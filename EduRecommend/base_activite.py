"""Activité des étudiants (consultations, favoris, ressources terminées) gardée dans la base
MySQL edurecommend_db_v2, pour qu'elle soit retrouvée à la connexion suivante.

Tables utilisées (elles existent déjà dans la base) :

  - user_interactions   : une ligne par action, avec son type :
                            view                  ressource ouverte (bibliothèque, historique, similaires)
                            recommendation_click  ressource ouverte depuis une recommandation
                            favorite_add / favorite_remove / completed
  - favorites           : les favoris actuels de l'étudiant ;
  - completed_resources : les ressources qu'il a marquées comme terminées.

Ces tables désignent l'étudiant par son compte (app_users.id). Le lien avec id_student est dans
student_profiles.id_student :
  - étudiant inscrit depuis l'application : son compte existe depuis l'inscription ;
  - étudiant OULAD : il n'a pas de compte au départ. Un compte technique est créé à sa première
    action (nom « Étudiant OULAD <id> », email oulad-<id>@edurecommend.invalid, sans profil : son
    profil reste celui des données OULAD).

Les clics OULAD d'origine ne sont jamais modifiés : l'activité faite dans l'application s'y AJOUTE.

Fonctions à appeler :
    load_activity(db_config, id_student) -> dictionnaire
        views     : {id_site: nombre de consultations}, de la plus récente à la plus ancienne
        favorites : ensemble d'id_site ;  completed : ensemble d'id_site
        events    : les 12 dernières actions, [(type d'action, id_site), ...], la plus récente d'abord
    record_action(db_config, id_student, resource, action, oulad=False)
        resource : (id_site, code_module, code_presentation)
        action   : un type d'action ci-dessus, ou "completed_remove" (ressource plus terminée)
        oulad    : True pour un étudiant OULAD (autorise la création de son compte technique)
    Les deux lèvent DatabaseUnavailable si la base ne répond pas (le message dit pourquoi).
"""
from base_etudiants import DatabaseUnavailable, _connect, _ensure_columns, _profile_columns

__all__ = ["load_activity", "record_action", "VIEW_ACTIONS", "OULAD_EMAIL_DOMAIN"]

VIEW_ACTIONS = ("view", "recommendation_click")      # les deux types d'action qui sont une consultation
LOGGED_ACTIONS = VIEW_ACTIONS + ("favorite_add", "favorite_remove", "completed")
OULAD_EMAIL_DOMAIN = "@edurecommend.invalid"         # email des comptes techniques (domaine qui n'existe pas)
N_EVENTS = 12                                        # nombre de dernières actions relues


def _user_id(conn, id_student, create_oulad=False):
    """Numéro de compte (app_users.id) de l'étudiant ; None s'il n'en a pas.
    create_oulad=True : crée le compte technique d'un étudiant OULAD s'il n'existe pas encore."""
    cur = conn.cursor()
    cur.execute("SELECT user_id FROM student_profiles WHERE id_student = %s", (id_student,))
    row = cur.fetchone()
    if row is None and create_oulad:
        cur.execute("INSERT INTO app_users (full_name, email, password_hash, role) VALUES (%s, %s, '', 'student')",
                    (f"Étudiant OULAD {id_student}", f"oulad-{id_student}{OULAD_EMAIL_DOMAIN}"))
        row = (cur.lastrowid,)
        cur.execute("INSERT INTO student_profiles (user_id, id_student) VALUES (%s, %s)", (row[0], id_student))
    cur.close()
    return None if row is None else row[0]


def _empty():
    return dict(views={}, favorites=set(), completed=set(), events=[])


def load_activity(db_config, id_student):
    """Ce que la base a gardé de l'activité de l'étudiant (voir l'en-tête du fichier).
    Tout est vide s'il n'a encore rien fait dans l'application."""
    conn = _connect(db_config)
    try:
        if "id_student" not in _profile_columns(conn):
            return _empty()             # base importée avant les inscriptions : personne n'a d'activité
        user_id = _user_id(conn, int(id_student))
        if user_id is None:
            return _empty()
        cur = conn.cursor()
        marks = ", ".join(["%s"] * len(VIEW_ACTIONS))
        cur.execute(f"SELECT id_site, COUNT(*), MAX(id) FROM user_interactions "
                    f"WHERE user_id = %s AND action IN ({marks}) GROUP BY id_site ORDER BY MAX(id) DESC",
                    (user_id, *VIEW_ACTIONS))
        views = {int(site): int(n) for site, n, _ in cur.fetchall()}
        cur.execute("SELECT id_site FROM favorites WHERE user_id = %s", (user_id,))
        favorites = {int(row[0]) for row in cur.fetchall()}
        cur.execute("SELECT id_site FROM completed_resources WHERE user_id = %s", (user_id,))
        completed = {int(row[0]) for row in cur.fetchall()}
        cur.execute("SELECT action, id_site FROM user_interactions WHERE user_id = %s "
                    "ORDER BY id DESC LIMIT %s", (user_id, N_EVENTS))
        events = [(str(action), int(site)) for action, site in cur.fetchall()]
        cur.close()
        return dict(views=views, favorites=favorites, completed=completed, events=events)
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"lecture de l'activité impossible : {exc}")
    finally:
        conn.close()


def record_action(db_config, id_student, resource, action, oulad=False):
    """Enregistre UNE action de l'étudiant sur une ressource (voir l'en-tête du fichier).
    Tout est écrit en une seule transaction : en cas d'erreur, rien n'est enregistré."""
    if action not in LOGGED_ACTIONS + ("completed_remove",):
        raise ValueError(f"action inconnue : {action}")
    key = tuple(resource)               # (id_site, code_module, code_presentation)
    conn = _connect(db_config)
    try:
        _ensure_columns(conn)
        user_id = _user_id(conn, int(id_student), create_oulad=oulad)
        if user_id is None:
            raise DatabaseUnavailable(f"l'étudiant {id_student} n'a pas de compte dans la base")
        cur = conn.cursor()
        if action == "favorite_add":
            cur.execute("INSERT IGNORE INTO favorites (user_id, id_site, code_module, code_presentation) "
                        "VALUES (%s, %s, %s, %s)", (user_id, *key))
        elif action == "favorite_remove":
            cur.execute("DELETE FROM favorites WHERE user_id = %s AND id_site = %s "
                        "AND code_module = %s AND code_presentation = %s", (user_id, *key))
        elif action == "completed":
            cur.execute("INSERT IGNORE INTO completed_resources (user_id, id_site, code_module, code_presentation) "
                        "VALUES (%s, %s, %s, %s)", (user_id, *key))
        elif action == "completed_remove":
            cur.execute("DELETE FROM completed_resources WHERE user_id = %s AND id_site = %s "
                        "AND code_module = %s AND code_presentation = %s", (user_id, *key))
        if action in LOGGED_ACTIONS:    # le journal des actions (« completed_remove » n'y a pas de type prévu)
            cur.execute("INSERT INTO user_interactions (user_id, id_site, code_module, code_presentation, action) "
                        "VALUES (%s, %s, %s, %s, %s)", (user_id, *key, action))
        conn.commit()
        cur.close()
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:               # connexion déjà perdue : rien à annuler
            pass
        raise DatabaseUnavailable(f"enregistrement de l'activité impossible : {exc}")
    finally:
        conn.close()
