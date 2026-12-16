"""Ce que l'application produit elle-même et qui sert à TOUT LE MONDE, par opposition à
base_activite.py qui ne rend à un étudiant que sa propre activité.

Trois apports, lus dans la même base edurecommend_db_v2 que le reste :

  - les ressources ajoutées depuis l'espace administrateur (table app_resources, créée au
    besoin par ce fichier). Ce sont de vraies ressources, avec une adresse web, qui viennent
    s'ajouter au catalogue OULAD ;
  - les consultations enregistrées dans user_interactions, qui viennent s'ajouter aux clics
    des fichiers OULAD ;
  - les PDF RÉELS rattachés à des ressources OULAD existantes (table ressources_reelles,
    créée au besoin). La ressource garde son id_site, donc tout son historique de clics : les
    modèles la classent comme avant, l'application affiche simplement le PDF à la place du
    nom fictif. Rien n'est fabriqué : aucune consultation n'est ajoutée.

Les deux entrent dans la matrice étudiants x ressources sur laquelle tournent les modèles. Une
ressource ajoutée hier et consultée par trois étudiants devient donc recommandable aux autres,
exactement comme une ressource du jeu de données.

Les identifiants des ressources ajoutées commencent à CATALOGUE_START, bien au-dessus des
id_site d'OULAD : aucune collision possible avec le catalogue d'origine.

Fonctions à appeler :
    content_stamp(db_config)        -> empreinte de l'état de la base, ou None si elle ne répond pas
        Sert de clé de mémoire : tant qu'elle ne change pas, rien n'est relu ni recalculé.
    load_added_resources(db_config) -> liste de dictionnaires (id_site, nom, url, module, ...)
    load_shared_clicks(db_config)   -> [(id_student, id_site, nombre de consultations), ...]
    load_shared_profiles(db_config) -> [(id_student, région, tranche d'âge, ...), ...]
    add_resource(db_config, nom, url, module, presentation, type_activite) -> id_site attribué
    remove_resource(db_config, id_site)
    load_real_resources(db_config)  -> {id_site: {"titre": ..., "lien": ...}}
    attach_real_resource(db_config, id_site, titre, lien)  (remplace un rattachement existant)
    detach_real_resource(db_config, id_site)
"""
from base_etudiants import OULAD_EMAIL_DOMAIN, DatabaseUnavailable, _connect

__all__ = ["content_stamp", "load_added_resources", "load_shared_clicks", "load_shared_profiles",
           "add_resource", "remove_resource", "load_real_resources", "attach_real_resource",
           "detach_real_resource", "CATALOGUE_START", "DatabaseUnavailable"]

CATALOGUE_START = 9_000_000      # premier id_site attribué à une ressource ajoutée
VIEW_ACTIONS = ("view", "recommendation_click")
# Comptes de démonstration (étudiants OULAD, mot de passe connu de tous) : leurs consultations
# restent les leurs mais n'entrent pas dans la matrice partagée. Sinon, n'importe qui pourrait
# se connecter sur l'un d'eux et fausser les recommandations des vrais étudiants.
DEMO_EMAIL_PATTERN = "%" + OULAD_EMAIL_DOMAIN
PROFILE_COLUMNS = ["region", "age_band", "highest_education", "gender", "imd_band"]

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS app_resources (
  id_site           INT PRIMARY KEY,
  nom               VARCHAR(255) NOT NULL,
  url               VARCHAR(500) DEFAULT '',
  code_module       VARCHAR(10)  NOT NULL,
  code_presentation VARCHAR(10)  NOT NULL,
  activity_type     VARCHAR(40)  DEFAULT 'resource',
  added_at          DATETIME     DEFAULT CURRENT_TIMESTAMP
) CHARACTER SET utf8mb4
"""


# Un PDF réel par ressource OULAD. `lien` : une adresse https://…, ou le nom d'un fichier
# déposé dans le dossier static/pdf_reels/ de l'application.
CREATE_REELLES_SQL = """
CREATE TABLE IF NOT EXISTS ressources_reelles (
  id_site      INT PRIMARY KEY,
  titre        VARCHAR(200) NOT NULL,
  lien         VARCHAR(500) NOT NULL,
  rattache_le  DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) CHARACTER SET utf8mb4
"""


def _tables(conn, table="app_resources"):
    cur = conn.cursor()
    cur.execute("SHOW TABLES LIKE %s", (table,))
    existe = cur.fetchone() is not None
    cur.close()
    return existe


def _ensure_table(conn):
    """Crée app_resources si elle n'est pas encore là. La base livrée ne la contient pas :
    plutôt que d'imposer un script à exécuter, l'application la crée au premier besoin."""
    if not _tables(conn):
        cur = conn.cursor()
        cur.execute(CREATE_SQL)
        conn.commit()
        cur.close()


def content_stamp(db_config):
    """Empreinte de l'état de la base : (nombre de consultations, dernière consultation,
    nombre de ressources ajoutées, dernière ressource ajoutée).

    Sert uniquement de clé de mémoire. Tant qu'elle ne bouge pas, l'application garde ses
    modèles en mémoire ; dès qu'un étudiant consulte une ressource ou qu'on en ajoute une,
    elle change et tout est reconstruit. C'est une requête minuscule, faite à chaque
    affichage ; les calculs lourds, eux, ne sont refaits que si elle a changé.

    None quand la base ne répond pas : l'application tourne alors sur les seuls fichiers."""
    try:
        conn = _connect(db_config)
    except DatabaseUnavailable:
        return None
    try:
        cur = conn.cursor()
        marks = ", ".join(["%s"] * len(VIEW_ACTIONS))
        cur.execute(f"SELECT COUNT(*), COALESCE(MAX(i.id), 0) FROM user_interactions i "
                    f"JOIN app_users u ON u.id = i.user_id "
                    f"WHERE i.action IN ({marks}) AND u.email NOT LIKE %s",
                    (*VIEW_ACTIONS, DEMO_EMAIL_PATTERN))
        clics = cur.fetchone()
        ressources = (0, 0)
        if _tables(conn):
            cur.execute("SELECT COUNT(*), COALESCE(MAX(id_site), 0) FROM app_resources")
            ressources = cur.fetchone()
        cur.close()
        return (int(clics[0]), int(clics[1]), int(ressources[0]), int(ressources[1]))
    except Exception:
        return None
    finally:
        conn.close()


def load_added_resources(db_config):
    """Les ressources ajoutées depuis l'espace administrateur, de la plus récente à la plus
    ancienne. Liste vide si la table n'existe pas encore."""
    conn = _connect(db_config)
    try:
        if not _tables(conn):
            return []
        cur = conn.cursor()
        cur.execute("SELECT id_site, nom, url, code_module, code_presentation, activity_type, "
                    "added_at FROM app_resources ORDER BY id_site DESC")
        lignes = cur.fetchall()
        cur.close()
        return [dict(id_site=int(r[0]), nom=r[1], url=r[2] or "", code_module=r[3],
                     code_presentation=r[4], activity_type=r[5] or "resource", added_at=r[6])
                for r in lignes]
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"lecture des ressources ajoutées impossible : {exc}")
    finally:
        conn.close()


def load_shared_clicks(db_config):
    """Les consultations enregistrées dans l'application par les étudiants INSCRITS :
    [(id_student, id_site, nombre de consultations), ...]. Celles des comptes de démonstration
    (étudiants OULAD) sont écartées : elles ne modifient pas les recommandations des autres.

    Une consultation n'est pas la même chose qu'un clic OULAD, qui compte les clics d'une
    journée. Les deux sont ramenés à la même échelle par le logarithme au moment de
    construire la matrice, comme les clics d'origine."""
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        marks = ", ".join(["%s"] * len(VIEW_ACTIONS))
        cur.execute(f"SELECT p.id_student, i.id_site, COUNT(*) FROM user_interactions i "
                    f"JOIN student_profiles p ON p.user_id = i.user_id "
                    f"JOIN app_users u ON u.id = i.user_id "
                    f"WHERE i.action IN ({marks}) AND p.id_student IS NOT NULL "
                    f"AND u.email NOT LIKE %s "
                    f"GROUP BY p.id_student, i.id_site", (*VIEW_ACTIONS, DEMO_EMAIL_PATTERN))
        lignes = cur.fetchall()
        cur.close()
        return [(str(a), int(b), int(c)) for a, b, c in lignes]
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"lecture de l'activité partagée impossible : {exc}")
    finally:
        conn.close()


def load_shared_profiles(db_config):
    """Les caractéristiques des étudiants inscrits dans l'application, au même format que le
    fichier OULAD : [(id_student, region, age_band, highest_education, gender, imd_band), ...].

    Sans elles, un inscrit entrerait dans la matrice sans profil, et le modèle hybride ne
    saurait pas le rapprocher des autres."""
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute("SELECT id_student, " + ", ".join(PROFILE_COLUMNS) +
                    " FROM student_profiles WHERE id_student IS NOT NULL")
        lignes = cur.fetchall()
        cur.close()
        return [(str(r[0]),) + tuple((x or "") for x in r[1:]) for r in lignes]
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"lecture des profils inscrits impossible : {exc}")
    finally:
        conn.close()


def add_resource(db_config, nom, url, module, presentation, type_activite="resource"):
    """Ajoute une vraie ressource au catalogue et renvoie l'id_site qui lui a été attribué.

    Le numéro suit le dernier attribué, en partant de CATALOGUE_START : il ne peut donc pas
    entrer en conflit avec un id_site d'OULAD."""
    nom = (nom or "").strip()
    if not nom:
        raise ValueError("le nom de la ressource est vide")
    conn = _connect(db_config)
    try:
        _ensure_table(conn)
        cur = conn.cursor()
        cur.execute("SELECT COALESCE(MAX(id_site), %s) FROM app_resources", (CATALOGUE_START - 1,))
        id_site = int(cur.fetchone()[0]) + 1
        cur.execute("INSERT INTO app_resources (id_site, nom, url, code_module, code_presentation, "
                    "activity_type) VALUES (%s, %s, %s, %s, %s, %s)",
                    (id_site, nom, (url or "").strip(), module, presentation, type_activite))
        conn.commit()
        cur.close()
        return id_site
    except (DatabaseUnavailable, ValueError):
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"ajout de la ressource impossible : {exc}")
    finally:
        conn.close()


def remove_resource(db_config, id_site):
    """Retire une ressource ajoutée. Les consultations déjà enregistrées restent dans
    user_interactions ."""
    conn = _connect(db_config)
    try:
        if not _tables(conn):
            return
        cur = conn.cursor()
        cur.execute("DELETE FROM app_resources WHERE id_site = %s", (int(id_site),))
        conn.commit()
        cur.close()
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"suppression de la ressource impossible : {exc}")
    finally:
        conn.close()


# ----------------------------------------------------------------------------- PDF réels
def load_real_resources(db_config):
    """{id_site: {"titre": ..., "lien": ...}} pour les ressources OULAD auxquelles un PDF réel
    est rattaché ; dictionnaire vide si la table n'existe pas encore."""
    conn = _connect(db_config)
    try:
        if not _tables(conn, "ressources_reelles"):
            return {}
        cur = conn.cursor()
        cur.execute("SELECT id_site, titre, lien FROM ressources_reelles ORDER BY id_site")
        rows = cur.fetchall()
        cur.close()
        return {int(r[0]): {"titre": r[1], "lien": r[2]} for r in rows}
    except Exception as exc:
        raise DatabaseUnavailable(f"lecture des ressources réelles impossible : {exc}")
    finally:
        conn.close()


def attach_real_resource(db_config, id_site, titre, lien):
    """Rattache un PDF réel à la ressource `id_site` (une ressource OULAD existante). Un PDF
    déjà rattaché à cette ressource est remplacé."""
    titre, lien = (titre or "").strip(), (lien or "").strip()
    if not titre:
        raise ValueError("le titre du PDF est vide")
    if not lien:
        raise ValueError("aucun PDF ni aucune adresse")
    if int(id_site) >= CATALOGUE_START:
        raise ValueError("un PDF réel se rattache à une ressource OULAD, pas à une ressource ajoutée")
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute(CREATE_REELLES_SQL)
        cur.execute("INSERT INTO ressources_reelles (id_site, titre, lien) VALUES (%s, %s, %s) "
                    "ON DUPLICATE KEY UPDATE titre = VALUES(titre), lien = VALUES(lien)",
                    (int(id_site), titre[:200], lien[:500]))
        conn.commit()
        cur.close()
    except Exception as exc:
        raise DatabaseUnavailable(f"rattachement impossible : {exc}")
    finally:
        conn.close()


def detach_real_resource(db_config, id_site):
    """Retire le PDF rattaché à `id_site` : la ressource redevient une ressource OULAD ordinaire."""
    conn = _connect(db_config)
    try:
        if not _tables(conn, "ressources_reelles"):
            return
        cur = conn.cursor()
        cur.execute("DELETE FROM ressources_reelles WHERE id_site = %s", (int(id_site),))
        conn.commit()
        cur.close()
    except Exception as exc:
        raise DatabaseUnavailable(f"retrait impossible : {exc}")
    finally:
        conn.close()
