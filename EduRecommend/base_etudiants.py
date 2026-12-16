"""Inscription des NOUVEAUX étudiants dans la base MySQL edurecommend_db_v2.

Un nouvel étudiant saisit ses informations une seule fois, à l'inscription. Elles sont
enregistrées dans trois tables de la base, et un identifiant id_student lui est attribué :

  - app_users              : nom, email (un email = un seul compte) ;
  - student_profiles       : région, tranche d'âge, niveau d'études, genre,
                             indice de précarité (imd_band) et id_student ;
  - user_module_selections : les modules choisis.

Les colonnes id_student et imd_band n'existent pas dans la table student_profiles
d'origine : elles sont ajoutées par le script de la base (edurecommend_db_v2_complet.sql)
et, si ce n'est pas encore fait, par ce fichier à la première inscription.

L'identifiant attribué est le plus grand id_student déjà connu + 1 : il ne peut donc pas
être confondu avec celui d'un étudiant OULAD.

Ce fichier ne dépend pas de Streamlit. Réglages de connexion : connexion_mysql.json
(lu par read_db_config).

Fonctions à appeler :
    register_student(db_config, name, email, modules, profile, min_id=0) -> id_student (entier)
        profile : {"region": ..., "age_band": ..., "highest_education": ..., "gender": ..., "imd_band": ...}
        erreurs : EmailAlreadyRegistered (email déjà inscrit) ou DatabaseUnavailable (base injoignable)
    load_registered_students(db_config) -> (etudiants, probleme)
        etudiants : dictionnaire id_student (texte) -> informations de l'étudiant
        probleme  : None si la base a répondu, sinon l'explication (texte)

Connexion :
    check_student_login(db_config, email, mot_de_passe) -> (id_student, doit_changer) ou None
    check_admin_login(db_config, email, mot_de_passe)   -> (nom, doit_changer) ou None
        doit_changer : True si la personne est entrée avec un mot de passe PROVISOIRE ; elle
        doit alors le remplacer avant toute autre chose. Un provisoire expire au bout de
        securite.TEMP_VALIDITY_MINUTES minutes : passé ce délai, il n'ouvre plus le compte.

Mot de passe oublié, en deux temps pour que l'étudiant ne se retrouve jamais enfermé dehors :
    find_student_account(db_config, email)        -> (nom, id_student) ou None
    (on envoie d'abord le mot de passe provisoire par email, et seulement s'il est parti :)
    set_student_password(db_config, email, provisoire)   -> écrit le provisoire et son expiration
    change_password(db_config, id_student, ancien, nouveau) -> True, ou False si l'ancien est faux
    update_email(db_config, id_student, email)  -> lève EmailAlreadyRegistered si elle est prise
Les mêmes opérations existent pour l'administrateur : find_admin_account,
set_admin_password et change_admin_password, qui travaillent sur l'email au lieu de
l'identifiant étudiant.
"""

import json
from pathlib import Path

from securite import TEMP_VALIDITY_MINUTES, hash_password, needs_rehash, verify_password

__all__ = ["read_db_config", "register_student", "load_registered_students", "check_student_login",
           "check_admin_login", "account_id", "load_profile", "update_profile",
           "find_student_account", "set_student_password", "change_password", "update_email", "update_name",
           "find_admin_account", "set_admin_password", "change_admin_password",
           "OULAD_EMAIL_DOMAIN", "EmailAlreadyRegistered", "DatabaseUnavailable"]

PASSWORD_PLACEHOLDER = "A_REMPLIR"   # valeur du fichier modèle : mot de passe pas encore saisi
PROFILE_COLUMNS = ["region", "age_band", "highest_education", "gender", "imd_band"]
OULAD_EMAIL_DOMAIN = "@edurecommend.invalid"   # email des comptes techniques des étudiants OULAD
DUPLICATE_KEY = 1062                 # code d'erreur MySQL : valeur déjà présente dans une colonne unique


def read_db_config(path):
    """Lit connexion_mysql.json (host, port, user, password, database). None si le fichier
    n'existe pas ou n'est pas lisible."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class DatabaseUnavailable(Exception):
    """La base ne répond pas ou n'a pas la structure attendue (le message dit pourquoi)."""


class EmailAlreadyRegistered(Exception):
    """Cet email a déjà un compte ; .id_student donne l'identifiant déjà attribué (ou None)."""

    def __init__(self, id_student):
        super().__init__("email déjà inscrit")
        self.id_student = id_student


def _connect(cfg):
    """Ouvre la connexion ; lève DatabaseUnavailable avec une explication lisible."""
    if not cfg:
        raise DatabaseUnavailable("fichier connexion_mysql.json absent ou illisible")
    if cfg.get("password") == PASSWORD_PLACEHOLDER:
        raise DatabaseUnavailable("mot de passe MySQL non renseigné dans connexion_mysql.json")
    try:
        import mysql.connector          # installé avec : pip install mysql-connector-python
    except ImportError:
        raise DatabaseUnavailable("module mysql-connector-python non installé "
                                  "(pip install mysql-connector-python)")
    try:
        return mysql.connector.connect(
            host=cfg.get("host", "localhost"), port=int(cfg.get("port", 3306)),
            user=cfg.get("user", "root"), password=cfg.get("password", ""),
            database=cfg.get("database", "edurecommend_db_v2"), connection_timeout=5,
        )
    except Exception as exc:
        raise DatabaseUnavailable(f"connexion à MySQL impossible : {exc}")


def _profile_columns(conn):
    """Noms des colonnes de la table student_profiles (ensemble vide si la table n'existe pas)."""
    cur = conn.cursor()
    cur.execute("SELECT COLUMN_NAME FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'student_profiles'")
    columns = {str(row[0]).lower() for row in cur.fetchall()}
    cur.close()
    return columns


def _ensure_columns(conn):
    """Ajoute à student_profiles les colonnes imd_band et id_student si elles manquent."""
    columns = _profile_columns(conn)
    if not columns:
        raise DatabaseUnavailable("la table student_profiles n'existe pas dans la base "
                                  "(importer d'abord edurecommend_db_v2_complet.sql)")
    cur = conn.cursor()
    if "imd_band" not in columns:
        cur.execute("ALTER TABLE student_profiles ADD COLUMN imd_band VARCHAR(50) NULL")
    if "id_student" not in columns:
        cur.execute("ALTER TABLE student_profiles ADD COLUMN id_student INT NULL, "
                    "ADD UNIQUE KEY uq_student_profiles_id_student (id_student)")
    cur.close()


def _ensure_password_columns(conn):
    """Ajoute à app_users la colonne mdp_provisoire_expire si elle manque.
    NULL = mot de passe normal ; une date = mot de passe provisoire, valable jusqu'à cette date."""
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() "
                "AND TABLE_NAME = 'app_users' AND COLUMN_NAME = 'mdp_provisoire_expire'")
    if cur.fetchone()[0] == 0:
        cur.execute("ALTER TABLE app_users ADD COLUMN mdp_provisoire_expire DATETIME NULL")
    cur.close()


def _next_id_student(cur, min_id):
    """Plus grand id_student connu (étudiants OULAD, étudiants déjà inscrits, min_id) + 1."""
    highest = int(min_id or 0)
    for table in ("oulad_students", "student_profiles"):
        try:
            cur.execute(f"SELECT MAX(id_student) FROM {table}")
            value = cur.fetchone()[0]
        except Exception:               # table absente : on l'ignore
            value = None
        if value is not None:
            highest = max(highest, int(value))
    return highest + 1


def register_student(db_config, name, email, modules, profile, min_id=0, password=None):
    """Enregistre un nouvel étudiant et renvoie l'id_student qui lui est attribué.

    name, email : texte ; modules : liste de codes ("BBB", "DDD", "FFF") ;
    profile : dictionnaire avec les clés de PROFILE_COLUMNS (valeur vide = non renseignée) ;
    min_id : l'identifiant attribué sera strictement plus grand que ce nombre ;
    password : le mot de passe choisi par l'étudiant. Seule son empreinte est enregistrée
               (voir securite.py) ; le mot de passe lui-même n'est gardé nulle part.

    Tout est écrit en une seule transaction : en cas d'erreur, rien n'est enregistré."""
    email = email.strip().lower()
    values = [(profile.get(col) or None) for col in PROFILE_COLUMNS]
    conn = _connect(db_config)
    try:
        import mysql.connector
        _ensure_columns(conn)
        cur = conn.cursor()

        # 1) un email = un seul compte
        cur.execute("SELECT p.id_student FROM app_users u "
                    "LEFT JOIN student_profiles p ON p.user_id = u.id WHERE u.email = %s", (email,))
        row = cur.fetchone()
        if row is not None:
            raise EmailAlreadyRegistered(row[0])

        for attempt in range(3):        # nouvel essai si un autre inscrit a pris le même identifiant
            try:                        # (mysql-connector ouvre la transaction tout seul)
                # 2) le compte, avec l'EMPREINTE du mot de passe (jamais le mot de passe)
                cur.execute("INSERT INTO app_users (full_name, email, password_hash, role) "
                            "VALUES (%s, %s, %s, 'student')",
                            (name.strip(), email, hash_password(password) if password else ""))
                user_id = cur.lastrowid
                # 3) le profil, avec l'identifiant attribué
                id_student = _next_id_student(cur, min_id)
                cur.execute("INSERT INTO student_profiles "
                            "(user_id, region, age_band, highest_education, gender, imd_band, id_student) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s)", (user_id, *values, id_student))
                # 4) les modules choisis
                cur.executemany("INSERT INTO user_module_selections (user_id, code_module) VALUES (%s, %s)",
                                [(user_id, module) for module in sorted(set(modules))])
                conn.commit()
                cur.close()
                return id_student
            except mysql.connector.Error as exc:
                conn.rollback()
                if exc.errno == DUPLICATE_KEY and "email" in str(exc).lower():
                    raise EmailAlreadyRegistered(None)
                if exc.errno == DUPLICATE_KEY and attempt < 2:
                    continue            # identifiant déjà pris entre-temps : on recalcule
                raise
    except (EmailAlreadyRegistered, DatabaseUnavailable):
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"enregistrement impossible : {exc}")
    finally:
        conn.close()


def load_registered_students(db_config):
    """Étudiants inscrits depuis l'application : ({id_student: informations}, problème).

    informations : dictionnaire avec name, modules (ensemble) et les clés de PROFILE_COLUMNS
    ("" si non renseignée). Dictionnaire vide si personne n'est inscrit ou si la base ne répond pas."""
    try:
        conn = _connect(db_config)
    except DatabaseUnavailable as exc:
        return {}, str(exc)
    try:
        if not {"id_student", "imd_band"} <= _profile_columns(conn):
            return {}, None             # personne ne s'est encore inscrit depuis l'application
        cur = conn.cursor()
        cur.execute("SELECT p.id_student, u.full_name, u.email, p.region, p.age_band, "
                    "p.highest_education, p.gender, p.imd_band FROM student_profiles p "
                    "JOIN app_users u ON u.id = p.user_id "
                    "WHERE p.id_student IS NOT NULL ORDER BY p.id_student")
        students = {}
        for sid, name, email, *values in cur.fetchall():
            students[str(sid)] = dict(name=name or "", email=email or "", modules=set(),
                                      **{col: (v or "") for col, v in zip(PROFILE_COLUMNS, values)})
        cur.execute("SELECT p.id_student, m.code_module FROM user_module_selections m "
                    "JOIN student_profiles p ON p.user_id = m.user_id WHERE p.id_student IS NOT NULL")
        for sid, module in cur.fetchall():
            if str(sid) in students:
                students[str(sid)]["modules"].add(module)
        cur.close()
        return students, None
    except Exception as exc:
        return {}, f"lecture des étudiants inscrits impossible : {exc}"
    finally:
        conn.close()


def _login(db_config, email, password, role):
    """Vérifie un couple (email, mot de passe) pour ce rôle.
    Renvoie (ligne du compte, doit_changer) si le mot de passe correspond, None sinon.
    Un mot de passe provisoire expiré ne correspond plus à rien."""
    conn = _connect(db_config)
    try:
        _ensure_password_columns(conn)
        cur = conn.cursor()
        # colonnes 0 à 2 : compte ; 3 : provisoire ? ; 4 : provisoire expiré ? (5 : id_student)
        colonnes = ("u.id, u.full_name, u.password_hash, u.mdp_provisoire_expire IS NOT NULL, "
                    "COALESCE(u.mdp_provisoire_expire < NOW(), 0)")
        jointure = ""
        if role == "student":                 # on veut aussi l'id_student, qui est dans le profil
            colonnes += ", p.id_student"
            jointure = "LEFT JOIN student_profiles p ON p.user_id = u.id"
        ident = email.strip().lower()
        if role == "student" and ident.isdigit():
            # un étudiant peut aussi se connecter avec son identifiant (id_student)
            condition, valeur = "p.id_student = %s", int(ident)
        else:
            condition, valeur = "u.email = %s", ident
        cur.execute(f"SELECT {colonnes} FROM app_users u {jointure} "
                    f"WHERE {condition} AND u.role = %s AND u.is_active = 1", (valeur, role))
        row = cur.fetchone()
        cur.close()
        stored = row[2] if row else ""
        if not verify_password(password, stored):
            return None
        provisoire, expire = bool(row[3]), bool(row[4])
        if provisoire and expire:
            return None                     # provisoire périmé : il faut en redemander un
        if not provisoire and needs_rehash(stored):
            # ancienne empreinte (moins d'itérations) : on la refait maintenant qu'on a le mot de passe
            cur = conn.cursor()
            cur.execute("UPDATE app_users SET password_hash = %s WHERE id = %s",
                        (hash_password(password), row[0]))
            conn.commit()
            cur.close()
        return row, provisoire
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"vérification impossible : {exc}")
    finally:
        conn.close()


def check_student_login(db_config, email, password):
    """(id_student en texte, doit_changer) si le couple identifiant / mot de passe est celui
    d'un étudiant inscrit dans l'application, None sinon. `email` peut être l'adresse email
    ou l'identifiant étudiant (id_student, que des chiffres)."""
    found = _login(db_config, email, password, "student")
    if found is None or found[0][5] is None:
        return None
    return str(found[0][5]), found[1]


def check_admin_login(db_config, email, password):
    """(nom, doit_changer) si le couple email / mot de passe est celui d'un compte de rôle
    « admin », None sinon. Ce compte se crée dans la base (voir le LISEZ-MOI)."""
    found = _login(db_config, email, password, "admin")
    return None if found is None else ((found[0][1] or email), found[1])


def update_name(db_config, id_student, name):
    """Change le nom d'un étudiant inscrit (colonne app_users.full_name)."""
    name = name.strip()
    if not name:
        raise ValueError("nom vide")
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute("UPDATE app_users u JOIN student_profiles p ON p.user_id = u.id "
                    "SET u.full_name = %s WHERE p.id_student = %s AND u.role = 'student'",
                    (name[:150], int(id_student)))
        conn.commit()
        cur.close()
    except Exception as exc:
        raise DatabaseUnavailable(f"changement de nom impossible : {exc}")
    finally:
        conn.close()


def update_email(db_config, id_student, email):
    """Change l'adresse email d'un étudiant inscrit.

    Lève EmailAlreadyRegistered si un autre compte utilise déjà cette adresse : un email
    reste un email, et c'est avec lui que l'étudiant se connecte."""
    email = email.strip().lower()
    conn = _connect(db_config)
    try:
        import mysql.connector
        cur = conn.cursor()
        cur.execute("SELECT u.id FROM app_users u JOIN student_profiles p ON p.user_id = u.id "
                    "WHERE p.id_student = %s AND u.role = 'student'", (int(id_student),))
        row = cur.fetchone()
        if row is None:
            raise DatabaseUnavailable(f"l'étudiant {id_student} n'a pas de compte dans la base")
        try:
            cur.execute("UPDATE app_users SET email = %s WHERE id = %s", (email, row[0]))
            conn.commit()
        except mysql.connector.Error as exc:
            conn.rollback()
            if exc.errno == DUPLICATE_KEY:
                raise EmailAlreadyRegistered(None)
            raise
        cur.close()
    except (EmailAlreadyRegistered, DatabaseUnavailable):
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"changement d'email impossible : {exc}")
    finally:
        conn.close()


def find_student_account(db_config, email):
    """(nom, id_student) de l'étudiant inscrit qui a cette adresse, ou None si elle est inconnue.

    Ne répond que pour les étudiants inscrits depuis l'application. Les comptes techniques des
    étudiants OULAD sont écartés ."""
    email = email.strip().lower()
    if email.endswith(OULAD_EMAIL_DOMAIN):
        return None
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute("SELECT u.full_name, p.id_student FROM app_users u "
                    "LEFT JOIN student_profiles p ON p.user_id = u.id "
                    "WHERE u.email = %s AND u.role = 'student' AND u.is_active = 1", (email,))
        row = cur.fetchone()
        cur.close()
        if row is None or row[1] is None:
            return None
        return (row[0] or "étudiant"), str(row[1])
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"recherche du compte impossible : {exc}")
    finally:
        conn.close()


def find_admin_account(db_config, email):
    """(nom, None) du compte administrateur qui a cette adresse, ou None si elle est inconnue.

    Le deuxième élément est toujours None : un administrateur n'a pas d'identifiant étudiant.
    La forme du résultat reste celle de find_student_account pour que « mot de passe oublié »
    traite les deux cas de la même façon."""
    email = email.strip().lower()
    conn = _connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute("SELECT full_name FROM app_users "
                    "WHERE email = %s AND role = 'admin' AND is_active = 1", (email,))
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        return (row[0] or "administrateur"), None
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"recherche du compte impossible : {exc}")
    finally:
        conn.close()


def set_admin_password(db_config, email, nouveau):
    """Remplace le mot de passe d'un compte administrateur. Mêmes précautions que pour un
    étudiant : à n'appeler qu'une fois le mot de passe provisoire effectivement parti."""
    _set_password(db_config, email, nouveau, "admin")


def change_admin_password(db_config, email, ancien, nouveau):
    """Change le mot de passe d'un administrateur qui connaît l'ancien.

    True si c'est fait, False si `ancien` ne correspond pas."""
    email = email.strip().lower()
    conn = _connect(db_config)
    try:
        _ensure_password_columns(conn)      # avant toute lecture : la colonne doit exister
        cur = conn.cursor()
        cur.execute("SELECT id, password_hash FROM app_users "
                    "WHERE email = %s AND role = 'admin' AND is_active = 1", (email,))
        row = cur.fetchone()
        if row is None or not verify_password(ancien, row[1]):
            cur.close()
            return False
        cur.execute("UPDATE app_users SET password_hash = %s, mdp_provisoire_expire = NULL "
                    "WHERE id = %s", (hash_password(nouveau), row[0]))
        conn.commit()
        cur.close()
        return True
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"changement de mot de passe impossible : {exc}")
    finally:
        conn.close()


def set_student_password(db_config, email, nouveau):
    """Remplace le mot de passe de ce compte par un mot de passe PROVISOIRE, valable
    securite.TEMP_VALIDITY_MINUTES minutes et à changer dès la connexion suivante.
    Seule l'empreinte est enregistrée.

    À n'appeler qu'une fois le mot de passe provisoire effectivement parti : écrit avant
    l'envoi, un email qui échoue laisserait l'étudiant avec un mot de passe inconnu de tous."""
    _set_password(db_config, email, nouveau, "student")


def _set_password(db_config, email, nouveau, role):
    """Écrit l'empreinte du mot de passe PROVISOIRE sur le compte qui a cette adresse et ce
    rôle, avec sa date d'expiration (calculée par MySQL, pour ne pas dépendre de l'heure du PC)."""
    email = email.strip().lower()
    conn = _connect(db_config)
    try:
        _ensure_password_columns(conn)
        cur = conn.cursor()
        cur.execute("UPDATE app_users SET password_hash = %s, "
                    "mdp_provisoire_expire = NOW() + INTERVAL %s MINUTE "
                    "WHERE email = %s AND role = %s AND is_active = 1",
                    (hash_password(nouveau), int(TEMP_VALIDITY_MINUTES), email, role))
        touchees = cur.rowcount
        conn.commit()
        cur.close()
        if touchees == 0:
            raise DatabaseUnavailable("aucun compte ne correspond à cette adresse")
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"changement de mot de passe impossible : {exc}")
    finally:
        conn.close()


def change_password(db_config, id_student, ancien, nouveau):
    """Change le mot de passe d'un étudiant qui connaît l'ancien.

    True si c'est fait, False si `ancien` ne correspond pas — ou si l'étudiant n'a pas de
    mot de passe enregistré, ce qui est le cas des étudiants OULAD."""
    conn = _connect(db_config)
    try:
        _ensure_password_columns(conn)      # avant toute lecture : la colonne doit exister
        cur = conn.cursor()
        cur.execute("SELECT u.id, u.password_hash FROM app_users u "
                    "JOIN student_profiles p ON p.user_id = u.id "
                    "WHERE p.id_student = %s AND u.role = 'student' AND u.is_active = 1",
                    (int(id_student),))
        row = cur.fetchone()
        if row is None or not verify_password(ancien, row[1]):
            cur.close()
            return False
        cur.execute("UPDATE app_users SET password_hash = %s, mdp_provisoire_expire = NULL "
                    "WHERE id = %s", (hash_password(nouveau), row[0]))
        conn.commit()
        cur.close()
        return True
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        raise DatabaseUnavailable(f"changement de mot de passe impossible : {exc}")
    finally:
        conn.close()


def account_id(conn, id_student, create_oulad=False):
    """Numéro de compte (app_users.id) de l'étudiant ; None s'il n'en a pas.

    create_oulad=True crée le compte technique d'un étudiant OULAD s'il n'en a pas encore :
    ces étudiants viennent du jeu de données et n'ont pas de compte tant qu'ils n'ont rien
    fait dans l'application."""
    cur = conn.cursor()
    cur.execute("SELECT user_id FROM student_profiles WHERE id_student = %s", (id_student,))
    row = cur.fetchone()
    if row is None and create_oulad:
        cur.execute("INSERT INTO app_users (full_name, email, password_hash, role) "
                    "VALUES (%s, %s, '', 'student')",
                    (f"Étudiant OULAD {id_student}", f"oulad-{id_student}{OULAD_EMAIL_DOMAIN}"))
        row = (cur.lastrowid,)
        cur.execute("INSERT INTO student_profiles (user_id, id_student) VALUES (%s, %s)",
                    (row[0], id_student))
    cur.close()
    return None if row is None else row[0]


def load_profile(db_config, id_student):
    """Profil enregistré dans la base pour cet id_student, ou None s'il n'y en a pas.

    Pour un étudiant OULAD, ce profil n'existe que s'il l'a modifié dans l'application ;
    il remplace alors celui du fichier de caractéristiques."""
    try:
        conn = _connect(db_config)
    except DatabaseUnavailable:
        return None
    try:
        if "id_student" not in _profile_columns(conn):
            return None
        cur = conn.cursor()
        cur.execute(f"SELECT {', '.join(PROFILE_COLUMNS)} FROM student_profiles "
                    "WHERE id_student = %s", (int(id_student),))
        row = cur.fetchone()
        cur.close()
        if row is None or not any(row):          # ligne absente, ou profil entièrement vide
            return None
        return {col: (v or "") for col, v in zip(PROFILE_COLUMNS, row)}
    except Exception:
        return None
    finally:
        conn.close()


def update_profile(db_config, id_student, profile, oulad=False):
    """Enregistre le profil modifié d'un étudiant. `profile` a les clés de PROFILE_COLUMNS.
    oulad=True autorise la création du compte technique d'un étudiant OULAD qui n'en a pas."""
    values = [(profile.get(col) or None) for col in PROFILE_COLUMNS]
    conn = _connect(db_config)
    try:
        _ensure_columns(conn)
        user_id = account_id(conn, int(id_student), create_oulad=oulad)
        if user_id is None:
            raise DatabaseUnavailable(f"l'étudiant {id_student} n'a pas de compte dans la base")
        cur = conn.cursor()
        cur.execute("UPDATE student_profiles SET " + ", ".join(f"{c} = %s" for c in PROFILE_COLUMNS)
                    + " WHERE user_id = %s", (*values, user_id))
        conn.commit()
        cur.close()
    except DatabaseUnavailable:
        raise
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        raise DatabaseUnavailable(f"enregistrement du profil impossible : {exc}")
    finally:
        conn.close()
