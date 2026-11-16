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
(lu par noms_ressources.read_db_config).

Fonctions à appeler :
    register_student(db_config, name, email, modules, profile, min_id=0) -> id_student (entier)
        profile : {"region": ..., "age_band": ..., "highest_education": ..., "gender": ..., "imd_band": ...}
        erreurs : EmailAlreadyRegistered (email déjà inscrit) ou DatabaseUnavailable (base injoignable)
    load_registered_students(db_config) -> (etudiants, probleme)
        etudiants : dictionnaire id_student (texte) -> informations de l'étudiant
        probleme  : None si la base a répondu, sinon l'explication (texte)
"""

__all__ = ["register_student", "load_registered_students",
           "EmailAlreadyRegistered", "DatabaseUnavailable"]

PASSWORD_PLACEHOLDER = "A_REMPLIR"   # valeur du fichier modèle : mot de passe pas encore saisi
PROFILE_COLUMNS = ["region", "age_band", "highest_education", "gender", "imd_band"]
DUPLICATE_KEY = 1062                 # code d'erreur MySQL : valeur déjà présente dans une colonne unique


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


def register_student(db_config, name, email, modules, profile, min_id=0):
    """Enregistre un nouvel étudiant et renvoie l'id_student qui lui est attribué.

    name, email : texte ; modules : liste de codes ("BBB", "DDD", "FFF") ;
    profile : dictionnaire avec les clés de PROFILE_COLUMNS (valeur vide = non renseignée) ;
    min_id : l'identifiant attribué sera strictement plus grand que ce nombre.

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
                # 2) le compte. Pas de mot de passe dans l'application : password_hash reste vide.
                cur.execute("INSERT INTO app_users (full_name, email, password_hash, role) "
                            "VALUES (%s, %s, '', 'student')", (name.strip(), email))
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
        cur.execute("SELECT p.id_student, u.full_name, p.region, p.age_band, p.highest_education, "
                    "p.gender, p.imd_band FROM student_profiles p JOIN app_users u ON u.id = p.user_id "
                    "WHERE p.id_student IS NOT NULL ORDER BY p.id_student")
        students = {}
        for sid, name, *values in cur.fetchall():
            students[str(sid)] = dict(name=name or "", modules=set(),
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
