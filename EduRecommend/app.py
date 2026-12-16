"""EduRecommend - application Streamlit de recommandation de ressources pédagogiques,
construite sur les données OULAD.
Lancer avec :  streamlit run app.py

Les données arrivent par donnees_oulad.py, au format standard (interactions, ressources,
etudiants) . Fichiers attendus à côté de app.py :
  - les fichiers OULAD listés dans donnees_oulad.py (catalogue, clics, caractéristiques)
  - connexion_mysql.json : réglages de connexion à la base edurecommend_db_v2, où sont
        enregistrés les noms fictifs des ressources (à défaut : ressources_fictives.csv)
  - precision_modeles.json : score global mesuré par evaluer_modeles.py (bouton « Meilleur modèle »)
  - popularite.py, knn_users.py, hybride.py, knn_items.py, reco_utils.py
  - base_etudiants.py : enregistre les nouveaux étudiants dans la base (inscription)
  - base_activite.py  : garde dans la base les consultations, favoris et ressources terminées
  - securite.py       : empreintes des mots de passe
  - courriel.py       : envoie par email l'identifiant d'un inscrit, et les mots de passe
                        provisoires après un oubli (réglages : courriel.json)
"""
from pathlib import Path
import html
import json
import random
import numpy as np
import pandas as pd
import streamlit as st

from base_activite import load_activity, record_action
from base_etudiants import (DatabaseUnavailable, EmailAlreadyRegistered, change_admin_password,
                            change_password, check_admin_login, check_student_login,
                            find_admin_account, find_student_account, load_profile,
                            load_registered_students, register_student, set_admin_password,
                            set_student_password, update_email, update_name, update_profile)
from base_contenu import (CATALOGUE_START, add_resource, attach_real_resource, content_stamp,
                           detach_real_resource, load_added_resources, load_real_resources,
                           load_shared_clicks, load_shared_profiles, remove_resource)
from base_contenu import _connect as _db_connect, _tables as _db_tables, CREATE_REELLES_SQL
from base_contenu import PROFILE_COLUMNS as SHARED_PROFILE_COLUMNS
from courriel import MailUnavailable, read_mail_config, send_student_id, send_temp_password
from securite import MIN_LENGTH, TEMP_VALIDITY_MINUTES, temp_password
import donnees_oulad as oulad
from base_etudiants import read_db_config
from hybride import encode_profile, fit_profiles, hybrid_discovery, hybrid_revision, hybrid_scores
from knn_items import N_SIMILAR, fit_knn_items, similar_items
from knn_users import fit_knn, knn_discovery, knn_revision, knn_scores
from popularite import popularity_discovery, popularity_revision, popularity_scores
from reco_utils import REVISION_SEEN_RATIO, build_matrix, update_student_row

BASE_DIR = Path(__file__).resolve().parent
DB_CONFIG_JSON = BASE_DIR / "connexion_mysql.json"       # connexion à la base MySQL
PRECISION_JSON = BASE_DIR / "precision_modeles.json"     # score global mesuré par evaluer_modeles.py
LEARNING_JSON = BASE_DIR / "mesures_apprentissage.json"  # mesure orientée apprentissage (mesure_apprentissage.py)
MODULES = oulad.MODULES
FEATURES = oulad.CARACTERISTIQUES     # caractéristiques passées au modèle hybride

# Seuls les étudiants inscrits dans l'application se connectent. Les étudiants OULAD n'ont pas
# de compte : leur historique sert uniquement de base aux modèles (popularité, voisins).

# PDF RÉELS rattachés à des ressources OULAD existantes (table ressources_reelles). Les fichiers
# déposés depuis l'espace administrateur sont rangés dans static/pdf_reels/ et servis par
# Streamlit (enableStaticServing dans .streamlit/config.toml).
PDF_DIR = BASE_DIR / "static" / "pdf_reels"
PDF_URL = "app/static/pdf_reels"          # adresse de ce dossier vue depuis le navigateur
# Les ressources réelles CHOISIES PAR L'ÉQUIPE (id_site, titre, lien, source, note). Au premier
# lancement sur un PC, elles sont copiées dans la table ressources_reelles de la base ; ensuite
# c'est la base qui fait foi (rattacher / retirer depuis l'espace administrateur). Sans base,
# l'application les lit directement ici : elles s'affichent quand même.
REAL_CSV = BASE_DIR / "ressources_reelles.csv"
# Mode « ressources réelles uniquement » : RÉSERVÉ À LA DÉMONSTRATION (listes courtes, limitées
# aux PDF rattachés). Il ne touche ni aux modèles ni à l'évaluation, qui portent toujours sur
# tout le catalogue.
REELLES_SEULEMENT_DISPONIBLE = True
ALL = "Toutes"              # « présentation » spéciale : TOUT l'historique, toutes présentations réunies
DEFAULT_PRES = ALL          # période utilisée par défaut (modifiable dans l'application)
NEW_STUDENT = "__nouvel_etudiant__"   # ligne réservée, dans la matrice, à un étudiant qui vient de s'inscrire

st.set_page_config(page_title="EduRecommend", page_icon="🎓", layout="wide")

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
:root{--navy:#173b57;--teal:#2f7d75}
.stApp{background:#f3f6f9;color:#173b57}
h1,h2,h3{font-family:Georgia,serif;color:#173b57}
.hero{background:#173b57;border-radius:28px;padding:48px;color:#fff}
.hero .eyebrow{color:#a9e5d9;font-weight:700;letter-spacing:.12em;text-transform:uppercase;font-size:13px}
.hero h1{color:#fff;margin:14px 0}
.hero p{color:#e3eff2}
.pill{display:inline-block;border-radius:999px;padding:4px 10px;background:#e2f0ed;color:#23635d;font-size:12px;font-weight:700;margin-right:6px}
.note{background:#e2f0ed;border-radius:12px;padding:16px;color:#173b57}
.field{background:#f3f6f9;border:1px solid #dfe8ed;border-radius:12px;padding:10px 14px;margin-bottom:12px}
.field span{display:block;font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#516576!important}
.field strong{font-size:16px}
.model-box{background:#eaf4f2;border-left:4px solid #2f7d75;border-radius:0 12px 12px 0;padding:12px 16px}
div.stButton>button[kind="primary"]{background:#24645e;color:#fff;border:1px solid #24645e;border-radius:12px;font-weight:700}
div.stButton>button[kind="secondary"]{background:#fff;color:#173b57;border:2px solid #bdced6;border-radius:12px;font-weight:600}
div.stButton>button:hover{border-color:#2f7d75}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:16px}

/* ---- Forcer le rendu clair (libellés visibles même si Windows/Streamlit est en mode sombre) ---- */
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]{background:#f3f6f9!important}
[data-testid="stHeader"] *{color:#173b57!important}
.stApp,.stApp p,.stApp li,.stApp span,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:#173b57}
[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] *,
[data-testid="stRadio"] label,[data-testid="stRadio"] label *,
[data-testid="stCheckbox"] label,[data-testid="stCheckbox"] label *,
[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"],
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:#173b57!important;font-weight:600}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:#516576!important}
.hero,.hero *{color:#fff!important}
.hero .eyebrow{color:#a9e5d9!important}
.hero p{color:#e3eff2!important}
.pill,.pill *{color:#23635d!important}
/* champs de saisie */
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#fff!important;border:1px solid #bacdd5!important;border-radius:12px!important}
[data-baseweb="input"] input,[data-baseweb="base-input"] input,[data-baseweb="select"] *{color:#173b57!important;-webkit-text-fill-color:#173b57!important;background:transparent!important}
[data-baseweb="tag"]{background:#173b57!important}
[data-baseweb="tag"] *{color:#fff!important;-webkit-text-fill-color:#fff!important}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li,[data-baseweb="menu"]{background:#fff!important;color:#173b57!important}
[data-baseweb="popover"] li *{color:#173b57!important}
[data-testid="stNumberInput"] button{background:#e2f0ed!important;color:#173b57!important}
[data-testid="stExpander"]{background:#fff;border:1px solid #dfe8ed;border-radius:12px}
/* boutons */
div.stButton>button[kind="primary"] *,div[data-testid="stFormSubmitButton"]>button[kind="primary"] *{color:#fff!important}
div.stButton>button[kind="secondary"] *{color:#173b57!important}
div[data-testid="stFormSubmitButton"]>button{background:#24645e!important;color:#fff!important;border-radius:12px;font-weight:700}
div[data-testid="stFormSubmitButton"]>button *{color:#fff!important}
[data-testid="stForm"]{background:#fff;border:1px solid #dfe8ed;border-radius:16px}
[data-testid="stDataFrame"]{background:#fff;border-radius:12px}
</style>
""",
    unsafe_allow_html=True,
)
# Streamlit déclare ses pages en anglais (<html lang="en">) : Chrome propose alors de les
# « traduire » en français et abîme des textes qui le sont déjà (« Retirer » devenait
# « retraiter », « EduRecommend » « Edurecommande »). On déclare la page en français et non
# traduisible. Le script tourne dans un cadre invisible et agit sur la page qui le contient.
_LANGUE_FR = """<script>
const d = window.parent.document, h = d.documentElement;
h.setAttribute("lang", "fr"); h.setAttribute("translate", "no"); h.classList.add("notranslate");
if (!d.querySelector('meta[name="google"]')) {
  const m = d.createElement("meta"); m.name = "google"; m.content = "notranslate"; d.head.appendChild(m);
}
</script>"""
if hasattr(st, "iframe"):                   # Streamlit récent
    st.iframe(_LANGUE_FR, height=1)
else:                                       # versions plus anciennes
    import streamlit.components.v1 as components
    components.html(_LANGUE_FR, height=0)

# ----------------------------------------------------------------------------
# Données réelles OULAD
# ----------------------------------------------------------------------------
# Libellés et modalités propres à OULAD : ils sont définis dans donnees_oulad.py
TYPE_LABELS = oulad.LIBELLES_TYPES
MODULE_LABELS = oulad.LIBELLES_GROUPES
LEVELS = oulad.NIVEAUX
MODELS = {"pop": "Popularité", "knn": "Filtrage collaboratif", "hybrid": "Hybride"}
DESCRIPTIONS = {
    "pop": "Nombre d'étudiants distincts ayant consulté la ressource ; ce n'est pas une probabilité.",
    "knn": "KNN user-based : les étudiants les plus proches (similarité cosinus sur les clics) ; nécessite un historique.",
    "hybrid": "KNN user-based enrichi du profil : les voisins sont choisis sur les clics ET sur la tranche d'âge, "
              "la région, l'indice de précarité et le niveau d'études.",
}
PAGE_SIZE = 24
# Colonnes du profil (tableau etudiants et table student_profiles) -> clé dans le profil de session
PROFILE_KEYS = {"age_band": "age", "region": "region", "imd_band": "imd", "highest_education": "level"}
IMD_BANDS = oulad.TRANCHES_IMD
AGE_BANDS = oulad.TRANCHES_AGE
GENDERS = oulad.GENRES
REGIONS = list(oulad.REGIONS)
MISSING = "Non renseigné"


# Copie des données déjà lues, rangée à côté de app.py. Lire le fichier Excel des
# caractéristiques prend à lui seul une vingtaine de secondes : on ne le fait qu'une fois,
# puis l'application relit cette copie (moins d'une seconde). Elle est refaite toute seule
# dès qu'un fichier de données ou donnees_oulad.py change. On peut la supprimer sans risque.
DATA_CACHE = BASE_DIR / "donnees_prechargees.pkl"


def _data_stamp():
    """Empreinte des fichiers lus par load_data : nom, taille et date de modification."""
    sources = [oulad.FICHIER_RESSOURCES, oulad.FICHIER_ETUDIANTS, *oulad.FICHIERS_CLICS,
               Path(oulad.__file__)]
    return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sources if f.exists())


@st.cache_data(show_spinner="Chargement des données…")
def load_data():
    """Renvoie (ressources, interactions agrégées, etudiants) au FORMAT STANDARD
    (voir donnees_oulad.py), plus une colonne « vues » dans les ressources.
    interactions : une ligne par (étudiant, ressource), id_etudiant en texte."""
    stamp = _data_stamp()
    try:
        saved = pd.read_pickle(DATA_CACHE)
        if saved.get("stamp") == stamp:
            return saved["data"]
    except Exception:                       # pas de copie, ou copie illisible : on relit les fichiers
        pass
    clicks, cat, info = oulad.charger(agreger=True, avec_noms=False)
    clicks["id_etudiant"] = clicks["id_etudiant"].astype(str)
    views = clicks.groupby("id_ressource")["id_etudiant"].nunique()
    cat["vues"] = cat["id_ressource"].map(views).fillna(0).astype(int)
    if len(info):
        info["id_etudiant"] = info["id_etudiant"].astype(str)
    try:
        pd.to_pickle({"stamp": stamp, "data": (cat, clicks, info)}, DATA_CACHE)
    except OSError:                         # dossier en lecture seule : on s'en passe
        pass
    return cat, clicks, info


@st.cache_data(show_spinner=False)
def load_measures(last_modified):
    """Précisions mesurées par evaluer_modeles.py (fichier precision_modeles.json) ; {} si absent.
    `last_modified` sert de clé de mémoire : si le fichier est recalculé, il est relu."""
    try:
        return json.loads(PRECISION_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def load_learning(last_modified):
    """Mesure orientée apprentissage (mesures_apprentissage.json) ; {} si absent."""
    try:
        return json.loads(LEARNING_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def mysql_config():
    """Réglages de connexion à la base (fichier connexion_mysql.json à côté de app.py)."""
    return read_db_config(DB_CONFIG_JSON)


@st.cache_data(show_spinner="Lecture des noms des ressources dans la base…")
def load_names(db_config):
    """Noms des ressources : (dictionnaire id_ressource -> nom, source, problème éventuel).
    Fournis par donnees_oulad.py (base MySQL, à défaut ressources_fictives.csv).
    L'argument sert de clé de mémoire : si connexion_mysql.json change, on relit la base."""
    return oulad.noms_ressources(db_config)


@st.cache_data(show_spinner=False)
def mail_config():
    """Réglages d'envoi des emails (courriel.json), ou None si le fichier est absent."""
    return read_mail_config(BASE_DIR / "courriel.json")


@st.cache_data(show_spinner=False, ttl=60)
def load_registered(db_config):
    """Étudiants inscrits depuis l'application, lus dans la base : ({id_student: informations}, problème).
    Relu au plus une fois par minute, et tout de suite après une inscription.
    Les étudiants OULAD qui ont une activité dans la base (compte technique) n'en font pas partie."""
    students, problem = load_registered_students(db_config)
    return {sid: data for sid, data in students.items() if sid not in OULAD_IDS}, problem


try:
    _CAT, CLICKS, STUDENT_INFO = load_data()
except Exception as exc:
    st.error(f"Impossible de charger les données : {exc}")
    st.info("Placez les fichiers de données dans le même dossier que app.py (voir donnees_oulad.py).")
    st.stop()

# précisions mesurées hors ligne : servent au bouton « Meilleur modèle »
MEASURES = load_measures(PRECISION_JSON.stat().st_mtime if PRECISION_JSON.exists() else 0)

# id_ressource -> nom fictif, lu dans la base de données (voir donnees_oulad.noms_ressources)
NAMES, NAMES_SOURCE, NAMES_PROBLEM = load_names(mysql_config())

# ----------------------------------------------------------------------------
# Ce que l'application a produit depuis sa mise en service : les ressources ajoutées depuis
# l'espace administrateur, et les consultations enregistrées. Les deux s'ajoutent aux fichiers
# OULAD avant toute autre chose, pour que les modèles les voient comme le reste (base_contenu.py).
# ----------------------------------------------------------------------------
CONTENT_STAMP = content_stamp(mysql_config())      # requête minuscule, faite à chaque affichage


@st.cache_data(show_spinner="Lecture des ressources ajoutées et de l'activité enregistrée…")
def load_shared(db_config, stamp):
    """(ressources ajoutées, consultations, profils des inscrits), relu quand `stamp` change.
    Trois listes vides si la base ne répond pas : l'application tourne alors sur les fichiers."""
    if stamp is None:
        return [], [], []
    try:
        return (load_added_resources(db_config), load_shared_clicks(db_config),
                load_shared_profiles(db_config))
    except DatabaseUnavailable:
        return [], [], []


# Les identifiants OULAD se figent AVANT toute fusion.
OULAD_IDS = set(CLICKS["id_etudiant"].unique()) | (set(STUDENT_INFO["id_etudiant"]) if len(STUDENT_INFO) else set())


@st.cache_resource(show_spinner="Prise en compte des ressources ajoutées et de l’activité…")
def merge_shared(db_config, stamp, _cat, _clicks, _info, _names, _oulad_ids):
    """Fusionne les apports de l'application dans le catalogue, les clics et les profils.

    Refait seulement quand `stamp` change, c'est-à-dire quand une ressource est ajoutée ou
    qu'un étudiant consulte quelque chose. Renvoie (catalogue, clics, caractéristiques,
    ressources ajoutées, noms)."""
    added, shared_clicks, shared_profiles = load_shared(db_config, stamp)
    if added:                                   # les ressources ajoutées entrent au catalogue
        _cat = pd.concat([_cat, pd.DataFrame([
            dict(id_ressource=r["id_site"], groupe=r["code_module"], type=r["activity_type"],
                 periode=r["code_presentation"], semaine=None, nom=r["nom"], vues=0) for r in added])],
            ignore_index=True)
        _names = {**_names, **{r["id_site"]: r["nom"] for r in added}}

    if shared_clicks:                           # les consultations s'ajoutent aux interactions d'origine
        extra = pd.DataFrame(shared_clicks, columns=["id_etudiant", "id_ressource", "poids"])
        extra = extra[extra["id_ressource"].isin(set(_cat["id_ressource"]))]
        if len(extra):
            _clicks = (pd.concat([_clicks, extra], ignore_index=True)
                      .groupby(["id_etudiant", "id_ressource"], as_index=False)["poids"].sum())
            _cat = _cat.copy()
            _cat["vues"] = _cat["id_ressource"].map(
                _clicks.groupby("id_ressource")["id_etudiant"].nunique()).fillna(0).astype(int)

    if shared_profiles:
        # Un inscrit reçoit une ligne de caractéristiques par présentation où il a consulté
        # quelque chose, comme un étudiant OULAD en a une par inscription. Sans cela, le modèle
        # hybride ne saurait pas le rapprocher des autres quand on filtre sur une présentation.
        pres_of = dict(zip(_cat["id_ressource"], _cat["periode"]))
        seen = _clicks.copy()
        seen["periode"] = seen["id_ressource"].map(pres_of)
        by_student = seen.groupby("id_etudiant")["periode"].unique().to_dict()
        rows = []
        for sid, *values in shared_profiles:
            if sid in _oulad_ids:                # étudiant OULAD : son profil reste celui d'OULAD
                continue
            for pr in by_student.get(sid, []):
                rows.append(dict(id_etudiant=sid, periode=pr,
                                 **dict(zip(SHARED_PROFILE_COLUMNS, values))))
        if rows:
            _info = pd.concat([_info, pd.DataFrame(rows)], ignore_index=True)
    return _cat, _clicks, _info, added, _names


_CAT, CLICKS, STUDENT_INFO, ADDED, NAMES = merge_shared(
    mysql_config(), CONTENT_STAMP, _CAT, CLICKS, STUDENT_INFO, NAMES, OULAD_IDS)

ADDED_URL = {r["id_site"]: r["url"] for r in ADDED if r["url"]}
ADDED_IDS = {r["id_site"] for r in ADDED}


def read_real_csv():
    """Lignes de ressources_reelles.csv (liste de dictionnaires) ; liste vide si absent.
    Les colonnes source et note sont facultatives."""
    if not REAL_CSV.exists():
        return []
    try:
        df = pd.read_csv(REAL_CSV, dtype={"id_site": int}).fillna("")
    except (OSError, ValueError):
        return []
    lignes = []
    for r in df.to_dict("records"):
        if str(r.get("titre", "")).strip() and str(r.get("lien", "")).strip():
            lignes.append(dict(id_site=int(r["id_site"]), titre=str(r["titre"]).strip(),
                               lien=str(r["lien"]).strip(), source=str(r.get("source", "")).strip() or None,
                               note=str(r.get("note", "")).strip() or None))
    return lignes


def seed_real_from_csv(db_config, lignes):
    """Copie `lignes` dans la table ressources_reelles SEULEMENT si la table n'existe pas encore
    (premier lancement sur ce PC). Ensuite, la base fait foi : un lien retiré par
    l'administrateur n'est pas réimporté."""
    conn = _db_connect(db_config)
    try:
        if _db_tables(conn, "ressources_reelles"):
            return
    finally:
        conn.close()
    # tout en une fois : avec un fichier de plusieurs milliers de lignes, une connexion par
    # ligne prendrait plusieurs dizaines de secondes au premier lancement
    lignes = [(l["id_site"], l["titre"][:200], l["lien"][:500]) for l in lignes if l["id_site"] < CATALOGUE_START]
    conn = _db_connect(db_config)
    try:
        cur = conn.cursor()
        cur.execute(CREATE_REELLES_SQL)
        cur.executemany("INSERT INTO ressources_reelles (id_site, titre, lien) VALUES (%s, %s, %s) "
                        "ON DUPLICATE KEY UPDATE titre = VALUES(titre), lien = VALUES(lien)", lignes)
        conn.commit()
        cur.close()
    finally:
        conn.close()


@st.cache_data(show_spinner=False)
def load_real(db_config):
    """Ressources réelles : ({id_site: {"titre", "lien", "source", "note"}}, problème éventuel).
    Avec la base : la remplit depuis ressources_reelles.csv au premier lancement, puis la lit.
    Sans base (ou si elle ne répond pas) : lit directement ressources_reelles.csv.
    La source et la note viennent du fichier (la base ne garde que le titre et le lien).
    Vidé par load_real.clear() après chaque rattachement ou retrait."""
    lignes = read_real_csv()
    from_csv = {l["id_site"]: dict(titre=l["titre"], lien=l["lien"], source=l["source"], note=l["note"])
                for l in lignes}
    if not db_config:
        return from_csv, None
    try:
        seed_real_from_csv(db_config, lignes)
        reel = load_real_resources(db_config)
    except DatabaseUnavailable as exc:
        return from_csv, str(exc)
    except Exception as exc:                  # base injoignable au moment de l'import
        return from_csv, f"base injoignable : {exc}"
    for rid, d in reel.items():               # même lien que dans le fichier : on reprend source et note
        csv = from_csv.get(rid)
        same = csv is not None and csv["lien"] == d["lien"]
        d["source"] = csv["source"] if same else None
        d["note"] = csv["note"] if same else None
    return reel, None

RESOURCES = [
    dict(id=int(r.id_ressource), module=r.groupe, type=r.type, pres=r.periode,
         week=None if pd.isna(r.semaine) else int(r.semaine), views=int(r.vues))
    for r in _CAT.itertuples()
]
BY_ID = {r["id"]: r for r in RESOURCES}
_real, REAL_PROBLEM = load_real(mysql_config())
REAL = {rid: d for rid, d in _real.items() if rid in BY_ID}       # PDF réels sur des ressources OULAD
SITE_MODULE = {rid: r["module"] for rid, r in BY_ID.items()}
PRES_LIST = sorted({r["pres"] for r in RESOURCES})
PRES_OPTIONS = [ALL] + PRES_LIST          # « tout l'historique » en premier, puis chaque présentation
CLICKS["periode"] = CLICKS["id_ressource"].map({rid: r["pres"] for rid, r in BY_ID.items()})
# plus grand identifiant étudiant des fichiers : un nouvel inscrit reçoit toujours un numéro plus grand
MAX_STUDENT_ID = max((int(x) for x in CLICKS["id_etudiant"].unique() if x.isdigit()), default=0)
if len(STUDENT_INFO):
    REGIONS = sorted(set(REGIONS) | set(STUDENT_INFO["region"].dropna().astype(str)))


@st.cache_resource(show_spinner=False)
def pdata(p, stamp=None):
    """Données d'une période : clics, ressources, étudiants, profils.
    `p` = ALL (tout l'historique, toutes présentations réunies) ou une présentation (ex. "2013J").
    `stamp` n'est pas utilisé dans le calcul : il sert de clé de mémoire. Quand une ressource est
    ajoutée ou qu'un étudiant consulte quelque chose, il change, et tout est reconstruit."""
    if p == ALL:
        # aucun filtre : un étudiant inscrit à plusieurs présentations garde tous ses clics
        clicks = CLICKS
        resources = RESOURCES
        info = STUDENT_INFO
    else:
        clicks = CLICKS[CLICKS["periode"] == p]
        resources = [r for r in RESOURCES if r["pres"] == p]
        info = STUDENT_INFO[STUDENT_INFO["periode"] == p] if len(STUDENT_INFO) else STUDENT_INFO
    # une ligne de caractéristiques par étudiant (la plus récente s'il a plusieurs inscriptions)
    profiles = pd.DataFrame()
    if len(info):
        profiles = info.sort_values("periode").drop_duplicates("id_etudiant", keep="last").set_index("id_etudiant")
    return dict(
        clicks=clicks,
        resources=resources,
        ids=sorted(clicks["id_etudiant"].unique(), key=lambda x: (len(x), x)),
        profiles=profiles,
    )


def pres():
    """Période active : ALL (tout l'historique) par défaut, ou la présentation choisie."""
    p = st.session_state.get("pres", DEFAULT_PRES)
    return p if p in PRES_OPTIONS else ALL


def pres_label(p=None):
    p = pres() if p is None else p
    return "toutes les présentations (tout l'historique)" if p == ALL else f"présentation {p}"


def type_label(t):
    return TYPE_LABELS.get(t, t)


def is_real(rid):
    """Ressource réelle : un PDF rattaché à une ressource OULAD, ou une ressource ajoutée."""
    return rid in REAL or rid in ADDED_IDS


def real_link(rid):
    """Adresse à ouvrir pour une ressource réelle, None s'il n'y en a pas (ou si le PDF a
    disparu du dossier static/pdf_reels/)."""
    if rid in REAL:
        lien = REAL[rid]["lien"]
        if lien.startswith(("http://", "https://")):
            return lien
        if Path(lien).name != lien:            # un simple nom de fichier, jamais un chemin
            return None
        return f"{PDF_URL}/{lien}" if (PDF_DIR / lien).is_file() else None
    return ADDED_URL.get(rid)


def title(r):
    """Titre affiché : celui du PDF réel s'il y en a un, sinon le nom fictif enregistré dans
    la base ; à défaut « type · id_site »."""
    if r["id"] in REAL:
        return REAL[r["id"]]["titre"]
    name = NAMES.get(r["id"])
    if name:
        return name
    wk = f"Semaine {r['week']} · " if r["week"] is not None else ""
    return f"{wk}{type_label(r['type'])} · {r['id']}"


def long_title(r):
    """Titre + module et présentation : deux ressources de présentations différentes peuvent
    porter le même nom fictif, cette précision évite de les confondre dans une liste."""
    return f"{title(r)} · {r['module']} {r['pres']}"


# ----------------------------------------------------------------------------
# État de session
# ----------------------------------------------------------------------------
def new_profile():
    return dict(name="", student_id=None, generated=False, mode="discovery", model="pop",
                modules={"BBB"}, seen=set(), favorites=set(), completed=set(),
                history=[], events=[], clicks={}, level="", region="", age="", gender="", imd="",
                email="", saved=None, problem="",
                sync=None, sync_problem="",     # sync : l'activité est-elle enregistrée dans la base ?
                mail="")                        # mail : ce qu'il est advenu de l'email d'inscription


def registered_profile(sid, data):
    """Profil d'un étudiant inscrit depuis l'application, tel qu'il est enregistré dans la base.

    Ses consultations sont lues dans la même table que celles des étudiants OULAD : elles y
    ont été fusionnées au démarrage (voir le bloc « ce que l'application a produit »). Un seul
    endroit d'où viennent les clics, donc aucun risque de les compter deux fois."""
    clk = pdata(pres(), CONTENT_STAMP)["clicks"]
    rows = clk[clk["id_etudiant"] == sid].sort_values("poids", ascending=False)
    clicks = {int(i): int(c) for i, c in zip(rows["id_ressource"], rows["poids"]) if int(i) in BY_ID}
    p = new_profile()
    p.update(seen=set(clicks), history=list(clicks), clicks=clicks)
    p.update(name=data["name"] or sid, student_id=sid, email=data.get("email", ""),
             modules=set(data["modules"]) & set(MODULES) or {"BBB"},
             level=data["highest_education"], region=data["region"], age=data["age_band"],
             gender=data["gender"], imd=data["imd_band"], saved=True)
    return p


EVENT_LABELS = {"view": "Ressource consultée", "recommendation_click": "Ressource recommandée consultée",
                "favorite_add": "Favori ajouté", "favorite_remove": "Favori retiré",
                "completed": "Achèvement ajouté", "completed_remove": "Achèvement retiré"}


def event_label(action, rid):
    """Ligne affichée dans « Mon activité » pour une action sur la ressource `rid`."""
    name = long_title(BY_ID[rid]) if action in ("view", "recommendation_click") else title(BY_ID[rid])
    return f"{EVENT_LABELS[action]} · {name}"


def restore_activity(p):
    """Ajoute au profil `p` ce que la base a gardé des connexions précédentes : ordre de
    l'historique, favoris, ressources terminées, dernières actions, et le profil modifié.

    Les consultations elles-mêmes ne sont pas rajoutées ici : elles sont déjà dans p["clicks"],
    fusionnées aux clics OULAD au démarrage de l'application."""
    try:
        activity = load_activity(mysql_config(), p["student_id"])
    except DatabaseUnavailable as exc:
        p.update(sync=False, sync_problem=str(exc))
        return p
    saved_profile = load_profile(mysql_config(), p["student_id"])
    if saved_profile:                   # l'étudiant a modifié son profil : c'est celui-là qui compte
        p.update(region=saved_profile["region"], age=saved_profile["age_band"],
                 level=saved_profile["highest_education"], gender=saved_profile["gender"],
                 imd=saved_profile["imd_band"])
    # Les consultations sont déjà dans p["clicks"] : elles ont été fusionnées aux clics OULAD
    # au démarrage. On ne les rajoute donc pas ici — ce serait les compter deux fois. Elles
    # servent seulement à remettre l'historique dans l'ordre, de la plus récente à la plus ancienne.
    views = {rid: n for rid, n in activity["views"].items() if rid in BY_ID}
    p["seen"] |= set(views)
    p["history"] = list(views) + [rid for rid in p["history"] if rid not in views]   # plus récentes d'abord
    p["favorites"] = {rid for rid in activity["favorites"] if rid in BY_ID}
    p["completed"] = {rid for rid in activity["completed"] if rid in BY_ID}
    p["events"] = [event_label(action, rid) for action, rid in activity["events"] if rid in BY_ID]
    p["sync"] = True
    return p


def store(rid, action):
    """Enregistre dans la base une action de l'étudiant courant sur la ressource `rid`.
    Si la base ne répond pas, l'application continue : l'action reste valable pour la session."""
    s = cur()
    if not s["sync"]:
        return
    r = BY_ID[rid]
    try:
        record_action(mysql_config(), s["student_id"], (rid, r["module"], r["pres"]), action)
    except DatabaseUnavailable as exc:
        s["sync"], s["sync_problem"] = False, str(exc)


def admin_ok():
    """Vrai si un administrateur s'est connecté dans cette session."""
    return bool(st.session_state.get("admin_name"))


if "init" not in st.session_state:
    st.session_state.init = True
    st.session_state.view = "home"
    st.session_state.previous = "library"
    st.session_state.journey = None
    st.session_state.access_mode = "new"
    st.session_state.detail_id = None
    st.session_state.profiles = {"new": new_profile()}
    st.session_state.best_model = False


def cur():
    return st.session_state.profiles[st.session_state.journey]


def go(view):
    st.session_state.view = view


def open_detail(rid, from_recommendation=False):
    """Ouvre la fiche d'une ressource : c'est une consultation, ajoutée à l'historique de l'étudiant
    et enregistrée dans la base. from_recommendation : la fiche est ouverte depuis une recommandation."""
    if st.session_state.view != "detail":
        st.session_state.previous = st.session_state.view
    action = "recommendation_click" if from_recommendation else "view"
    s = cur()
    s["seen"].add(rid)
    s["clicks"][rid] = s["clicks"].get(rid, 0) + 1     # alimente la matrice étudiants x ressources
    s["history"] = [rid] + [x for x in s["history"] if x != rid]
    s["events"].insert(0, event_label(action, rid))
    store(rid, action)
    st.session_state.detail_id = rid
    st.session_state.view = "detail"


def toggle(key, rid):
    """Ajoute ou retire la ressource des favoris (key="favorites") ou des terminées (key="completed"),
    dans la session et dans la base."""
    s = cur()
    added = rid not in s[key]
    if added:
        s[key].add(rid)
    else:
        s[key].discard(rid)
    if key == "favorites":
        action = "favorite_add" if added else "favorite_remove"
    else:
        action = "completed" if added else "completed_remove"
    s["events"].insert(0, event_label(action, rid))
    store(rid, action)


# ----------------------------------------------------------------------------
# Moteur de recommandation sur les vrais clics :
# popularite.py + knn_users.py + hybride.py (recommandations) et knn_items.py (ressources similaires)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Préparation des modèles de recommandation…")
def base_engine(p, stamp=None):
    """Tout ce qui ne dépend PAS de l'étudiant connecté, calculé une seule fois par période `p` :
    matrice étudiants x ressources, popularité, profils du pool, modèle KNN items.
    `stamp` sert seulement de clé de mémoire (voir pdata).
    Aucune date de coupure : TOUS les clics de la période sont utilisés (tout l'historique si p = ALL)."""
    d = pdata(p, stamp)
    base = d["clicks"]
    sites = np.array(sorted(r["id"] for r in d["resources"]))        # position -> id_ressource
    site_index = {int(x): i for i, x in enumerate(sites)}
    students = d["ids"]                                              # étudiants réels (le « pool »)
    student_index = {x: i for i, x in enumerate(students)}
    student_index[NEW_STUDENT] = len(students)                       # dernière ligne, vide : nouvel inscrit

    X = build_matrix(base, student_index, site_index)
    pool_idx = np.arange(len(students))
    pop = popularity_scores(base, site_index)                        # modèle 1 : popularité
    P, columns = fit_profiles(d["profiles"], students, FEATURES)     # modèle 3 : profils du pool
    nn_items, Xt = fit_knn_items(X)                                  # modèle 4 : ressources similaires
    return dict(X=X, sites=sites, site_index=site_index, student_index=student_index,
                pool_idx=pool_idx, pop=pop, P=P, columns=columns, nn_items=nn_items, Xt=Xt, similar={})


def student_features():
    """Caractéristiques de l'étudiant courant, au format attendu par hybride.py
    (ex. {"age_band": "0-35", "region": "Wales", ...}) ; "" si non renseignée."""
    s = cur()
    return {col: s.get(key, "") for col, key in PROFILE_KEYS.items()}


def get_engine():
    """Scores de l'étudiant courant (mémorisés tant que ni ses clics ni son profil ne changent) :
    sa ligne dans la matrice, puis les scores Popularité, KNN user et Hybride."""
    s = cur()
    uid = str(s["student_id"] or "utilisateur")
    features = student_features()
    sig = (st.session_state.journey, uid, pres(), tuple(sorted(s["clicks"].items())),
           tuple(sorted(features.items())))
    cache = st.session_state.get("_engine")
    if cache and cache["sig"] == sig:
        return cache

    b = base_engine(pres(), CONTENT_STAMP)
    site_index, pool_idx = b["site_index"], b["pool_idx"]
    # ligne de l'étudiant : la sienne s'il existe dans OULAD, sinon la ligne réservée aux nouveaux
    u = b["student_index"].get(uid, b["student_index"][NEW_STUDENT])
    # son historique vient de s["clicks"] (clics réels + clics faits dans l'application)
    X = update_student_row(b["X"], u, {site_index[rid]: c for rid, c in s["clicks"].items() if rid in site_index})

    nn = fit_knn(X, pool_idx)                                        # modèle 2 : KNN user
    knn = knn_scores(u, X, nn, pool_idx)                             # None si cold start
    p_u = encode_profile(features, b["columns"], FEATURES)           # modèle 3 : hybride
    hyb = hybrid_scores(u, X, pool_idx, b["P"], p_u)                 # None si ni historique ni profil

    cache = dict(sig=sig, X=X, u=u, sites=b["sites"], site_index=site_index, pop=b["pop"], knn=knn, hybrid=hyb,
                 has_history=X[u].nnz > 0, has_profile=float(p_u.sum()) > 0)
    st.session_state["_engine"] = cache
    return cache


def best_model(has_history):
    """Meilleur modèle mesuré dans la situation de l'étudiant (avec ou sans historique).

    Le choix est fait hors ligne par evaluer_modeles.py, sur le SCORE GLOBAL S (voir
    score_global.py) : NDCG, précision, rappel, hit rate et couverture, chacun rapporté à la
    popularité. Deux modèles dont l'écart de S tient dans l'intervalle de confiance à 95 %
    (bootstrap sur les étudiants) ne sont pas départageables : on retient alors le plus simple.

    Renvoie (clé du modèle, {modèle: S}, phrase expliquant le choix) ;
    (None, {}, "") si le fichier des mesures est absent ou d'une ancienne version."""
    situation = "avec_historique" if has_history else "sans_historique"
    analyse = MEASURES.get("score_global", {}).get(situation)
    if not analyse or analyse.get("retenu") not in MODELS:
        return None, {}, ""
    scores = {m: v for m, v in analyse["S"].items() if m in MODELS}
    ex_aequo = [m for m in analyse.get("ex_aequo", []) if m in MODELS]
    best = analyse["retenu"]
    noms = lambda keys: " et ".join(MODELS[m] for m in keys)
    if len(ex_aequo) > 1:
        raison = (f"{noms(ex_aequo)} ne sont pas départageables : l'écart de leurs scores tient dans "
                  f"la marge d'erreur. Le plus simple, {MODELS[best]}, est retenu.")
    else:
        raison = f"{MODELS[best]} devance les autres au-delà de la marge d'erreur."
    return best, scores, raison


def model_scores(model):
    """Vecteur de scores (1 par ressource) du modèle demandé.
    None si le modèle n'a rien sur quoi s'appuyer (KNN sans historique, hybride sans historique ni profil)."""
    e = get_engine()
    return {"pop": e["pop"], "knn": e["knn"], "hybrid": e["hybrid"]}[model]


def score(r, model):
    """Score d'une ressource ramené sur 0-100 (relatif à la meilleure ressource du catalogue)."""
    v = model_scores(model)
    if v is None or float(np.max(v)) <= 0:
        return 0
    return round(100 * float(v[get_engine()["site_index"][r["id"]]]) / float(np.max(v)))


def recommend(model, mode, n, type_filter="all", reelles_seulement=False):
    """Appelle les fonctions de popularite.py / knn_users.py / hybride.py et renvoie la liste de ressources.
    reelles_seulement : ne garder que les ressources réelles (démonstration). Les modèles classent
    exactement comme d'habitude ; on retire seulement les autres ressources de la liste permise."""
    e, s = get_engine(), cur()
    X, u = e["X"], e["u"]

    def in_scope(r):                 # les ressources des modules de l'étudiant, toutes présentations
        return not s["modules"] or r["module"] in s["modules"]

    allowed = np.array([in_scope(BY_ID[int(i)]) and (type_filter == "all" or BY_ID[int(i)]["type"] == type_filter)
                        and (not reelles_seulement or is_real(int(i)))
                        for i in e["sites"]])
    n = int(n)

    if model == "pop":
        if mode == "discovery":
            idx = popularity_discovery(u, X, e["pop"], n, allowed=allowed)
        else:
            idx = np.concatenate(popularity_revision(u, X, e["pop"], n, REVISION_SEEN_RATIO, allowed))
    elif model == "knn":
        if mode == "discovery":
            idx = knn_discovery(u, X, e["knn"], n, allowed=allowed)
        else:
            idx = np.concatenate(knn_revision(u, X, e["knn"], n, REVISION_SEEN_RATIO, allowed))
    else:
        if mode == "discovery":
            idx = hybrid_discovery(u, X, e["hybrid"], n, allowed=allowed)
        else:
            idx = np.concatenate(hybrid_revision(u, X, e["hybrid"], n, REVISION_SEEN_RATIO, allowed))
    return [BY_ID[int(e["sites"][i])] for i in idx]


def similar_to(r):
    """Les 3 ressources les plus similaires à `r` selon knn_items.py (consultées par les mêmes
    étudiants). Liste vide si personne n'a encore consulté `r`."""
    b = base_engine(pres(), CONTENT_STAMP)
    if r["id"] not in b["site_index"]:
        return []
    if r["id"] not in b["similar"]:            # calculé une fois par ressource, puis mémorisé
        idx = similar_items(b["site_index"][r["id"]], b["Xt"], b["nn_items"], N_SIMILAR)
        b["similar"][r["id"]] = [int(b["sites"][i]) for i in idx]
    return [BY_ID[i] for i in b["similar"][r["id"]]]


def render_similar(r, prefix):
    """Boutons « ressources similaires » d'une ressource (modèle KNN items)."""
    items = similar_to(r)
    if not items:
        st.caption("Aucune ressource similaire : cette ressource n'a pas encore été consultée.")
    for item in items:
        st.button(long_title(item), key=f"{prefix}_{r['id']}_{item['id']}", on_click=open_detail, args=(item["id"],))


# ----------------------------------------------------------------------------
# Composants
# ----------------------------------------------------------------------------
def render_cards(items, prefix, recommended=False, model="pop"):
    if not items:
        return
    cols = st.columns(3)
    for idx, r in enumerate(items):
        with cols[idx % 3]:
            with st.container(border=True):
                seen = r["id"] in cur()["seen"]
                st.markdown(
                    f"<span class='pill'>{type_label(r['type'])}</span>"
                    + ("<span class='pill'>Ressource réelle</span>" if is_real(r["id"]) else "")
                    + ("<span class='pill'>Déjà consultée</span>" if seen else ""),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{title(r)}**")
                if REAL.get(r["id"], {}).get("source"):
                    st.caption(f"Source : {REAL[r['id']]['source']}")
                if real_link(r["id"]):
                    st.markdown(f"[Ouvrir la ressource]({real_link(r['id'])})")
                st.caption(
                    f"Module : {MODULE_LABELS[r['module']]}  \n"
                    f"Présentation : {r['module']}_{r['pres']}  \n"
                    f"id_site : {r['id']}  \n"
                    f"activity_type : {r['type']}  \n"
                    f"Étudiants distincts : {r['views']}"
                )
                label = "Score : " if recommended else "Popularité : "
                st.markdown(f"**{label}{score(r, model) / 100:.2f}**".replace(".", ","))
                st.button("Ouvrir la fiche", key=f"{prefix}_open_{r['id']}", type="primary",
                          on_click=open_detail, args=(r["id"], recommended))
                is_fav = r["id"] in cur()["favorites"]
                is_done = r["id"] in cur()["completed"]
                st.button("Retirer des favoris" if is_fav else "Ajouter aux favoris",
                          key=f"{prefix}_fav_{r['id']}", on_click=toggle, args=("favorites", r["id"]))
                st.button("Terminée ✓" if is_done else "Marquer comme terminé",
                          key=f"{prefix}_done_{r['id']}", on_click=toggle, args=("completed", r["id"]))
                with st.expander("Ressources similaires"):
                    render_similar(r, f"{prefix}_sim")


def index_of(values, current):
    """Position de `current` dans `values` pour pré-sélectionner une liste déroulante,
    ou None si la valeur est absente (la liste s'ouvre alors sur son texte d'invite)."""
    return values.index(current) if current in values else None


def fixed_field(column, label, value):
    """Affiche une information NON modifiable (libellé + valeur) dans la colonne donnée."""
    column.markdown(f"<div class='field'><span>{html.escape(label)}</span>"
                    f"<strong>{html.escape(str(value) if value else MISSING)}</strong></div>",
                    unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home():
    st.markdown(
        """<div class='hero'><div class='eyebrow'>L’apprentissage, à votre rythme</div>
        <h1>Trouvez la bonne ressource au bon moment.</h1>
        <p>Recevez des recommandations pédagogiques adaptées à vos modules, comparez les modèles
        et découvrez de nouveaux contenus.</p></div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("Explorer mes recommandations", type="primary"):
        st.session_state.access_mode = "new"
        go("access")
        st.rerun()
    c1, c2, c3 = st.columns(3)
    for col, (t, b) in zip(
        (c1, c2, c3),
        [("Explorer", "Une bibliothèque de ressources pédagogiques classées par module et par type d’activité."),
         ("Personnaliser", "Choisissez vos modules et comparez les classements."),
         ("Comprendre", "Chaque proposition affiche un score de classement et des ressources similaires.")],
    ):
        with col.container(border=True):
            st.subheader(t)
            st.write(b)
    with st.container(border=True):
        st.subheader("Espace administrateur")
        st.write("Consultez les indicateurs et le suivi des activités étudiantes.")
        if admin_ok():                       # déjà connecté dans cette session
            if st.button("Accéder à l’espace administrateur", type="primary"):
                go("admin")
                st.rerun()
        else:
            with st.form("admin_login"):
                admin_mail = st.text_input("Email administrateur", max_chars=120)
                admin_pwd = st.text_input("Mot de passe", type="password", max_chars=100)
                ok_admin = st.form_submit_button("Accéder à l’espace administrateur", type="primary")
            forgotten_password("admin")
            if ok_admin:
                try:
                    found = check_admin_login(mysql_config(), admin_mail, admin_pwd)
                except DatabaseUnavailable as exc:
                    found = None
                    st.error(f"Connexion impossible : {exc}")
                else:
                    if found is None:
                        st.error("Email ou mot de passe incorrect (ou mot de passe provisoire expiré).")
                    else:
                        nom, doit_changer = found
                        st.session_state.admin_name = nom
                        st.session_state.admin_email = admin_mail.strip().lower()
                        st.session_state.force_pwd = "admin" if doit_changer else None
                        go("admin")
                        st.rerun()


def forgotten_password(role="student"):
    """« Mot de passe oublié » : envoie un mot de passe provisoire à un étudiant inscrit,
    ou à un administrateur quand `role` vaut "admin".

    L'ordre des trois opérations compte. On cherche le compte, on envoie le mot de passe
    provisoire, et on ne l'écrit dans la base qu'une fois le message parti. Écrit avant
    l'envoi, un email qui échoue laisserait la personne avec un mot de passe que personne
    ne connaît, donc enfermée dehors."""
    admin = role == "admin"
    chercher = find_admin_account if admin else find_student_account
    enregistrer = set_admin_password if admin else set_student_password
    with st.expander("Mot de passe oublié"):
        with st.form(f"oubli_{role}"):
            adresse = st.text_input("Votre email", max_chars=120,
                                    key=f"oubli_mail_{role}",
                                    help="Réservé au compte administrateur." if admin else
                                         "L’adresse email donnée à l’inscription.")
            demande = st.form_submit_button("Recevoir un mot de passe provisoire")
        if not demande:
            return
        adresse = adresse.strip().lower()
        if "@" not in adresse:
            st.error("Saisissez votre adresse email.")
            return
        try:
            compte = chercher(mysql_config(), adresse)
        except DatabaseUnavailable as exc:
            st.error(f"Opération impossible : {exc}")
            return
        st.info("Si cette adresse correspond à un compte, un mot de passe provisoire vient "
                f"d’être envoyé. Il est valable {TEMP_VALIDITY_MINUTES} minutes et devra être "
                "remplacé dès la connexion. Pensez à regarder vos indésirables.")
        if compte is None:
            return
        nom, sid = compte
        provisoire = temp_password()
        try:                                  # 1) envoyer
            ecrit = send_temp_password(mail_config(), adresse, nom, sid, provisoire)
        except MailUnavailable as exc:
            st.error(f"L’email n’est pas parti ({exc}). Votre mot de passe actuel reste valable.")
            return
        try:                                  # 2) seulement ensuite, enregistrer
            enregistrer(mysql_config(), adresse, provisoire)
        except DatabaseUnavailable as exc:
            st.error(f"Le message est parti mais la base n’a pas été mise à jour ({exc}). "
                     "Votre mot de passe actuel reste valable.")
            return
        if ecrit:
            st.caption(f"Mode « dossier » : message écrit dans {ecrit}.")


def page_access():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.caption("VOTRE PARCOURS")
        st.title("Bienvenue sur EduRecommend")
        st.write("Inscrivez-vous, ou connectez-vous avec votre email ou votre identifiant étudiant.")
        # Le choix est rangé dans st.session_state.pres (clé simple) pour rester valable sur les autres pages.
        st.session_state.pres = st.selectbox(
            "Période", PRES_OPTIONS, index=PRES_OPTIONS.index(pres()),
            format_func=lambda p: "Toutes les présentations (tout l'historique)" if p == ALL else f"Présentation {p}",
            help="Par défaut, les modèles utilisent tout l'historique. "
                 "Choisir une présentation limite les clics et les ressources à cette cohorte.")
        mode = st.radio("Parcours", ["Première inscription", "Se connecter"], horizontal=True,
                        label_visibility="collapsed")
        if mode == "Première inscription":
            with st.form("signup"):
                name = st.text_input("Votre nom", max_chars=60)
                email = st.text_input("Email", max_chars=120)
                modules = st.multiselect("Modules étudiés", list(MODULE_LABELS),
                                         default=["BBB"], format_func=lambda m: MODULE_LABELS[m])
                st.caption("Votre profil — vous pourrez le modifier plus tard depuis la page "
                           "« Profil étudiant ».")
                c1, c2 = st.columns(2)
                region = c1.selectbox("Région", REGIONS, index=None, placeholder="Choisir une région")
                age = c2.selectbox("Tranche d’âge", AGE_BANDS, index=None, placeholder="Choisir une tranche d’âge")
                level = c1.selectbox("Niveau d’études", LEVELS, index=None, placeholder="Choisir un niveau")
                imd = c2.selectbox("Indice de précarité (IMD)", IMD_BANDS, index=None,
                                   placeholder="Choisir une tranche",
                                   help="Index of Multiple Deprivation du lieu de résidence : "
                                        "0-10% = zones les plus défavorisées, 90-100% = les moins défavorisées.")
                gender = c1.selectbox("Genre (facultatif)", list(GENDERS), index=None, placeholder="Ne pas préciser",
                                      format_func=lambda g: GENDERS[g])
                st.caption(f"Choisissez un mot de passe d’au moins {MIN_LENGTH} caractères. "
                           "Il vous servira à vous reconnecter avec votre email.")
                pwd = c1.text_input("Mot de passe", type="password", max_chars=100)
                pwd2 = c2.text_input("Confirmez le mot de passe", type="password", max_chars=100)
                ok = st.form_submit_button("M’inscrire", type="primary")
            if ok:
                missing = [label for label, value in (("la région", region), ("la tranche d’âge", age),
                                                      ("le niveau d’études", level),
                                                      ("l’indice de précarité", imd)) if not value]
                if not name.strip():
                    st.error("Saisissez votre nom.")
                elif "@" not in email or "." not in email.split("@")[-1]:
                    st.error("Saisissez une adresse email valide.")
                elif not modules:
                    st.error("Choisissez au moins un module.")
                elif missing:
                    st.error("Renseignez " + ", ".join(missing) + ".")
                elif len(pwd) < MIN_LENGTH:
                    st.error(f"Le mot de passe doit faire au moins {MIN_LENGTH} caractères.")
                elif pwd != pwd2:
                    st.error("Les deux mots de passe ne correspondent pas.")
                else:
                    profile = new_profile()
                    profile.update(name=name.strip(), email=email.strip().lower(), modules=set(modules),
                                   region=region, age=age, level=level, imd=imd, gender=gender or "")
                    try:
                        # enregistrement dans la base ; l'identifiant est attribué à ce moment-là
                        sid = register_student(
                            mysql_config(), profile["name"], profile["email"], modules,
                            {"region": region, "age_band": age, "highest_education": level,
                             "gender": gender, "imd_band": imd}, min_id=MAX_STUDENT_ID,
                            password=pwd)
                        profile.update(student_id=str(sid), saved=True, sync=True)
                        load_registered.clear()          # le nouvel inscrit pourra se reconnecter tout de suite
                        # l'email est un plus : s'il échoue, l'inscription reste valable
                        try:
                            ecrit = send_student_id(mail_config(), profile["email"],
                                                    profile["name"], sid)
                            profile["mail"] = ("écrit dans " + ecrit) if ecrit else "envoyé"
                        except MailUnavailable as exc:
                            profile["mail"] = f"non envoyé : {exc}"
                    except EmailAlreadyRegistered as exc:
                        known = f" (identifiant {exc.id_student})" if exc.id_student else ""
                        st.error(f"Cette adresse email est déjà inscrite{known}. "
                                 "Choisissez « Se connecter » pour retrouver votre profil.")
                        profile = None
                    except DatabaseUnavailable as exc:
                        # base injoignable : l'inscription reste possible, mais seulement pour cette session
                        profile.update(student_id="nouveau" + str(random.randint(10000, 99999)),
                                       saved=False, problem=str(exc))
                    if profile:
                        st.session_state.profiles["new"] = profile
                        st.session_state.journey = "new"
                        st.session_state.pop("_engine", None)
                        go("welcome")
                        st.rerun()
        else:
            with st.form("login"):
                ident = st.text_input("Email ou identifiant étudiant", max_chars=120)
                pwd = st.text_input("Mot de passe", type="password", max_chars=100)
                st.caption("Votre email, ou l’identifiant reçu à l’inscription, et le mot de passe "
                           "choisi à l’inscription.")
                ok = st.form_submit_button("Se connecter", type="primary")
            forgotten_password()
            if ok:
                ident = ident.strip()
                if not ident or not pwd:
                    st.error("Saisissez votre email ou votre identifiant, et votre mot de passe.")
                else:
                    try:
                        found = check_student_login(mysql_config(), ident, pwd)
                    except DatabaseUnavailable as exc:
                        found = None
                        st.error(f"Connexion impossible : {exc}")
                    else:
                        registered, _ = load_registered(mysql_config())
                        sid, doit_changer = found if found else (None, False)
                        if sid is None or sid not in registered:
                            st.error("Identifiant ou mot de passe incorrect (ou mot de passe "
                                     "provisoire expiré : redemandez-en un).")
                        else:
                            st.session_state.profiles["new"] = restore_activity(
                                registered_profile(sid, registered[sid]))
                            st.session_state.journey = "new"
                            st.session_state.force_pwd = "student" if doit_changer else None
                            st.session_state.pop("_engine", None)
                            go("recommendations")
                            st.rerun()


def page_welcome():
    _, mid, _ = st.columns([1, 2, 1])
    with mid, st.container(border=True):
        s = cur()
        st.caption("INSCRIPTION TERMINÉE")
        st.title(f"Salut {s['name']}")
        st.markdown(f"**Votre identifiant est : {s['student_id']}**")
        if s["saved"]:
            st.success("Votre inscription est enregistrée dans la base de données. "
                       "Conservez cet identifiant : il vous permet de vous reconnecter, "
                       "avec le mot de passe que vous venez de choisir.")
            if s["mail"] == "envoyé":
                st.info(f"Votre identifiant vient de vous être envoyé à l’adresse {s['email']}.")
            elif s["mail"].startswith("écrit dans"):
                st.info(f"Email {s['mail']} (mode dossier : aucun message n’a été envoyé).")
            elif s["mail"]:
                st.warning(f"L’email n’a pas pu partir — {s['mail'].split(' : ', 1)[-1]}. "
                           "Notez votre identifiant : l’inscription, elle, est bien enregistrée.")
        else:
            st.warning(f"Inscription non enregistrée dans la base de données : {s['problem']}. "
                       "Elle reste valable pour cette session uniquement.")
        if st.button("Suivant", type="primary"):
            go("recommendations")
            st.rerun()


def page_recommendations():
    s = cur()
    st.title("Mes recommandations")

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.subheader("Mode de recommandation")
            # Le mode Révision a besoin de ressources déjà consultées : un nouvel inscrit y a accès
            # dès sa première consultation (avant, il restait bloqué en mode Découverte).
            if s["seen"]:
                mode = st.radio("Mode", ["Découverte", "Révision"], horizontal=True,
                                index=0 if s["mode"] == "discovery" else 1, label_visibility="collapsed")
                s["mode"] = "discovery" if mode == "Découverte" else "revision"
            else:
                s["mode"] = "discovery"
                st.markdown("<span class='pill'>Mode découverte · actif par défaut</span>", unsafe_allow_html=True)
        with c2:
            st.metric("Ressources déjà consultées", len(s["seen"]))
        st.divider()
        st.subheader("Modèle")
        # Nouvel inscrit : sans aucune consultation, le KNN n'a pas de voisins (cold start), on ne le
        # propose pas. Dès la première consultation, sa ligne de la matrice se remplit et le KNN apparaît.
        options = ["pop", "knn", "hybrid"] if s["seen"] else ["pop", "hybrid"]
        if s["model"] not in options:
            s["model"] = "pop"
        s["model"] = st.radio("Modèle", options, index=options.index(s["model"]), horizontal=True,
                              format_func=lambda m: MODELS[m], label_visibility="collapsed")
        if "knn" not in options:
            st.caption("Le filtrage collaboratif (KNN) apparaîtra dès votre première consultation : "
                       "il a besoin de votre historique pour trouver des étudiants proches de vous.")
        e = get_engine()
        model, name, expl = s["model"], "Modèle actif : " + MODELS[s["model"]], DESCRIPTIONS[s["model"]]
        if st.session_state.best_model:
            # « Meilleur modèle » : celui que retient le score global MESURÉ pour cet étudiant
            best_key, scores, raison = best_model(e["has_history"])
            if best_key is None:
                expl = ("Aucun score global disponible pour comparer les modèles (lancer "
                        "evaluer_modeles.py). En attendant, le modèle choisi ci-dessus est utilisé. ") + expl
            else:
                model = best_key
                name = "Meilleur modèle mesuré : " + MODELS[model]
                ranking = " · ".join(f"{MODELS[m]} {v:.2f}".replace(".", ",")
                                     for m, v in sorted(scores.items(), key=lambda x: -x[1]))
                expl = (f"Score global pour un étudiant {'avec' if e['has_history'] else 'sans'} "
                        f"historique (1 = popularité) : {ranking}.")
                if raison:
                    expl += " " + raison
                if not e["has_history"]:
                    expl += " Le filtrage collaboratif n'est pas comparé : sans historique, il ne recommande rien."
        if model == "knn" and e["knn"] is None:
            expl += " Aucun historique pour l'instant : le KNN n'a pas de voisins fiables (cold start)."
        elif model == "hybrid" and e["hybrid"] is None:
            expl += (" Ni historique ni profil pour cet étudiant : le modèle hybride n'a rien sur quoi "
                     "s'appuyer. Choisissez le modèle Popularité.")
        elif model == "hybrid" and not e["has_history"]:
            expl += " Aucun historique pour l'instant : les voisins sont choisis sur le profil seul."
        elif model == "hybrid" and not e["has_profile"]:
            expl += " Profil non renseigné : les voisins sont choisis sur les clics seuls (comme le KNN)."
        st.markdown(f"<div class='model-box'><strong>{name}</strong><br>{expl}</div>", unsafe_allow_html=True)

    present_types = sorted({r["type"] for r in pdata(pres(), CONTENT_STAMP)["resources"]})
    c1, c2 = st.columns(2)
    type_filter = c1.selectbox("Type de ressource", ["all"] + present_types,
                               format_func=lambda t: "Tous les types recommandables" if t == "all" else type_label(t))
    n = c2.number_input("Nombre de recommandations (N)", min_value=5, max_value=15, value=10, step=1,
                        help="Nombre entier de 5 à 15 ; valeur initiale : 10.")
    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("Générer des recommandations", type="primary"):
        s["generated"] = True
    b2.checkbox("Meilleur modèle", key="best_model")
    reelles = False
    if REELLES_SEULEMENT_DISPONIBLE and REAL:
        reelles = b3.checkbox("Ressources réelles uniquement (démonstration)", key="reelles_seulement",
                              help="Ne montre que les ressources auxquelles un PDF ou un ouvrage réel est rattaché. "
                                   "Les listes sont souvent plus courtes que N.")

    if not s["generated"]:
        with st.container(border=True):
            st.subheader("Aucune recommandation pour le moment")
            st.write("Choisissez vos critères, puis lancez la génération de recommandations.")
        return

    shown = recommend(model, s["mode"], n, type_filter, reelles)
    st.markdown(f"**{len(shown)} ressource(s) recommandée(s) · {MODELS[model]}**")
    if reelles and len(shown) < n:
        st.caption(f"Mode démonstration : seulement {len(shown)} ressource(s) réelle(s) à proposer dans "
                   "vos cours avec ces critères.")
    if not shown:
        e = get_engine()
        if model == "knn" and e["knn"] is not None:
            # des voisins existent, mais ce qu'ils consultent est hors des modules de l'étudiant
            st.info("Vos consultations portent surtout sur des ressources d'autres modules que les vôtres : "
                    "le filtrage collaboratif n'a rien à proposer dans vos modules. Consultez quelques "
                    "ressources de vos modules (bibliothèque, filtre « Mes modules »).")
        else:
            st.info("Aucune recommandation pour ces critères (pas d'historique ni de profil, ou rien de nouveau à proposer).")
    render_cards(shown, "rec", recommended=True, model=model)


def page_library():
    st.title("Bibliothèque de ressources")
    st.write(f"Explorez le catalogue ({pres_label()}) par module, par type et par origine.")
    present_types = sorted({r["type"] for r in pdata(pres(), CONTENT_STAMP)["resources"]})
    c1, c2, c3 = st.columns(3)
    # Par défaut : les modules de l'étudiant. Ce qu'il consulte ailleurs compte aussi, mais ses
    # recommandations ne portent que sur ses modules : autant l'y guider.
    m = c1.selectbox("Filtrer par module", ["mine", "all"] + list(MODULE_LABELS),
                     format_func=lambda x: {"mine": "Mes modules", "all": "Tous les modules"}.get(x)
                     or MODULE_LABELS[x])
    t = c2.selectbox("Filtrer par type", ["all"] + present_types, key="lib_type",
                     format_func=lambda x: "Tous les types" if x == "all" else type_label(x))
    o = c3.selectbox("Filtrer par origine", ["all", "added", "oulad"], key="lib_origine",
                     format_func=lambda x: {"all": "Toutes les ressources",
                                            "added": "Ressources réelles",
                                            "oulad": "Jeu de données OULAD"}[x])
    items = [r for r in pdata(pres(), CONTENT_STAMP)["resources"]
             if (m == "all" or r["module"] == m or (m == "mine" and r["module"] in cur()["modules"]))
             and (t == "all" or r["type"] == t)
             and (o == "all" or is_real(r["id"]) == (o == "added"))]
    # les ressources réelles d'abord ; les ressources ajoutées n'ont pas encore de consultations
    # et se retrouveraient sinon en dernière page d'un classement par popularité
    items.sort(key=lambda r: (not is_real(r["id"]), -r["views"], r["id"]))
    pages = max(1, -(-len(items) // PAGE_SIZE))
    page = st.number_input(f"Page (1 à {pages}) · {len(items)} ressources", min_value=1, max_value=pages,
                           value=1, step=1)
    render_cards(items[(page - 1) * PAGE_SIZE: page * PAGE_SIZE], "lib")


def page_detail():
    r = BY_ID[st.session_state.detail_id]
    if st.button("← Retour à la liste"):
        prev = st.session_state.previous
        go("library" if prev == "detail" else prev)
        st.rerun()
    s = cur()
    with st.container(border=True):
        st.markdown(f"<span class='pill'>{type_label(r['type'])}</span>"
                    + ("<span class='pill'>Ressource réelle</span>" if is_real(r["id"]) else ""),
                    unsafe_allow_html=True)
        st.header(title(r))
        if REAL.get(r["id"], {}).get("source"):
            st.caption(f"Source : {REAL[r['id']]['source']}")
        if real_link(r["id"]):
            st.markdown(f"[Ouvrir la ressource]({real_link(r['id'])})")
        st.write(f"id_site : {r['id']} · Module : {MODULE_LABELS[r['module']]} · "
                 f"Présentation : {r['module']}_{r['pres']} · activity_type : {r['type']}")
        st.write(f"Étudiants distincts ayant consulté cette ressource : {r['views']}")
        st.subheader("Ressources similaires")
        st.caption("Modèle KNN items : ressources consultées par les mêmes étudiants.")
        render_similar(r, "det_sim")
        a, b = st.columns(2)
        a.button("Retirer des favoris" if r["id"] in s["favorites"] else "Ajouter aux favoris",
                 key="det_fav", on_click=toggle, args=("favorites", r["id"]))
        b.button("Terminée ✓" if r["id"] in s["completed"] else "Marquer comme terminé",
                 key="det_done", on_click=toggle, args=("completed", r["id"]))


def page_favorites():
    st.title("Mes favoris")
    items = [r for r in pdata(pres(), CONTENT_STAMP)["resources"] if r["id"] in cur()["favorites"]]
    if not items:
        st.info("Aucun favori pour le moment. Ajoutez-en depuis une fiche ou une carte.")
    render_cards(items, "fav")


def sync_status(s):
    """Indique si l'activité de l'étudiant est gardée dans la base de données."""
    if s["sync"]:
        st.caption("Votre activité est enregistrée dans la base de données : vous la retrouverez à la "
                   "prochaine connexion.")
    else:
        reason = s["sync_problem"] or s["problem"] or "base de données non utilisée"
        st.warning(f"Activité non enregistrée dans la base de données : {reason}. "
                   "Elle sera perdue à la fin de la session.")


def page_activity():
    s = cur()
    st.title("Mon activité")
    st.write("Vos consultations, favoris et ressources terminées.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Consultées", len(s["seen"]))
    c2.metric("Favoris", len(s["favorites"]))
    c3.metric("Terminées", len(s["completed"]))
    st.subheader("Dernières actions")
    with st.container(border=True):
        for e in (s["events"][:12] or ["Aucune action pour le moment."]):
            st.write(e)
    sync_status(s)


def page_history():
    st.title("Historique des consultations")
    st.write("Ressources consultées. Celles ouvertes dans l’application viennent en premier, de la plus "
             "récente à la plus ancienne.")
    sync_status(cur())
    hist = cur()["history"]
    if not hist:
        st.info("Aucune ressource consultée.")
    for rid in hist[:50]:
        st.button(long_title(BY_ID[rid]) + " · Ouvrir la fiche", key=f"hist_{rid}",
                  on_click=open_detail, args=(rid,), use_container_width=True)
    if len(hist) > 50:
        st.caption(f"{len(hist) - 50} autres ressources non affichées.")


def page_profile():
    s = cur()
    st.title("Profil étudiant")
    st.write("Vos informations. Vous pouvez les modifier : elles sont enregistrées dans la "
             "base de données, et le modèle hybride tient compte de votre profil dès la "
             "recommandation suivante.")
    with st.container(border=True):
        st.subheader("Identité")
        c1, c2 = st.columns(2)
        fixed_field(c1, "Identifiant étudiant (id_student)", s["student_id"])
        fixed_field(c2, "Modules", " · ".join(MODULE_LABELS[m] for m in sorted(s["modules"])))
        with st.form("identite"):
            c1, c2 = st.columns(2)
            nom = c1.text_input("Nom", value=s["name"], max_chars=60)
            adresse = c2.text_input("Email", value=s["email"], max_chars=120)
            enregistrer_identite = st.form_submit_button("Enregistrer mon nom et mon email")
        st.caption("L’identifiant et les modules ne se modifient pas. Vous pouvez vous connecter "
                   "avec votre email ou avec votre identifiant.")
        if enregistrer_identite:
            nom, adresse = nom.strip(), adresse.strip().lower()
            if not nom:
                st.error("Saisissez votre nom.")
            elif "@" not in adresse or "." not in adresse.split("@")[-1]:
                st.error("Saisissez une adresse email valide.")
            elif nom == s["name"] and adresse == s["email"]:
                st.info("Rien n’a changé.")
            else:
                try:
                    if nom != s["name"]:
                        update_name(mysql_config(), s["student_id"], nom)
                        s["name"] = nom
                    if adresse != s["email"]:
                        update_email(mysql_config(), s["student_id"], adresse)
                        s["email"] = adresse
                except EmailAlreadyRegistered:
                    st.error("Cette adresse est déjà utilisée par un autre compte.")
                except DatabaseUnavailable as exc:
                    st.error(f"Changement impossible : {exc}")
                else:
                    st.success("Nom et email enregistrés.")
                load_registered.clear()
    with st.container(border=True):
        st.subheader("Profil")
        with st.form("profil"):
            c1, c2 = st.columns(2)
            region = c1.selectbox("Région", REGIONS, index=index_of(REGIONS, s["region"]),
                                  placeholder="Choisir une région")
            age = c2.selectbox("Tranche d’âge", AGE_BANDS, index=index_of(AGE_BANDS, s["age"]),
                               placeholder="Choisir une tranche d’âge")
            level = c1.selectbox("Niveau d’études", LEVELS, index=index_of(LEVELS, s["level"]),
                                 placeholder="Choisir un niveau")
            imd = c2.selectbox("Indice de précarité (IMD)", IMD_BANDS, index=index_of(IMD_BANDS, s["imd"]),
                               placeholder="Choisir une tranche",
                               help="Index of Multiple Deprivation du lieu de résidence : "
                                    "0-10% = zones les plus défavorisées, 90-100% = les moins défavorisées.")
            gender = c1.selectbox("Genre (facultatif)", list(GENDERS), index=index_of(list(GENDERS), s["gender"]),
                                  placeholder="Ne pas préciser", format_func=lambda g: GENDERS[g])
            enregistrer = st.form_submit_button("Enregistrer les modifications", type="primary")
        if enregistrer:
            try:
                update_profile(mysql_config(), s["student_id"],
                               {"region": region, "age_band": age, "highest_education": level,
                                "gender": gender, "imd_band": imd})
            except DatabaseUnavailable as exc:
                st.error(f"Modifications non enregistrées dans la base : {exc}. "
                         "Elles restent valables pour cette session.")
            else:
                st.success("Profil enregistré.")
                load_registered.clear()
            s.update(region=region or "", age=age or "", level=level or "",
                     gender=gender or "", imd=imd or "")
            st.session_state.pop("_engine", None)      # les recommandations seront recalculées
        st.caption("Le modèle hybride utilise la tranche d’âge, la région, l’indice de précarité et le "
                   "niveau d’études pour trouver des étudiants au profil proche. Le genre n’est pas utilisé.")
    with st.container(border=True):
        st.subheader("Mot de passe")
        with st.form("mot_de_passe"):
            c1, c2 = st.columns(2)
            ancien = c1.text_input("Mot de passe actuel", type="password", max_chars=100)
            nouveau = c1.text_input("Nouveau mot de passe", type="password", max_chars=100)
            nouveau2 = c2.text_input("Confirmez le nouveau mot de passe", type="password", max_chars=100)
            changer = st.form_submit_button("Changer mon mot de passe", type="primary")
        if changer:
            if not ancien:
                st.error("Saisissez votre mot de passe actuel.")
            elif len(nouveau) < MIN_LENGTH:
                st.error(f"Le nouveau mot de passe doit faire au moins {MIN_LENGTH} caractères.")
            elif nouveau != nouveau2:
                st.error("Les deux nouveaux mots de passe ne correspondent pas.")
            else:
                try:
                    fait = change_password(mysql_config(), s["student_id"], ancien, nouveau)
                except DatabaseUnavailable as exc:
                    st.error(f"Changement impossible : {exc}")
                else:
                    if fait:
                        st.success("Mot de passe changé. Il servira à votre prochaine connexion.")
                    else:
                        st.error("Mot de passe actuel incorrect.")
        st.caption(f"Au moins {MIN_LENGTH} caractères. Si vous êtes entré avec un mot de passe "
                   "provisoire reçu par email, c’est ici qu’il faut le remplacer.")
    if s["saved"] is False:
        st.warning(f"Ce profil n’est pas enregistré dans la base de données : {s['problem']}.")


def page_system():
    st.title("Analyse du système")
    if not admin_ok():                  # page de diagnostic : elle n'est plus dans l'espace étudiant
        st.warning("Connectez-vous avec un compte administrateur pour voir cette page.")
        if st.button("Retour à l’accueil"):
            go("home")
            st.rerun()
        return
    if st.button("Retour à l’administration"):
        go("admin")
        st.rerun()
    cols = st.columns(2)
    for i, (t, b) in enumerate(
        [("Popularité", "Nombre d’étudiants distincts ayant consulté chaque ressource."),
         ("Filtrage collaboratif", "KNN user-based : similarité cosinus entre étudiants sur leurs clics."),
         ("Modèle hybride", "KNN user-based dont les voisins sont choisis sur les clics ET sur le profil : tranche "
                            "d’âge, région, indice de précarité, niveau d’études. Sans historique, "
                            "le profil seul est utilisé."),
         ("Ressources similaires", "KNN item-based : pour une ressource, les 3 ressources consultées par les mêmes "
                                   "étudiants, par similarité cosinus.")]
    ):
        with cols[i % 2].container(border=True):
            st.subheader(t)
            st.write(b)
    if MEASURES.get("avec_historique") or MEASURES.get("sans_historique"):
        st.header("Résultats mesurés")
        st.write("Mesure hors ligne (" + MEASURES.get("protocole", "top 10") + "). "
                 "Les cinq mesures sont celles de la table model_evaluations de la base.")
        pct = lambda v: f"{100 * v:.1f} %".replace(".", ",")
        rows = [{"Situation": label, "Modèle": MODELS[m], "Précision@10": pct(v["precision"]),
                 "Rappel@10": pct(v["rappel"]), "NDCG@10": pct(v.get("ndcg", 0)),
                 "Au moins 1 bonne reco": pct(v["hit"]),
                 "Couverture du catalogue": pct(v.get("couverture", 0))}
                for key, label in (("avec_historique", "Étudiant avec historique"),
                                   ("sans_historique", "Nouvel inscrit (sans historique)"))
                for m, v in sorted(MEASURES.get(key, {}).items(), key=lambda x: -x[1]["precision"]) if m in MODELS]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        sg = MEASURES.get("score_global", {})
        if sg:
            st.subheader("Score global")
            st.write("S = 0,40 NDCG + 0,15 précision + 0,15 rappel + 0,10 hit rate + 0,20 couverture, "
                     "chaque mesure étant rapportée à celle de la popularité (popularité = 1). "
                     "Intervalle de confiance à 95 % par bootstrap sur les étudiants.")
            fmt = lambda v: f"{v:.3f}".replace(".", ",")
            rows = [{"Situation": label, "Modèle": MODELS[m], "S": fmt(v),
                     "IC 95 %": f"[{fmt(sg[key]['IC95'][m][0])} ; {fmt(sg[key]['IC95'][m][1])}]",
                     "Retenu": "oui" if m == sg[key]["retenu"] else ""}
                    for key, label in (("avec_historique", "Étudiant avec historique"),
                                       ("sans_historique", "Nouvel inscrit (sans historique)"))
                    if key in sg for m, v in sg[key]["S"].items() if m in MODELS]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(" · ".join(best_model(key == "avec_historique")[2]
                                  for key in ("avec_historique", "sans_historique") if key in sg))
    learning_section()
    st.header("Comment évaluer les recommandations ?")
    st.write("Définition des métriques usuelles pour évaluer un système de recommandation.")
    metrics = [
        ("NDCG@10", "Qualité du classement selon la position des résultats pertinents."),
        ("Recall@10", "Part des ressources pertinentes retrouvées."),
        ("Precision@10", "Part pertinente des dix premières recommandations."),
        ("Hit Rate@10", "Présence d’au moins une recommandation pertinente."),
        ("Couverture du catalogue", "Diversité des ressources recommandées."),
    ]
    cols = st.columns(3)
    for i, (t, b) in enumerate(metrics):
        with cols[i % 3].container(border=True):
            st.markdown(f"**{t}**")
            st.write(b)
    st.markdown(f"<div class='note'>Application construite sur les données OULAD réelles "
                f"(modules {', '.join(MODULES)}, {pres_label()}) : "
                f"{len(pdata(pres(), CONTENT_STAMP)['resources'])} ressources, {len(pdata(pres(), CONTENT_STAMP)['ids'])} étudiants. "
                f"Les modèles utilisent tous les clics de cette période, sans date de coupure. "
                f"Noms des ressources : {NAMES_SOURCE}.</div>",
                unsafe_allow_html=True)


CIBLES = {"classique": "Consultées ensuite par l’étudiant (cible du score global)",
          "resultat_final": "Prioritaires des étudiants Pass ou Distinction",
          "note_evaluation": "Prioritaires des étudiants ayant au moins 40 à l’évaluation",
          "propre_aux_reussis": "Plus consultées par ceux qui réussissent que par les autres"}


def learning_section():
    """Mesure orientée apprentissage : un complément au score global, qui ne le modifie pas."""
    L = load_learning(LEARNING_JSON.stat().st_mtime if LEARNING_JSON.exists() else 0)
    if not L:
        return
    pct = lambda v: f"{100 * v:.1f} %".replace(".", ",")
    st.header("Mesure orientée apprentissage")
    st.write("Complément au score global : les mêmes modèles sont notés une seconde "
             "fois, en jugeant une recommandation bonne si elle va vers ce qu’ont consulté, avant "
             "l’évaluation suivante, les étudiants qui ont réussi.")
    situation = st.radio("Situation", ["avec_historique", "sans_historique"], horizontal=True,
                         key="learning_situation",
                         format_func=lambda k: {"avec_historique": "Étudiant avec historique",
                                                "sans_historique": "Nouvel inscrit (sans historique)"}[k])
    taille = L.get("parametres", {}).get("taille_cible", 20)
    with st.expander("Comment on procède"):
        if situation == "avec_historique":
            st.markdown(
                "1. **On se place à 70 % du cours**, comme pour le score global : l’étudiant reçoit ses "
                "10 recommandations à partir de ce qu’il a consulté jusque-là (mode découverte).\n"
                "2. **On prend l’évaluation suivante** : la première évaluation datée après ce moment "
                "(les examens sans date sont ignorés).\n"
                f"3. **On construit la cible** : entre ce moment et l’évaluation, on classe les ressources "
                f"selon la part des étudiants ayant réussi qui les ont consultées, et on garde les {taille} "
                "premières, moins celles que l’étudiant a déjà vues. L’étudiant noté ne compte jamais "
                "dans sa propre cible.\n"
                "4. **On note les 10 recommandations** sur cette cible : précision, NDCG, et part des "
                "étudiants ayant au moins une bonne recommandation, avec un intervalle de confiance à 95 %.")
        else:
            st.markdown(
                "1. **On met de côté un étudiant sur cinq**, comme pour le score global : pour les modèles, "
                "ce sont des nouveaux inscrits, sans aucune consultation.\n"
                "2. **On prend la première évaluation datée du cours.**\n"
                f"3. **On construit la cible** : du début du cours à cette évaluation, on classe les "
                f"ressources selon la part des étudiants ayant réussi qui les ont consultées (parmi les autres "
                f"étudiants), et on garde les {taille} premières.\n"
                "4. **On note les 10 recommandations** de la popularité et de l’hybride sur cette cible "
                "(le KNN ne recommande rien sans historique).\n\n"
                "La cible étant la même pour tous les nouveaux inscrits d’un cours, les scores sont élevés : "
                "au tout début, ceux qui réussiront consultent surtout les ressources les plus suivies.")
        st.markdown(
            "**« Réussi » se lit de trois façons** (une par ligne du tableau) : résultat final Pass ou "
            "Distinction ; note d’au moins 40 à l’évaluation ; ou, plus exigeant, les ressources que les "
            "étudiants ayant réussi consultent *nettement plus* que les autres étudiants actifs, car les deux "
            "premières listes ressemblent beaucoup à ce que tout le monde consulte. La première ligne rappelle "
            "la cible du score global sur les mêmes étudiants, pour comparer.")
    rows = []
    for cible, d in L.get(situation, {}).items():
        for m, v in d["modeles"].items():
            if m in MODELS:
                lo, hi = v["precision"]["IC95"]
                rows.append({"Bonne recommandation =": CIBLES.get(cible, cible), "Modèle": MODELS[m],
                             "Précision@10": pct(v["precision"]["moyenne"]),
                             "IC 95 %": f"[{pct(lo)} ; {pct(hi)}]", "NDCG@10": pct(v["ndcg"]["moyenne"]),
                             "Au moins 1 bonne reco": pct(v["hit"]["moyenne"]), "Étudiants": d["nb_etudiants"]})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    rf = L.get("resultats_finaux", {})
    if rf.get("knn"):
        st.subheader("Résultats finaux et recommandations suivies")
        st.write("À la coupure, chaque étudiant reçoit 10 recommandations ; on compte combien il en a "
                 "consulté ensuite, puis on compare les taux de réussite (Pass ou Distinction).")
        r = rf["knn"]
        rows = [{"Recommandations KNN consultées": g, "Étudiants": v["n"],
                 "Taux de réussite": pct(v["taux_reussite"]) if v["n"] else "—",
                 "IC 95 %": f"[{pct(v['IC95'][0])} ; {pct(v['IC95'][1])}]" if v["n"] else "—"}
                for g, v in r["par_groupe"].items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        pts = lambda v: f"{100 * v:+.1f} points".replace(".", ",")
        rows = []
        for m in ("knn", "pop"):
            if rf.get(m):
                a = rf[m]["a_activite_egale"]
                rows.append({"Recommandations de": MODELS[m], "Écart brut": pts(rf[m]["ecart_brut"]),
                             "Écart à activité égale": pts(a["ecart"]),
                             "IC 95 %": f"[{pts(a['IC95'][0])} ; {pts(a['IC95'][1])}]"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Écart = taux de réussite des étudiants ayant consulté au moins 3 de leurs 10 "
                   "recommandations, moins celui des autres. « À activité égale » : même comparaison entre "
                   "étudiants ayant consulté autant de nouvelles ressources, puis moyenne.")
        st.warning(rf.get("avertissement", "Corrélation et non causalité."))


def page_admin_pdf(partie):
    """PDF réels rattachés à des ressources OULAD existantes.
    partie="gestion" : la liste, avec l'avancement et le bouton Retirer ;
    partie="ajout"   : le formulaire de rattachement.

    La ressource garde son id_site et donc tout son historique : les modèles la classent comme
    avant, et chaque étudiant à qui elle est recommandée voit le PDF ou l'ouvrage. Les ouvrages
    ScholarVox sont reliés en masse par associer_ouvrages.py ; ce formulaire sert aux ajouts
    ou remplacements un par un."""
    with st.container(border=True):
        st.subheader("Ressources réelles rattachées aux ressources OULAD (PDF, ouvrages)" if partie == "gestion"
                     else "Rattacher un PDF ou un ouvrage réel à une ressource OULAD")
        lecture_seule = not mysql_config() or REAL_PROBLEM
        if lecture_seule:
            st.warning("Base MySQL " + ("non configurée" if not mysql_config() else f"injoignable ({REAL_PROBLEM})")
                       + f" : les {len(REAL)} ressources réelles de ressources_reelles.csv sont affichées, "
                       "mais aucun rattachement ne peut être ajouté ou retiré.")
            if partie == "ajout":
                return
        if partie == "gestion":
            admin_pdf_list(lecture_seule)
            return

        def etiquette(rid):
            r = BY_ID[rid]
            txt = (f"{rid} · {r['pres']} · {type_label(r['type'])} · {NAMES.get(rid, '')} · "
                   f"{r['views']} étudiants")
            return txt + (f" · déjà relié : {REAL[rid]['titre']}" if rid in REAL else "")

        # le module se choisit hors du formulaire : la liste des ressources se met à jour aussitôt
        module = st.selectbox("Module", MODULES, key="adm_rattacher_mod", format_func=lambda m: MODULE_LABELS[m])
        choix = sorted((r["id"] for r in RESOURCES if r["module"] == module and r["type"] != "quiz"
                        and r["id"] < CATALOGUE_START), key=lambda i: (-BY_ID[i]["views"], i))
        with st.form("rattacher_pdf", clear_on_submit=True):
            rid = st.selectbox("Ressource OULAD (de la plus consultée à la moins consultée)",
                               [None] + choix, format_func=lambda x: "Choisir…" if x is None else etiquette(x))
            autre = st.text_input("… ou un autre id_site", max_chars=12)
            titre = st.text_input("Titre affiché du PDF", max_chars=200,
                                  placeholder="Chapitre 3 — Variables aléatoires")
            fichier = st.file_uploader("Fichier PDF", type=["pdf"])
            url = st.text_input("… ou adresse web du PDF", max_chars=500, placeholder="https://…")
            ok = st.form_submit_button("Rattacher le PDF", type="primary")
        if ok:
            if autre.strip():
                rid = int(autre) if autre.strip().isdigit() else -1
            if rid is None or rid not in BY_ID:
                st.error("Choisissez une ressource OULAD existante.")
            elif rid >= CATALOGUE_START:
                st.error("Un PDF réel se rattache à une ressource OULAD, pas à une ressource ajoutée.")
            elif not titre.strip():
                st.error("Donnez un titre au PDF.")
            elif fichier is None and not url.strip():
                st.error("Déposez un fichier PDF ou indiquez une adresse web.")
            elif fichier is None and not url.strip().startswith(("http://", "https://")):
                st.error("L’adresse web doit commencer par http:// ou https://.")
            else:
                lien = url.strip()
                if fichier is not None:
                    contenu = fichier.getvalue()
                    if not contenu.startswith(b"%PDF-"):
                        st.error("Ce fichier n’est pas un PDF.")
                        return
                    PDF_DIR.mkdir(parents=True, exist_ok=True)
                    lien = f"{rid}.pdf"          # nommé d'après la ressource : pas de nom de fichier à nettoyer
                    (PDF_DIR / lien).write_bytes(contenu)
                try:
                    attach_real_resource(mysql_config(), rid, titre, lien)
                except (DatabaseUnavailable, ValueError) as exc:
                    st.error(f"Rattachement impossible : {exc}")
                else:
                    load_real.clear()
                    st.success(f"PDF rattaché à la ressource {rid}.")
                    st.rerun()


def admin_pdf_list(lecture_seule):
    """Liste des PDF réels rattachés, filtrable par module, avec le bouton Retirer."""
    if not REAL:
        st.caption("Aucun PDF réel rattaché pour l’instant : utilisez le menu « Ajout de ressources ».")
        return
    c1, c2 = st.columns([1, 2])
    mod = c1.selectbox("Module", ["all"] + MODULES, key="adm_pdf_mod",
                       format_func=lambda m: "Tous les modules" if m == "all" else MODULE_LABELS[m])
    cherche = c2.text_input("Rechercher (titre ou id_site)", key="adm_pdf_cherche").strip().casefold()
    liste = [(rid, d) for rid, d in REAL.items() if (mod == "all" or BY_ID[rid]["module"] == mod)
             and (not cherche or cherche in d["titre"].casefold() or cherche == str(rid))]
    liste.sort(key=lambda x: (BY_ID[x[0]]["module"], -BY_ID[x[0]]["views"], x[0]))   # les plus vues d'abord
    par_page = 25
    pages = max(1, -(-len(liste) // par_page))
    page = st.number_input(f"Page (1 à {pages})", min_value=1, max_value=pages, value=1, step=1,
                           key="adm_pdf_page")
    st.write(f"{len(liste)} ressource(s) réelle(s) rattachée(s) · affichées : "
             f"{min(len(liste), (page - 1) * par_page + 1)} à {min(len(liste), page * par_page)}")
    for rid, d in liste[(page - 1) * par_page: page * par_page]:
        r = BY_ID[rid]
        c1, c2 = st.columns([5, 1])
        lien = real_link(rid)
        c1.markdown(f"**{d['titre']}**" + (f" — [ouvrir]({lien})" if lien else " — *fichier introuvable*"))
        if d.get("note"):
            c1.warning(f"Note : {d['note']}")
        c1.caption((f"{d['source']} · " if d.get("source") else "")
                   + f"id_site {rid} · {r['module']}_{r['pres']} · {type_label(r['type'])} · "
                   f"nom fictif : {NAMES.get(rid, '—')} · {r['views']} étudiants l’ont consultée")
        if c2.button("Retirer", key=f"del_pdf_{rid}", disabled=bool(lecture_seule)):
            try:
                detach_real_resource(mysql_config(), rid)
            except DatabaseUnavailable as exc:
                st.error(f"Retrait impossible : {exc}")
            else:
                if not d["lien"].startswith(("http://", "https://")):
                    (PDF_DIR / d["lien"]).unlink(missing_ok=True)
                load_real.clear()
                st.rerun()


def page_admin_resources(partie):
    """Ressources ajoutées au catalogue, avec leur adresse web.
    partie="ajout" : le formulaire ; partie="gestion" : la liste avec le bouton Retirer.

    Une ressource ajoutée ici entre dans la bibliothèque comme n'importe quelle ressource du
    jeu de données. Dès que des étudiants la consultent, elle entre dans la matrice et les
    modèles peuvent la recommander à d'autres."""
    with st.container(border=True):
        st.subheader("Ajouter une ressource au catalogue" if partie == "ajout"
                     else "Ressources ajoutées au catalogue")
        try:
            ajoutees = load_added_resources(mysql_config())
        except DatabaseUnavailable as exc:
            st.error(f"Lecture impossible : {exc}")
            return
        if partie == "gestion":
            admin_added_list(ajoutees)
            return

        with st.form("ajout_ressource", clear_on_submit=True):
            nom = st.text_input("Nom de la ressource", max_chars=200,
                                placeholder="Introduction aux probabilités — cours vidéo")
            url = st.text_input("Adresse web", max_chars=500, placeholder="https://…")
            c1, c2, c3 = st.columns(3)
            module = c1.selectbox("Module", MODULES, format_func=lambda m: MODULE_LABELS[m])
            presentation = c2.selectbox("Présentation", PRES_LIST,
                                        index=index_of(PRES_LIST, PRES_LIST[-1] if PRES_LIST else None))
            # « url » par défaut : c'est ce qu'est une ressource réelle avec une adresse web,
            # et c'est le type qui la met le mieux en valeur quand on filtre les recommandations
            type_act = c3.selectbox("Type", sorted(TYPE_LABELS), format_func=type_label,
                                    index=index_of(sorted(TYPE_LABELS), "url"))
            ajouter = st.form_submit_button("Ajouter au catalogue", type="primary")
        if ajouter:
            if not nom.strip():
                st.error("Donnez un nom à la ressource.")
            elif url.strip() and not url.strip().startswith(("http://", "https://")):
                st.error("L’adresse web doit commencer par http:// ou https://.")
            else:
                try:
                    rid = add_resource(mysql_config(), nom, url, module, presentation, type_act)
                except (DatabaseUnavailable, ValueError) as exc:
                    st.error(f"Ajout impossible : {exc}")
                else:
                    st.success(f"Ressource ajoutée au catalogue sous l’id_site {rid}. "
                               "Elle est dès maintenant visible dans la bibliothèque.")
                    st.rerun()


def admin_added_list(ajoutees):
    """Liste des ressources ajoutées au catalogue, avec le bouton Retirer."""
    if not ajoutees:
        st.caption("Aucune ressource réelle pour l’instant. Celles que vous ajoutez ici "
                   "rejoignent la bibliothèque et deviennent recommandables dès que des "
                   "étudiants les consultent.")
        return
    st.write(f"{len(ajoutees)} ressource(s) ajoutée(s) :")
    for r in ajoutees:
        c1, c2 = st.columns([5, 1])
        lien = f" — [ouvrir]({r['url']})" if r["url"] else ""
        c1.markdown(f"**{r['nom']}**{lien}")
        c1.caption(f"id_site {r['id_site']} · {MODULE_LABELS.get(r['code_module'], r['code_module'])} · "
                   f"{r['code_module']}_{r['code_presentation']} · {type_label(r['activity_type'])}")
        if c2.button("Retirer", key=f"del_res_{r['id_site']}"):
            try:
                remove_resource(mysql_config(), r["id_site"])
            except DatabaseUnavailable as exc:
                st.error(f"Suppression impossible : {exc}")
            else:
                st.rerun()
    st.caption(f"Les identifiants des ressources ajoutées commencent à {CATALOGUE_START} : "
               "ils ne peuvent pas entrer en conflit avec ceux du jeu de données OULAD.")


# Menu de l'espace administrateur : une section à la fois, comme la barre de l'espace étudiant
ADMIN_NAV = [("dashboard", "Tableau de bord"), ("ressources", "Gestion des ressources"),
             ("ajout", "Ajout de ressources"), ("inscrits", "Gestion des inscrits"),
             ("activite", "Activité")]


def page_admin():
    if not admin_ok():                  # garde-fou : on n'entre pas sans s'être connecté
        st.title("Administration")
        st.warning("Connectez-vous avec un compte administrateur pour voir cette page.")
        if st.button("Retour à l’accueil"):
            go("home")
            st.rerun()
        return
    st.title("Administration")
    st.caption(f"Connecté en tant que {st.session_state.admin_name}.")
    onglet = st.session_state.setdefault("admin_tab", "dashboard")
    cols = st.columns(len(ADMIN_NAV))
    for col, (key, label) in zip(cols, ADMIN_NAV):
        col.button(label, key=f"adm_nav_{key}", use_container_width=True,
                   type="primary" if onglet == key else "secondary",
                   on_click=st.session_state.__setitem__, args=("admin_tab", key))
    st.divider()
    {"dashboard": admin_dashboard, "ressources": admin_ressources, "ajout": admin_ajout,
     "inscrits": admin_inscrits, "activite": admin_activite}[onglet]()


def admin_activities():
    """Les consultations faites DANS L'APPLICATION par les étudiants inscrits :
    [(id_student, id_site, nombre de consultations), ...]. L'historique OULAD n'y figure pas :
    il sert de base aux modèles, mais ce ne sont pas des utilisateurs de l'application."""
    _, consultations, _ = load_shared(mysql_config(), CONTENT_STAMP)
    p = pres()
    return [(sid, rid, n) for sid, rid, n in consultations
            if rid in BY_ID and (p == ALL or BY_ID[rid]["pres"] == p)]


def admin_dashboard():
    """Vue d'ensemble : indicateurs d'activité, analyse du système, mot de passe."""
    ADMIN_ACTIVITIES = admin_activities()
    st.write(f"Activité des étudiants inscrits dans l’application · {pres_label()}.")
    if not ADMIN_ACTIVITIES:
        st.info("Aucune consultation enregistrée dans l’application pour l’instant.")
    rows = ADMIN_ACTIVITIES
    total = sum(a[2] for a in rows)
    counts = {m: 0 for m in MODULES}
    rc = {}
    for s_, rid, c in rows:
        counts[BY_ID[rid]["module"]] += c
        rc[rid] = rc.get(rid, 0) + c
    ranked = sorted(rc.items(), key=lambda x: (-x[1], x[0]))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Étudiants actifs", len({a[0] for a in rows}))
    m2.metric("Consultations totales", f"{total:,}".replace(",", " "))
    m3.metric("Module le plus consulté", max(counts, key=counts.get) if total else "—")
    m4.metric("Ressource la plus consultée", ranked[0][0] if ranked else "—",
              help=long_title(BY_ID[ranked[0][0]]) if ranked else None)

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("Répartition par module")
        for m, c in counts.items():
            st.markdown(f"**{MODULE_LABELS[m]} · {c} consultation(s)**")
            st.progress(c / total if total else 0.0)
    with c2.container(border=True):
        st.subheader("Ressources les plus consultées")
        for rid, c in ranked[:4]:
            st.write(f"{long_title(BY_ID[rid])} · {c} consultation(s)")
        if not ranked:
            st.caption("Aucune pour l’instant.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Ressources du catalogue", f"{len(RESOURCES):,}".replace(",", " "))
    c2.metric("Ressources réelles", len(REAL) + len(ADDED_IDS))
    registered, _ = load_registered(mysql_config())
    c3.metric("Étudiants inscrits", len(registered))
    if st.button("Analyse du système", type="primary"):
        go("system")
        st.rerun()
    with st.expander("Mon compte : changer mon mot de passe"):
        with st.container(border=True):
            st.subheader("Mot de passe")
            with st.form("mot_de_passe_admin"):
                c1, c2 = st.columns(2)
                ancien = c1.text_input("Mot de passe actuel", type="password", max_chars=100)
                nouveau = c1.text_input("Nouveau mot de passe", type="password", max_chars=100)
                nouveau2 = c2.text_input("Confirmez le nouveau mot de passe", type="password", max_chars=100)
                changer = st.form_submit_button("Changer mon mot de passe", type="primary")
            if changer:
                if not ancien:
                    st.error("Saisissez votre mot de passe actuel.")
                elif len(nouveau) < MIN_LENGTH:
                    st.error(f"Le nouveau mot de passe doit faire au moins {MIN_LENGTH} caractères.")
                elif nouveau != nouveau2:
                    st.error("Les deux nouveaux mots de passe ne correspondent pas.")
                else:
                    try:
                        fait = change_admin_password(mysql_config(),
                                                     st.session_state.get("admin_email", ""),
                                                     ancien, nouveau)
                    except DatabaseUnavailable as exc:
                        st.error(f"Changement impossible : {exc}")
                    else:
                        if fait:
                            st.success("Mot de passe changé. Il servira à votre prochaine connexion.")
                        else:
                            st.error("Mot de passe actuel incorrect.")
            st.caption(f"Au moins {MIN_LENGTH} caractères. Si vous êtes entré avec un mot de passe "
                       "provisoire reçu par email, c’est ici qu’il faut le remplacer.")


def admin_ressources():
    """Ce qui est déjà au catalogue : PDF réels rattachés, ressources ajoutées, noms fictifs."""
    page_admin_pdf("gestion")
    page_admin_resources("gestion")
    with st.container(border=True):
        st.subheader("Noms des ressources")
        if NAMES_PROBLEM is None:
            st.success(f"Noms fictifs lus dans la {NAMES_SOURCE}.")
        else:
            st.warning(f"Base MySQL non utilisée : {NAMES_PROBLEM}. Noms affichés : {NAMES_SOURCE}.")
        if st.button("Relire les noms dans la base"):
            load_names.clear()          # on oublie les noms mémorisés, puis on relance la page
            load_registered.clear()
            st.rerun()


def admin_ajout():
    """Ajouter du contenu : rattacher un PDF réel, ou ajouter une ressource au catalogue."""
    page_admin_pdf("ajout")
    page_admin_resources("ajout")


def admin_inscrits():
    """Les étudiants inscrits dans l'application."""
    with st.container(border=True):
        st.subheader("Étudiants inscrits dans l’application")
        registered, problem = load_registered(mysql_config())
        if problem:
            st.warning(f"Base MySQL non utilisée : {problem}. Les inscriptions ne sont pas enregistrées.")
        elif not registered:
            st.write("Aucun étudiant inscrit pour le moment.")
        else:
            st.caption(f"{len(registered)} étudiant(s) inscrit(s).")
            st.dataframe(pd.DataFrame(
                [{"id_student": sid, "Nom": d["name"], "Modules": ", ".join(sorted(d["modules"])),
                  "Région": d["region"], "Tranche d’âge": d["age_band"], "Niveau d’études": d["highest_education"],
                  "IMD": d["imd_band"], "Genre": GENDERS.get(d["gender"], d["gender"])}
                 for sid, d in registered.items()]), use_container_width=True, hide_index=True)


def admin_activite():
    """Les consultations, filtrables par module et par étudiant."""
    ADMIN_ACTIVITIES = admin_activities()
    registered, _ = load_registered(mysql_config())
    nom = lambda sid: registered.get(sid, {}).get("name") or ""
    with st.container(border=True):
        st.subheader("Filtrer les activités")
        c1, c2 = st.columns(2)
        mod = c1.selectbox("Module", ["all", "BBB", "DDD", "FFF"],
                           format_func=lambda x: "Tous les modules" if x == "all" else x, key="adm_mod")
        stu = c2.selectbox("Étudiant", ["all"] + sorted({a[0] for a in ADMIN_ACTIVITIES}),
                           format_func=lambda x: "Tous les étudiants" if x == "all"
                           else f"{x} · {nom(x)}" if nom(x) else x, key="adm_stu")
    rows = [a for a in ADMIN_ACTIVITIES
            if (mod == "all" or BY_ID[a[1]]["module"] == mod) and (stu == "all" or a[0] == stu)]
    m1, m2 = st.columns(2)
    m1.metric("Étudiants", len({a[0] for a in rows}))
    m2.metric("Consultations", f"{sum(a[2] for a in rows):,}".replace(",", " "))

    st.subheader("Activités des étudiants")
    st.caption(f"{len(rows)} ligne(s)")
    if rows:
        df = pd.DataFrame(
            [{"Identifiant étudiant": a[0], "Nom": nom(a[0]), "Module consulté": BY_ID[a[1]]["module"],
              "Ressource consultée": title(BY_ID[a[1]]), "id_site": a[1], "Type": BY_ID[a[1]]["type"],
              "Présentation": BY_ID[a[1]]["pres"], "Consultations": a[2]} for a in rows]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Aucune activité pour ces filtres.")


def page_new_password():
    """Changement OBLIGATOIRE du mot de passe après une connexion avec un mot de passe
    provisoire. Tant qu'il n'est pas fait, toutes les autres pages renvoient ici."""
    role = st.session_state.get("force_pwd")
    _, mid, _ = st.columns([1, 2, 1])
    with mid, st.container(border=True):
        st.title("Choisissez un nouveau mot de passe")
        st.write("Vous êtes entré avec un mot de passe provisoire. Remplacez-le avant de continuer.")
        with st.form("mdp_obligatoire"):
            ancien = st.text_input("Mot de passe provisoire reçu par email", type="password", max_chars=100)
            nouveau = st.text_input(f"Nouveau mot de passe (au moins {MIN_LENGTH} caractères)",
                                    type="password", max_chars=100)
            nouveau2 = st.text_input("Confirmez le nouveau mot de passe", type="password", max_chars=100)
            ok = st.form_submit_button("Enregistrer", type="primary")
        if not ok:
            return
        if len(nouveau) < MIN_LENGTH:
            st.error(f"Le nouveau mot de passe doit faire au moins {MIN_LENGTH} caractères.")
        elif nouveau != nouveau2:
            st.error("Les deux nouveaux mots de passe ne correspondent pas.")
        elif nouveau == ancien:
            st.error("Le nouveau mot de passe doit être différent du provisoire.")
        else:
            try:
                if role == "admin":
                    fait = change_admin_password(mysql_config(), st.session_state.get("admin_email", ""),
                                                 ancien, nouveau)
                else:
                    fait = change_password(mysql_config(), cur()["student_id"], ancien, nouveau)
            except DatabaseUnavailable as exc:
                st.error(f"Changement impossible : {exc}")
                return
            if not fait:
                st.error("Mot de passe provisoire incorrect.")
                return
            st.session_state.force_pwd = None
            go("admin" if role == "admin" else "recommendations")
            st.rerun()


# ----------------------------------------------------------------------------
# Navigation / routage
# ----------------------------------------------------------------------------
# « Analyse du système » n'est plus ici : c'est une page de diagnostic, réservée à
# l'administrateur, qui y accède depuis son espace.
NAV = [("recommendations", "Mes recommandations"), ("library", "Bibliothèque"),
       ("favorites", "Favoris"), ("activity", "Activité"), ("history", "Historique"),
       ("profile", "Profil étudiant")]

PAGES = dict(home=page_home, access=page_access, welcome=page_welcome,
             recommendations=page_recommendations, library=page_library, detail=page_detail,
             favorites=page_favorites, activity=page_activity, history=page_history,
             profile=page_profile, system=page_system, admin=page_admin,
             new_password=page_new_password)

view = st.session_state.view
# Entré avec un mot de passe provisoire : on ne va nulle part ailleurs avant de l'avoir remplacé.
if st.session_state.get("force_pwd") and view not in ("home", "access"):
    view = st.session_state.view = "new_password"

# En-tête
h1, h2 = st.columns([4, 1])
h1.markdown("### Edu<span style='color:#2f7d75'>Recommend</span>",
            unsafe_allow_html=True)
if view == "home":
    if h2.button("Accéder à l’espace étudiant", type="primary"):
        st.session_state.access_mode = "new"
        go("access")
        st.rerun()
else:
    if h2.button("Retour à l’accueil"):
        go("home")
        st.rerun()

# Barre de navigation de l'espace étudiant
if view not in ("home", "access", "welcome", "admin", "new_password") and st.session_state.journey:
    cols = st.columns(len(NAV))
    for col, (key, label) in zip(cols, NAV):
        col.button(label, key=f"nav_{key}", use_container_width=True,
                   type="primary" if view == key else "secondary", on_click=go, args=(key,))
    st.divider()

PAGES[view]()

st.divider()
st.caption("EduRecommend · Données OULAD (Open University Learning Analytics Dataset) · "
           f"Noms des ressources : {NAMES_SOURCE}.")
