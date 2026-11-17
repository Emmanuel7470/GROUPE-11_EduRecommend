"""EduRecommend - prototype Streamlit branché sur les VRAIES données OULAD.
Lancer avec :  streamlit run app.py

Fichiers attendus dans le MÊME dossier que app.py :
  - edurecommend_ressources_filtrees.csv : catalogue des ressources (id_site, module, type...)
  - edurecommend_clics_filtres.csv       : clics étudiants (sortie de filtrer_clics.py)
        (à défaut, l'app lit studentVle.csv et filtre elle-même)
  - edurecommend_caracteristiques_etudiants.xlsx (OPTIONNEL) : région, âge, précarité, niveau
        (sans ce fichier, le modèle hybride se comporte comme le KNN user)
  - connexion_mysql.json : réglages de connexion à la base edurecommend_db_v2, où sont
        enregistrés les noms fictifs des ressources (à défaut : ressources_fictives.csv)
  - precision_modeles.json : précisions mesurées par evaluer_modeles.py (bouton « Meilleur modèle »)
  - popularite.py, knn_users.py, hybride.py, knn_items.py, noms_ressources.py, reco_utils.py
  - base_etudiants.py : enregistre les nouveaux étudiants dans la base (inscription)
  - base_activite.py  : garde dans la base les consultations, favoris et ressources terminées
"""
from pathlib import Path
import html
import json
import random
import numpy as np
import pandas as pd
import streamlit as st

from base_activite import load_activity, record_action
from base_etudiants import (DatabaseUnavailable, EmailAlreadyRegistered,
                            load_registered_students, register_student)
from hybride import encode_profile, fit_profiles, hybrid_discovery, hybrid_revision, hybrid_scores
from knn_items import N_SIMILAR, fit_knn_items, similar_items
from knn_users import fit_knn, knn_discovery, knn_revision, knn_scores
from noms_ressources import load_resource_names, read_db_config
from popularite import popularity_discovery, popularity_revision, popularity_scores
from reco_utils import REVISION_SEEN_RATIO, build_matrix, update_student_row

BASE_DIR = Path(__file__).resolve().parent
RESOURCES_CSV = BASE_DIR / "edurecommend_ressources_filtrees.csv"
CLICKS_CSVS = [BASE_DIR / "edurecommend_clics_filtres.csv", BASE_DIR / "studentVle.csv"]
STUDENTS_XLSX = BASE_DIR / "edurecommend_caracteristiques_etudiants.xlsx"
DB_CONFIG_JSON = BASE_DIR / "connexion_mysql.json"       # connexion à la base MySQL
NAMES_CSV = BASE_DIR / "ressources_fictives.csv"         # secours si la base ne répond pas
PRECISION_JSON = BASE_DIR / "precision_modeles.json"     # précisions mesurées par evaluer_modeles.py
MODULES = ["BBB", "DDD", "FFF"]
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

# ----------------------------------------------------------------------------
# Données réelles OULAD
# ----------------------------------------------------------------------------
TYPE_LABELS = {
    "resource": "Document",
    "oucontent": "Page de cours",
    "subpage": "Page de navigation",
    "url": "Lien externe",
    "forumng": "Forum",
    "quiz": "Quiz",
    "ouwiki": "Wiki",
}
MODULE_LABELS = {
    "BBB": "BBB - Sociologie",
    "DDD": "DDD - Mathématiques",
    "FFF": "FFF - Informatique",
}
LEVELS = ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
          "HE Qualification", "Post Graduate Qualification"]
MODELS = {"pop": "Popularité", "knn": "Filtrage collaboratif", "hybrid": "Hybride"}
DESCRIPTIONS = {
    "pop": "Nombre d'étudiants distincts ayant consulté la ressource ; ce n'est pas une probabilité.",
    "knn": "KNN user-based : les étudiants les plus proches (similarité cosinus sur les clics) ; nécessite un historique.",
    "hybrid": "KNN user-based enrichi du profil : les voisins sont choisis sur les clics ET sur la tranche d'âge, "
              "la région, l'indice de précarité et le niveau d'études.",
}
PAGE_SIZE = 24
# Colonnes de studentInfo utilisées pour le profil -> clé correspondante dans le profil de session
PROFILE_KEYS = {"age_band": "age", "region": "region", "imd_band": "imd", "highest_education": "level"}
IMD_BANDS = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
AGE_BANDS = ["0-35", "35-55", "55<="]
GENDERS = {"F": "Femme", "M": "Homme"}
REGIONS = ["East Anglian Region", "East Midlands Region", "Ireland", "London Region", "North Region",
           "North Western Region", "Scotland", "South East Region", "South Region", "South West Region",
           "Wales", "West Midlands Region", "Yorkshire Region"]
MISSING = "Non renseigné"


@st.cache_data(show_spinner="Chargement des données OULAD…")
def load_data():
    """Renvoie (catalogue, clics agrégés, caractéristiques étudiants).
    clics : colonnes id_student (str), id_site, sum_click, une ligne par (étudiant, ressource)."""
    if not RESOURCES_CSV.exists():
        raise FileNotFoundError(f"Fichier introuvable : {RESOURCES_CSV.name}")
    cat = pd.read_csv(RESOURCES_CSV)
    cat = cat[cat["code_module"].isin(MODULES)]
    cat = cat.drop_duplicates("id_site").reset_index(drop=True)
    site_ids = set(cat["id_site"])

    src = next((p for p in CLICKS_CSVS if p.exists()), None)
    if src is None:
        raise FileNotFoundError("Fichier de clics introuvable (edurecommend_clics_filtres.csv ou studentVle.csv).")
    parts = []
    cols = ["id_student", "id_site", "sum_click"]
    for chunk in pd.read_csv(src, usecols=cols, chunksize=500_000):
        chunk = chunk[chunk["id_site"].isin(site_ids)]     # id_site identifie déjà la présentation
        if len(chunk):
            parts.append(chunk.groupby(["id_student", "id_site"], as_index=False)["sum_click"].sum())
    if not parts:
        raise ValueError("Aucun clic correspondant aux ressources du catalogue.")
    clicks = pd.concat(parts, ignore_index=True).groupby(["id_student", "id_site"], as_index=False)["sum_click"].sum()
    clicks["id_student"] = clicks["id_student"].astype(str)

    views = clicks.groupby("id_site")["id_student"].nunique()
    cat["views"] = cat["id_site"].map(views).fillna(0).astype(int)

    info = pd.DataFrame()
    if STUDENTS_XLSX.exists():
        try:
            info = pd.read_excel(STUDENTS_XLSX)
            info["id_student"] = info["id_student"].astype(str)
            if "code_module" in info.columns:
                info = info[info["code_module"].isin(MODULES)]
            if "imd_band" in info.columns:            # OULAD écrit « 10-20 » sans le signe % : on uniformise
                info["imd_band"] = info["imd_band"].replace("10-20", "10-20%")
            info = info.drop_duplicates(["id_student", "code_presentation"]).reset_index(drop=True)
        except Exception:
            info = pd.DataFrame()
    return cat, clicks, info


@st.cache_data(show_spinner=False)
def load_measures(last_modified):
    """Précisions mesurées par evaluer_modeles.py (fichier precision_modeles.json) ; {} si absent.
    `last_modified` sert de clé de mémoire : si le fichier est recalculé, il est relu."""
    try:
        return json.loads(PRECISION_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def mysql_config():
    """Réglages de connexion à la base (fichier connexion_mysql.json à côté de app.py)."""
    return read_db_config(DB_CONFIG_JSON)


@st.cache_data(show_spinner="Lecture des noms des ressources dans la base…")
def load_names(db_config, csv_exists):
    """Noms fictifs des ressources : (dictionnaire id_site -> nom, source, problème éventuel).
    Lus dans la base MySQL edurecommend_db_v2 ; à défaut dans ressources_fictives.csv.
    Les deux arguments servent de clé de mémoire : si connexion_mysql.json change, on relit la base."""
    return load_resource_names(db_config, NAMES_CSV if csv_exists else None)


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
    st.info("Placez les fichiers CSV dans le même dossier que app.py (voir l'en-tête du fichier).")
    st.stop()

# précisions mesurées hors ligne : servent au bouton « Meilleur modèle »
MEASURES = load_measures(PRECISION_JSON.stat().st_mtime if PRECISION_JSON.exists() else 0)

# id_site -> nom fictif, lu dans la base de données (voir noms_ressources.py)
NAMES, NAMES_SOURCE, NAMES_PROBLEM = load_names(mysql_config(), NAMES_CSV.exists())

RESOURCES = [
    dict(id=int(r.id_site), module=r.code_module, type=r.activity_type, pres=r.code_presentation,
         week=None if pd.isna(r.week_from) else int(r.week_from), views=int(r.views))
    for r in _CAT.itertuples()
]
BY_ID = {r["id"]: r for r in RESOURCES}
SITE_MODULE = {rid: r["module"] for rid, r in BY_ID.items()}
PRES_LIST = sorted({r["pres"] for r in RESOURCES})
PRES_OPTIONS = [ALL] + PRES_LIST          # « tout l'historique » en premier, puis chaque présentation
CLICKS["pres"] = CLICKS["id_site"].map({rid: r["pres"] for rid, r in BY_ID.items()})
OULAD_IDS = set(CLICKS["id_student"].unique()) | {str(x) for x in STUDENT_INFO.index}
# plus grand identifiant étudiant des fichiers : un nouvel inscrit reçoit toujours un numéro plus grand
MAX_STUDENT_ID = max((int(x) for x in CLICKS["id_student"].unique() if x.isdigit()), default=0)
if len(STUDENT_INFO):
    REGIONS = sorted(set(REGIONS) | set(STUDENT_INFO["region"].dropna().astype(str)))


@st.cache_resource(show_spinner=False)
def pdata(p):
    """Données d'une période : clics, ressources, étudiants, profils, activités admin.
    `p` = ALL (tout l'historique, toutes présentations réunies) ou une présentation (ex. "2013J")."""
    if p == ALL:
        # aucun filtre : un étudiant inscrit à plusieurs présentations garde tous ses clics
        clicks = CLICKS
        resources = RESOURCES
        info = STUDENT_INFO
    else:
        clicks = CLICKS[CLICKS["pres"] == p]
        resources = [r for r in RESOURCES if r["pres"] == p]
        info = STUDENT_INFO[STUDENT_INFO["code_presentation"] == p] if len(STUDENT_INFO) else STUDENT_INFO
    # une ligne de caractéristiques par étudiant (la plus récente s'il a plusieurs inscriptions)
    profiles = pd.DataFrame()
    if len(info):
        profiles = info.sort_values("code_presentation").drop_duplicates("id_student", keep="last").set_index("id_student")
    return dict(
        clicks=clicks,
        resources=resources,
        ids=sorted(clicks["id_student"].unique(), key=lambda x: (len(x), x)),
        profiles=profiles,
        admin=[(a, int(b), int(c)) for a, b, c in
               clicks.nlargest(300, "sum_click")[["id_student", "id_site", "sum_click"]].itertuples(index=False)],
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


def title(r):
    """Titre affiché : le nom fictif enregistré dans la base ; à défaut « type · id_site »."""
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
                courses=set(), email="", saved=None, problem="",
                sync=None, sync_problem="")     # sync : l'activité est-elle enregistrée dans la base ?


def real_profile(sid):
    """Profil d'un VRAI étudiant OULAD : historique de clics et caractéristiques issus des fichiers."""
    clk = pdata(pres())["clicks"]
    rows = clk[clk["id_student"] == sid].sort_values("sum_click", ascending=False)
    clicks = {int(i): int(c) for i, c in zip(rows["id_site"], rows["sum_click"])}
    p = new_profile()
    p.update(name=sid, student_id=sid, modules={SITE_MODULE[i] for i in clicks} or {"BBB"},
             seen=set(clicks), history=list(clicks), clicks=clicks,
             courses={(BY_ID[i]["module"], BY_ID[i]["pres"]) for i in clicks})
    profiles = pdata(pres())["profiles"]
    if sid in profiles.index:
        row = profiles.loc[sid]

        def val(col):                      # valeur du fichier, "" si absente ou manquante (NaN)
            v = row.get(col, "")
            return "" if pd.isna(v) else str(v)

        p.update(level=val("highest_education"), region=val("region"), age=val("age_band"),
                 gender=val("gender"), imd=val("imd_band"))
    return p


def registered_profile(sid, data):
    """Profil d'un étudiant inscrit depuis l'application, tel qu'il est enregistré dans la base."""
    p = new_profile()
    p.update(name=data["name"] or sid, student_id=sid, modules=set(data["modules"]) & set(MODULES) or {"BBB"},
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
    """Ajoute au profil `p` ce que la base a gardé des connexions précédentes : consultations,
    favoris, ressources terminées, dernières actions. Pour un étudiant OULAD, ces consultations
    s'ajoutent à son historique OULAD."""
    try:
        activity = load_activity(mysql_config(), p["student_id"])
    except DatabaseUnavailable as exc:
        p.update(sync=False, sync_problem=str(exc))
        return p
    views = {rid: n for rid, n in activity["views"].items() if rid in BY_ID}
    for rid, n in views.items():
        p["clicks"][rid] = p["clicks"].get(rid, 0) + n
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
        record_action(mysql_config(), s["student_id"], (rid, r["module"], r["pres"]), action,
                      oulad=st.session_state.journey == "old")
    except DatabaseUnavailable as exc:
        s["sync"], s["sync_problem"] = False, str(exc)


if "init" not in st.session_state:
    st.session_state.init = True
    st.session_state.view = "home"
    st.session_state.previous = "library"
    st.session_state.journey = None
    st.session_state.access_mode = "new"
    st.session_state.detail_id = None
    st.session_state.profiles = {"new": new_profile(), "old": new_profile()}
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
def base_engine(p):
    """Tout ce qui ne dépend PAS de l'étudiant connecté, calculé une seule fois par période `p` :
    matrice étudiants x ressources, popularité, profils du pool, modèle KNN items.
    Aucune date de coupure : TOUS les clics de la période sont utilisés (tout l'historique si p = ALL)."""
    d = pdata(p)
    base = d["clicks"]
    sites = np.array(sorted(r["id"] for r in d["resources"]))        # position -> id_site
    site_index = {int(x): i for i, x in enumerate(sites)}
    students = d["ids"]                                              # étudiants réels (le « pool »)
    student_index = {x: i for i, x in enumerate(students)}
    student_index[NEW_STUDENT] = len(students)                       # dernière ligne, vide : nouvel inscrit

    X = build_matrix(base, student_index, site_index)
    pool_idx = np.arange(len(students))
    pop = popularity_scores(base, site_index)                        # modèle 1 : popularité
    P, columns = fit_profiles(d["profiles"], students)               # modèle 3 : profils du pool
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

    b = base_engine(pres())
    site_index, pool_idx = b["site_index"], b["pool_idx"]
    # ligne de l'étudiant : la sienne s'il existe dans OULAD, sinon la ligne réservée aux nouveaux
    u = b["student_index"].get(uid, b["student_index"][NEW_STUDENT])
    # son historique vient de s["clicks"] (clics réels + clics faits dans l'application)
    X = update_student_row(b["X"], u, {site_index[rid]: c for rid, c in s["clicks"].items() if rid in site_index})

    nn = fit_knn(X, pool_idx)                                        # modèle 2 : KNN user
    knn = knn_scores(u, X, nn, pool_idx)                             # None si cold start
    p_u = encode_profile(features, b["columns"])                     # modèle 3 : hybride
    hyb = hybrid_scores(u, X, pool_idx, b["P"], p_u)                 # None si ni historique ni profil

    cache = dict(sig=sig, X=X, u=u, sites=b["sites"], site_index=site_index, pop=b["pop"], knn=knn, hybrid=hyb,
                 has_history=X[u].nnz > 0, has_profile=float(p_u.sum()) > 0)
    st.session_state["_engine"] = cache
    return cache


def beaten_on(situation, mesure, winner, loser):
    """Vrai si `winner` devance `loser` sur cette mesure d'un écart supérieur à la marge
    d'erreur (comparaison appariée faite par evaluer_modeles.py). Faux si l'écart tient dans
    la marge : les deux modèles ne sont alors pas départageables."""
    for c in MEASURES.get("comparaisons", {}).get(situation, []):
        if c.get("mesure") == mesure and set(c["modeles"]) == {winner, loser}:
            return c.get("gagnant") == winner
    return False


def best_model(has_history):
    """Meilleur modèle mesuré dans la situation de l'étudiant (avec ou sans historique).

    Deux modèles séparés par moins que la marge d'erreur ne sont PAS départageables : les
    classer sur la troisième décimale reviendrait à suivre le bruit de la mesure. On retient
    donc d'abord ceux que personne ne bat en précision, puis on les départage au NDCG (la même
    idée que la précision, mais une bonne recommandation compte davantage si elle est placée
    haut dans la liste). S'ils restent à égalité, on prend le modèle le plus simple.

    Renvoie (clé du modèle, {modèle: précision}, phrase expliquant le départage) ;
    (None, {}, "") si le fichier des mesures est absent."""
    situation = "avec_historique" if has_history else "sans_historique"
    precisions = {m: v["precision"] for m, v in MEASURES.get(situation, {}).items()
                  if m in MODELS and isinstance(v, dict) and "precision" in v}
    if not precisions:
        return None, {}, ""
    simplicity = ["pop", "knn", "hybrid"]          # du plus simple au plus élaboré
    top = [m for m in precisions if not any(beaten_on(situation, "precision", o, m)
                                            for o in precisions)]
    noms = lambda keys: " et ".join(MODELS[m] for m in keys)
    raison = ""
    if len(top) > 1:                               # ex æquo en précision : on tranche au NDCG
        better = [m for m in top if not any(beaten_on(situation, "ndcg", o, m) for o in top)]
        if better and len(better) < len(top):
            raison = (f"{noms(top)} ont la même précision, à la marge d'erreur près ; "
                      f"le NDCG les départage en faveur de {noms(better)}, qui place ses bonnes "
                      f"recommandations plus haut dans la liste.")
            top = better
        else:
            raison = (f"{noms(top)} ne sont pas départageables, ni en précision ni au NDCG : "
                      f"leurs écarts tiennent dans la marge d'erreur. Le plus simple est retenu.")
    best = min(top, key=lambda m: simplicity.index(m) if m in simplicity else 9)
    return best, precisions, raison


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


def recommend(model, mode, n, type_filter="all"):
    """Appelle les fonctions de popularite.py / knn_users.py / hybride.py et renvoie la liste de ressources."""
    e, s = get_engine(), cur()
    X, u = e["X"], e["u"]
    courses = s.get("courses")       # (module, présentation) suivis par un étudiant OULAD ; vide pour un nouvel inscrit

    def in_scope(r):
        if courses:                  # étudiant OULAD : uniquement les ressources de SES cours. Les modèles
            return (r["module"], r["pres"]) in courses     # apprennent sur tout l'historique, mais on ne lui
        return not s["modules"] or r["module"] in s["modules"]   # propose pas la ressource d'une autre cohorte.

    allowed = np.array([in_scope(BY_ID[int(i)]) and (type_filter == "all" or BY_ID[int(i)]["type"] == type_filter)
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
    b = base_engine(pres())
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
                    + ("<span class='pill'>Déjà consultée</span>" if seen else ""),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{title(r)}**")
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
        <p>Explorez un prototype de recommandations pédagogiques. Choisissez votre parcours,
        comparez les modèles et découvrez de nouveaux contenus.</p></div>""",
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
        if st.button("Accéder à l’espace administrateur", type="primary"):
            go("admin")
            st.rerun()


def page_access():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.caption("VOTRE PARCOURS")
        st.title("Bienvenue sur EduRecommend")
        st.write("Choisissez une première inscription ou connectez-vous avec un identifiant étudiant OULAD.")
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
                st.caption("Votre profil — ces informations sont demandées une seule fois et ne seront "
                           "plus modifiables ensuite.")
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
                else:
                    profile = new_profile()
                    profile.update(name=name.strip(), email=email.strip().lower(), modules=set(modules),
                                   region=region, age=age, level=level, imd=imd, gender=gender or "")
                    try:
                        # enregistrement dans la base ; l'identifiant est attribué à ce moment-là
                        sid = register_student(
                            mysql_config(), profile["name"], profile["email"], modules,
                            {"region": region, "age_band": age, "highest_education": level,
                             "gender": gender, "imd_band": imd}, min_id=MAX_STUDENT_ID)
                        profile.update(student_id=str(sid), saved=True, sync=True)
                        load_registered.clear()          # le nouvel inscrit pourra se reconnecter tout de suite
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
                oulad_ids = pdata(pres())["ids"]
                registered, _ = load_registered(mysql_config())      # inscrits depuis l'application
                known = set(oulad_ids)
                ids = oulad_ids + [x for x in registered if x not in known]
                sid = st.selectbox("Identifiant étudiant (id_student)", ids, index=None,
                                   placeholder="Choisir ou taper un identifiant",
                                   format_func=lambda x: x if x in known else f"{x} · inscrit dans l’application")
                st.caption(f"{len(oulad_ids)} identifiants OULAD ({pres_label()}) et "
                           f"{len(ids) - len(oulad_ids)} étudiant(s) inscrit(s) dans l’application. "
                           "Connexion simulée : aucun mot de passe n’est nécessaire.")
                ok = st.form_submit_button("Se connecter", type="primary")
            if ok:
                if sid is None:
                    st.error("Choisissez un identifiant étudiant.")
                elif sid in known:
                    st.session_state.profiles["old"] = restore_activity(real_profile(sid))
                    st.session_state.journey = "old"
                    st.session_state.pop("_engine", None)
                    go("recommendations")
                    st.rerun()
                else:
                    # étudiant inscrit depuis l'application : son profil vient de la base, pas d'historique OULAD
                    st.session_state.profiles["new"] = restore_activity(registered_profile(sid, registered[sid]))
                    st.session_state.journey = "new"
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
                       "Conservez cet identifiant : il vous permet de vous reconnecter.")
        else:
            st.warning(f"Inscription non enregistrée dans la base de données : {s['problem']}. "
                       "Elle reste valable pour cette session uniquement.")
        if st.button("Suivant", type="primary"):
            go("recommendations")
            st.rerun()


def page_recommendations():
    s = cur()
    st.title("Mes recommandations")
    if st.session_state.journey == "old":
        st.write(f"Étudiant connecté : **{s['student_id']}** · {pres_label()} · modules : "
                 + ", ".join(sorted(s["modules"])))
    is_old = st.session_state.journey == "old"

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.subheader("Mode de recommandation")
            if is_old:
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
        options = ["pop", "knn", "hybrid"] if is_old else ["pop", "hybrid"]
        if s["model"] not in options:
            s["model"] = "pop"
        s["model"] = st.radio("Modèle", options, index=options.index(s["model"]), horizontal=True,
                              format_func=lambda m: MODELS[m], label_visibility="collapsed")
        e = get_engine()
        model, name, expl = s["model"], "Modèle actif : " + MODELS[s["model"]], DESCRIPTIONS[s["model"]]
        if st.session_state.best_model:
            # « Meilleur modèle » : celui dont la précision MESURÉE est la plus haute pour cet étudiant
            best_key, precisions, raison = best_model(e["has_history"])
            if best_key is None:
                expl = ("Aucune mesure de précision disponible pour comparer les modèles. "
                        "En attendant, le modèle choisi ci-dessus est utilisé. ") + expl
            else:
                model = best_key
                name = "Meilleur modèle mesuré : " + MODELS[model]
                ranking = " · ".join(f"{MODELS[m]} {100 * p:.1f} %".replace(".", ",")
                                     for m, p in sorted(precisions.items(), key=lambda x: -x[1]))
                expl = (f"Précision des 10 premières recommandations pour un étudiant "
                        f"{'avec' if e['has_history'] else 'sans'} historique : {ranking}.")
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

    present_types = sorted({r["type"] for r in pdata(pres())["resources"]})
    c1, c2 = st.columns(2)
    type_filter = c1.selectbox("Type de ressource", ["all"] + present_types,
                               format_func=lambda t: "Tous les types recommandables" if t == "all" else type_label(t))
    n = c2.number_input("Nombre de recommandations (N)", min_value=5, max_value=15, value=10, step=1,
                        help="Nombre entier de 5 à 15 ; valeur initiale : 10.")
    b1, b2 = st.columns([1, 3])
    if b1.button("Générer des recommandations", type="primary"):
        s["generated"] = True
    b2.checkbox("Meilleur modèle", key="best_model")

    if not s["generated"]:
        with st.container(border=True):
            st.subheader("Aucune recommandation pour le moment")
            st.write("Choisissez vos critères, puis lancez la génération de recommandations.")
        return

    shown = recommend(model, s["mode"], n, type_filter)
    st.markdown(f"**{len(shown)} ressource(s) recommandée(s) · {MODELS[model]}**")
    if not shown:
        st.info("Aucune recommandation pour ces critères (pas d'historique ni de profil, ou rien de nouveau à proposer).")
    render_cards(shown, "rec", recommended=True, model=model)


def page_library():
    st.title("Bibliothèque de ressources")
    st.write(f"Explorez les ressources réelles ({pres_label()}) par module et par type.")
    present_types = sorted({r["type"] for r in pdata(pres())["resources"]})
    c1, c2 = st.columns(2)
    m = c1.selectbox("Filtrer par module", ["all"] + list(MODULE_LABELS),
                     format_func=lambda x: "Tous les modules" if x == "all" else MODULE_LABELS[x])
    t = c2.selectbox("Filtrer par type", ["all"] + present_types, key="lib_type",
                     format_func=lambda x: "Tous les types" if x == "all" else type_label(x))
    items = [r for r in pdata(pres())["resources"] if (m == "all" or r["module"] == m) and (t == "all" or r["type"] == t)]
    items.sort(key=lambda r: (-r["views"], r["id"]))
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
        st.markdown(f"<span class='pill'>{type_label(r['type'])}</span>", unsafe_allow_html=True)
        st.header(title(r))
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
    items = [r for r in pdata(pres())["resources"] if r["id"] in cur()["favorites"]]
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
    is_old = st.session_state.journey == "old"
    st.title("Profil étudiant")
    if is_old:
        st.write("Caractéristiques de l’étudiant. Elles sont fixes : elles ne peuvent pas être modifiées ici.")
    else:
        st.write("Informations saisies à l’inscription. Elles sont fixes : elles ne peuvent pas être modifiées ici.")
    with st.container(border=True):
        st.subheader("Identité")
        c1, c2 = st.columns(2)
        fixed_field(c1, "Identifiant étudiant (id_student)", s["student_id"])
        if not is_old:
            fixed_field(c2, "Nom", s["name"])
        fixed_field(c1 if not is_old else c2, "Modules",
                    " · ".join(MODULE_LABELS[m] for m in sorted(s["modules"])))
        if s["email"]:
            fixed_field(c2, "Email", s["email"])
    with st.container(border=True):
        st.subheader("Profil")
        c1, c2 = st.columns(2)
        fixed_field(c1, "Région", s["region"])
        fixed_field(c2, "Tranche d’âge", s["age"])
        fixed_field(c1, "Niveau d’études", s["level"])
        fixed_field(c2, "Indice de précarité (IMD)", s["imd"])
        fixed_field(c1, "Genre", GENDERS.get(s["gender"], s["gender"]))
        st.caption("Le modèle hybride utilise la tranche d’âge, la région, l’indice de précarité et le niveau "
                   "d’études pour trouver des étudiants au profil proche. Le genre n’est pas utilisé. "
                   "Indice de précarité : 0-10% = zones les plus défavorisées, 90-100% = les moins défavorisées.")
    if not is_old and s["saved"] is False:
        st.warning(f"Ce profil n’est pas enregistré dans la base de données : {s['problem']}.")


def page_system():
    st.title("Analyse du système")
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
        ecarts = [c for situation in ("avec_historique", "sans_historique")
                  for c in MEASURES.get("comparaisons", {}).get(situation, [])]
        if ecarts:
            st.caption("Deux modèles séparés par moins que la marge d'erreur ne sont pas "
                       "départageables. Écarts mesurés sur les mêmes étudiants : "
                       + " · ".join(f"{MODELS[c['modeles'][0]]} − {MODELS[c['modeles'][1]]} "
                                    f"{100 * c['ecart']:+.2f} ± {100 * c['marge_95']:.2f} pt "
                                    f"({c['mesure']})".replace(".", ",")
                                    for c in ecarts if c.get("gagnant") is None)
                       + (" — les autres écarts dépassent la marge." if any(c.get("gagnant") for c in ecarts) else ""))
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
    st.markdown(f"<div class='note'>Prototype pédagogique basé sur les données OULAD réelles "
                f"(modules {', '.join(MODULES)}, {pres_label()}) : "
                f"{len(pdata(pres())['resources'])} ressources, {len(pdata(pres())['ids'])} étudiants. "
                f"Les modèles utilisent tous les clics de cette période, sans date de coupure. "
                f"Noms des ressources : {NAMES_SOURCE}.</div>",
                unsafe_allow_html=True)


def page_admin():
    st.title("Administration")
    ADMIN_ACTIVITIES = pdata(pres())["admin"]
    st.write(f"Période : {pres_label()} · indicateurs calculés sur les 300 couples (étudiant, ressource) "
             "les plus cliqués.")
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
    with st.container(border=True):
        st.subheader("Étudiants inscrits dans l’application")
        registered, problem = load_registered(mysql_config())
        if problem:
            st.warning(f"Base MySQL non utilisée : {problem}. Les inscriptions ne sont pas enregistrées.")
        elif not registered:
            st.write("Aucun étudiant inscrit pour le moment.")
        else:
            st.dataframe(pd.DataFrame(
                [{"id_student": sid, "Nom": d["name"], "Modules": ", ".join(sorted(d["modules"])),
                  "Région": d["region"], "Tranche d’âge": d["age_band"], "Niveau d’études": d["highest_education"],
                  "IMD": d["imd_band"], "Genre": GENDERS.get(d["gender"], d["gender"])}
                 for sid, d in registered.items()]), use_container_width=True, hide_index=True)
    with st.container(border=True):
        st.subheader("Filtrer les activités")
        c1, c2 = st.columns(2)
        mod = c1.selectbox("Module", ["all", "BBB", "DDD", "FFF"],
                           format_func=lambda x: "Tous les modules" if x == "all" else x, key="adm_mod")
        stu = c2.selectbox("Étudiant", ["all"] + sorted({a[0] for a in ADMIN_ACTIVITIES}),
                           format_func=lambda x: "Tous les étudiants" if x == "all" else x, key="adm_stu")
    rows = [a for a in ADMIN_ACTIVITIES
            if (mod == "all" or BY_ID[a[1]]["module"] == mod) and (stu == "all" or a[0] == stu)]
    total = sum(a[2] for a in rows)
    counts = {"BBB": 0, "DDD": 0, "FFF": 0}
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
            st.markdown(f"**{m} · {c} consultations**")
            st.progress(c / total if total else 0.0)
    with c2.container(border=True):
        st.subheader("Ressources les plus consultées")
        for rid, c in ranked[:4]:
            st.write(f"{long_title(BY_ID[rid])} · {c} consultations")

    st.subheader("Activités des étudiants")
    st.caption(f"{len(rows)} ligne(s)")
    if rows:
        df = pd.DataFrame(
            [{"Identifiant étudiant": a[0], "Module consulté": BY_ID[a[1]]["module"],
              "Ressource consultée": title(BY_ID[a[1]]), "id_site": a[1], "Type": BY_ID[a[1]]["type"],
              "Présentation": BY_ID[a[1]]["pres"], "Consultations": a[2]} for a in rows]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Aucune activité pour ces filtres.")


# ----------------------------------------------------------------------------
# Navigation / routage
# ----------------------------------------------------------------------------
NAV = [("recommendations", "Mes recommandations"), ("library", "Bibliothèque"),
       ("favorites", "Favoris"), ("activity", "Activité"), ("history", "Historique"),
       ("profile", "Profil étudiant"), ("system", "Analyse du système")]

PAGES = dict(home=page_home, access=page_access, welcome=page_welcome,
             recommendations=page_recommendations, library=page_library, detail=page_detail,
             favorites=page_favorites, activity=page_activity, history=page_history,
             profile=page_profile, system=page_system, admin=page_admin)

view = st.session_state.view

# En-tête
h1, h2 = st.columns([4, 1])
h1.markdown("### Edu<span style='color:#2f7d75'>Recommend</span> <small style='color:#64748b'>PROTOTYPE</small>",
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
if view not in ("home", "access", "welcome", "admin") and st.session_state.journey:
    cols = st.columns(len(NAV))
    for col, (key, label) in zip(cols, NAV):
        col.button(label, key=f"nav_{key}", use_container_width=True,
                   type="primary" if view == key else "secondary", on_click=go, args=(key,))
    st.divider()

PAGES[view]()

st.divider()
st.caption("EduRecommend · Prototype · Données OULAD (Open University Learning Analytics Dataset) · "
           f"Noms des ressources : {NAMES_SOURCE}.")
