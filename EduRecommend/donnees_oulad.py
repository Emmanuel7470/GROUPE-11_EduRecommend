""" ce qui est propre au jeu de données OULAD.

Le reste du projet (modèles, évaluation, réglage, application) ne connaît que trois tableaux
au FORMAT STANDARD. Pour brancher EduRecommend sur d'autres données (résultats aux quiz et aux
exercices, par exemple), il suffit d'écrire un module équivalent à celui-ci qui renvoie les
mêmes trois tableaux.

    interactions : une ligne par interaction d'un étudiant avec une ressource
        id_etudiant   identifiant de l'étudiant (entier ou texte)
        id_ressource  identifiant de la ressource (entier)
        poids         intensité de l'interaction (ici : clics ; ailleurs : note à un quiz…).
                      Les modèles la passent au logarithme, log(1 + poids).
        date          moment de l'interaction (nombre : jour, horodatage…), pour le découpage
                      temporel de l'évaluation
    ressources   : une ligne par ressource
        id_ressource, groupe (module, cours…), type, nom
        colonnes facultatives : periode (session de cours), semaine
    etudiants    : une ligne par étudiant (et par période si la colonne periode existe)
        id_etudiant, puis des caractéristiques FACULTATIVES (ici : tranche d'âge, région…)
        colonne facultative : periode

Ce qui est propre à OULAD et se trouve donc ici :
  - les noms et l'emplacement des fichiers (CSV des clics et du catalogue, Excel des étudiants) ;
  - le choix des modules BBB, DDD et FFF ;
  - les codes de présentation (2013B, 2013J…), qui deviennent la colonne « periode » ;
  - les noms fictifs des ressources (base MySQL, à défaut ressources_fictives.csv) ;
  - les libellés affichés (modules, types d'activité) et les modalités des caractéristiques.

Ce fichier ne dépend pas de Streamlit.

Fonctions à appeler :
    charger(modules, agreger, db_config)  -> (interactions, ressources, etudiants)
    charger_ressources(modules)           -> ressources (sans les noms)
    charger_interactions(ids, agreger)    -> interactions
    charger_etudiants(modules)            -> etudiants
    noms_ressources(db_config)            -> (noms, source, probleme)
"""
import csv
import re
from pathlib import Path

import pandas as pd

__all__ = ["charger", "charger_ressources", "charger_interactions", "charger_etudiants",
           "noms_ressources", "MODULES", "CARACTERISTIQUES", "LIBELLES_GROUPES", "LIBELLES_TYPES",
           "REGIONS", "TRANCHES_AGE", "NIVEAUX", "TRANCHES_IMD", "GENRES", "DOSSIER"]

DOSSIER = Path(__file__).resolve().parent
FICHIER_RESSOURCES = DOSSIER / "edurecommend_ressources_filtrees.csv"
FICHIERS_CLICS = [DOSSIER / "edurecommend_clics_filtres.csv",    # sortie de filtrer_clics.py
                  DOSSIER / "studentVle.csv"]                    # à défaut : le fichier OULAD brut
FICHIER_ETUDIANTS = DOSSIER / "edurecommend_caracteristiques_etudiants.xlsx"
FICHIER_NOMS = DOSSIER / "ressources_fictives.csv"               # secours si la base ne répond pas

MODULES = ["BBB", "DDD", "FFF"]          # modules retenus pour le projet

# Caractéristiques des étudiants utilisées par le modèle hybride, et leur poids relatif.
# Le genre est volontairement absent. Pour en ajouter une (ex. "gender"), ajouter une ligne.
CARACTERISTIQUES = {
    "age_band": 1.0,            # tranche d'âge
    "region": 1.0,              # région
    "imd_band": 1.0,            # indice de précarité (Index of Multiple Deprivation)
    "highest_education": 1.0,   # niveau d'études à l'entrée
}

# Libellés affichés dans l'application
LIBELLES_GROUPES = {"BBB": "BBB - Sociologie", "DDD": "DDD - Mathématiques", "FFF": "FFF - Informatique"}
LIBELLES_TYPES = {"resource": "Document", "oucontent": "Page de cours", "subpage": "Page de navigation",
                  "url": "Lien externe", "forumng": "Forum", "quiz": "Quiz", "ouwiki": "Wiki"}

# Modalités proposées dans les formulaires de profil (les valeurs d'OULAD)
NIVEAUX = ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
           "HE Qualification", "Post Graduate Qualification"]
TRANCHES_IMD = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%",
                "80-90%", "90-100%"]
TRANCHES_AGE = ["0-35", "35-55", "55<="]
GENRES = {"F": "Femme", "M": "Homme"}
REGIONS = ["East Anglian Region", "East Midlands Region", "Ireland", "London Region", "North Region",
           "North Western Region", "Scotland", "South East Region", "South Region", "South West Region",
           "Wales", "West Midlands Region", "Yorkshire Region"]

# Colonnes OULAD -> colonnes du format standard
_RESSOURCES = {"id_site": "id_ressource", "code_module": "groupe", "activity_type": "type",
               "code_presentation": "periode", "week_from": "semaine"}
_INTERACTIONS = {"id_student": "id_etudiant", "id_site": "id_ressource", "sum_click": "poids"}


# ----------------------------------------------------------------------------- ressources
def charger_ressources(modules=MODULES):
    """Catalogue des ressources des `modules`, au format standard (colonne nom vide)."""
    if not FICHIER_RESSOURCES.exists():
        raise FileNotFoundError(f"Fichier introuvable : {FICHIER_RESSOURCES.name}")
    cat = pd.read_csv(FICHIER_RESSOURCES)
    cat = cat[cat["code_module"].isin(modules)].drop_duplicates("id_site").reset_index(drop=True)
    cat = cat.rename(columns=_RESSOURCES)[["id_ressource", "groupe", "type", "periode", "semaine"]]
    cat["nom"] = None
    return cat


# ----------------------------------------------------------------------------- interactions
def charger_interactions(ids_ressources, agreger=False):
    """Clics des étudiants sur les ressources `ids_ressources`, au format standard.

    agreger=False : une ligne par (étudiant, ressource, jour), comme dans OULAD. C'est ce
                    qu'il faut à l'évaluation, qui coupe dans le temps.
    agreger=True  : une ligne par (étudiant, ressource) : clics additionnés, date = dernier
                    jour de consultation. Beaucoup moins de mémoire : c'est ce que prend
                    l'application, qui utilise tout l'historique sans le couper."""
    source = next((p for p in FICHIERS_CLICS if p.exists()), None)
    if source is None:
        raise FileNotFoundError("Fichier de clics introuvable (edurecommend_clics_filtres.csv ou studentVle.csv).")
    ids = set(ids_ressources)
    parts = []
    for chunk in pd.read_csv(source, usecols=["id_student", "id_site", "date", "sum_click"],
                             chunksize=500_000):
        chunk = chunk[chunk["id_site"].isin(ids)]          # id_site identifie déjà la présentation
        if agreger and len(chunk):
            chunk = chunk.groupby(["id_student", "id_site"], as_index=False).agg(
                sum_click=("sum_click", "sum"), date=("date", "max"))
        if len(chunk):
            parts.append(chunk)
    if not parts:
        raise ValueError("Aucun clic correspondant aux ressources du catalogue.")
    clics = pd.concat(parts, ignore_index=True)
    if agreger:                     # un même couple peut se trouver dans deux morceaux du fichier
        clics = clics.groupby(["id_student", "id_site"], as_index=False).agg(
            sum_click=("sum_click", "sum"), date=("date", "max"))
    return clics.rename(columns=_INTERACTIONS)[["id_etudiant", "id_ressource", "poids", "date"]]


# ----------------------------------------------------------------------------- étudiants
def charger_etudiants(modules=MODULES):
    """Caractéristiques des étudiants inscrits aux `modules`, une ligne par (étudiant, période).

    Un étudiant inscrit à deux de ces modules la même présentation a deux lignes dans OULAD :
    on garde la première après tri par présentation (le même tri que l'évaluation d'origine).
    Tableau vide si le fichier est absent : le modèle hybride se comporte alors comme le KNN."""
    if not FICHIER_ETUDIANTS.exists():
        return pd.DataFrame(columns=["id_etudiant", "periode"])
    info = pd.read_excel(FICHIER_ETUDIANTS)
    if "code_module" in info.columns:
        info = info[info["code_module"].isin(modules)]
    if "imd_band" in info.columns:      # OULAD écrit « 10-20 » sans le signe % : on uniformise
        info["imd_band"] = info["imd_band"].replace("10-20", "10-20%")
    info = info.sort_values("code_presentation")
    info = info.drop_duplicates(["id_student", "code_presentation"]).reset_index(drop=True)
    info = info.rename(columns={"id_student": "id_etudiant", "code_presentation": "periode"})
    return info.drop(columns=["code_module"], errors="ignore")


# ----------------------------------------------------------------------------- noms fictifs
# La base edurecommend_db_v2 contient (voir le script ajout_noms_fictifs_ressources.sql) :
#   - la table resources           : colonnes id_site et nom_fictif_ressource ;
#   - la table ressources_fictives : la même correspondance (table de secours).
# Ordre de lecture : la base MySQL, à défaut ressources_fictives.csv, à défaut aucun nom.
TABLE_NOMS = "resources"
COLONNE_ID = "id_site"
COLONNE_NOM = "nom_fictif_ressource"
TABLE_SECOURS = "ressources_fictives"
PASSWORD_PLACEHOLDER = "A_REMPLIR"          # valeur du fichier modèle : mot de passe pas encore saisi


def _identifiant_sql(name):
    """Nom de table ou de colonne entouré d'accents graves ; refuse tout caractère suspect
    (on ne colle jamais un texte libre dans une requête SQL)."""
    name = str(name)
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(f"nom de table ou de colonne invalide : {name!r}")
    return f"`{name}`"


def _noms_mysql(cfg):
    """Interroge MySQL et renvoie (noms, table utilisée). Lève une erreur si rien n'est lisible."""
    import mysql.connector          # installé avec : pip install mysql-connector-python

    conn = mysql.connector.connect(
        host=cfg.get("host", "localhost"), port=int(cfg.get("port", 3306)),
        user=cfg.get("user", "root"), password=cfg.get("password", ""),
        database=cfg.get("database", "edurecommend_db_v2"), connection_timeout=5,
    )
    try:
        candidates = [(cfg.get("table", TABLE_NOMS), cfg.get("colonne_id", COLONNE_ID),
                       cfg.get("colonne_nom", COLONNE_NOM)),
                      (TABLE_SECOURS, COLONNE_ID, COLONNE_NOM)]
        last_error = "aucune table lisible"
        for table, id_col, name_col in candidates:
            try:
                cur = conn.cursor()
                cur.execute(f"SELECT {_identifiant_sql(id_col)}, {_identifiant_sql(name_col)} "
                            f"FROM {_identifiant_sql(table)} WHERE {_identifiant_sql(name_col)} IS NOT NULL")
                rows = cur.fetchall()
                cur.close()
            except Exception as exc:              # table ou colonne absente : on essaie la suivante
                last_error = f"table {table} : {exc}"
                continue
            names = {}
            for site, name in rows:
                try:
                    names[int(site)] = str(name)
                except (TypeError, ValueError):
                    continue
            if names:
                return names, table
            last_error = f"table {table} : aucun nom fictif enregistré"
        raise RuntimeError(last_error)
    finally:
        conn.close()


def _noms_csv(csv_path):
    """Lit ressources_fictives.csv (colonnes id_site, nom_fictif_ressource)."""
    names = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                names[int(row[COLONNE_ID])] = row[COLONNE_NOM]
            except (KeyError, TypeError, ValueError):
                continue
    return names


def noms_ressources(db_config=None, csv_path=FICHIER_NOMS):
    """(noms, source, probleme) :
        noms     : dictionnaire id_ressource -> nom fictif
        source   : d'où viennent les noms (texte affiché dans l'application)
        probleme : None si la base a répondu, sinon l'explication (texte)"""
    problem = None
    if not db_config:
        problem = "fichier connexion_mysql.json absent ou illisible"
    elif db_config.get("password") == PASSWORD_PLACEHOLDER:
        problem = "mot de passe MySQL non renseigné dans connexion_mysql.json"
    else:
        try:
            names, table = _noms_mysql(db_config)
            database = db_config.get("database", "edurecommend_db_v2")
            return names, f"base MySQL {database} (table {table}, {len(names)} noms)", None
        except ImportError:
            problem = "module mysql-connector-python non installé (pip install mysql-connector-python)"
        except Exception as exc:
            problem = f"connexion à MySQL impossible : {exc}"
    if csv_path and Path(csv_path).exists():
        try:
            names = _noms_csv(csv_path)
            if names:
                return names, f"fichier {Path(csv_path).name} ({len(names)} noms)", problem
        except OSError as exc:
            problem = f"{problem} ; fichier CSV illisible : {exc}"
    return {}, "aucun nom disponible", problem


# ----------------------------------------------------------------------------- tout ensemble
def charger(modules=MODULES, agreger=False, db_config=None, avec_noms=True):
    """Les trois tableaux au format standard : (interactions, ressources, etudiants).

    Rien de ce que l'application a enregistré dans la
    base (consultations, ressources ajoutées) n'y entre. L'évaluation, qui passe par ici, reste
    donc figée et reproductible ; c'est l'application qui ajoute ensuite son propre apport."""
    ressources = charger_ressources(modules)
    if avec_noms:
        noms, _, _ = noms_ressources(db_config)
        ressources["nom"] = ressources["id_ressource"].map(noms)
    interactions = charger_interactions(ressources["id_ressource"], agreger=agreger)
    return interactions, ressources, charger_etudiants(modules)