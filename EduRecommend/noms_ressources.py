"""Lien entre les id_site et les NOMS FICTIFS des ressources, lus dans la base MySQL.

La base edurecommend_db_v2 contient (voir le script ajout_noms_fictifs_ressources.sql) :
  - la table resources           : colonnes id_site et nom_fictif_ressource ;
  - la table ressources_fictives : la même correspondance (table de secours).

Ordre de lecture :
  1. la base MySQL (réglages de connexion dans connexion_mysql.json) ;
  2. à défaut, le fichier ressources_fictives.csv placé à côté de app.py ;
  3. à défaut, aucun nom : l'application affiche alors « type · id_site » comme avant.

Ce fichier ne dépend pas de Streamlit.

Fonctions à appeler :
    read_db_config(path)                      -> réglages de connexion (dictionnaire) ou None
    load_resource_names(db_config, csv_path)  -> (noms, source, probleme)
        noms     : dictionnaire id_site -> nom fictif
        source   : d'où viennent les noms (texte affiché dans l'application)
        probleme : None si la base a répondu, sinon l'explication (texte)
"""
import csv
import json
import re
from pathlib import Path

__all__ = ["read_db_config", "load_resource_names"]

DEFAULT_TABLE = "resources"                 # table principale de la base
DEFAULT_ID_COLUMN = "id_site"               # colonne de l'identifiant du site
DEFAULT_NAME_COLUMN = "nom_fictif_ressource"  # colonne du nom fictif
FALLBACK_TABLE = "ressources_fictives"      # table de correspondance créée par le script SQL
PASSWORD_PLACEHOLDER = "A_REMPLIR"          # valeur du fichier modèle : mot de passe pas encore saisi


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


def _identifier(name):
    """Nom de table ou de colonne entouré d'accents graves ; refuse tout caractère suspect
    (on ne colle jamais un texte libre dans une requête SQL)."""
    name = str(name)
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(f"nom de table ou de colonne invalide : {name!r}")
    return f"`{name}`"


def _names_from_mysql(cfg):
    """Interroge MySQL et renvoie (noms, table utilisée). Lève une erreur si rien n'est lisible."""
    import mysql.connector          # installé avec : pip install mysql-connector-python

    conn = mysql.connector.connect(
        host=cfg.get("host", "localhost"), port=int(cfg.get("port", 3306)),
        user=cfg.get("user", "root"), password=cfg.get("password", ""),
        database=cfg.get("database", "edurecommend_db_v2"), connection_timeout=5,
    )
    try:
        # 1er essai : la table principale ; 2e essai : la table de correspondance
        candidates = [
            (cfg.get("table", DEFAULT_TABLE), cfg.get("colonne_id", DEFAULT_ID_COLUMN),
             cfg.get("colonne_nom", DEFAULT_NAME_COLUMN)),
            (FALLBACK_TABLE, DEFAULT_ID_COLUMN, DEFAULT_NAME_COLUMN),
        ]
        last_error = "aucune table lisible"
        for table, id_col, name_col in candidates:
            try:
                query = (f"SELECT {_identifier(id_col)}, {_identifier(name_col)} "
                         f"FROM {_identifier(table)} WHERE {_identifier(name_col)} IS NOT NULL")
                cur = conn.cursor()
                cur.execute(query)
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
                    continue                      # identifiant non numérique : ligne ignorée
            if names:
                return names, table
            last_error = f"table {table} : aucun nom fictif enregistré"
        raise RuntimeError(last_error)
    finally:
        conn.close()


def _names_from_csv(csv_path):
    """Lit ressources_fictives.csv (colonnes id_site, nom_fictif_ressource)."""
    names = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                names[int(row[DEFAULT_ID_COLUMN])] = row[DEFAULT_NAME_COLUMN]
            except (KeyError, TypeError, ValueError):
                continue
    return names


def load_resource_names(db_config=None, csv_path=None):
    """Renvoie (noms, source, probleme) — voir l'en-tête du fichier."""
    problem = None
    if not db_config:
        problem = "fichier connexion_mysql.json absent ou illisible"
    elif db_config.get("password") == PASSWORD_PLACEHOLDER:
        problem = "mot de passe MySQL non renseigné dans connexion_mysql.json"
    else:
        try:
            names, table = _names_from_mysql(db_config)
            database = db_config.get("database", "edurecommend_db_v2")
            return names, f"base MySQL {database} (table {table}, {len(names)} noms)", None
        except ImportError:
            problem = "module mysql-connector-python non installé (pip install mysql-connector-python)"
        except Exception as exc:
            problem = f"connexion à MySQL impossible : {exc}"

    # Secours : le fichier CSV, pour que l'application reste utilisable sans la base
    if csv_path and Path(csv_path).exists():
        try:
            names = _names_from_csv(csv_path)
            if names:
                return names, f"fichier {Path(csv_path).name} ({len(names)} noms)", problem
        except OSError as exc:
            problem = f"{problem} ; fichier CSV illisible : {exc}"
    return {}, "aucun nom disponible", problem
