"""Relie les ouvrages ScholarVox choisis par l'équipe aux ressources que les NOUVEAUX INSCRITS voient.

Lancer avec :  python associer_ouvrages.py Ouvrages_EduRecommend.xlsx      (une dizaine de minutes)
Résultat     :  ressources_reelles.csv, remplacé. Sur un PC où l'application a déjà tourné, faire
                ensuite une fois « DROP TABLE ressources_reelles; » dans MySQL, puis relancer
                l'application : elle recharge la table depuis ce fichier.

Le fichier Excel a trois colonnes : « Module OULAD – Domaine » (« BBB – Sociologie »…),
« Titre de l'ouvrage » et « Lien ScholarVox ».

Principe
  1. Visibilité (classer_visibilite). On simule des nouveaux inscrits, exactement comme
     l'application les traite : toutes les réponses possibles du formulaire d'inscription, dans
     chaque module. Chacun reçoit les listes des trois modèles (popularité et hybride dès
     l'inscription, KNN dès la première consultation ; mode découverte ; jusqu'à 15
     recommandations, le maximum de l'application ; ressources de son module, toutes
     présentations), avec les 3 ressources similaires (KNN items) affichées sous chaque
     recommandation. Il ouvre la première recommandation, et recommence 5 fois. Chaque
     ressource reçoit le nombre de fois où elle a été vue ; on classe ainsi les ressources de
     chaque module, de la plus vue à la moins vue (à égalité, et pour celles qui ne sont jamais
     vues : la plus populaire d'abord). Les quiz sont laissés de côté : un livre n'y a pas sa place.
     Aucun étudiant OULAD n'est simulé : leur historique sert seulement de base aux modèles.
  2. Pertinence. Dans chaque module, les ouvrages sont classés par pertinence pour le domaine
     (mots-clés du titre).
  3. Association. Le premier ouvrage va à la ressource la plus vue, le deuxième à la suivante,
     etc., jusqu'à épuisement des ouvrages ou des ressources. Un ouvrage n'est utilisé qu'une
     fois ; un titre en double dans un module n'est gardé qu'une fois.

Les liens ScholarVox s'ouvrent avec le compte de la bibliothèque (accès de l'école).
classer_visibilite() ne connaît que le format standard (voir donnees_oulad.py) : seul le bloc
du bas charge OULAD.
"""
import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from hybride import encode_profile, fit_profiles, hybrid_scores
from knn_items import N_SIMILAR, fit_knn_items, similar_items
from knn_users import fit_knn, knn_scores
from popularite import popularity_scores
from reco_utils import build_matrix, discovery_from_scores, update_student_row

__all__ = ["classer_visibilite", "profils_du_formulaire", "lire_ouvrages", "associer"]

TYPES_LIVRE = ("resource", "url", "subpage", "oucontent")   
DOMAINES_MIXTES = {"Mathématiques, Informatique": "DDD",   
                   "Informatique, Sociologie": "FFF"}

# mots-clés de pertinence (on cherche des racines, en minuscules)
MOTS = {
    "BBB": r"sociolog|social|soci[ée]t|cultur|in[ée]galit|famill|travail|genre|urbain|ville|politi|migra|"
           r"[ée]ducation|sant[ée]|m[ée]dia|communic|psycholog|anthropolog|enqu[êe]te|m[ée]thod|d[ée]mograph|"
           r"religio|identit|classe|pauvret|jeunes|organisation|sciences humaines|durkheim|weber|bourdieu",
    "DDD": r"math|probabilit|statisti|analyse|alg[èe]bre|g[ée]om[ée]tr|calcul|[ée]quation|fonction|int[ée]gr|"
           r"matric|lin[ée]aire|optimisation|nombre|arithm|topolog|diff[ée]rentiel|s[ée]rie|logique|"
           r"exercices|al[ée]atoire|variable|estimation|test|r[ée]gression",
    "FFF": r"python|programm|algorithm|donn[ée]es|data|java|langage|\bc\+\+|\bc\b|r[ée]seau|syst[èe]me|"
           r"linux|unix|s[ée]curit|cyber|web|sql|intelligence artificielle|machine learning|apprentissage|"
           r"informatique|logiciel|d[ée]velopp|html|javascript|git|code|compil|objet",
}
BUREAUTIQUE = (r"flash|dreamweaver|3ds|autocad|revit|photoshop|illustrator|indesign|excel|\bword\b|"
               r"powerpoint|outlook|\boffice\b|windows|premiere|after effects|sketchup|maya|blender")


def profils_du_formulaire(modalites):
    """Toutes les combinaisons d'un formulaire : {caractéristique: [modalités]} -> liste de dicts."""
    cles = list(modalites)
    return [dict(zip(cles, valeurs)) for valeurs in product(*(modalites[c] for c in cles))]


def classer_visibilite(interactions, ressources, etudiants=None, caracteristiques=None, *, profils=None,
                       n=15, etapes=5, types=TYPES_LIVRE, similaires=N_SIMILAR, transformation=np.log1p,
                       bavard=True):
    """Ressources de chaque groupe, de la plus vue à la moins vue par des nouveaux inscrits simulés.

    interactions, ressources, etudiants : format standard ; ils servent de BASE aux modèles
    profils    : profils des nouveaux inscrits ({caractéristique: valeur}) ; None = un profil vide
    etapes     : nombre de consultations simulées après l'inscription
    similaires : ressources similaires (KNN items) affichées sous chaque recommandation, comptées
                 aussi puisque l'étudiant les voit (0 = on ne les compte pas)
    Colonnes renvoyées : groupe, periode, id_ressource, type, nom, vue (nombre de fois vue), rang."""
    afficher = print if bavard else (lambda *a, **k: None)
    res = ressources.set_index("id_ressource")
    periode = res["periode"] if "periode" in res.columns else pd.Series("tout", index=res.index)
    items = np.array(sorted(res.index))
    item_index = {int(r): i for i, r in enumerate(items)}
    groupe = res.loc[items, "groupe"].to_numpy()
    type_ = res.loc[items, "type"].to_numpy()

    # la base des modèles : l'historique, comme dans l'application, plus une ligne vide
    # pour le nouvel inscrit (sa ligne se remplit au fil de ses consultations)
    students = sorted(interactions["id_etudiant"].unique())
    X = build_matrix(interactions, {s: i for i, s in enumerate(students)}, item_index, transformation)
    pool = np.arange(len(students))
    nn = fit_knn(X, pool)
    pop = popularity_scores(interactions, item_index)
    info = etudiants if etudiants is not None else pd.DataFrame(columns=["id_etudiant"])
    if "periode" in info.columns:      # comme l'application : le profil de la période la plus récente
        info = info.sort_values("periode")
    P, colonnes = fit_profiles(info.drop_duplicates("id_etudiant", keep="last").set_index("id_etudiant"),
                               students, caracteristiques)
    X_new = vstack([X, csr_matrix((1, X.shape[1]))], format="csr")
    u = X.shape[0]
    if similaires:
        nn_items, Xt = fit_knn_items(X)
    voisines = {}        # ressources similaires d'une ressource : calculées une fois

    profils = profils if profils else [{}]
    knn_cache = {}       # le KNN ne dépend que des consultations, pas du profil
    compte = Counter()
    for g in sorted(res["groupe"].unique()):
        allowed = groupe == g
        for k, profil in enumerate(profils):
            p_u = encode_profile(profil, colonnes, caracteristiques)
            vus = {}
            for etape in range(etapes + 1):
                Xs = X_new if not vus else update_student_row(X_new, u, vus, transformation)
                cle = (g, tuple(sorted(vus)))
                if cle not in knn_cache:
                    sc = knn_scores(u, Xs, nn, pool)
                    knn_cache[cle] = [] if sc is None else list(discovery_from_scores(u, Xs, sc, n, allowed))
                listes = {"knn": knn_cache[cle],
                          "hybrid": [] if (sh := hybrid_scores(u, Xs, pool, P, p_u)) is None
                          else list(discovery_from_scores(u, Xs, sh, n, allowed)),
                          "pop": list(discovery_from_scores(u, Xs, pop, n, allowed))}
                for liste in listes.values():
                    compte.update(int(items[i]) for i in liste)
                    if similaires:
                        for i in liste:
                            if i not in voisines:
                                voisines[i] = [int(items[j]) for j in similar_items(i, Xt, nn_items, similaires)]
                            compte.update(voisines[i])
                suivante = listes["knn"] or listes["hybrid"] or listes["pop"]
                if not suivante:
                    break
                vus[int(suivante[0])] = 1.0          # il ouvre la première recommandation
            if bavard and k % 500 == 0:
                afficher(f"groupe {g} : {k} / {len(profils)} profils", flush=True)

    lignes = []
    for g in sorted(res["groupe"].unique()):
        cand = [i for i in range(len(items)) if groupe[i] == g and type_[i] in types]
        cand.sort(key=lambda i: (-compte[int(items[i])], -pop[i], int(items[i])))
        for rang, i in enumerate(cand, start=1):
            r = int(items[i])
            lignes.append(dict(groupe=g, periode=periode.loc[r], id_ressource=r, type=type_[i],
                               nom=res.loc[r, "nom"] if "nom" in res.columns else None,
                               vue=compte[r], rang=rang))
    return pd.DataFrame(lignes)


def lire_ouvrages(chemin, modules=("BBB", "DDD", "FFF")):
    """Ouvrages du fichier Excel : module, titre, lien, pertinence (plus c'est grand, mieux c'est),
    triés du plus pertinent au moins pertinent dans chaque module."""
    x = pd.read_excel(chemin)
    x.columns = ["domaine", "titre", "lien"]
    x["titre"] = x["titre"].astype(str).str.strip()
    x["lien"] = x["lien"].astype(str).str.strip()
    x["module"] = x["domaine"].map(lambda d: DOMAINES_MIXTES.get(str(d).strip(), str(d).strip()[:3]))
    x = x[x["module"].isin(modules) & x["lien"].str.startswith("http")]
    x = x.drop_duplicates("lien")
    x = x[~x.assign(t=x["titre"].str.casefold()).duplicated(["module", "t"])]
    t = x["titre"].str.casefold()
    x["pertinence"] = [len(re.findall(MOTS.get(m, r"(?!)"), titre)) for m, titre in zip(x["module"], t)]
    x.loc[t.str.contains(BUREAUTIQUE), "pertinence"] -= 3
    x["ordre_fichier"] = range(len(x))
    return x.sort_values(["module", "pertinence", "ordre_fichier"], ascending=[True, False, True])


def associer(ouvrages, classement):
    """Le k-ième ouvrage le plus pertinent d'un module va à sa k-ième ressource la plus vue."""
    lignes = []
    for m in sorted(classement["groupe"].unique()):
        livres = ouvrages[ouvrages["module"] == m]
        places = classement[classement["groupe"] == m].sort_values("rang")
        for (_, o), (_, r) in zip(livres.iterrows(), places.iterrows()):
            lignes.append(dict(id_site=int(r["id_ressource"]), titre=o["titre"][:200], lien=o["lien"],
                               source="ScholarVox", note="", module=m, presentation=r["periode"],
                               nom_fictif=r["nom"], type=r["type"], vue=int(r["vue"]),
                               rang_visibilite=int(r["rang"])))
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    import donnees_oulad as oulad

    if len(sys.argv) != 2:
        sys.exit("Usage : python associer_ouvrages.py <fichier Excel des ouvrages>")
    ouvrages = lire_ouvrages(sys.argv[1], oulad.MODULES)
    print("ouvrages utilisables :", ouvrages.groupby("module").size().to_dict())
    interactions, ressources, etudiants = oulad.charger(agreger=True)
    formulaire = {"age_band": oulad.TRANCHES_AGE, "region": oulad.REGIONS,
                  "imd_band": oulad.TRANCHES_IMD, "highest_education": oulad.NIVEAUX}
    classement = classer_visibilite(interactions, ressources, etudiants, oulad.CARACTERISTIQUES,
                                    profils=profils_du_formulaire(formulaire))
    resultat = associer(ouvrages, classement)
    sortie = Path(__file__).resolve().parent / "ressources_reelles.csv"
    resultat.to_csv(sortie, index=False)
    print(f"\n{len(resultat)} ressources reliées à un ouvrage, enregistrées dans {sortie.name} :")
    print(resultat.groupby("module").agg(reliees=("id_site", "size"),
                                         dont_vues=("vue", lambda v: int((v > 0).sum()))).to_string())
