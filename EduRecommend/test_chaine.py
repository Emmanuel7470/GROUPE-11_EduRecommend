"""Test de TOUTE la chaîne sur un petit jeu de données fictif, SANS OULAD.

Le jeu (dossier donnees_fictives/) ne ressemble volontairement pas à OULAD : 20 étudiants
(identifiants en texte, E01…E20), 20 ressources (quiz et exercices de deux groupes, MATH et
INFO), et des NOTES sur 20 au lieu de clics. Les caractéristiques des étudiants sont aussi
différentes (niveau, filière), et deux profils sont incomplets.

Si ce test passe, la séparation est réussie : les modèles, l'évaluation, le réglage et le
score global (et la mesure orientée apprentissage, avec evaluations.csv et resultats.csv)
tournent sur des données qui ne sont pas OULAD, sans jamais importer
donnees_oulad.py ni lire un fichier OULAD.

Lancer depuis le dossier du projet :   python -m unittest tests.test_chaine -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # le dossier du projet

from evaluer_modeles import evaluer                                     # noqa: E402
from hybride import encode_profile, fit_profiles, hybrid_discovery, hybrid_scores  # noqa: E402
from knn_items import fit_knn_items, similar_items                      # noqa: E402
from knn_users import fit_knn, knn_discovery, knn_revision, knn_scores  # noqa: E402
from mesure_apprentissage import mesurer_apprentissage                  # noqa: E402
from popularite import popularity_discovery, popularity_scores          # noqa: E402
from reco_utils import build_matrix, update_student_row                 # noqa: E402
from regler_hyperparametres import regler                               # noqa: E402
from associer_ouvrages import associer, classer_visibilite              # noqa: E402
from score_global import analyser, score                                # noqa: E402

DONNEES = Path(__file__).resolve().parent / "donnees_fictives"
CARACTERISTIQUES = {"niveau": 1.0, "filiere": 1.0}     # pas celles d'OULAD
NOTE = lambda v: v / 20                                # des notes sur 20, pas des clics


def charger():
    """Les trois tableaux du format standard, lus dans les CSV fictifs."""
    return (pd.read_csv(DONNEES / "interactions.csv"), pd.read_csv(DONNEES / "ressources.csv"),
            pd.read_csv(DONNEES / "etudiants.csv"))


class ChaineSansOulad(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.inter, cls.res, cls.etu = charger()
        cls.etudiants = sorted(cls.inter["id_etudiant"].unique())
        cls.s_index = {s: i for i, s in enumerate(cls.etudiants)}
        cls.items = np.array(sorted(cls.res["id_ressource"]))
        cls.i_index = {int(r): i for i, r in enumerate(cls.items)}
        cls.X = build_matrix(cls.inter, cls.s_index, cls.i_index, NOTE)
        cls.pool = np.arange(len(cls.etudiants))
        cls.profils = cls.etu.set_index("id_etudiant")

    # ------------------------------------------------------------------ format
    def test_format_standard(self):
        self.assertTrue({"id_etudiant", "id_ressource", "poids", "date"} <= set(self.inter.columns))
        self.assertTrue({"id_ressource", "groupe", "type", "nom"} <= set(self.res.columns))
        self.assertIn("id_etudiant", self.etu.columns)
        self.assertEqual(self.X.shape, (20, 20))
        self.assertLessEqual(self.X.max(), 2.0)        # notes / 20 (au plus deux passages)

    # ------------------------------------------------------------------ modèles
    def test_popularite(self):
        pop = popularity_scores(self.inter, self.i_index)
        self.assertEqual(len(pop), 20)
        reco = popularity_discovery(0, self.X, pop, 5)
        self.assertEqual(len(reco), 5)
        self.assertFalse(set(reco) & set(self.X[0].indices))   # jamais déjà vues

    def test_knn_users(self):
        nn = fit_knn(self.X, self.pool)
        sc = knn_scores(0, self.X, nn, self.pool, k=5)
        self.assertIsNotNone(sc)
        self.assertGreater(len(knn_discovery(0, self.X, sc, 5)), 0)
        deja, nouvelles = knn_revision(0, self.X, sc, 6)
        self.assertTrue(set(deja) <= set(self.X[0].indices))

    def test_hybride_avec_caracteristiques(self):
        P, cols = fit_profiles(self.profils, self.etudiants, CARACTERISTIQUES)
        self.assertEqual(P.shape[0], 20)
        self.assertGreater(P.shape[1], 0)
        p_u = encode_profile(self.profils.loc["E01"].to_dict(), cols, CARACTERISTIQUES)
        self.assertGreater(len(hybrid_discovery(0, self.X, hybrid_scores(0, self.X, self.pool, P, p_u, k=5), 5)), 0)
        # nouvel inscrit (aucune note) : l'hybride s'appuie sur le profil seul
        X_new = update_student_row(self.X, 0, {}, NOTE)
        self.assertIsNotNone(hybrid_scores(0, X_new, self.pool, P, p_u, k=5))

    def test_hybride_sans_aucune_caracteristique(self):
        """Sans caractéristique, l'hybride doit tourner, et se réduire au KNN user."""
        P, cols = fit_profiles(self.profils, self.etudiants, None)
        self.assertEqual(P.shape, (20, 0))
        p_u = encode_profile({"niveau": "L1"}, cols, None)
        k = len(self.etudiants)                  # tout le monde : les deux gardent les mêmes voisins
        hyb = hybrid_scores(0, self.X, self.pool, P, p_u, k=k)
        knn = knn_scores(0, self.X, fit_knn(self.X, self.pool), self.pool, k=k)
        np.testing.assert_allclose(np.asarray(hyb).ravel(), np.asarray(knn).ravel(), atol=1e-12)
        # et sans historique ni profil : rien sur quoi s'appuyer, donc aucune recommandation
        X_new = update_student_row(self.X, 0, {}, NOTE)
        self.assertIsNone(hybrid_scores(0, X_new, self.pool, P, p_u, k=5))

    def test_ressources_similaires(self):
        nn_items, Xt = fit_knn_items(self.X)
        sim = similar_items(0, Xt, nn_items, 3)
        self.assertEqual(len(sim), 3)
        self.assertNotIn(0, sim)

    # ------------------------------------------------------------------ score global
    def test_score_global_reference(self):
        M = {"pop": dict(ndcg=.2, precision=.1, rappel=.1, hit=.5, couverture=.1),
             "knn": dict(ndcg=.3, precision=.2, rappel=.1, hit=.5, couverture=.1)}
        S = score(M)
        self.assertAlmostEqual(S["pop"], 1.0)              # la référence vaut toujours 1
        self.assertAlmostEqual(S["knn"], 0.4 * 1.5 + 0.15 * 2 + 0.15 + 0.10 + 0.20)
        # ajouter un modèle ne change pas la note des autres (normalisation par la popularité)
        M["autre"] = dict(ndcg=.9, precision=.9, rappel=.9, hit=.9, couverture=.9)
        self.assertAlmostEqual(score(M)["knn"], S["knn"])

    # ------------------------------------------------------------------ évaluation et réglage
    def test_evaluation_complete(self):
        out = evaluer(self.inter, self.res, self.etu, CARACTERISTIQUES, groupes=["MATH", "INFO"],
                      part_apprentissage=0.7, n=5, echantillon=50, part_nouveaux=4,
                      n_bootstrap=200, transformation=NOTE, bavard=False)
        for situation in ("avec_historique", "sans_historique"):
            sg = out["score_global"][situation]
            self.assertAlmostEqual(sg["S"]["pop"], 1.0)
            self.assertIn(sg["retenu"], sg["S"])
            self.assertIn("bascule_des_poids", sg["sensibilite"])
            for m, (bas, haut) in sg["IC95"].items():
                self.assertLessEqual(bas, haut)
        self.assertEqual(set(out["score_global"]["avec_historique"]["S"]), {"pop", "knn", "hybrid"})
        # mêmes paramètres, mêmes chiffres : l'évaluation est reproductible
        out2 = evaluer(self.inter, self.res, self.etu, CARACTERISTIQUES, n=5, echantillon=50,
                       part_nouveaux=4, n_bootstrap=200, transformation=NOTE, bavard=False)
        self.assertEqual(out["avec_historique"], out2["avec_historique"])

    def test_evaluation_un_seul_groupe_sans_caracteristique(self):
        out = evaluer(self.inter, self.res, None, None, groupes=["INFO"], part_apprentissage=0.6,
                      n=3, n_bootstrap=100, bavard=False)
        self.assertEqual(out["parametres"]["groupes"], ["INFO"])
        self.assertIn("avec_historique", out["score_global"])

    def test_reglage(self):
        out = regler(self.inter, self.res, self.etu, CARACTERISTIQUES, part_validation=0.5,
                     part_apprentissage=0.75, n=5, k_grid=[2, 5, 10], alpha_grid=[0.5, 1.0],
                     transformation=NOTE, bavard=False)
        self.assertIn(out["avec_historique_knn"]["K"], [2, 5, 10])

    def test_ouvrages_relies_aux_ressources_vues(self):
        """Ressources classées par visibilité chez des nouveaux inscrits, puis reliées aux ouvrages."""
        cl = classer_visibilite(self.inter, self.res, self.etu, CARACTERISTIQUES, profils=[{}, {}],
                                n=5, etapes=2, types=("quiz", "exercice"), similaires=1, bavard=False)
        self.assertTrue(set(cl["type"]) <= {"quiz", "exercice"})
        for _, g in cl.groupby("groupe"):
            self.assertEqual(list(g["rang"]), list(range(1, len(g) + 1)))
            self.assertTrue((g["vue"].diff().dropna() <= 0).all())      # de la plus vue à la moins vue
        livres = pd.DataFrame({"module": ["MATH", "MATH", "INFO"], "titre": ["A", "B", "C"],
                               "lien": ["https://a", "https://b", "https://c"]})
        rel = associer(livres, cl)
        self.assertEqual(len(rel), 3)
        premiere = cl[cl["groupe"] == "MATH"].sort_values("rang")["id_ressource"].iloc[0]
        self.assertEqual(rel[rel["titre"] == "A"]["id_site"].iloc[0], premiere)   # 1er ouvrage -> la plus vue

    def test_mesure_orientee_apprentissage(self):
        """Nouvelles cibles (étudiants ayant réussi) et résultats finaux, sur des données fictives."""
        evals = pd.read_csv(DONNEES / "evaluations.csv")            # une évaluation sans date : ignorée
        resultats = pd.read_csv(DONNEES / "resultats.csv")
        notes = resultats.assign(id_evaluation=resultats["groupe"].map({"MATH": "M2", "INFO": "I2"}),
                                 note=resultats["resultat"].map({"Distinction": 85, "Pass": 60,
                                                                 "Fail": 30, "Withdrawn": None}))
        kw = dict(groupes=["MATH", "INFO"], part_apprentissage=0.7, n=5, taille_cible=4,
                  part_nouveaux=4, tranches_activite=2, transformation=NOTE, bavard=False)
        out = mesurer_apprentissage(self.inter, self.res, self.etu, CARACTERISTIQUES, evals, resultats,
                                    notes, **kw)
        self.assertEqual(set(out["avec_historique"]),
                         {"classique", "resultat_final", "note_evaluation", "propre_aux_reussis"})
        for cible, d in out["avec_historique"].items():
            self.assertEqual(set(d["modeles"]), {"pop", "knn", "hybrid"})
            self.assertLessEqual(d["taille_moyenne_cible"], 4 if cible != "classique" else 20)
            for m in d["modeles"].values():
                self.assertTrue(0 <= m["precision"]["moyenne"] <= 1)
        # l'évaluation suivante est la première DATÉE après la coupure (M3, sans date, est ignorée)
        utilisees = {e["groupe"]: e["id_evaluation"] for e in out["evaluations_utilisees"]
                     if e["situation"] == "avec_historique"}
        self.assertEqual(utilisees, {"MATH": "M2", "INFO": "I2"})
        self.assertIn("orrélation", out["resultats_finaux"]["avertissement"])
        self.assertIn("a_activite_egale", out["resultats_finaux"]["knn"])
        # sans notes : seule la variante « résultat final » (et sa version propre aux réussis)
        out2 = mesurer_apprentissage(self.inter, self.res, self.etu, CARACTERISTIQUES, evals, resultats,
                                     None, **kw)
        self.assertNotIn("note_evaluation", out2["avec_historique"])
        self.assertEqual(out2["avec_historique"]["resultat_final"], out["avec_historique"]["resultat_final"])

    # ------------------------------------------------------------------ la preuve
    def test_zz_oulad_jamais_charge(self):
        """Rien de ce qui précède n'a eu besoin d'OULAD (ni de Streamlit, ni de MySQL)."""
        for module in ("donnees_oulad", "streamlit", "mysql"):
            self.assertNotIn(module, sys.modules, f"{module} a été importé")


if __name__ == "__main__":
    unittest.main(verbosity=2)
