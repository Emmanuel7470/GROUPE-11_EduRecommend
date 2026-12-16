# EduRecommend

**La bonne ressource, au bon moment.**

EduRecommend est un système de recommandation de ressources pédagogiques pour l'enseignement supérieur. Il propose à chaque étudiant les ressources de ses cours à consulter (documents, pages, quiz, liens) et explique ses choix. Il est construit et évalué sur les données réelles de l'Open University (jeu de données OULAD).

L'application est écrite en Python avec Streamlit, et garde l'activité des utilisateurs dans une base MySQL.

---

## Sommaire

- [Ce que fait l'application](#ce-que-fait-lapplication)
- [Les modèles de recommandation](#les-modèles-de-recommandation)
- [Résultats](#résultats)
- [Structure du dépôt](#structure-du-dépôt)
- [Installation](#installation)
- [Lancer l'application](#lancer-lapplication)
- [Scripts hors ligne](#scripts-hors-ligne)
- [Tests](#tests)
- [Brancher d'autres données](#brancher-dautres-données)
- [Sécurité](#sécurité)
- [Données et licence](#données-et-licence)
- [Équipe](#équipe)

---

## Ce que fait l'application

### Espace étudiant

- S'inscrire avec son profil et ses modules, ou se connecter avec son email ou son identifiant
- Recevoir N ressources recommandées (10 par défaut), en mode **découverte** (ressources jamais vues) ou **révision** (ressources déjà vues et nouvelles)
- Choisir la méthode de recommandation, ou laisser le bouton **« Meilleur modèle »** choisir
- Voir 3 ressources similaires pour chaque ressource proposée
- Filtrer par module et par type de ressource
- Bibliothèque, favoris, ressources terminées, historique
- Modifier son profil et son mot de passe, recevoir un mot de passe provisoire par email

### Espace administrateur

- Tableau de bord de l'activité des inscrits
- Rattacher des ouvrages ScholarVox ou des PDF réels aux ressources
- Ajouter de nouvelles ressources au catalogue
- Suivre les inscrits et leurs consultations
- **Analyse du système** : résultats de chaque modèle, score global, mesure orientée apprentissage

Chaque consultation est enregistrée dans MySQL : au tour suivant, le moteur en tient compte, pour l'étudiant et pour les autres.

---

## Les modèles de recommandation

| Modèle | Idée | Réglage retenu |
|---|---|---|
| **Popularité** (référence) | Les ressources ouvertes par le plus d'étudiants **distincts** | aucun |
| **KNN user** | Les étudiants qui ont consulté les mêmes ressources que vous ; on recommande ce qu'ils consultent | K = 800 voisins |
| **Hybride** | Comme le KNN user, mais la ressemblance tient aussi compte du profil (âge, région, niveau de vie de la zone, niveau d'études). Fonctionne sans historique | K = 50, ALPHA = 0,6 (60 % clics, 40 % profil) ; K = 400 pour un nouvel inscrit |
| **KNN item** | Deux ressources sont proches si les mêmes étudiants les consultent : sert aux « ressources similaires » | 3 ressources similaires |

Les clics sont transformés en `log(1 + clics)` : 200 clics ne pèsent pas 200 fois plus qu'un seul. Le genre n'est pas utilisé.

Pour un **nouvel inscrit**, l'application part de son profil (hybride) ou de la popularité ; dès sa première consultation, le KNN user devient disponible.

---

## Résultats

**Protocole.** Chaque cours est coupé dans le temps, session par session. Les réglages (K, ALPHA) sont choisis en apprenant jusqu'à 55 % du cours et en validant entre 55 % et 70 %. Le test final apprend jusqu'à 70 % et vérifie sur les 30 % restants, jamais vus pendant le réglage.

**Étudiant avec historique** (6 000 étudiants, top 10, mode découverte) :

| Modèle | NDCG@10 | Precision@10 | Recall@10 | Hit Rate@10 | Couverture |
|---|---|---|---|---|---|
| Popularité | 0,151 | 0,130 | 0,118 | 0,645 | 22,2 % |
| KNN user | **0,202** | **0,158** | **0,149** | **0,751** | 22,6 % |
| Hybride | 0,195 | 0,157 | 0,147 | 0,749 | **25,6 %** |

- Le KNN user fait **34 % mieux** que la popularité sur NDCG@10.
- Le **score global** S = 0,40 NDCG + 0,15 Précision + 0,15 Rappel + 0,10 Hit rate + 0,20 Couverture (chaque mesure divisée par celle de la popularité) place l'hybride (1,232) et le KNN user (1,228) à égalité, dans la marge d'erreur du bootstrap (2 000 tirages). À égalité, on retient le plus simple : **le KNN user**.
- **Nouvel inscrit** : l'hybride (S = 1,083) bat la popularité au-delà de la marge d'erreur, avec 41 % de ressources différentes en plus. Il est retenu.
- **Mesure orientée apprentissage** : les recommandations du KNN user vont le plus vers les ressources consultées par les étudiants qui ont réussi. À activité égale, le lien avec la réussite n'est pas significatif : corrélation n'est pas causalité.

---

## Structure du dépôt

```
.
├── app.py                          Application Streamlit (espace étudiant et administrateur)
│
├── donnees_oulad.py                Seul fichier qui sait lire OULAD → renvoie le format standard
├── noms_ressources.py              Noms des ressources (base MySQL, à défaut ressources_fictives.csv)
│
├── reco_utils.py                   Briques communes : matrice étudiants × ressources, listes
├── popularite.py                   Modèle 1 : popularité
├── knn_users.py                    Modèle 2 : KNN user
├── hybride.py                      Modèle 3 : hybride (clics + profil)
├── knn_items.py                    Modèle 4 : KNN item (ressources similaires)
│
├── regler_hyperparametres.py       Réglage de K et ALPHA sur la validation  → reglages_valides.json
├── evaluer_modeles.py              Évaluation et score global              → precision_modeles.json
├── score_global.py                 Score S, bootstrap, règle d'égalité, sensibilité aux poids
├── mesure_apprentissage.py         Mesure orientée apprentissage           → mesures_apprentissage.json
├── reperer_ressources_frequentes.py Ressources vues par les nouveaux inscrits → ressources_reelles_candidates.csv
├── associer_ouvrages.py            Rattache les ouvrages ScholarVox         → ressources_reelles.csv
│
├── base_etudiants.py               Comptes, inscription, connexion (MySQL)
├── base_activite.py                Consultations, favoris, ressources terminées (MySQL)
├── base_contenu.py                 Ressources ajoutées, PDF réels, consultations partagées (MySQL)
├── securite.py                     Empreintes des mots de passe (PBKDF2-SHA256)
├── courriel.py                     Emails d'inscription et de mot de passe provisoire
│
├── compte_admin.sql                Création du compte administrateur
├── connexion_mysql.exemple.json    Modèle de réglages MySQL (à recopier sans « .exemple »)
├── courriel.exemple.json           Modèle de réglages email (à recopier sans « .exemple »)
├── requirements.txt
│
├── assessments.csv                 OULAD : évaluations (dates)
├── studentAssessment.csv           OULAD : notes aux évaluations
├── ressources_fictives.csv         Noms des ressources (secours si MySQL ne répond pas)
├── ressources_reelles.csv          Ouvrages ScholarVox rattachés aux ressources
├── ressources_reelles_candidates.csv
├── precision_modeles.json          Résultats de l'évaluation (bouton « Meilleur modèle »)
├── reglages_valides.json           Réglages retenus
├── mesures_apprentissage.json      Résultats de la mesure orientée apprentissage
│
├── .streamlit/config.toml          Sert les PDF réels déposés dans static/pdf_reels/
│
└── tests/
    ├── test_chaine.py              Test de toute la chaîne, sans OULAD
    └── donnees_fictives/           Petit jeu de données fictif (20 étudiants, 20 ressources)
```

Les modèles, le réglage, l'évaluation et le score global ne dépendent ni de Streamlit ni d'OULAD : ils ne connaissent que le format standard décrit dans `donnees_oulad.py`.

---

## Installation

### 1. Prérequis

- Python 3 (version récente ; les tests passent avec Python 3.13)
- MySQL 8, sur le port **3307**

### 2. Dépendances Python

```bash
pip install -r requirements.txt
```

(streamlit, pandas, numpy, scipy, scikit-learn, openpyxl, mysql-connector-python)

### 3. Fichiers de données

Ces fichiers sont trop lourds pour GitHub et ne sont pas dans le dépôt. Ils sont à placer à côté de `app.py` :

| Fichier | Contenu |
|---|---|
| `edurecommend_clics_filtres.csv` | Clics des modules BBB, DDD et FFF (à défaut, le fichier OULAD brut `studentVle.csv` est lu) |
| `edurecommend_ressources_filtrees.csv` | Catalogue des ressources des 3 modules, sans les pages d'accueil |
| `edurecommend_caracteristiques_etudiants.xlsx` | Profil des étudiants (OULAD `studentInfo`) |
| `edurecommend_db_v2_complet.sql` | Sauvegarde complète de la base MySQL |

Lien de téléchargement : [Données EduRecommend (Google Drive)](https://drive.google.com/drive/folders/1Xx8yGpy60WHTlpXQ2Op3y99GRX4wzBSC?usp=drive_link)

### 4. Base de données

Dans MySQL Workbench, sur la connexion du port 3307 :
*Server > Data Import > Import from Self-Contained File*, choisir `edurecommend_db_v2_complet.sql`, puis *Start Import*.
L'import dure plusieurs minutes (environ 7,9 millions de lignes de clics).

> Relancer ce script recrée toutes les tables : les étudiants inscrits depuis l'application sont alors effacés.

Créer ensuite le compte administrateur :

```bash
python -c "import securite; print(securite.hash_password('VOTRE_MOT_DE_PASSE'))"
```

Coller l'empreinte obtenue dans `compte_admin.sql`, remplacer l'email, puis exécuter le script dans MySQL.

### 5. Réglages

Recopier les deux fichiers d'exemple sans « .exemple », puis les remplir :

```bash
cp connexion_mysql.exemple.json connexion_mysql.json
cp courriel.exemple.json courriel.json
```

- `connexion_mysql.json` : hôte, port (3307), utilisateur, mot de passe, base `edurecommend_db_v2`
- `courriel.json` : `"mode": "smtp"` pour envoyer les emails (avec un **mot de passe d'application** Gmail), ou `"mode": "dossier"` pour les écrire dans le dossier `courrier/` sans les envoyer

Ces deux fichiers contiennent des mots de passe : ils sont dans `.gitignore` et ne doivent jamais être poussés.

---

## Lancer l'application

```bash
streamlit run app.py
```

Au premier lancement, les données sont chargées puis mises en cache dans `donnees_prechargees.pkl` (fichier recréé automatiquement) : les lancements suivants sont plus rapides.

---

## Scripts hors ligne

Ces scripts produisent les fichiers que l'application lit. Ils ne sont à relancer que si les données ou les modèles changent.

| Commande | Durée | Résultat |
|---|---|---|
| `python regler_hyperparametres.py` | environ 10 min | `reglages_valides.json` |
| `python evaluer_modeles.py` | environ 1 min | `precision_modeles.json` (bouton « Meilleur modèle ») |
| `python mesure_apprentissage.py` | quelques minutes | `mesures_apprentissage.json` (« Analyse du système ») |
| `python reperer_ressources_frequentes.py` | quelques minutes | `ressources_reelles_candidates.csv` |
| `python associer_ouvrages.py Ouvrages_EduRecommend.xlsx` | une dizaine de minutes | `ressources_reelles.csv` |

Après `associer_ouvrages.py`, sur une machine où l'application a déjà tourné, exécuter une fois `DROP TABLE ressources_reelles;` dans MySQL : l'application recharge la table depuis le fichier au lancement suivant.

---

## Tests

```bash
python -m unittest tests.test_chaine -v
```

Le test fait tourner toute la chaîne (modèles, réglage, évaluation, score global, mesure orientée apprentissage) sur un petit jeu de données fictif qui ne ressemble volontairement pas à OULAD : identifiants en texte, notes sur 20 au lieu de clics, autres caractéristiques d'étudiants. Il n'importe jamais `donnees_oulad.py`, n'a besoin ni d'OULAD ni de MySQL, et dure environ une seconde.

---

## Brancher d'autres données

Tout ce qui est propre à OULAD est dans `donnees_oulad.py`. Pour utiliser EduRecommend sur d'autres données (une autre plateforme, des résultats à des quiz…), il suffit d'écrire un module équivalent qui renvoie les trois mêmes tableaux :

| Tableau | Colonnes principales |
|---|---|
| `interactions` | `id_etudiant`, `id_ressource`, `poids` (clics, note…), `date` |
| `ressources` | `id_ressource`, `groupe` (module, cours…), `type`, `nom` |
| `etudiants` | `id_etudiant`, puis les caractéristiques du profil (facultatives) |

Les caractéristiques utilisées par l'hybride sont un paramètre (`CARACTERISTIQUES` dans `donnees_oulad.py`).

---

## Sécurité

- Les mots de passe ne sont jamais enregistrés en clair : seule leur empreinte PBKDF2-SHA256 (sel aléatoire, 600 000 itérations) est gardée dans la base.
- Les mots de passe provisoires sont valables 30 minutes ; un nouveau mot de passe est alors exigé.
- Le message affiché après « Mot de passe oublié » est le même que l'adresse existe ou non.
- Les noms de tables et de colonnes sont contrôlés avant d'entrer dans une requête SQL.
- Les réglages contenant des mots de passe, les emails écrits sur le disque et les PDF déposés restent hors du dépôt (`.gitignore`).

---

## Données et licence

Le projet utilise l'**Open University Learning Analytics Dataset** (OULAD), publié par l'Open University sous licence CC BY 4.0 :

> Kuzilek J., Hlosta M., Zdrahal Z. *Open University Learning Analytics dataset.* Scientific Data 4, 170171 (2017).

Seuls les modules BBB, DDD et FFF sont utilisés (13 218 étudiants, 3 773 ressources recommandables). Les 12 pages d'accueil des cours sont exclues : 99,8 % des étudiants les ouvrent, et elles écraseraient toutes les recommandations.

---

## Équipe

**Équipe EduRecommend** : Abo Samuel KONAN, JAURES GNAKOU, EMMANUEL KOUAME, IBRAHIM SIDIBE

**Cliente** : Mme Salma EL FEKRI
**Encadrante** : Mme Selwa EL FIRDOUSSI
