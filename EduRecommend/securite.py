"""Mots de passe : fabrication et vérification des empreintes.

Un mot de passe n'est JAMAIS enregistré tel quel dans la base. On y range une empreinte
(un « hash ») dont on ne peut pas revenir au mot de passe. À la connexion, on refait
l'empreinte de ce qui est tapé et on la compare à celle qui est enregistrée.

Format enregistré dans app_users.password_hash (varchar 255) :

    pbkdf2_sha256$<nombre d'itérations>$<sel en base64>$<empreinte en base64>

Le « sel » est un tirage au hasard, différent pour chaque compte : deux étudiants qui
choisissent le même mot de passe n'ont pas la même empreinte. Les itérations rendent le
calcul volontairement lent (quelques dizaines de millisecondes), ce qui gêne celui qui
essaierait des millions de mots de passe.

Tout vient de la bibliothèque standard de Python : aucune dépendance à installer.

Fonctions à appeler :
    hash_password(mot_de_passe)                  -> le texte à ranger dans password_hash
    verify_password(mot_de_passe, enregistre)    -> True si le mot de passe correspond
    temp_password()                              -> un mot de passe provisoire tiré au hasard
"""
import base64
import hashlib
import hmac
import os
import secrets

__all__ = ["hash_password", "verify_password", "needs_rehash", "oulad_password", "temp_password",
           "OULAD_SUFFIX", "MIN_LENGTH", "ITERATIONS", "TEMP_VALIDITY_MINUTES"]

ALGO = "pbkdf2_sha256"
ITERATIONS = 600_000     # coût du calcul : minimum recommandé par l'OWASP pour PBKDF2-HMAC-SHA256.
                         # Le nombre est rangé DANS chaque empreinte : les anciennes (240 000)
                         # restent lisibles et sont refaites à 600 000 à la connexion suivante.
SALT_BYTES = 16
MIN_LENGTH = 8           # longueur minimale demandée à l'inscription
OULAD_SUFFIX = "CI"      # mot de passe d'un étudiant OULAD : son id_student suivi de CI
TEMP_LENGTH = 10         # longueur du mot de passe provisoire envoyé après un oubli
TEMP_VALIDITY_MINUTES = 30   # durée de validité du mot de passe provisoire
# Alphabet sans l, I, O, 0 et 1 : un mot de passe recopié depuis un email ne doit pas se
# lire de deux façons.
TEMP_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"


def _derive(password, salt, iterations):
    """L'empreinte brute de `password` avec ce sel et ce nombre d'itérations."""
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def hash_password(password, iterations=ITERATIONS):
    """Empreinte d'un mot de passe, à ranger dans app_users.password_hash.

    Deux appels sur le même mot de passe donnent deux textes différents : c'est normal,
    le sel change à chaque fois. verify_password les reconnaît tous les deux."""
    if not password:
        raise ValueError("mot de passe vide")
    salt = os.urandom(SALT_BYTES)
    digest = _derive(password, salt, iterations)
    return "$".join([ALGO, str(iterations),
                     base64.b64encode(salt).decode("ascii"),
                     base64.b64encode(digest).decode("ascii")])


def verify_password(password, stored):
    """True si `password` correspond à l'empreinte `stored`. False si elle est vide,
    ou d'un autre algorithme : un compte sans mot de passe ne s'ouvre pas."""
    if not password or not stored:
        return False
    try:
        algo, iterations, salt_b64, digest_b64 = stored.split("$")
        if algo != ALGO:
            return False
        expected = base64.b64decode(digest_b64)
        salt = base64.b64decode(salt_b64)
    except (ValueError, TypeError):
        return False
    # compare_digest compare en temps constant : le temps de réponse ne révèle pas
    # combien de caractères du mot de passe étaient justes.
    return hmac.compare_digest(_derive(password, salt, int(iterations)), expected)


def needs_rehash(stored, iterations=ITERATIONS):
    """True si l'empreinte a été faite avec moins d'itérations qu'aujourd'hui : elle est alors
    refaite au prochain mot de passe correct (on ne peut pas la refaire sans lui)."""
    try:
        algo, n, _, _ = stored.split("$")
        return algo != ALGO or int(n) < iterations
    except (ValueError, AttributeError):
        return False


def oulad_password(id_student):
    """Mot de passe d'un étudiant OULAD : son identifiant suivi de CI, par exemple 333129CI."""
    return f"{id_student}{OULAD_SUFFIX}"


def temp_password(length=TEMP_LENGTH):
    """Mot de passe provisoire tiré au hasard, envoyé par email à l'étudiant qui a oublié le sien.

    Tiré avec `secrets`, et non avec `random` : `random` produit une suite prévisible à partir
    de son état interne, ce qui convient aux simulations mais pas à un mot de passe. Dix
    caractères pris dans un alphabet de 32 font autant de possibilités qu'un nombre de
    cinquante chiffres binaires : on ne les essaie pas un par un."""
    return "".join(secrets.choice(TEMP_ALPHABET) for _ in range(max(length, MIN_LENGTH)))
