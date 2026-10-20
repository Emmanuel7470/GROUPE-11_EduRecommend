import hashlib
import hmac
import os
import sqlite3

import streamlit as st

st.set_page_config(page_title="Inscription", page_icon="🎓", layout="centered")

DB_PATH = "etudiants.db"
ITERATIONS = 600_000


# ---------- Base de données ----------
def get_connexion():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS etudiants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pseudo TEXT NOT NULL UNIQUE,
            mot_de_passe_hash TEXT NOT NULL
        )
        """
    )
    return conn


# ---------- Hachage ----------
def hacher_mot_de_passe(mot_de_passe: str) -> str:
    sel = os.urandom(16)
    h = hashlib.pbkdf2_hmac("sha256", mot_de_passe.encode(), sel, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${sel.hex()}${h.hex()}"


def verifier_mot_de_passe(mot_de_passe: str, hachage_stocke: str) -> bool:
    try:
        algo, iterations, sel_hex, hash_hex = hachage_stocke.split("$")
        calcule = hashlib.pbkdf2_hmac(
            "sha256", mot_de_passe.encode(), bytes.fromhex(sel_hex), int(iterations)
        )
        return hmac.compare_digest(calcule.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# ---------- Inscription ----------
def inscrire_etudiant(pseudo: str, mot_de_passe: str):
    """Crée l'étudiant et retourne son id_student (ex. 'id0001'), ou None si le pseudo existe déjà."""
    hachage = hacher_mot_de_passe(mot_de_passe)
    conn = get_connexion()
    try:
        cur = conn.execute(
            "INSERT INTO etudiants (pseudo, mot_de_passe_hash) VALUES (?, ?)",
            (pseudo, hachage),
        )
        conn.commit()
        return f"id{cur.lastrowid:04d}"
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


# ---------- Pages ----------
def page_inscription():
    st.title("🎓 Inscription")
    st.write("Choisissez un pseudo et un mot de passe pour créer votre compte.")

    with st.form("formulaire_inscription"):
        pseudo = st.text_input("Pseudo")
        mot_de_passe = st.text_input("Mot de passe", type="password")
        confirmation = st.text_input("Confirmer le mot de passe", type="password")
        valider = st.form_submit_button("S'inscrire")

    if valider:
        pseudo = pseudo.strip()
        if not pseudo or not mot_de_passe:
            st.error("Le pseudo et le mot de passe sont obligatoires.")
        elif len(mot_de_passe) < 6:
            st.error("Le mot de passe doit contenir au moins 6 caractères.")
        elif mot_de_passe != confirmation:
            st.error("Les deux mots de passe ne correspondent pas.")
        else:
            id_student = inscrire_etudiant(pseudo, mot_de_passe)
            if id_student is None:
                st.error("Ce pseudo est déjà utilisé, choisissez-en un autre.")
            else:
                st.session_state["pseudo"] = pseudo
                st.session_state["id_student"] = id_student
                st.session_state["page"] = "bienvenue"
                st.rerun()


def page_bienvenue():
    st.balloons()
    st.title("✅ Compte créé !")
    st.success(
        f"Salut **{st.session_state['pseudo']}**, bienvenue dans l'appli ! "
        f"Votre id_student est : **{st.session_state['id_student']}**"
    )
    st.caption("Conservez bien cet identifiant.")

    if st.button("Retour à l'inscription"):
        for cle in ("pseudo", "id_student"):
            st.session_state.pop(cle, None)
        st.session_state["page"] = "inscription"
        st.rerun()


# ---------- Point d'entrée ----------
if st.session_state.get("page", "inscription") == "inscription":
    page_inscription()
else:
    page_bienvenue()