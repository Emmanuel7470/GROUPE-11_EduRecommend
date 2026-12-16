"""Envoi de l'email d'inscription, qui donne à l'étudiant son identifiant.

Réglages : courriel.json, à côté de app.py. CE FICHIER NE DOIT PAS ÊTRE MIS SUR GIT :
il contient le mot de passe du compte qui envoie. Mettre « courriel.json » dans .gitignore.

    {
      "mode": "smtp",                      "smtp" pour envoyer, "dossier" pour écrire un fichier
      "serveur": "smtp.gmail.com",
      "port": 587,
      "expediteur": "mon.adresse@gmail.com",
      "mot_de_passe": "abcd efgh ijkl mnop",   mot de passe d'APPLICATION, pas celui du compte
      "nom_expediteur": "EduRecommend",
      "dossier": "courrier"                 où écrire les messages quand mode vaut "dossier"
    }

Gmail refuse le mot de passe habituel du compte. Il faut, sur le compte expéditeur :
  1. activer la validation en deux étapes ;
  2. créer un « mot de passe d'application » (16 lettres) et le coller dans mot_de_passe.

mode = "dossier" n'envoie rien : chaque message est écrit dans un fichier .eml du dossier
indiqué. Pratique pour essayer l'application sans identifiants, et pour les tests.

Fonctions à appeler :
    read_mail_config(chemin)                     -> dictionnaire des réglages, ou None
    send_student_id(cfg, email, nom, id_student) -> chemin du fichier écrit, ou None si envoyé
    send_temp_password(cfg, email, nom, id_student, mot_de_passe)   -> pareil
        toutes deux lèvent MailUnavailable si la configuration manque ou si l'envoi échoue
"""
import json
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

__all__ = ["read_mail_config", "send_student_id", "send_temp_password",
           "MailUnavailable", "PASSWORD_PLACEHOLDER"]

PASSWORD_PLACEHOLDER = "A_REMPLIR"
TIMEOUT = 15


class MailUnavailable(Exception):
    """L'email n'a pas pu partir (le message dit pourquoi). L'inscription reste valable."""


def read_mail_config(path="courriel.json"):
    """Réglages d'envoi, ou None si le fichier est absent ou illisible."""
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return cfg if isinstance(cfg, dict) else None
    except (OSError, ValueError):
        return None


def _message(cfg, email, objet, texte):
    """Le message prêt à partir : expéditeur, destinataire, objet et texte."""
    msg = EmailMessage()
    expediteur = cfg.get("expediteur", "")
    if expediteur == PASSWORD_PLACEHOLDER:  # fichier modèle : adresse pas encore renseignée
        expediteur = ""
    nom_expediteur = cfg.get("nom_expediteur", "EduRecommend")
    msg["From"] = f"{nom_expediteur} <{expediteur}>" if expediteur else nom_expediteur
    msg["To"] = email
    msg["Subject"] = objet
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="edurecommend.local")
    msg.set_content(texte)
    return msg


def send_student_id(cfg, email, nom, id_student):
    """Envoie à l'étudiant son identifiant, juste après son inscription."""
    texte = (f"Bonjour {nom},\n\n"
             f"Votre inscription à EduRecommend est enregistrée.\n\n"
             f"    Votre identifiant étudiant : {id_student}\n\n"
             f"Conservez-le : il vous permet de vous reconnecter, avec le mot de passe que vous\n"
             f"avez choisi à l'inscription. Vos ressources consultées, vos favoris et vos\n"
             f"ressources terminées sont enregistrés et vous les retrouverez à chaque connexion.\n\n"
             f"Bon travail,\n"
             f"L'équipe EduRecommend\n")
    return _envoyer(cfg, email, f"Votre identifiant EduRecommend : {id_student}",
                    texte, f"{id_student}.eml")


def send_temp_password(cfg, email, nom, id_student, mot_de_passe):
    """Envoie un mot de passe provisoire à qui a oublié le sien.

    id_student vaut None pour un administrateur, qui n'en a pas : la ligne de l'identifiant
    disparaît alors du message, et le fichier écrit en mode « dossier » prend le nom du
    compte au lieu du numéro.

    À appeler AVANT d'écrire le nouveau mot de passe dans la base : si le message ne part
    pas, cette fonction lève MailUnavailable, et l'ancien mot de passe doit rester valable.
    Sinon la personne se retrouverait avec un mot de passe que personne ne connaît."""
    if id_student is None:
        identite = ""
        page = "l'espace administrateur"
        fichier = email.strip().lower().split("@")[0] + "-mot-de-passe.eml"
    else:
        identite = f"    Votre identifiant étudiant : {id_student}\n"
        page = "la page « Profil étudiant »"
        fichier = f"{id_student}-mot-de-passe.eml"
    texte = (f"Bonjour {nom},\n\n"
             f"Vous avez demandé un nouveau mot de passe pour EduRecommend.\n\n"
             f"{identite}"
             f"    Mot de passe provisoire    : {mot_de_passe}\n\n"
             f"Connectez-vous avec ce mot de passe, puis changez-le depuis {page}.\n"
             f"Tant que vous ne l'avez pas changé, c'est lui qui ouvre votre compte.\n\n"
             f"Si vous n'êtes pas à l'origine de cette demande, changez votre mot de passe\n"
             f"dès votre prochaine connexion.\n\n"
             f"Bon travail,\n"
             f"L'équipe EduRecommend\n")
    return _envoyer(cfg, email, "EduRecommend : votre mot de passe provisoire", texte, fichier)


def _envoyer(cfg, email, objet, texte, nom_fichier):
    """Écrit ou envoie le message. Renvoie le chemin du fichier écrit en mode « dossier »,
    ou None quand le message est parti par SMTP."""
    if not cfg:
        raise MailUnavailable("fichier courriel.json absent ou illisible")
    msg = _message(cfg, email, objet, texte)

    if cfg.get("mode") == "dossier":        # on n'envoie rien : on écrit le message sur disque
        dossier = Path(cfg.get("dossier", "courrier"))
        dossier.mkdir(parents=True, exist_ok=True)
        fichier = dossier / nom_fichier
        fichier.write_bytes(bytes(msg))
        return str(fichier)

    manquants = [k for k in ("serveur", "expediteur", "mot_de_passe") if not cfg.get(k)]
    if manquants:
        raise MailUnavailable("réglages manquants dans courriel.json : " + ", ".join(manquants))
    if cfg.get("mot_de_passe") == PASSWORD_PLACEHOLDER:
        raise MailUnavailable("mot de passe d'application non renseigné dans courriel.json")
    try:
        port = int(cfg.get("port", 587))
        if port == 465:                     # connexion chiffrée dès l'ouverture
            with smtplib.SMTP_SSL(cfg["serveur"], port, timeout=TIMEOUT,
                                  context=ssl.create_default_context()) as serveur:
                serveur.login(cfg["expediteur"], cfg["mot_de_passe"])
                serveur.send_message(msg)
        else:                               # 587 : on ouvre en clair puis on chiffre (STARTTLS)
            with smtplib.SMTP(cfg["serveur"], port, timeout=TIMEOUT) as serveur:
                serveur.starttls(context=ssl.create_default_context())
                serveur.login(cfg["expediteur"], cfg["mot_de_passe"])
                serveur.send_message(msg)
    except smtplib.SMTPAuthenticationError:
        raise MailUnavailable("le serveur a refusé l'adresse ou le mot de passe d'application")
    except Exception as exc:
        raise MailUnavailable(f"envoi impossible : {exc}")
    return None