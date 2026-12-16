-- Création du compte administrateur dans edurecommend_db_v2.
-- L'empreinte ci-dessous est celle du mot de passe AdminEdu2026 : REMPLACE-LA.
-- Pour fabriquer la tienne, dans le dossier de l'application :
--     python -c "import securite; print(securite.hash_password('TON_MOT_DE_PASSE'))"
-- puis colle le résultat à la place de la longue chaîne.

USE edurecommend_db_v2;

INSERT INTO app_users (full_name, email, password_hash, role)
VALUES ('Abo Samuel KONAN',
        'samuelaboblackbird777@gmail.com',
        'pbkdf2_sha256$240000$8Dhvlz5OJUKplccMN0ycdQ==$MOozKnH8m/XeRkLgoNDD+H43RrT2HCHu0KulnkX2CO8=',
        'admin')
ON DUPLICATE KEY UPDATE password_hash = VALUES(password_hash), role = 'admin';

-- Vérification :
SELECT id, full_name, email, role FROM app_users WHERE role = 'admin';
