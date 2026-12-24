-- Socle commun « événements et contextes », multi-projets.
-- unite = la machine suivie (ici un moteur ; une rame dans le ferroviaire).
PRAGMA foreign_keys = ON;
CREATE TABLE projet     (id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE, description TEXT);
CREATE TABLE flotte     (id INTEGER PRIMARY KEY, projet_id INTEGER NOT NULL REFERENCES projet, code TEXT NOT NULL,
                         UNIQUE (projet_id, code));
CREATE TABLE unite      (id INTEGER PRIMARY KEY, flotte_id INTEGER NOT NULL REFERENCES flotte, code TEXT NOT NULL UNIQUE,
                         version TEXT NOT NULL, mise_en_service TEXT NOT NULL);
CREATE TABLE equipement (id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE, libelle TEXT NOT NULL);
CREATE TABLE variable   (id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE, libelle TEXT NOT NULL, unite_mesure TEXT NOT NULL,
                         mini REAL NOT NULL, maxi REAL NOT NULL, equipement_id INTEGER REFERENCES equipement);
CREATE TABLE evenement  (id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE, libelle TEXT NOT NULL,
                         equipement_id INTEGER NOT NULL REFERENCES equipement);
CREATE TABLE fichier    (id INTEGER PRIMARY KEY, nom TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, format TEXT NOT NULL,
                         version_schema TEXT NOT NULL, importe_le TEXT NOT NULL);
CREATE TABLE occurrence (id INTEGER PRIMARY KEY, unite_id INTEGER NOT NULL REFERENCES unite,
                         evenement_id INTEGER NOT NULL REFERENCES evenement, horodatage_utc TEXT NOT NULL,
                         horodatage_brut TEXT NOT NULL, UNIQUE (unite_id, evenement_id, horodatage_utc));
-- traçabilité : une occurrence peut venir de plusieurs fichiers ; le brut est conservé à chaque fois
CREATE TABLE source     (id INTEGER PRIMARY KEY, occurrence_id INTEGER REFERENCES occurrence, fichier_id INTEGER NOT NULL REFERENCES fichier,
                         position INTEGER NOT NULL, statut TEXT NOT NULL CHECK (statut IN ('chargee','doublon','complement','rejetee')),
                         brut TEXT NOT NULL, UNIQUE (fichier_id, position));
CREATE TABLE contexte   (id INTEGER PRIMARY KEY, occurrence_id INTEGER NOT NULL REFERENCES occurrence,
                         source_id INTEGER NOT NULL REFERENCES source, type TEXT NOT NULL CHECK (type IN ('instantane','film')));
CREATE TABLE valeur     (contexte_id INTEGER NOT NULL REFERENCES contexte, variable_id INTEGER NOT NULL REFERENCES variable,
                         decalage INTEGER NOT NULL, valeur REAL, valeur_brute TEXT, unite_brute TEXT,
                         qualite TEXT NOT NULL CHECK (qualite IN ('ok','absente','unite_inconnue','hors_plage')),
                         PRIMARY KEY (contexte_id, variable_id, decalage)) WITHOUT ROWID;
CREATE TABLE anomalie   (id INTEGER PRIMARY KEY, fichier_id INTEGER NOT NULL REFERENCES fichier, position INTEGER NOT NULL,
                         regle TEXT NOT NULL, detail TEXT NOT NULL);
CREATE INDEX i_occ ON occurrence (evenement_id, horodatage_utc);
CREATE INDEX i_ctx ON contexte (occurrence_id);
CREATE VIEW v_mesure AS
SELECT p.code projet, f.code flotte, u.code unite, u.version, e.code evenement, o.id occurrence, o.horodatage_utc, c.id contexte,
       c.type, v.decalage, x.code variable, v.valeur, x.unite_mesure, v.qualite, fi.nom fichier, s.position
FROM valeur v JOIN variable x ON x.id=v.variable_id JOIN contexte c ON c.id=v.contexte_id JOIN occurrence o ON o.id=c.occurrence_id
JOIN evenement e ON e.id=o.evenement_id JOIN unite u ON u.id=o.unite_id JOIN flotte f ON f.id=u.flotte_id
JOIN projet p ON p.id=f.projet_id JOIN source s ON s.id=c.source_id JOIN fichier fi ON fi.id=s.fichier_id;
