# Base commune d'événements et de contextes

Regrouper dans une seule base les événements remontés par plusieurs flottes, avec les mesures relevées autour de
chaque événement, puis en tirer des jeux d'apprentissage sans fuite. Un même socle sert à plusieurs projets : ici FD001 et FD002.

**Ce qui est réel, ce qui est simulé.** Les valeurs des capteurs viennent du jeu NASA C-MAPSS, lui-même issu d'un
simulateur de turboréacteurs. Les événements, les dates, les formats d'export et les défauts sont fabriqués par `generer.py`.
Aucune donnée ferroviaire n'est utilisée : la « machine » est un moteur, là où une base ferroviaire suivrait une rame.

## Le modèle

`projet → flotte → unité (machine, version, mise en service) → occurrence → contexte (instantané ou film) → valeur`

- **Rien n'est perdu.** Le contenu d'origine de chaque occurrence est conservé, même si elle est rejetée. Chaque valeur garde
  aussi son texte et son unité d'origine.
- **Tout est traçable.** Chaque mesure renvoie à son fichier (empreinte SHA-256, version de schéma) et à sa position dedans.
- **Plusieurs contextes par occurrence.** Un instantané, un film de −5 à +2 cycles, et les compléments reçus plus tard.
- **Import rejouable.** Un fichier par transaction ; un fichier déjà importé est ignoré.

Schéma : [`schema.sql`](schema.sql) · Dictionnaire généré depuis la base : [`DICTIONNAIRE.md`](DICTIONNAIRE.md)

## Qualité de l'import (`results/evenements_import.json`)

360 fichiers XML, JSON et CSV, deux versions de schéma, 7 203 occurrences lues, **564 300 mesures en base** en 15 secondes environ.
Les 588 défauts injectés sont tous signalés au bon fichier et à la bonne position, sans fausse alerte.

| Défaut | Injectés | Traitement |
|---|---|---|
| Doublon exact | 89 | signalé, non rechargé |
| Même occurrence, mesures différentes | 60 | contexte ajouté, rien n'est écrasé |
| Date invalide | 69 | occurrence rejetée, brut conservé |
| Heure locale ambiguë (passage à l'heure d'hiver) | 9 | première heure retenue, signalée |
| Machine absente du registre | 72 | occurrence rejetée, brut conservé |
| Valeur absente | 79 | valeur marquée |
| Unité de mesure inconnue | 77 | valeur marquée, non convertie |
| Mauvaise étiquette d'unité (valeur hors plage) | 70 | valeur marquée |
| Variable inconnue du référentiel | 63 | signalée, conservée dans le brut |

Les **559 214 mesures valides comparées** au fichier NASA d'origine, après conversion d'unités, sont toutes identiques.

Ce score parfait montre que l'import fait ce qui est prévu. Il ne dit rien des défauts auxquels je n'ai pas pensé : les règles et
les défauts ont le même auteur.

## Cas pilote : repérer une machine proche de la panne (`results/evenements_pilote.json`)

À chaque événement de FD002 (5 123 événements, 260 machines), la panne arrive-t-elle dans les 30 cycles ? Seules les mesures
**antérieures** à l'événement servent. Validation croisée en 5 plis, machines séparées. Intervalles à 95 % par rééchantillonnage des machines.

| Méthode | AUC | IC à 95 % |
|---|---|---|
| Âge de la machine seul | 0,627 | 0,592 à 0,666 |
| Distance de Mahalanobis, sans étiquette | 0,659 | 0,639 à 0,682 |
| Nombre d'événements sur 7 jours | 0,667 | 0,639 à 0,697 |
| **Isolation Forest, sans étiquette** | **0,776** | 0,760 à 0,797 |
| Supervisé, machines séparées | 0,869 | 0,857 à 0,883 |
| Supervisé, machines mélangées (**à ne pas faire**) | 0,913 | 0,904 à 0,923 |

- **Sans date de panne**, on fait déjà mieux que compter les événements. La distance de Mahalanobis, elle, n'apporte rien.
- Des étiquettes de panne fiables feraient passer l'AUC de 0,776 à 0,869.
- **Mélanger les événements d'une même machine** entre apprentissage et validation gonfle l'AUC de 0,044 (IC 0,036 à 0,052).

## Limites

Un seul mode de panne et des événements définis par un seuil simple (écart de plus de 2 écarts-types). SQLite suffit à ce volume ;
une flotte réelle demanderait une base serveur. Les plages plausibles ont été fixées à la main.

## Reproduire

```bash
./telecharger_donnees.sh
python -m base_evenements.etude import      # environ 40 s
python -m base_evenements.etude pilote      # environ 1 min
python -m base_evenements --projet FD002 --evenement DERIVE_TEMP_HP --sortie extrait.csv
```
