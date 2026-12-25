# Contrôle qualité de données de vol

Avant d'analyser un vol, peut-on se fier à l'enregistrement ? Ce module cherche automatiquement les capteurs muets, figés, décalés dans
le temps, enregistrés dans la mauvaise unité ou qui dérivent, et compare des **règles physiques** à un **petit réseau de neurones**.

**Ce qui est réel, ce qui est simulé.** Les vols sont de **vrais vols de Cessna 172** : jeu NGAFID, 23 capteurs, une mesure par seconde
([Zenodo 6624956](https://doi.org/10.5281/zenodo.6624956), Hong Yang, CC BY 4.0). Les défauts qui servent à mesurer les taux de détection sont
**injectés** dans ces vols. Ce ne sont pas des données d'avion de ligne.

## Vrais défauts trouvés, sans rien injecter (`results/qualite_vols_reel.json`)

**40 vols sur 2 205** ont un défaut avéré pendant le vol :

| Défaut réel | Vols |
|---|---|
| Vitesse, vitesse verticale et température d'air absentes **au même moment**, de 24 à 268 s | 19 |
| Température du cylindre 1 absente, de 4 min à tout le vol | 11 |
| Pression d'huile négative | 4 |
| Sonde de température d'échappement absente ou hors de toute plage plausible | 4 |
| Altitude absente | 2 |

La disparition simultanée des trois premières mesures fait penser à une source commune, comme la centrale anémométrique. Les données ne permettent
pas de le vérifier. À part, 113 vols sur 2 267 n'ont aucune mesure pour cinq voies à la fois : sans doute un autre équipement, pas une panne.

## Défauts injectés : test final (`results/qualite_vols.json`)

1 013 vols de la seconde moitié du fichier, **jamais regardés** pendant la mise au point. Un défaut par vol, sur un seul capteur ; il compte comme trouvé
seulement si le **bon capteur** est désigné. Seuils réglés sur d'autres vols réels pour 5 % de vols en fausse alarme.

| Défaut injecté | Règles | Régression linéaire | Réseau (3 graines) |
|---|---|---|---|
| Trou de 45 s | **99,5 %** | 0 % | 0 % |
| Voie décalée de 8 s | **100 %** | 33 % | 10 à 21 % |
| Mauvaise unité pendant 5 min | **100 %** | 57 % | 65 à 67 % |
| Valeur figée 5 min | **83 %** | 6 % | 4 à 7 % |
| Pic d'une seconde | **76 %** | 0 % | 0 % |
| Biais brusque de 5 min | **43 %** | 28 % | 27 à 30 % |
| Dérive lente (2 min de montée, 2 min de retour) | 4 % | 10 % | **16 à 22 %** |
| *Vols en fausse alarme* | *4,3 %* | *6,4 %* | *4,0 à 5,7 %* |

- **Les règles suffisent pour presque tout.** Le réseau n'est utile que pour les dérives lentes, invisibles d'une seconde à l'autre.
- **Les réunir n'apporte pas de gain fiable.** À 5 % de fausses alarmes au total, la dérive passe de 4 % à 5, 15 ou 17 % selon la graine.
- **Tout dépend du capteur.** Le réseau voit 88 % des dérives de température de cylindre (100 °F), mais aucune des dérives de vitesse (25 kt) : sans
  vitesse sol dans les données, rien ne permet de recouper l'anémomètre.
- La vitesse verticale suit l'altitude de **2 s** dans presque tous les vols réels ; la règle de décalage part de cette valeur.

## Méthode

- **Lecture sûre.** Les vols sont dans un fichier `pickle`, qui peut exécuter du code à l'ouverture. `lecture.py` le parcourt sans rien exécuter, n'accepte
  que des tableaux de nombres et vérifie l'empreinte de l'archive.
- **Règles** (`regles.py`) : trou, valeur invraisemblable, valeur figée, saut, altitude contre intégrale de la vitesse verticale, retard entre les deux.
- **Capteur virtuel** (`modeles.py`) : chaque capteur est prédit à partir des autres, puis l'écart est surveillé sur 3 min. Le capteur prédit est masqué en entrée
  (un test le vérifie). Réseau de convolution 1D en PyTorch, sans étiquette de défaut.
- **Seuils appris** sur des vols réels, à une échelle commune qui évite qu'un contrôle aux valeurs extrêmes fréquentes masque les autres.

Une erreur corrigée en route : définir « en vol » par l'altitude faisait passer pour des pannes d'anémomètre des avions simplement **posés sur un aérodrome plus haut**.

## Limites

- Défauts injectés assez francs (25 kt, 24 psi, 50 °F d'huile, 100 °F de cylindre) et choisis par moi ; des défauts réels peuvent être différents.
- Un biais présent du début à la fin du vol n'est pas vu par le réseau, qui retire l'écart habituel du vol.
- L'avion n'est pas publié : la seconde moitié du fichier peut contenir des avions déjà vus dans la première.
- Mesures stockées sur 16 bits par les auteurs du jeu (pas de 4 ft au-dessus de 4 096 ft).

## Reproduire

```bash
pip install -r requirements.txt && pip install torch --index-url https://download.pytorch.org/whl/cpu
curl -L -o 2days.tar.gz 'https://zenodo.org/records/6624956/files/2days.tar.gz?download=1'      # 1,1 Go
python -m qualite_vols.etude extraire 2days.tar.gz vols.npz      # 25 s, 580 Mo
python -m qualite_vols.reel vols.npz                             # défauts réels
python -m qualite_vols.etude etudier vols.npz                    # environ 15 min sur 8 cœurs
python -m pytest -q tests/test_qualite_vols.py
```
