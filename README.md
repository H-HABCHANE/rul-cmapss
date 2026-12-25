# Durée de vie restante de turboréacteurs (NASA C-MAPSS) : précision, robustesse, variables influentes

Prédire **combien de cycles il reste avant la panne** (RUL, *remaining useful life*) d'un moteur à partir de
ses 21 capteurs et de ses **conditions d'utilisation**, puis répondre aux questions qu'on se pose sur un outil
de prédiction de durée de vie : quel modèle, quels prétraitements apportent vraiment quelque chose,
la précision tient-elle **selon les conditions d'utilisation** et **selon la phase de vie**,
quelles **variables** comptent, le modèle **généralise-t-il** à un autre jeu ?

Données : jeu public **NASA C-MAPSS**, sous-ensemble **FD002** (260 moteurs en entraînement, 259 en test,
**6 conditions d'utilisation**, dégradation jusqu'à la panne). La cible est plafonnée à 125 cycles (convention
usuelle : en début de vie, la dégradation n'est pas encore visible). Validation croisée **groupée par moteur**
(5 plis, aucun moteur à la fois en entraînement et en validation), puis jeu de test officiel.

**Nouveau : [base commune d'événements et de contextes](base_evenements/README.md).** Import de fichiers XML, JSON et CSV dans
une base SQL traçable (564 300 mesures, 588 défauts injectés tous signalés), puis détection d'anomalies sans date de panne.

**Nouveau : [contrôle qualité de données de vol](qualite_vols/README.md).** Sur 2 205 vrais vols de Cessna 172, 40 ont un défaut de capteur avéré.
Règles physiques contre réseau de neurones, testés sur 1 013 vols jamais regardés : les règles gagnent partout, sauf sur les dérives lentes.

## Résultats (`results/rul.json`)

Erreur quadratique moyenne (RMSE, en cycles) sur le test officiel ; score NASA PHM08 (asymétrique : prédire la
panne **trop tard** coûte plus cher que trop tôt ; plus bas = mieux). Référence « toujours la moyenne » : **44,9 cycles**.

| Prétraitement | Ridge (linéaire) | **XGBoost** | Réseau de neurones (MLP) |
|---|---|---|---|
| 1. capteurs bruts + réglages | 20,8 (score 2 718) | 17,0 (2 500) | 18,4 (3 185) |
| 2. capteurs normalisés **par condition** | 20,8 (2 855) | 17,7 (3 698) | 17,6 (4 323) |
| 3. + **historique** des 10 derniers cycles (moyenne, pente) | 18,6 (1 671) | **15,5 (1 318)** | 17,2 (1 775) |

- **Ce qui marche : l'historique.** La tendance sur 10 cycles améliore les trois modèles ; XGBoost passe de
  17,7 à **15,5 cycles** et son score NASA est **divisé par 2,8**. La validation croisée dit la même chose
  (19,6 → 17,5) : le gain n'est pas un hasard du jeu de test.
- **Ce qui ne marche pas seul : normaliser par condition.** Pour XGBoost, c'est même un peu pire : les arbres
  séparent déjà les 6 conditions à partir des réglages. Le réseau de neurones, lui, y gagne un peu.
- **XGBoost est le meilleur** et s'entraîne en 2,5 s, contre 54 s pour le MLP.

### Robustesse du modèle retenu (XGBoost, étape 3)

| Selon la condition d'utilisation | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Moteurs de test | 69 | 39 | 42 | 41 | 36 | 32 |
| RMSE (cycles) | 13,2 | 15,9 | 15,5 | 15,7 | 16,0 | 18,7 |

| Selon la phase de vie | RMSE | Biais moyen |
|---|---|---|
| Fin de vie (≤ 30 cycles restants), 61 moteurs | **5,1** | +0,6 |
| Milieu de vie, 141 moteurs | 17,8 | +4,6 |
| Début de vie (125 et plus), 57 moteurs | 16,8 | −12,9 |

- La précision **varie de 1 à 1,4 selon la condition** : la condition 5 est la plus difficile.
- **Près de la panne, l'erreur n'est que de 5 cycles**, là où elle compte le plus. En début de vie, le modèle
  **sous-estime** la durée restante de 13 cycles : il est prudent, ce qui est le bon sens d'erreur pour la maintenance.

### Variables influentes (importance par permutation sur le test)

Dans l'ordre : **s11** (pression statique en sortie du compresseur haute pression), **s4** (température en sortie
de la turbine basse pression), **s9** (vitesse du corps haute pression), puis la **pente** de s11 : la *tendance*
d'un capteur compte, pas seulement sa valeur.

### Généralisation

Le modèle entraîné sur FD002 (6 conditions), appliqué au jeu **FD001 jamais vu** (une seule condition) :
**17,3 cycles**, contre 16,3 pour un modèle entraîné sur FD001 lui-même. Il ne perd qu'un cycle.

## Limites

Un seul type de panne (FD002), données simulées par la NASA et non mesurées en service ; hyperparamètres fixés,
pas optimisés ; pas de modèle séquentiel (LSTM, CNN 1D), qui obtient dans la littérature des erreurs plus faibles
sur ce jeu. Le but est la **méthode de mesure**, pas le record.

## Reproduire

```bash
./telecharger_donnees.sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python rul.py          # ~10 min sur 8 cœurs (le MLP et la validation croisée dominent)
.venv/bin/python -m pytest -q tests
```
