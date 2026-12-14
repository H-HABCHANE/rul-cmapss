#!/usr/bin/env bash
# Télécharge les fichiers texte NASA C-MAPSS FD001 et FD002 (miroir GitHub du jeu public, le lien NASA d'origine refusant l'accès direct)
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data_brutes
B=https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData
for f in train_FD001 test_FD001 RUL_FD001 train_FD002 test_FD002 RUL_FD002; do curl -sSL -o data_brutes/$f.txt $B/$f.txt; done
wc -l data_brutes/*.txt   # attendu : train_FD001 20631, train_FD002 53759 lignes
