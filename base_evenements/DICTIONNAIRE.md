# Dictionnaire de données

| Variable | Signification | Unité | Plage plausible | Équipement | Mesures valides |
|---|---|---|---|---|---|
| `altitude` | Altitude | kft | -1 à 45 | Conditions d’utilisation | 62684 / 62700 |
| `mach` | Nombre de Mach | 1 | -0.05 à 0.95 | Conditions d’utilisation | 62683 / 62700 |
| `manette` | Position de la manette des gaz | % | 50 à 105 | Conditions d’utilisation | 62686 / 62700 |
| `temp_bp` | Température en sortie du compresseur basse pression | K | 270 à 380 | Compresseur basse pression | 62660 / 62700 |
| `temp_hp` | Température en sortie du compresseur haute pression | K | 600 à 980 | Compresseur haute pression | 62656 / 62700 |
| `temp_turb` | Température en sortie de la turbine basse pression | K | 500 à 870 | Turbine basse pression | 62663 / 62700 |
| `pres_hp` | Pression totale en sortie du compresseur haute pression | kPa | 800 à 4200 | Compresseur haute pression | 62683 / 62700 |
| `pres_stat` | Pression statique en sortie du compresseur haute pression | kPa | 200 à 360 | Compresseur haute pression | 62679 / 62700 |
| `dilution` | Taux de dilution | 1 | 7 à 12 | Soufflante | 62680 / 62700 |

| Événement | Signification | Occurrences |
|---|---|---|
| `DERIVE_TEMP_BP` | Dérive : température en sortie du compresseur basse pression | 1233 |
| `DERIVE_TEMP_HP` | Dérive : température en sortie du compresseur haute pression | 1246 |
| `DERIVE_TEMP_TURB` | Dérive : température en sortie de la turbine basse pression | 1095 |
| `DERIVE_PRES_HP` | Dérive : pression totale en sortie du compresseur haute pression | 1122 |
| `DERIVE_PRES_STAT` | Dérive : pression statique en sortie du compresseur haute pression | 1036 |
| `DERIVE_DILUTION` | Dérive : taux de dilution | 1181 |
