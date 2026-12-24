"""Interroger la base : python -m base_evenements --projet FD002 --evenement DERIVE_TEMP_HP --sortie extrait.csv"""
import argparse, sqlite3
from . import base

a = argparse.ArgumentParser(description='Export CSV des mesures, avec leur qualité et leur fichier d’origine')
a.add_argument('--base', default='evenements.db')
for f in ('projet', 'evenement', 'variable', 'debut', 'fin'):
    a.add_argument('--' + f)
a.add_argument('--sortie', required=True)
o = a.parse_args()
print(base.exporter(sqlite3.connect(f'file:{o.base}?mode=ro', uri=True), o.sortie, o.projet, o.evenement, o.variable, o.debut, o.fin), 'mesures exportées')
