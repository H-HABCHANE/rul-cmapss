"""Étude complète : python -m base_evenements.etude import   puis   python -m base_evenements.etude pilote

import : génère les exports, remplit la base et mesure la qualité de l'import. pilote : détection d'anomalies.
"""
import json, os, sqlite3, sys, time
from collections import Counter
import pandas as pd
import rul
from . import base, generer, referentiel as R
from .apprentissage import pilote

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS, BASE = os.path.join(RACINE, 'exports'), os.path.join(RACINE, 'evenements.db')


def controle_import(con, dossier):
    """Compare, fichier par fichier et position par position, les anomalies signalées aux défauts injectés."""
    vrai = Counter(tuple(v) for v in json.load(open(os.path.join(dossier, 'verite.json'))))
    vu = Counter(con.execute('SELECT f.nom, a.position, a.regle FROM anomalie a JOIN fichier f ON f.id=a.fichier_id').fetchall())
    regles = sorted({k[2] for k in vrai | vu})
    return {r: dict(injectes=sum(n for k, n in vrai.items() if k[2] == r), retrouves=sum(n for k, n in (vrai & vu).items() if k[2] == r),
                    signales_a_tort=sum(n for k, n in (vu - vrai).items() if k[2] == r)) for r in regles}


def controle_valeurs(con, jeux):
    """Relit chaque mesure valide de la base et la compare au fichier NASA d'origine, reconverti."""
    m = pd.read_sql('''SELECT v.projet, v.unite, v.horodatage_utc, v.decalage, v.variable, v.valeur FROM v_mesure v
                       JOIN source s ON s.occurrence_id=v.occurrence AND s.statut='chargee'
                       JOIN fichier f ON f.id=s.fichier_id AND f.nom=v.fichier AND s.position=v.position WHERE v.qualite='ok' ''', con)
    m['unit'] = m['unite'].str[-3:].astype(int)
    depart = pd.to_datetime([generer.date_cycle(u, 0) for u in m['unit']])
    dates = pd.DatetimeIndex(pd.to_datetime(m['horodatage_utc'], format='ISO8601'))
    m['cycle'] = ((dates - depart) / generer.PAS).round().astype(int) + m['decalage']
    col = {v: d[0] for v, d in R.VARIABLES.items()}
    ref = pd.concat([d.melt(['unit', 'cycle'], list(col.values()), 'col', 'ref').assign(projet=p) for p, d in jeux.items()])
    m = m.assign(col=m['variable'].map(col)).merge(ref, on=['projet', 'unit', 'cycle', 'col'], how='left')
    conv = [R.convertir(r, R.UNITE_CMAPSS.get(R.VARIABLES[v][2], R.VARIABLES[v][2]), R.VARIABLES[v][2]) for r, v in zip(m['ref'], m['variable'])]
    ecart = (m['valeur'] - conv).abs()
    return dict(mesures_comparees=len(m), differentes=int((~(ecart < 1e-9)).sum()))


def cycles_restants(con, jeux):
    o = pd.read_sql('SELECT o.id occurrence, u.code unite, o.horodatage_utc FROM occurrence o JOIN unite u ON u.id=o.unite_id', con)
    fin = {(p, u): c for p, d in jeux.items() for u, c in d.groupby('unit')['cycle'].max().items()}
    r = [fin[(x.unite[:5], int(x.unite[-3:]))] - round((pd.Timestamp(x.horodatage_utc) - generer.date_cycle(int(x.unite[-3:]), 0)) / generer.PAS)
         for x in o.itertuples()]
    return pd.Series(r, index=o['occurrence'])


def etape_import(jeux):
    res = dict(exports=generer.generer(jeux, EXPORTS))
    if os.path.exists(BASE):
        os.remove(BASE)
    con = base.creer(BASE, json.load(open(os.path.join(EXPORTS, 'registre.json'))))
    t = time.perf_counter(); lues = base.importer(con, EXPORTS); duree = time.perf_counter() - t
    n = lambda q: con.execute(q).fetchone()[0]
    res['import'] = dict(fichiers=n('SELECT COUNT(*) FROM fichier'), occurrences_lues=lues, occurrences_en_base=n('SELECT COUNT(*) FROM occurrence'),
                         rejetees=n("SELECT COUNT(*) FROM source WHERE statut='rejetee'"), mesures_en_base=n('SELECT COUNT(*) FROM valeur'),
                         duree_s=round(duree, 1), second_import_occurrences=base.importer(con, EXPORTS))
    res['defauts'] = controle_import(con, EXPORTS)
    res['fidelite'] = controle_valeurs(con, jeux)
    open(os.path.join(RACINE, 'base_evenements', 'DICTIONNAIRE.md'), 'w').write(base.dictionnaire(con))
    return res


def main():
    etape = sys.argv[1]
    jeux = {p: rul.lire('train_' + p) for p in ('FD001', 'FD002')}
    if etape == 'import':
        res = etape_import(jeux)
    else:
        con = sqlite3.connect(BASE)
        res = pilote(con, cycles_restants(con, jeux))
    json.dump(res, open(os.path.join(RACINE, 'results', 'evenements_%s.json' % etape), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
