"""Défauts réels trouvés dans les vols, sans rien injecter : python -m qualite_vols.reel VOLS.npz"""
import json, os, sys
import numpy as np
from . import etude, lecture, regles
from .lecture import V


def bilan(vols):
    r = {k: [] for k in ('anemometrie_perdue', 'sonde_cht1_absente', 'pression_huile_negative', 'sonde_egt_en_defaut', 'autre')}; n = 0
    for num, a in vols.items():
        a = a.astype(np.float32); m = regles.coeur(regles.en_vol(a))
        if m.sum() < 600:
            continue
        n += 1; d = {k for k, x in regles.controler(a).items() if x >= etude.FIXES.get(k[0], np.inf)}
        if not d:
            continue
        nu = np.isnan(a[m][:, [V['IAS'], V['VSpd'], V['OAT']]]); capteurs = {c for _, c in d}
        ensemble = regles.plus_longue(nu.all(1))                   # les trois mesures manquent au même moment
        if ensemble >= 10: r['anemometrie_perdue'].append([num, ensemble])
        elif ('trou', 'E1 CHT1') in d: r['sonde_cht1_absente'].append([num, regles.plus_longue(np.isnan(a[m][:, V['E1 CHT1']]))])
        elif ('hors_bornes', 'E1 OilP') in d: r['pression_huile_negative'].append([num, round(float(np.nanmin(a[m][:, V['E1 OilP']])), 2)])
        elif any(c.startswith('E1 EGT') for c in capteurs): r['sonde_egt_en_defaut'].append([num, sorted(map(' '.join, d))])
        else: r['autre'].append([num, sorted(map(' '.join, d))])
    return dict(vols_examines=n, vols_avec_defaut_avere=sum(map(len, r.values())), nombre={k: len(v) for k, v in r.items()}, detail=r)


if __name__ == '__main__':
    b = bilan(lecture.charger(sys.argv[1]))
    json.dump(b, open(os.path.join(etude.DOSSIER, 'qualite_vols_reel.json'), 'w'), indent=1, ensure_ascii=False); print(json.dumps(b, ensure_ascii=False)[:3500])
