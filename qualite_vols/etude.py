"""Étude complète : python -m qualite_vols.etude extraire ARCHIVE VOLS.npz, puis python -m qualite_vols.etude etudier VOLS.npz"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import defauts, lecture, modeles, regles

DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
BLOC, ALARME, MILIEU = 200, 0.05, 16400
PARTS = ['apprentissage', 'echelle', 'seuil', 'reglage', 'test']


def part(n):
    """La seconde moitié du fichier est réservée au test final : la méthode a été mise au point sur la première seulement.
    Dans la première, des blocs entiers de numéros voisins restent ensemble : l'avion n'est pas publié, deux voisins peuvent partager le même."""
    if n >= MILIEU:
        return 'test'
    r = np.random.default_rng([7, n // BLOC]).random()
    return PARTS[int(np.searchsorted([0.5, 0.7, 0.9], r, side='right'))]


def garder(n):
    return np.random.default_rng([11, n]).random() < 0.2


def _regles(x):
    return regles.controler(x)


def _modele(arg):
    return modeles.surveiller(*arg)


def mesurer(vols, mods, pool):
    """Pour chaque vol : mesures des règles et des modèles."""
    r = list(pool.map(_regles, vols, chunksize=8))
    return {'regles': r, **{k: list(pool.map(_modele, ((v, m) for v in vols), chunksize=8)) for k, m in mods.items()}}


FIXES = {'trou': 10, 'hors_bornes': 5}      # secondes ; ces deux règles ont un sens direct, leur seuil n'est pas appris


def normes(mes):
    """Pour chaque contrôle appris : quantiles à 90 et 99 % sur la part 'echelle', en logarithme.
    Le score vaut 0 au quantile 90 %, 1 à 99 %, et environ 2 à 99,9 % : un contrôle aux valeurs extrêmes fréquentes
    ne fait donc pas monter le seuil des autres."""
    r = {}
    for k in sorted({k for d in mes for k in d if k[0] not in FIXES}):
        q = np.quantile([d[k] for d in mes if k in d], [0.9, 0.99]); eps = 0.01 * q[1] + 1e-6
        r[k] = (float(np.log(q[0] + eps)), max(float(np.log(q[1] + eps) - np.log(q[0] + eps)), 0.05), eps)
    return r


def par_capteur(d, nor):
    """Score du vol pour chaque capteur : le pire de ses contrôles."""
    s = {}
    for (regle, nom), x in d.items():
        if regle in FIXES:
            v = np.inf if x >= FIXES[regle] else -np.inf
        elif (regle, nom) in nor:
            m, e, eps = nor[regle, nom]; v = (np.log(x + eps) - m) / e
        else:
            continue
        s[nom] = max(s.get(nom, -np.inf), v)
    return s


def seuil(scores, taux):
    """Seuil laissant `taux` des vols réels en alarme, avec la correction de taille finie."""
    m = np.sort([max(s.values(), default=-np.inf) for s in scores]); k = int(np.ceil((len(m) + 1) * (1 - taux)))
    return float(m[min(k, len(m)) - 1])


def ic(x, tirages=2000):
    x = np.asarray(x, float); i = np.random.default_rng(0).integers(0, len(x), (tirages, len(x)))
    return [round(float(q), 3) for q in np.quantile(x[i].mean(1), [.025, .975])]


def etat_reel(vols):
    """Ce que les contrôles trouvent dans les vols réels, sans rien injecter."""
    n = len(vols); absents = {}; figes = {}; bornes = {}; muets = 0; ecarts = []; retards = []
    for a in vols:
        for nom, j in lecture.V.items():
            absents[nom] = absents.get(nom, 0) + int(not np.isfinite(a[:, j]).any())
        r = regles.controler(a)
        if not r:
            muets += 1; continue
        for (g, nom), x in r.items():
            if g == 'hors_bornes' and x >= 5: bornes[nom] = bornes.get(nom, 0) + 1
            if g == 'fige' and nom in ('IAS', 'E1 RPM', 'E1 EGT2') and x >= 60: figes[nom] = figes.get(nom, 0) + 1
        ecarts.append(r['coherence_altitude', 'AltMSL']); retards.append(r['retard', 'VSpd'])
    return dict(vols=n, sans_phase_de_vol_de_5_min=muets, capteur_absent_de_tout_le_vol={k: v for k, v in absents.items() if v},
                hors_bornes_5_s_ou_plus=bornes, fige_60_s_ou_plus=figes,
                ecart_altitude_ft={q: round(float(np.quantile(ecarts, float(q))), 1) for q in ('0.5', '0.95', '0.99')},
                retard_different_de_2_s_de_plus_de_2_s=int((np.array(retards) > 2).sum()))


def etudier(chemin, sortie='qualite_vols.json', epoques=20, graines=3, juge='test'):
    t0 = time.time(); tous = lecture.charger(chemin); P = {p: [] for p in PARTS}
    for n, a in tous.items():
        P[part(n)].append(a.astype(np.float32))
    reel = etat_reel([a for l in P.values() for a in l]) if juge == 'test' else {}
    if juge != 'test':
        P.pop('test')
    P = {p: [a for a in l if regles.coeur(regles.en_vol(a)).sum() >= 600] for p, l in P.items()}
    print({p: len(l) for p, l in P.items()}, flush=True)
    app = [modeles.reduire(a) for a in P['apprentissage']]; K = [modeles.pas_en_vol(a, len(v)) for a, v in zip(P['apprentissage'], app)]; ech = modeles.Echelle(app, K)
    mods = {'lineaire': modeles.Lineaire().apprendre(app, K, ech)}
    for g in range(graines):
        mods[f'convolution_{g}'] = modeles.Convolution(g).apprendre(app, K, ech, epoques)
    print('modeles appris', round(time.time() - t0), 's', flush=True)
    import torch; torch.set_num_threads(1)
    import multiprocessing as mp
    with ProcessPoolExecutor(min(8, os.cpu_count()), mp_context=mp.get_context('spawn')) as pool:
        me = {p: mesurer(P[p], mods, pool) for p in ('echelle', 'seuil', juge)}
        deja = [any(x >= FIXES.get(g, np.inf) for (g, _), x in d.items()) for d in me[juge]['regles']]; essais = {}
        for d in defauts.CAS:
            l = [defauts.injecter(a, d, np.random.default_rng([3, i])) for i, a in enumerate(P[juge])]
            l = [(i, *x) for i, x in enumerate(l) if x and not deja[i]]
            essais[d] = [(i, nom) for i, _, nom, _, _ in l], mesurer([x[1] for x in l], mods, pool)
    print('mesures', round(time.time() - t0), 's', flush=True)
    # Un vol où une règle fixe se déclenche a un défaut avéré : il ne compte ni pour régler les seuils, ni comme fausse alarme.
    avere = {p: [any(x >= FIXES.get(g, np.inf) for (g, _), x in d.items()) for d in me[p]['regles']] for p in me}
    methodes = {k: {k: ALARME} for k in ('regles', *mods)} | {f'regles+{k}': {'regles': ALARME / 2, k: ALARME / 2} for k in mods}
    res = {}
    for nom, budget in methodes.items():
        nor = {k: normes(me['echelle'][k]) for k in budget}
        s0 = {k: seuil([par_capteur(d, nor[k]) for d, v in zip(me['seuil'][k], avere['seuil']) if not v], t) for k, t in budget.items()}
        alarmes = lambda m: [set().union(*x) for x in zip(*([{c for c, z in par_capteur(d, nor[k]).items() if z > s0[k]} for d in m[k]] for k in budget))]
        b = [bool(x) for x, v in zip(alarmes(me[juge]), avere[juge]) if not v]
        r = {'seuils': {k: round(v, 2) for k, v in s0.items()}, 'fausses_alarmes_par_vol': [round(float(np.mean(b)), 3), ic(b)]}
        for d, (info, m) in essais.items():
            touche = [c in x or (d == 'decalage_temps' and bool(x & {'VSpd', 'AltMSL'})) for (i, c), x in zip(info, alarmes(m))]
            r[d] = [round(float(np.mean(touche)), 3), ic(touche)]
            r.setdefault('_touche', {})[d] = touche
        res[nom] = r
    paires = {}
    for d in essais:
        a, b = (np.array(res[k]['_touche'][d], float) for k in ('regles', 'regles+convolution_0'))
        paires[d] = [round(float((b - a).mean()), 3), ic(b - a)]
    detail = {}
    for d in ('biais', 'derive'):
        for k in ('regles', 'lineaire', 'convolution_0', 'regles+convolution_0'):
            t = {}
            for (i, c), x in zip(essais[d][0], res[k]['_touche'][d]):
                t.setdefault(c, []).append(x)
            detail[f'{d} {k}'] = {c: [round(float(np.mean(x)), 2), len(x)] for c, x in sorted(t.items())}
    for r in res.values():
        r.pop('_touche')
    out = dict(source='NGAFID, Zenodo 6624956, CC BY 4.0', vols={p: len(l) for p, l in P.items()}, taux_d_alarme_vise=ALARME, etat_reel=reel, vols_juges_avec_defaut_avere=int(sum(avere[juge])),
               essais_par_defaut={d: len(i) for d, (i, _) in essais.items()}, resultats=res, gain_convolution_sur_regles=paires, par_capteur=detail,
               duree_s=round(time.time() - t0))
    json.dump(out, open(os.path.join(DOSSIER, sortie), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    if sys.argv[1] == 'extraire':
        assert lecture.md5(sys.argv[2]) == lecture.MD5, 'archive incomplète ou modifiée'
        print(lecture.extraire(sys.argv[2], garder, sys.argv[3]), 'vols gardés')
    else:
        etudier(sys.argv[2])
