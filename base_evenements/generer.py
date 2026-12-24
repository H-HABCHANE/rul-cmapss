"""Fabrique des exports de télédiagnostic à partir de C-MAPSS, avec des défauts injectés et comptés.

Les valeurs des capteurs viennent du jeu NASA. Les événements, les dates, les formats et les défauts sont simulés.
Chaque défaut injecté est noté dans verite.json : on peut donc mesurer ce que l'import retrouve.
"""
import csv, json, os, shutil
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from . import referentiel as R

PARIS = ZoneInfo('Europe/Paris')
AVANT, APRES, LISSAGE, SEUIL = 5, 2, 5, 2.0
REGIMES = np.array([0, 10, 20, 25, 35, 42])
DEBUT = datetime(2025, 9, 1, 0, 30, tzinfo=timezone.utc)      # la période couvre le passage à l’heure d’hiver
PAS = timedelta(hours=8)                  # un cycle toutes les 8 heures
ALIAS = {v: k for k, v in R.ALIAS_V1.items()}


def regime(altitude):
    return REGIMES[np.abs(np.asarray(altitude)[..., None] - REGIMES).argmin(-1)]


def detecter(df):
    """Un événement au moment où la moyenne sur 5 cycles d'un capteur s'écarte de plus de 2 écarts-types du début de vie."""
    cap = {v: R.VARIABLES[v][0] for v in R.SURVEILLEES}
    reg = regime(df['op1'].values)
    sain = df['cycle'].values <= 30
    evts = []
    for v, col in cap.items():
        ref = df[col][sain].groupby(reg[sain]).agg(['mean', 'std'])
        z = (df[col].values - ref['mean'].loc[reg].values) / ref['std'].loc[reg].values
        m = pd.Series(z).groupby(df['unit'].values).rolling(LISSAGE).mean().reset_index(level=0, drop=True).abs()
        haut = (m > SEUIL)
        front = haut & ~haut.groupby(df['unit'].values).shift(1, fill_value=False)
        evts += [(int(df['unit'].iloc[i]), int(df['cycle'].iloc[i]), 'DERIVE_' + v.upper()) for i in np.flatnonzero(front)]
    return sorted(evts)


def date_cycle(unite, cycle):
    return DEBUT + timedelta(days=int(unite) % 28) + cycle * PAS


def contextes(moteur, cycle):
    """Un contexte instantané (tout) et un film temporel de -5 à +2 cycles, en unités d'origine."""
    def ligne(c, dec):
        s = moteur[c]
        return [dict(variable=v, decalage=dec, valeur=repr(float(s[d[0]])), unite=R.UNITE_CMAPSS.get(d[2], d[2]))
                for v, d in R.VARIABLES.items()]
    film = [x for c in range(cycle - AVANT, cycle + APRES + 1) if c in moteur for x in ligne(c, c - cycle)]
    return [dict(type='instantane', valeurs=ligne(cycle, 0)), dict(type='film', valeurs=film)]


def injecter(occ, rng, taux, verite, nom, pos):
    """Altère au plus une chose par occurrence."""
    def note(regle):
        verite.append([nom, pos, regle])
    if rng.random() > taux:
        return
    v = occ['contextes'][1]['valeurs']
    choix = rng.choice(['valeur_absente', 'unite_inconnue', 'hors_plage', 'unite_mesure_inconnue_au_referentiel',
                        'variable_inconnue', 'horodatage_invalide'])
    i = int(rng.integers(len(v)))
    if choix == 'valeur_absente':
        v[i]['valeur'] = str(rng.choice(['', 'NaN', 'null'])); note(choix)
    elif choix == 'unite_inconnue':                        # l'identifiant de la machine est mal saisi
        occ['unite'] = occ['unite'].replace('-', '_X'); note(choix)
    elif choix == 'hors_plage':                            # la bonne valeur avec la mauvaise étiquette d'unité
        t = [x for x in v if x['unite'] == 'degR']
        t[int(rng.integers(len(t)))]['unite'] = 'K'; note(choix)
    elif choix == 'unite_mesure_inconnue_au_referentiel':
        v[i]['unite'] = 'u.a.'; note(choix)
    elif choix == 'variable_inconnue':                     # un champ ajouté par une nouvelle version logicielle
        v.append(dict(variable='vib_axe3', decalage=0, valeur='0.12', unite='mm/s')); note(choix)
    else:
        occ['date'] = '2025-13-45T99:00:00'; note(choix)


def ecrire(chemin, fmt, version, occs):
    nom = (lambda v: ALIAS.get(v, v)) if version == '1' else (lambda v: v)
    if fmt == 'json':
        open(chemin, 'w').write(json.dumps(dict(schema=version, evenements=[dict(o, contextes=[dict(c, valeurs=[dict(x, variable=nom(x['variable']))
                  for x in c['valeurs']]) for c in o['contextes']]) for o in occs])))
    elif fmt == 'xml':
        t = dict(o='Event', c='Context', v='Value') if version == '1' else dict(o='Occurrence', c='Contexte', v='Mesure')
        rac = ET.Element('Export', schema=version)
        for o in occs:
            eo = ET.SubElement(rac, t['o'], unite=o['unite'], code=o['code'], date=o['date'])
            for c in o['contextes']:
                ec = ET.SubElement(eo, t['c'], type=c['type'])
                for x in c['valeurs']:
                    ET.SubElement(ec, t['v'], variable=nom(x['variable']), decalage=str(x['decalage']), unite=x['unite']).text = x['valeur']
        ET.ElementTree(rac).write(chemin, encoding='utf-8', xml_declaration=True)
    else:
        with open(chemin, 'w', newline='') as f:
            w = csv.writer(f, delimiter=';'); w.writerow(['schema', version])
            w.writerow(['num', 'unite', 'code', 'date', 'contexte', 'type', 'variable', 'decalage', 'valeur', 'unite_mesure'])
            for n, o in enumerate(occs, 1):
                for k, c in enumerate(o['contextes']):
                    for x in c['valeurs']:
                        w.writerow([n, o['unite'], o['code'], o['date'], k, c['type'], nom(x['variable']), x['decalage'], x['valeur'], x['unite']])


def date_texte(d, fmt):
    if fmt == 'json':
        return d.strftime('%Y-%m-%dT%H:%M:%SZ')
    local = d.astimezone(PARIS)
    return local.isoformat() if fmt == 'xml' else local.strftime('%Y-%m-%dT%H:%M:%S')      # le CSV perd le fuseau


def ambigu(d):
    n = d.astimezone(PARIS).replace(tzinfo=None)
    return n.replace(tzinfo=PARIS, fold=0).utcoffset() != n.replace(tzinfo=PARIS, fold=1).utcoffset()


def generer(jeux, dossier, taux=0.06, graine=0, unites_max=None):
    """jeux : {code projet: DataFrame C-MAPSS}. Écrit un fichier par machine et le registre des machines."""
    shutil.rmtree(dossier, ignore_errors=True); os.makedirs(dossier)
    rng, verite, registre, n_occ, n_val = np.random.default_rng(graine), [], [], 0, 0
    for projet, df in jeux.items():
        version = '1' if projet == 'FD001' else '2'
        evts = pd.DataFrame(detecter(df), columns=['unit', 'cycle', 'code'])
        for u, moteur in df.groupby('unit'):
            if unites_max and u > unites_max:
                break
            code, fmt = '%s-%03d' % (projet, u), ['csv', 'json', 'xml'][int(u) % 3]
            registre.append(dict(projet=projet, flotte='F1' if u % 2 else 'F2', unite=code, version='V' + version,
                                 mise_en_service=date_cycle(u, 0).isoformat()))
            moteur, nom = moteur.set_index('cycle').to_dict('index'), '%s_%s.%s' % (projet, '%03d' % u, fmt)
            occs, propres = [], []
            for pos, e in enumerate(evts[evts['unit'] == u].itertuples(), 1):
                d = date_cycle(u, e.cycle)
                o = dict(unite=code, code=e.code, date=date_texte(d, fmt), contextes=contextes(moteur, e.cycle))
                propres.append(json.loads(json.dumps(o)))
                avant = len(verite); injecter(o, rng, taux, verite, nom, pos)
                if fmt == 'csv' and ambigu(d) and not (len(verite) > avant and verite[-1][2] in ('horodatage_invalide', 'unite_inconnue')):
                    verite.append([nom, pos, 'horodatage_ambigu'])
                occs.append(o); n_occ += 1; n_val += sum(len(c['valeurs']) for c in o['contextes'])
            sain = [i for i in range(len(occs)) if occs[i] == propres[i]]
            if sain and rng.random() < 0.25:               # la même occurrence exportée une seconde fois
                occs.append(propres[sain[0]]); verite.append([nom, len(occs), 'doublon'])
                if fmt == 'csv' and [nom, sain[0] + 1, 'horodatage_ambigu'] in verite:
                    verite.append([nom, len(occs), 'horodatage_ambigu'])
            if len(sain) > 1 and rng.random() < 0.15:      # même occurrence, mais avec des mesures différentes
                o = json.loads(json.dumps(propres[sain[1]])); x = o['contextes'][0]['valeurs'][8]
                x['valeur'] = repr(float(x['valeur']) * 1.01)
                occs.append(o); verite.append([nom, len(occs), 'contexte_divergent'])
                if fmt == 'csv' and [nom, sain[1] + 1, 'horodatage_ambigu'] in verite:
                    verite.append([nom, len(occs), 'horodatage_ambigu'])
            if occs:
                ecrire(os.path.join(dossier, nom), fmt, version, occs)
    json.dump(registre, open(os.path.join(dossier, 'registre.json'), 'w'), indent=1)
    json.dump(verite, open(os.path.join(dossier, 'verite.json'), 'w'))
    return dict(machines=len(registre), occurrences=n_occ, mesures=n_val, defauts=len(verite))
