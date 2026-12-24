"""Import des exports XML, JSON et CSV dans la base commune, contrôles de qualité, requêtes et exports."""
import csv, glob, hashlib, json, math, os, sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from . import referentiel as R

ICI = os.path.dirname(os.path.abspath(__file__))
PARIS = ZoneInfo('Europe/Paris')
BALISES = {'1': ('Event', 'Context', 'Value'), '2': ('Occurrence', 'Contexte', 'Mesure')}


def creer(chemin, registre):
    con = sqlite3.connect(chemin)
    con.execute('PRAGMA journal_mode=WAL'); con.execute('PRAGMA synchronous=NORMAL')
    con.executescript(open(os.path.join(ICI, 'schema.sql'), encoding='utf-8').read())
    con.executemany('INSERT INTO equipement (code, libelle) VALUES (?,?)', R.EQUIPEMENTS.items())
    eq = dict(con.execute('SELECT code, id FROM equipement'))
    con.executemany('INSERT INTO variable (code, libelle, unite_mesure, mini, maxi, equipement_id) VALUES (?,?,?,?,?,?)',
                    [(k, d[1], d[2], d[3], d[4], eq[d[5]]) for k, d in R.VARIABLES.items()])
    con.executemany('INSERT INTO evenement (code, libelle, equipement_id) VALUES (?,?,?)',
                    [(k, l, eq[e]) for k, (l, e) in R.EVENEMENTS.items()])
    for r in registre:
        con.execute('INSERT OR IGNORE INTO projet (code) VALUES (?)', (r['projet'],))
        con.execute('INSERT OR IGNORE INTO flotte (projet_id, code) SELECT id, ? FROM projet WHERE code=?', (r['flotte'], r['projet']))
        con.execute('''INSERT INTO unite (flotte_id, code, version, mise_en_service) SELECT f.id, ?, ?, ? FROM flotte f
                       JOIN projet p ON p.id=f.projet_id WHERE p.code=? AND f.code=?''',
                    (r['unite'], r['version'], r['mise_en_service'], r['projet'], r['flotte']))
    con.commit()
    return con


# --- lecture : trois formats, une même structure en sortie -------------------------------------------------------------
def lire_json(octets):
    d = json.loads(octets)
    return d['schema'], d['evenements']


def lire_xml(octets):
    rac = ET.fromstring(octets); version = rac.get('schema'); o_, c_, v_ = BALISES[version]
    return version, [dict(unite=o.get('unite'), code=o.get('code'), date=o.get('date'), contextes=[
        dict(type=c.get('type'), valeurs=[dict(variable=v.get('variable'), decalage=int(v.get('decalage')), valeur=v.text or '',
             unite=v.get('unite')) for v in c.findall(v_)]) for c in o.findall(c_)]) for o in rac.findall(o_)]


def lire_csv(octets):
    lignes = list(csv.reader(octets.decode('utf-8').splitlines(), delimiter=';'))
    version, occs = lignes[0][1], {}
    for x in (dict(zip(lignes[1], l)) for l in lignes[2:]):
        o = occs.setdefault(x['num'], dict(unite=x['unite'], code=x['code'], date=x['date'], contextes={}))
        c = o['contextes'].setdefault(x['contexte'], dict(type=x['type'], valeurs=[]))
        c['valeurs'].append(dict(variable=x['variable'], decalage=int(x['decalage']), valeur=x['valeur'], unite=x['unite_mesure']))
    return version, [dict(o, contextes=list(o['contextes'].values())) for o in occs.values()]


LECTEURS = {'json': lire_json, 'xml': lire_xml, 'csv': lire_csv}


# --- normalisation -----------------------------------------------------------------------------------------------------
def normaliser_date(texte):
    """Renvoie (date UTC, règle). Une heure locale sans fuseau est lue à Paris ; si elle existe deux fois, on le signale."""
    try:
        d = datetime.fromisoformat(texte)
    except ValueError:
        return None, 'horodatage_invalide'
    regle = None
    if d.tzinfo is None:
        a, b = d.replace(tzinfo=PARIS, fold=0), d.replace(tzinfo=PARIS, fold=1)
        if a.utcoffset() != b.utcoffset():
            if a.astimezone(timezone.utc).astimezone(PARIS).replace(tzinfo=None) != d:
                return None, 'horodatage_invalide'         # heure sautée au passage à l'heure d'été
            regle = 'horodatage_ambigu'
        d = a
    return d.astimezone(timezone.utc).isoformat(), regle


def normaliser_valeur(brut, unite, variable):
    _, _, cible, mini, maxi, _ = R.VARIABLES[variable]
    try:
        v = float(brut)
    except ValueError:
        return None, 'absente'
    if not math.isfinite(v):
        return None, 'absente'
    c = R.convertir(v, unite, cible)
    if c is None:
        return None, 'unite_inconnue'
    return c, 'ok' if mini <= c <= maxi else 'hors_plage'


REGLE_VALEUR = {'absente': 'valeur_absente', 'unite_inconnue': 'unite_mesure_inconnue_au_referentiel', 'hors_plage': 'hors_plage'}


def empreinte(contextes):
    return sorted((t, v, d, None if x is None else round(x, 9), q) for t, vals in contextes for v, d, x, _, _, q in vals)


class Importeur:
    def __init__(self, con):
        self.con = con
        self.unites = dict(con.execute('SELECT code, id FROM unite'))
        self.evts = dict(con.execute('SELECT code, id FROM evenement'))
        self.vars = dict(con.execute('SELECT code, id FROM variable'))
        self.noms = {i: c for c, i in self.vars.items()}

    def fichier(self, chemin):
        """Importe un fichier en une transaction. Un fichier déjà vu (même contenu) est ignoré."""
        octets = open(chemin, 'rb').read(); sha = hashlib.sha256(octets).hexdigest()
        if self.con.execute('SELECT 1 FROM fichier WHERE sha256=?', (sha,)).fetchone():
            return 0
        fmt = chemin.rsplit('.', 1)[1]; version, occs = LECTEURS[fmt](octets)
        with self.con:
            fid = self.con.execute('INSERT INTO fichier (nom, sha256, format, version_schema, importe_le) VALUES (?,?,?,?,?)',
                                   (os.path.basename(chemin), sha, fmt, version, datetime.now(timezone.utc).isoformat())).lastrowid
            for pos, o in enumerate(occs, 1):
                self._occurrence(fid, pos, o)
        return len(occs)

    def _occurrence(self, fid, pos, o):
        con = self.con
        def signaler(regle, detail):
            con.execute('INSERT INTO anomalie (fichier_id, position, regle, detail) VALUES (?,?,?,?)', (fid, pos, regle, detail))
        def source(oid, statut):
            return con.execute('INSERT INTO source (occurrence_id, fichier_id, position, statut, brut) VALUES (?,?,?,?,?)',
                               (oid, fid, pos, statut, json.dumps(o, ensure_ascii=False))).lastrowid
        date, regle = normaliser_date(o['date'])
        if regle:
            signaler(regle, o['date'])
        uid, eid = self.unites.get(o['unite']), self.evts.get(o['code'])
        if uid is None:
            signaler('unite_inconnue', o['unite'])
        if eid is None:
            signaler('evenement_inconnu', o['code'])
        if None in (date, uid, eid):
            source(None, 'rejetee'); return                 # rien n'est perdu : le brut reste dans source

        ctx = []
        for c in o['contextes']:
            vals = []
            for x in c['valeurs']:
                nom = R.ALIAS_V1.get(x['variable'], x['variable'])
                if nom not in self.vars:
                    signaler('variable_inconnue', x['variable']); continue
                v, q = normaliser_valeur(x['valeur'], x['unite'], nom)
                if q != 'ok':
                    signaler(REGLE_VALEUR[q], '%s[%d] = %s %s' % (nom, x['decalage'], x['valeur'], x['unite']))
                vals.append((nom, x['decalage'], v, x['valeur'], x['unite'], q))
            ctx.append((c['type'], vals))

        deja = con.execute('SELECT id FROM occurrence WHERE unite_id=? AND evenement_id=? AND horodatage_utc=?', (uid, eid, date)).fetchone()
        if deja:
            oid = deja[0]
            if empreinte(ctx) in self._connus(oid):
                signaler('doublon', o['date']); source(oid, 'doublon'); return
            signaler('contexte_divergent', o['date']); sid = source(oid, 'complement')
        else:
            oid = con.execute('INSERT INTO occurrence (unite_id, evenement_id, horodatage_utc, horodatage_brut) VALUES (?,?,?,?)',
                              (uid, eid, date, o['date'])).lastrowid
            sid = source(oid, 'chargee')
        for t, vals in ctx:
            cid = con.execute('INSERT INTO contexte (occurrence_id, source_id, type) VALUES (?,?,?)', (oid, sid, t)).lastrowid
            con.executemany('INSERT INTO valeur VALUES (?,?,?,?,?,?,?)', [(cid, self.vars[n], d, v, b, u, q) for n, d, v, b, u, q in vals])

    def _connus(self, oid):
        """Empreintes des contextes déjà chargés pour cette occurrence, une par source."""
        par = {}
        for sid, t, var, d, v, q in self.con.execute('''SELECT c.source_id, c.type, v.variable_id, v.decalage, v.valeur, v.qualite
                FROM contexte c JOIN valeur v ON v.contexte_id=c.id WHERE c.occurrence_id=?''', (oid,)):
            par.setdefault(sid, []).append((t, self.noms[var], d, None if v is None else round(v, 9), q))
        return [sorted(x) for x in par.values()]


def importer(con, dossier):
    imp = Importeur(con)
    fichiers = [f for f in sorted(glob.glob(os.path.join(dossier, '*_*.*'))) if f.rsplit('.', 1)[1] in LECTEURS]
    return sum(imp.fichier(f) for f in fichiers)


# --- mise à disposition ------------------------------------------------------------------------------------------------
def exporter(con, sortie, projet=None, evenement=None, variable=None, debut=None, fin=None):
    """Export CSV au format long, chaque mesure avec sa qualité et son fichier d'origine."""
    q, p = 'SELECT * FROM v_mesure WHERE 1=1', []
    for col, op, val in [('projet', '=', projet), ('evenement', '=', evenement), ('variable', '=', variable),
                         ('horodatage_utc', '>=', debut), ('horodatage_utc', '<', fin)]:
        if val:
            q += f' AND {col} {op} ?'; p.append(val)
    cur = con.execute(q + ' ORDER BY occurrence, contexte, variable, decalage', p); n = 0
    with open(sortie, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow([c[0] for c in cur.description])
        for l in cur:
            w.writerow(l); n += 1
    return n


def dictionnaire(con):
    """Dictionnaire de données en Markdown, tiré de la base elle-même."""
    l = ['# Dictionnaire de données', '', '| Variable | Signification | Unité | Plage plausible | Équipement | Mesures valides |', '|---|---|---|---|---|---|']
    for c, lib, u, a, b, e, n, ok in con.execute('''SELECT x.code, x.libelle, x.unite_mesure, x.mini, x.maxi, e.libelle, COUNT(v.decalage),
            COALESCE(SUM(v.qualite='ok'),0) FROM variable x JOIN equipement e ON e.id=x.equipement_id LEFT JOIN valeur v ON v.variable_id=x.id GROUP BY x.id'''):
        l.append(f'| `{c}` | {lib} | {u} | {a:g} à {b:g} | {e} | {ok} / {n} |')
    l += ['', '| Événement | Signification | Occurrences |', '|---|---|---|']
    l += [f'| `{c}` | {lib} | {n} |' for c, lib, n in con.execute('''SELECT e.code, e.libelle, COUNT(o.id) FROM evenement e
            LEFT JOIN occurrence o ON o.evenement_id=e.id GROUP BY e.id''')]
    return '\n'.join(l) + '\n'
