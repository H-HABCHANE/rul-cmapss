import csv, json, os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rul
from base_evenements import apprentissage, base, etude, generer, referentiel as R

NOMINAL = dict(op1=0.0, op2=0.0, op3=100.0, s2=642.0, s3=1590.0, s4=1408.0, s7=553.0, s11=47.5, s15=8.4)


def moteurs(n=9, cycles=150):
    """Machines factices, dans les unités NASA, avec une dérive en fin de vie."""
    rng, l = np.random.default_rng(1), []
    for u in range(1, n + 1):
        for c in range(1, cycles + 1):
            d = {k: 1.0 for k in rul.COLS} | NOMINAL | dict(unit=u, cycle=c)
            for s in ('s2', 's3', 's4', 's7', 's11', 's15'):
                d[s] *= 1 + 0.001 * rng.normal() + 0.00008 * max(0, c - 80)
            l.append(d)
    return pd.DataFrame(l)[rul.COLS]


@pytest.fixture(scope='module')
def charge(tmp_path_factory):
    d = tmp_path_factory.mktemp('base'); jeux = {'FD001': moteurs(6), 'FD002': moteurs(12)}
    generer.generer(jeux, str(d / 'exports'), taux=0.4)
    con = base.creer(str(d / 'b.db'), json.load(open(d / 'exports' / 'registre.json')))
    base.importer(con, str(d / 'exports'))
    return con, str(d / 'exports'), jeux


def test_tous_les_defauts_injectes_sont_signales_au_bon_endroit(charge):
    c = etude.controle_import(charge[0], charge[1])
    assert len(c) >= 7
    for regle, r in c.items():
        assert r['retrouves'] == r['injectes'] and r['signales_a_tort'] == 0, regle


def test_valeurs_identiques_a_la_source(charge):
    f = etude.controle_valeurs(charge[0], charge[2])
    assert f['mesures_comparees'] > 1000 and f['differentes'] == 0


def test_reimporter_ne_change_rien(charge):
    con, dossier, _ = charge
    avant = con.execute('SELECT COUNT(*) FROM valeur').fetchone()
    assert base.importer(con, dossier) == 0
    assert con.execute('SELECT COUNT(*) FROM valeur').fetchone() == avant


def test_aucune_occurrence_perdue_et_brut_conserve(charge):
    con, dossier, _ = charge
    lues = sum(len(base.LECTEURS[f.rsplit('.', 1)[1]](open(os.path.join(dossier, f), 'rb').read())[1])
               for f in os.listdir(dossier) if '_' in f)
    assert con.execute('SELECT COUNT(*) FROM source').fetchone()[0] == lues
    assert all(json.loads(b)['code'] for b, in con.execute("SELECT brut FROM source WHERE statut='rejetee'"))


def test_contexte_divergent_ajoute_sans_ecraser(charge):
    con = charge[0]
    oid = con.execute("SELECT occurrence_id FROM source WHERE statut='complement'").fetchone()[0]
    assert con.execute('SELECT COUNT(*) FROM contexte WHERE occurrence_id=?', (oid,)).fetchone()[0] == 4


def test_les_trois_formats_donnent_la_meme_structure(tmp_path):
    m = moteurs(1).set_index('cycle').to_dict('index')
    occ = [dict(unite='FD001-001', code='DERIVE_TEMP_HP', date='2025-09-10T08:30:00+02:00', contextes=generer.contextes(m, 20))]
    for version in '12':
        lus = []
        for fmt in ('json', 'xml', 'csv'):
            f = tmp_path / ('x.' + fmt); generer.ecrire(str(f), fmt, version, occ)
            lus.append(base.LECTEURS[fmt](f.read_bytes()))
        assert lus[0] == lus[1] == lus[2] and lus[0][0] == version


@pytest.mark.parametrize('texte, attendu, regle', [
    ('2025-09-10T08:30:00+02:00', '2025-09-10T06:30:00+00:00', None),
    ('2025-09-10T06:30:00Z', '2025-09-10T06:30:00+00:00', None),
    ('2025-09-10T08:30:00', '2025-09-10T06:30:00+00:00', None),
    ('2025-12-10T08:30:00', '2025-12-10T07:30:00+00:00', None),
    ('2025-10-26T02:30:00', '2025-10-26T00:30:00+00:00', 'horodatage_ambigu'),
    ('2025-03-30T02:30:00', None, 'horodatage_invalide'),
    ('pas une date', None, 'horodatage_invalide')])
def test_dates(texte, attendu, regle):
    assert base.normaliser_date(texte) == (attendu, regle)


@pytest.mark.parametrize('brut, unite, valeur, qualite', [
    ('1590.0', 'degR', 1590 * 5 / 9, 'ok'), ('883.3', 'K', 883.3, 'ok'), ('1590.0', 'K', 1590.0, 'hors_plage'),
    ('', 'degR', None, 'absente'), ('NaN', 'degR', None, 'absente'), ('1590', 'u.a.', None, 'unite_inconnue'), ('0', 'K', 0.0, 'hors_plage')])
def test_valeurs_et_unites(brut, unite, valeur, qualite):
    v, q = base.normaliser_valeur(brut, unite, 'temp_hp')
    assert q == qualite and (v is None if valeur is None else v == pytest.approx(valeur))


def test_export_filtre_et_tracable(charge, tmp_path):
    n = base.exporter(charge[0], str(tmp_path / 'e.csv'), projet='FD002', variable='temp_hp')
    l = list(csv.DictReader(open(tmp_path / 'e.csv')))
    assert len(l) == n > 0 and {(x['projet'], x['variable']) for x in l} == {('FD002', 'temp_hp')}
    assert all(x['fichier'].startswith('FD002') and x['qualite'] for x in l)


def test_le_jeu_n_utilise_que_le_passe(charge):
    x = apprentissage.table(charge[0])
    assert x['decalage'].max() == 0 and x['occurrence'].nunique() > 20


def test_normalisation_apprise_sans_les_machines_de_test(charge):
    x = apprentissage.table(charge[0]); u = sorted(x['unite'].unique()); app = set(u[:-3])
    a, _ = apprentissage.variables(x, app)
    y = x.copy(); y.loc[~y['unite'].isin(app), R.SURVEILLEES] *= 3
    b, _ = apprentissage.variables(y, app)
    occ = x.loc[x['unite'].isin(app), 'occurrence'].unique()
    pd.testing.assert_frame_equal(a.loc[occ], b.loc[occ])
