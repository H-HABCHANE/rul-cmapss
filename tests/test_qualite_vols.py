"""Contrôle qualité des vols : tests sur des vols fabriqués, sans télécharger les données."""
import io, os, pickle, sys
import numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qualite_vols import defauts, etude, lecture, modeles, regles
from qualite_vols.lecture import V, VOIES


def vol(graine=0, n=3000):
    """Vol factice : roulage, montée, croisière, descente. La vitesse verticale suit l'altitude de 2 s."""
    g = np.random.default_rng(graine); t = np.arange(n); a = np.zeros((n, 23), np.float32)
    alt = np.interp(t, [0, 300, 900, n - 900, n - 300, n], [800, 800, 4000, 4000, 800, 800]) + 60 * np.sin(t / 90) * (t > 300) * (t < n - 300)
    air = (t > 290) & (t < n - 290)
    a[:, V['AltMSL']] = alt + g.normal(0, 1, n)
    a[:, V['VSpd']] = np.roll(np.gradient(alt) * 60, 2) + g.normal(0, 15, n)
    a[:, V['IAS']] = np.where(air, 105 + 5 * np.sin(t / 70), 0) + g.normal(0, 1, n) * air
    rpm = np.where(air, 2300 + 100 * np.sin(t / 200), 900); a[:, V['E1 RPM']] = rpm + g.normal(0, 5, n)
    for nom, b, k in (('volt1', 28, 0), ('E1 FFlow', 0, .0035), ('E1 OilT', 120, .02), ('E1 OilP', 20, .02), ('E1 CHT1', 100, .09),
                      ('E1 EGT1', 200, .48), ('E1 EGT2', 210, .48), ('E1 EGT3', 190, .48), ('E1 EGT4', 205, .48), ('OAT', 15, 0)):
        a[:, V[nom]] = b + k * rpm + g.normal(0, .02 * max(b, 10) / 3, n)
    return a


def octets(d):
    return pickle.dumps(d, protocol=3)


@pytest.mark.parametrize('ordre', ['F', 'C'])
def test_lecture_identique_a_pickle_et_ordre_des_colonnes(ordre):
    d = {5: np.asarray(vol(1, 700), '<f2', order=ordre), 9: np.asarray(vol(2, 900), '<f2', order=ordre), 70000: np.asarray(vol(3, 800), '<f2', order=ordre)}
    lu = dict(lecture.vols(io.BytesIO(octets(d))))
    assert list(lu) == list(d) and all(np.array_equal(lu[k], d[k]) for k in d)


def test_un_pickle_piege_est_refuse_sans_etre_execute(tmp_path):
    temoin = tmp_path / 'execute'

    class Piege:
        def __reduce__(self):
            return os.system, (f'touch {temoin}',)
    with pytest.raises(ValueError, match='objet refusé'):
        list(lecture.vols(io.BytesIO(octets({1: Piege()}))))
    assert not temoin.exists()


def test_forme_inattendue_refusee():
    with pytest.raises(ValueError):
        list(lecture.vols(io.BytesIO(octets({1: np.zeros((50, 7), '<f2', order='F')}))))


def test_avion_pose_sur_un_aerodrome_plus_haut_n_est_pas_en_vol():
    a = vol(); a[-250:, V['AltMSL']] += 1500
    assert not regles.en_vol(a)[-150:].any() and regles.en_vol(a)[1000:2000].all()


def test_vitesse_perdue_en_croisiere_reste_du_vol():
    a = vol(); a[1200:1500, V['IAS']] = 0
    assert regles.en_vol(a)[1200:1500].all()


def test_vol_sain():
    r = regles.controler(vol())
    assert r['retard', 'VSpd'] == 0 and r['coherence_altitude', 'AltMSL'] < 60
    assert all(x < etude.FIXES[g] for (g, _), x in r.items() if g in etude.FIXES)


def test_coherence_tient_compte_du_retard_de_2_s():
    t = np.arange(900); a = np.zeros((900, 23)); alt = 3000 + 300 * np.sin(t / 15)
    a[:, V['AltMSL']] = alt; a[2:, V['VSpd']] = (np.gradient(alt) * 60)[:-2]
    assert np.abs(regles.ecart_altitude(a)[5:]).max() < 25          # sans le retard : environ 90 ft


@pytest.mark.parametrize('defaut,regle', [('trou', 'trou'), ('fige', 'fige'), ('pic', 'saut'), ('biais', 'saut'), ('unite', 'saut'), ('decalage_temps', 'retard')])
def test_chaque_defaut_fait_monter_sa_regle(defaut, regle):
    a = vol(); sain = regles.controler(a)
    for g in range(8):
        b, nom, s, e = defauts.injecter(a, defaut, np.random.default_rng(g))
        autres = np.delete(np.arange(23), V[nom])
        assert np.array_equal(a[:, autres], b[:, autres])          # un seul capteur touché
        assert np.array_equal(a[:s, V[nom]], b[:s, V[nom]]) and np.array_equal(a[e:, V[nom]], b[e:, V[nom]])
        assert regles.controler(b)[regle, nom] > 1.5 * sain[regle, nom] + 1e-9, nom


def test_derive_sans_marche_brusque():
    a = vol(); b, nom, s, e = defauts.injecter(a, 'derive', np.random.default_rng(0))
    d = np.abs(b[:, V[nom]] - a[:, V[nom]])
    assert d.max() == pytest.approx(defauts.BIAIS[nom], rel=.02) and np.abs(np.diff(d)).max() < defauts.BIAIS[nom] / 50


def test_injection_refusee_si_vol_trop_court():
    assert defauts.injecter(vol(n=1000)[:500], 'biais', np.random.default_rng(0)) is None


def test_decoupage_test_final_separe_et_blocs_entiers():
    for n in range(0, etude.MILIEU, etude.BLOC):
        assert len({etude.part(k) for k in range(n, n + etude.BLOC, 17)}) == 1
    assert {etude.part(n) for n in range(etude.MILIEU, etude.MILIEU + 5000, 37)} == {'test'}
    assert 'test' not in {etude.part(n) for n in range(0, etude.MILIEU, 37)}


def test_seuil_respecte_le_taux():
    g = np.random.default_rng(0); r = []
    for _ in range(300):
        s = etude.seuil([{'x': v} for v in g.normal(size=200)], .05); r.append((g.normal(size=500) > s).mean())
    assert .03 < np.mean(r) < .055


def test_echelle_90_99():
    x = np.random.default_rng(0).lognormal(size=5000); n = etude.normes([{('saut', 'IAS'): v} for v in x])
    z = lambda v: etude.par_capteur({('saut', 'IAS'): v}, n)['IAS']
    assert z(np.quantile(x, .9)) == pytest.approx(0, abs=.01) and z(np.quantile(x, .99)) == pytest.approx(1, abs=.01)
    assert etude.par_capteur({('trou', 'IAS'): 10}, n)['IAS'] == np.inf


@pytest.fixture(scope='module')
def appris():
    pytest.importorskip('torch')
    A = [vol(i) for i in range(10, 22)]; v = [modeles.reduire(a) for a in A]; k = [modeles.pas_en_vol(a, len(x)) for a, x in zip(A, v)]
    e = modeles.Echelle(v, k)
    return modeles.Lineaire().apprendre(v, k, e), modeles.Convolution(0, 16).apprendre(v, k, e, epoques=15, lot=8)


@pytest.mark.parametrize('i', [0, 1])
def test_la_prediction_d_un_capteur_ne_depend_pas_de_lui(appris, i):
    """Sinon un capteur faux se validerait lui-même."""
    m = appris[i]; v = modeles.reduire(vol(50)); r = m.residus(v)
    for n, nom in enumerate(modeles.CIBLES):
        j = modeles.ENTREES.index(nom); w = v.copy(); w[:, j] += 0.5 * m.ech.s[j]
        z0, z1 = m.ech(v)[0][:, j], m.ech(w)[0][:, j]
        assert np.allclose(z0 - r[:, n], z1 - m.residus(w)[:, n], atol=1e-4), nom


@pytest.mark.parametrize('i', [0, 1])
def test_modele_voit_une_derive_lente(appris, i):
    a = vol(60); b = a.copy(); b[1200:1700, V['E1 EGT2']] += 240 * np.clip(np.minimum(np.arange(500), np.arange(500)[::-1]) / 120, 0, 1)
    k = ('modele', 'E1 EGT2')
    assert modeles.surveiller(b, appris[i])[k] > 3 * modeles.surveiller(a, appris[i])[k]


def test_reduction_ignore_les_absences():
    a = vol(); a[1000:1003, V['IAS']] = np.nan; a[2000:2005, V['IAS']] = np.nan; v = modeles.reduire(a)
    j = modeles.CIBLES.index('IAS')
    assert np.isfinite(v[200, j]) and np.isnan(v[400, j]) and v.shape == (600, len(modeles.ENTREES))
