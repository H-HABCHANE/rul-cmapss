import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rul


def faux_moteurs(n=3, cycles=40):
    lignes = []
    for u in range(1, n + 1):
        for c in range(1, cycles + u + 1):
            lignes.append([u, c, (u % 2) * 20.0, 0.7 * (u % 2), 100.0] + list(np.random.default_rng(u * 1000 + c).normal(size=21)))
    return pd.DataFrame(lignes, columns=rul.COLS)


def test_cible_nulle_au_dernier_cycle_et_plafonnee():
    df = faux_moteurs(cycles=200)
    y = rul.cible(df)
    assert (y[df.groupby('unit')['cycle'].transform('max') == df['cycle']] == 0).all()
    assert y.max() == rul.RUL_MAX


def test_score_nasa_penalise_davantage_le_retard():
    y = np.array([50.0])
    assert rul.score_nasa(y, y + 10) > rul.score_nasa(y, y - 10)
    assert rul.score_nasa(y, y) == 0


def test_historique_sans_melange_entre_moteurs():
    df = faux_moteurs()
    capteurs = rul.COLS[5:]
    x = rul.Pretraitement(capteurs, par_condition=True, historique=True, n_cond=2).fit(df).transform(df)
    assert len(x) == len(df) and not x.isna().any().any()
    # la moyenne glissante du 1er cycle d'un moteur ne dépend que de ce cycle
    pre = rul.Pretraitement(capteurs, True, False, n_cond=2).fit(df)
    brut = pre.transform(df)
    debut = df.groupby('unit').head(1).index
    assert np.allclose(x.loc[debut, 's1_moy'], brut.loc[debut, 's1'])
