"""Prédiction de la durée de vie restante (RUL) de turboréacteurs, jeu public NASA C-MAPSS.

Question : à partir des capteurs et des conditions d'utilisation, combien de cycles reste-t-il avant la panne ?
On mesure chaque amélioration (normalisation par condition, historique) sur 3 modèles, la précision
par condition d'utilisation et par phase de vie, l'importance des variables, et la généralisation
à un autre jeu (FD001). Usage : python rul.py  ->  results/rul.json
"""
import json, os, time
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

ICI = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ICI, 'data_brutes')
COLS = ['unit', 'cycle', 'op1', 'op2', 'op3'] + ['s%d' % i for i in range(1, 22)]
OPS = ['op1', 'op2', 'op3']
RUL_MAX = 125          # plafond classique : en début de vie, la dégradation n'est pas encore visible
FENETRE = 10           # historique utilisé : 10 derniers cycles
SEED = 0


def lire(nom):
    return pd.read_csv(os.path.join(D, nom + '.txt'), sep=r'\s+', header=None, names=COLS)


def cible(df):
    fin = df.groupby('unit')['cycle'].transform('max')
    return np.minimum(fin - df['cycle'], RUL_MAX)


class Pretraitement:
    """Conditions d'utilisation par k-means sur les réglages ; capteurs centrés-réduits par condition."""
    def __init__(self, capteurs, par_condition, historique, n_cond=6):
        self.capteurs, self.par_condition, self.historique, self.n_cond = capteurs, par_condition, historique, n_cond

    def fit(self, df):
        self.km = KMeans(n_clusters=self.n_cond, n_init=10, random_state=SEED).fit(df[OPS].round(2))
        c = self.condition(df)
        g = df[self.capteurs].groupby(c) if self.par_condition else df[self.capteurs].groupby(np.zeros(len(df)))
        self.moy, self.ect = g.mean(), g.std().replace(0, 1).fillna(1)
        return self

    def condition(self, df):
        return self.km.predict(df[OPS].round(2))

    def transform(self, df):
        c = self.condition(df) if self.par_condition else np.zeros(len(df), int)
        x = (df[self.capteurs].values - self.moy.loc[c].values) / self.ect.loc[c].values
        x = pd.DataFrame(x, columns=self.capteurs, index=df.index)
        if self.historique:
            g = x.groupby(df['unit'])
            m = g.rolling(FENETRE, min_periods=1).mean().reset_index(level=0, drop=True)
            pente = (m - m.groupby(df['unit']).shift(FENETRE).bfill()) / FENETRE
            x = pd.concat([m.add_suffix('_moy'), pente.add_suffix('_pente')], axis=1)
        if not self.par_condition:
            x = pd.concat([x, df[OPS]], axis=1)
        x['condition'] = self.condition(df)
        return x


def modeles():
    return {
        'Ridge (linéaire)': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        'XGBoost': XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=8, random_state=SEED),
        'Réseau de neurones (MLP)': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300,
                                                  early_stopping=True, random_state=SEED)),
    }


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def score_nasa(y, p):
    """Score asymétrique du challenge PHM08 : prédire trop tard (panne non anticipée) coûte plus cher."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def derniers(df):
    return df.groupby('unit').tail(1)


def evaluer(train, test, rul_test, capteurs, par_condition, historique, nom_modele=None, n_cond=6):
    pre = Pretraitement(capteurs, par_condition, historique, n_cond).fit(train)
    xtr, ytr = pre.transform(train), cible(train)
    xte_tout = pre.transform(test)
    xte = xte_tout.loc[derniers(test).index]
    yte = np.minimum(rul_test, RUL_MAX)
    sortie = {}
    for nom, m in modeles().items():
        if nom_modele and nom != nom_modele:
            continue
        # validation croisée groupée par moteur (aucun moteur à la fois en entraînement et en validation)
        cv = [rmse(ytr.iloc[v], m.fit(xtr.iloc[a], ytr.iloc[a]).predict(xtr.iloc[v]))
              for a, v in GroupKFold(5).split(xtr, ytr, train['unit'])]
        t0 = time.perf_counter(); m.fit(xtr, ytr); duree = time.perf_counter() - t0
        p = np.clip(m.predict(xte), 0, RUL_MAX)
        sortie[nom] = dict(rmse_cv=round(float(np.mean(cv)), 2), rmse_test=round(rmse(yte, p), 2),
                           score_nasa=round(score_nasa(yte, p)), entrainement_s=round(duree, 1))
        retenu = m
    return sortie, pre, retenu, xtr, ytr, xte, yte


def main():
    tr2, te2 = lire('train_FD002'), lire('test_FD002')
    rul2 = np.loadtxt(os.path.join(D, 'RUL_FD002.txt'))
    tr1, te1 = lire('train_FD001'), lire('test_FD001')
    rul1 = np.loadtxt(os.path.join(D, 'RUL_FD001.txt'))
    capteurs = [c for c in COLS[5:] if tr2[c].std() > 1e-6]

    res = dict(jeu='NASA C-MAPSS FD002 : 260 moteurs en entraînement, 259 en test, 6 conditions d utilisation',
               n_capteurs=len(capteurs), rul_max=RUL_MAX, fenetre=FENETRE)
    ref = np.full(len(rul2), np.mean(cible(tr2)))
    res['reference_moyenne'] = dict(rmse_test=round(rmse(np.minimum(rul2, RUL_MAX), ref), 2))

    etapes = {}
    for nom, pc, hist in [('1. capteurs bruts + réglages', False, False),
                          ('2. normalisés par condition', True, False),
                          ('3. normalisés par condition + historique 10 cycles', True, True)]:
        etapes[nom] = evaluer(tr2, te2, rul2, capteurs, pc, hist)[0]
        print(nom, json.dumps(etapes[nom], ensure_ascii=False))
    res['etapes'] = etapes

    # modèle retenu : étape 3, XGBoost
    _, pre, m, xtr, ytr, xte, yte = evaluer(tr2, te2, rul2, capteurs, True, True, 'XGBoost')
    p = np.clip(m.predict(xte), 0, RUL_MAX)
    cond = xte['condition'].values
    res['par_condition'] = {str(int(c)): dict(n=int((cond == c).sum()), rmse=round(rmse(yte[cond == c], p[cond == c]), 2))
                            for c in sorted(set(cond))}
    phases = {'fin de vie (RUL <= 30)': yte <= 30, 'milieu (30 < RUL < 125)': (yte > 30) & (yte < RUL_MAX), 'début (RUL = 125)': yte >= RUL_MAX}
    res['par_phase'] = {k: dict(n=int(v.sum()), rmse=round(rmse(yte[v], p[v]), 2), biais=round(float(np.mean(p[v] - yte[v])), 2))
                        for k, v in phases.items() if v.sum()}
    pi = permutation_importance(m, xte, yte, n_repeats=10, random_state=SEED, scoring='neg_root_mean_squared_error')
    imp = pd.Series(pi.importances_mean, index=xte.columns).sort_values(ascending=False)
    res['importance_permutation_top8'] = {k: round(float(v), 2) for k, v in imp.head(8).items()}

    # généralisation : modèle FD002 appliqué au jeu FD001 (une seule condition, jamais vu)
    xte1 = pre.transform(te1).loc[derniers(te1).index]
    p1 = np.clip(m.predict(xte1), 0, RUL_MAX)
    res['generalisation_FD001'] = dict(rmse=round(rmse(np.minimum(rul1, RUL_MAX), p1), 2))
    own = evaluer(tr1, te1, rul1, [c for c in capteurs if tr1[c].std() > 1e-6], True, True, 'XGBoost', n_cond=1)[0]['XGBoost']
    res['FD001_modele_dedie'] = own

    os.makedirs(os.path.join(ICI, 'results'), exist_ok=True)
    json.dump(res, open(os.path.join(ICI, 'results', 'rul.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ['reference_moyenne', 'par_condition', 'par_phase', 'importance_permutation_top8',
                                          'generalisation_FD001', 'FD001_modele_dedie']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
