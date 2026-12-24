"""Jeux d'apprentissage tirés de la base, et cas pilote de détection d'anomalies."""
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from . import referentiel as R
from .generer import regime

FIN_DE_VIE = 30          # cycles


def table(con):
    """Une ligne par occurrence. Seuls les instants antérieurs ou égaux à l'événement sont utilisés (pas de fuite du futur)."""
    m = pd.read_sql('''SELECT v.projet, v.unite, v.occurrence, v.horodatage_utc, v.evenement, v.contexte, v.decalage, v.variable,
                       CASE WHEN v.qualite='ok' THEN v.valeur END valeur FROM v_mesure v WHERE v.type='film' AND v.decalage<=0''', con)
    m = m[m['contexte'] == m.groupby('occurrence')['contexte'].transform('min')]
    x = m.pivot(index=['projet', 'unite', 'occurrence', 'horodatage_utc', 'evenement', 'decalage'], columns='variable', values='valeur').reset_index()
    x = x[x['altitude'].notna()].copy()             # sans altitude, le régime est inconnu : instant écarté
    x['regime'] = regime(x['altitude'].values)
    x['date'] = pd.to_datetime(x['horodatage_utc'], format='ISO8601')
    ms = pd.read_sql('SELECT code unite, mise_en_service FROM unite', con)
    x = x.merge(ms, on='unite')
    x['age_j'] = (x['date'] - pd.to_datetime(x['mise_en_service'], format='ISO8601')).dt.total_seconds() / 86400
    return x


def variables(x, unites_ref):
    """Moyenne et tendance du film, après centrage par régime appris sur le début de vie des seules machines d'apprentissage."""
    ref = x[x['unite'].isin(unites_ref) & (x['age_j'] <= x[x['unite'].isin(unites_ref)]['age_j'].quantile(0.3))]
    g = ref.groupby('regime')[R.SURVEILLEES]
    moy, ect = g.mean(), g.std()
    z = x.copy()
    z[R.SURVEILLEES] = (x[R.SURVEILLEES].values - moy.reindex(x['regime']).values) / ect.reindex(x['regime']).values
    g = z.groupby('occurrence')
    f = g[R.SURVEILLEES].mean().add_suffix('_moy')
    tot = z.assign(moitie=np.where(z['decalage'] >= -2, 'fin', 'deb')).groupby(['occurrence', 'moitie'])[R.SURVEILLEES].mean().unstack()
    for v in R.SURVEILLEES:
        f[v + '_pente'] = tot[(v, 'fin')] - tot[(v, 'deb')]
    f['manquantes'] = x.set_index('occurrence')[R.SURVEILLEES].isna().groupby(level=0).mean().mean(axis=1)
    info = g[['projet', 'unite', 'date', 'age_j']].first()
    # activité récente de la machine : nombre d'événements sur les 7 jours précédents (passé seulement)
    s = info.sort_values(['unite', 'date'])
    f['evts_7j'] = pd.concat([pd.Series([((d - q['date']) < pd.Timedelta(days=7)).loc[q['date'] <= d].sum() for d in q['date']], index=q.index)
                              for _, q in s.groupby('unite')])
    return f, info


def scores(y, s):
    return dict(auc=round(float(roc_auc_score(y, s)), 3), precision_moyenne=round(float(average_precision_score(y, s)), 3))


def sans_etiquette(f, info, app, test):
    """Appris sur le début de vie des machines d'apprentissage, sans aucune date de panne."""
    cols = [c for c in f if c.endswith(('_moy', '_pente'))]
    jeune = info['age_j'] <= info.loc[app, 'age_j'].quantile(0.3)
    a = f.loc[app & jeune, cols]; med = a.median(); a = a.fillna(med); t = f.loc[test, cols].fillna(med)
    lw = LedoitWolf().fit(a)
    return {'Isolation Forest': -IsolationForest(n_estimators=300, random_state=0).fit(a).score_samples(t), 'Distance de Mahalanobis': lw.mahalanobis(t)}


def pilote(con, reste, plis=5):
    """reste : cycles restants par occurrence (vérité C-MAPSS), utilisé pour évaluer et pour le modèle supervisé."""
    x = table(con)
    x = x[x['projet'] == 'FD002']
    occ = x.groupby('occurrence')['unite'].first()
    y = (reste.reindex(occ.index) <= FIN_DE_VIE).astype(int)
    res, hors = dict(occurrences=len(occ), machines=int(occ.nunique()), part_fin_de_vie=round(float(y.mean()), 3)), {}
    clf = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=0)
    for app, test in GroupKFold(plis).split(occ, y, occ):
        f, info = variables(x, set(occ.iloc[app]))
        f, info = f.reindex(occ.index), info.reindex(occ.index)
        ma, mt = np.isin(np.arange(len(occ)), app), np.isin(np.arange(len(occ)), test)
        s = sans_etiquette(f, info, ma, mt)
        s['Âge de la machine seul'] = info['age_j'].values[mt]
        s['Nombre d’événements sur 7 jours'] = f['evts_7j'].values[mt]
        s['Supervisé, machines séparées'] = clf().fit(f[ma], y[ma]).predict_proba(f[mt])[:, 1]
        for k, v in s.items():
            hors.setdefault(k, np.zeros(len(occ)))[test] = v
    # le découpage à ne pas faire : les occurrences d'une même machine des deux côtés
    f, _ = variables(x, set(occ)); f = f.reindex(occ.index); p = np.zeros(len(occ))
    for a, t in KFold(plis, shuffle=True, random_state=0).split(f):
        p[t] = clf().fit(f.iloc[a], y.iloc[a]).predict_proba(f.iloc[t])[:, 1]
    hors['Supervisé, machines mélangées (fuite)'] = p
    res['resultats'] = {k: scores(y, v) for k, v in hors.items()}
    # intervalle à 95 % en rééchantillonnant les machines, pas les occurrences
    rng, u = np.random.default_rng(0), occ.unique(); idx = {k: np.flatnonzero(occ.values == k) for k in u}
    tirages = [np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(300)]
    for k, v in hors.items():
        b = [roc_auc_score(y.values[i], v[i]) for i in tirages]
        res['resultats'][k]['auc_ic95'] = [round(float(q), 3) for q in np.percentile(b, [2.5, 97.5])]
    d = [roc_auc_score(y.values[i], hors['Supervisé, machines mélangées (fuite)'][i]) - roc_auc_score(y.values[i], hors['Supervisé, machines séparées'][i]) for i in tirages]
    res['optimisme_du_melange'] = dict(ecart_auc=round(float(np.mean(d)), 3), ic95=[round(float(q), 3) for q in np.percentile(d, [2.5, 97.5])])
    return res
