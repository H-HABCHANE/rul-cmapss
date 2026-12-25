"""Capteur virtuel : prédire chaque capteur à partir des AUTRES, puis surveiller l'écart. Deux versions, comparées à armes égales :
une régression linéaire et un petit réseau de convolution 1D (PyTorch). Aucune étiquette de défaut n'est utilisée."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from .lecture import V, VOIES
from .regles import SUIVIES, coeur, en_vol

PAS = 5                                       # moyenne sur 5 s
CIBLES = [n for n in SUIVIES if n not in ('volt1',)]
ENTREES = CIBLES + ['dAlt']                    # l'altitude entre aussi par sa variation
C = [ENTREES.index(n) for n in CIBLES]
LIES = {'AltMSL': ['dAlt'], 'VSpd': []}        # ne jamais donner au modèle une copie de ce qu'il doit prédire


def reduire(a):
    """Vol -> (pas de 5 s, entrées) ; NaN là où la mesure manque."""
    n = len(a) // PAS
    b = a[:n * PAS, [V[x] for x in CIBLES]].reshape(n, PAS, -1)
    ok = np.isfinite(b); k = ok.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.where(k > 0, np.where(ok, b, 0).sum(1) / k, np.nan)
    d = np.gradient(m[:, CIBLES.index('AltMSL')]) * 60 / PAS if n > 1 else np.zeros(n)
    return np.column_stack([m, d]).astype(np.float32)


def pas_en_vol(a, n):
    return en_vol(a)[:n * PAS].reshape(-1, PAS).mean(1) > 0.5


class Echelle:
    """Centre et échelle calculés EN VOL : avec le roulage, le modèle apprendrait surtout à distinguer le sol du vol."""
    def __init__(self, vols, masques):
        x = np.concatenate([v[k] for v, k in zip(vols, masques)]); self.m, self.s = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6

    def __call__(self, x):
        z = np.clip((x - self.m) / self.s, -8, 8)
        return np.nan_to_num(z, nan=0.0).astype(np.float32), np.isfinite(x).astype(np.float32)


def cachees(j):
    return [j] + [ENTREES.index(n) for n in LIES.get(ENTREES[j], [])]


class Lineaire:
    """Régression ridge sur l'instant présent et les moyennes centrées sur 30 s et 2 min."""
    def _x(self, z):
        return np.concatenate([z, uniform_filter1d(z, 7, axis=0, mode='nearest'), uniform_filter1d(z, 25, axis=0, mode='nearest')], 1)

    def apprendre(self, vols, masques, ech):
        self.ech = ech; Z = [ech(v) for v in vols]
        X = np.concatenate([self._x(z)[k] for (z, _), k in zip(Z, masques)])
        Y = np.concatenate([z[k] for (z, _), k in zip(Z, masques)]); M = np.concatenate([m[k] for (_, m), k in zip(Z, masques)]); p = Y.shape[1]
        self.w = {}
        for j in C:
            g = np.setdiff1d(np.arange(3 * p), [k + d * p for k in cachees(j) for d in range(3)]); l = M[:, j] > 0
            A = np.column_stack([X[l][:, g], np.ones(l.sum())])
            self.w[j] = g, np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ Y[l, j])
        return self

    def residus(self, v):
        z, m = self.ech(v); X = self._x(z)
        return np.column_stack([np.where(m[:, j] > 0, z[:, j] - X[:, g] @ w[:-1] - w[-1], np.nan) for j, (g, w) in self.w.items()])


class Convolution:
    """Le capteur à prédire est masqué en entrée ; un même réseau sert pour tous les capteurs."""
    T = 96                                     # fenêtres de 8 min

    def __init__(self, graine=0, canaux=48):
        import torch
        torch.manual_seed(graine); self.graine = graine
        nn, p = torch.nn, len(ENTREES)
        couches, e = [], 2 * p
        for d in (1, 2, 4, 8):
            couches += [nn.Conv1d(e, canaux, 5, padding=2 * d, dilation=d), nn.GELU()]; e = canaux
        self.net = nn.Sequential(*couches, nn.Conv1d(canaux, p, 1))

    def apprendre(self, vols, masques, ech, epoques=12, lot=128):
        import torch as t
        self.ech = ech; rng = np.random.default_rng(self.graine)
        z, m, vol = [], [], []
        for v, k in zip(vols, masques):
            a, b = ech(v)
            for s in range(0, len(a) - self.T + 1, self.T):
                if k[s:s + self.T].mean() < 0.5:
                    continue
                vol.append(k[s:s + self.T].astype(np.float32)); z.append(a[s:s + self.T].T); m.append(b[s:s + self.T].T)
        z, m, vol = t.tensor(np.stack(z)), t.tensor(np.stack(m)), t.tensor(np.stack(vol))
        opt = t.optim.AdamW(self.net.parameters(), 2e-3); pas = epoques * (len(z) // lot)
        plan = t.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=pas); self.net.train()
        for _ in range(epoques):
            o = rng.permutation(len(z))
            for k in range(len(z) // lot):
                i = o[k * lot:(k + 1) * lot]; x, vu = z[i].clone(), m[i].clone(); cible, pres = z[i], m[i]
                j = rng.choice(C, len(i)); poids = t.zeros_like(x)
                for n, q in enumerate(j):
                    poids[n, q] = pres[n, q] * vol[i[n]]
                    for c in cachees(q):
                        x[n, c] = 0; vu[n, c] = 0
                e = self.net(t.cat([x, vu], 1)) - cible
                perte = (t.nn.functional.huber_loss(e, t.zeros_like(e), reduction='none') * poids).sum() / poids.sum().clamp(min=1)
                opt.zero_grad(); perte.backward(); opt.step(); plan.step()
        self.net.eval(); return self

    def residus(self, v):
        import torch as t
        t.set_num_threads(1); z, m = self.ech(v)
        x = t.tensor(z.T)[None].repeat(len(C), 1, 1); vu = t.tensor(m.T)[None].repeat(len(C), 1, 1)
        for n, j in enumerate(C):
            for c in cachees(j):
                x[n, c] = 0; vu[n, c] = 0
        with t.no_grad():
            s = self.net(t.cat([x, vu], 1)).numpy()
        return np.column_stack([np.where(m[:, j] > 0, z[:, j] - s[n, j], np.nan) for n, j in enumerate(C)])


def surveiller(a, modele):
    """{('modele', capteur): plus grand écart durable, en vol}. Médiane sur 3 min, une fois retiré l'écart habituel du vol :
    chaque avion a ses propres décalages. Contrepartie : un biais présent du début à la fin du vol n'est pas vu."""
    v = reduire(a); m = coeur(en_vol(a))[:len(v) * PAS].reshape(-1, PAS).all(1)
    if m.sum() < 60:
        return {}
    e = modele.residus(v)[m]; r = {}
    for n, x in zip(CIBLES, e.T):
        if np.isfinite(x).mean() > 0.5:
            x = np.nan_to_num(x - np.nanmedian(x)); r['modele', n] = float(np.abs(median_filter(x, 36, mode='nearest')).max())
    return r
