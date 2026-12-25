"""Contrôles physiques d'un vol. Chaque règle donne, par capteur, une mesure continue : plus elle est grande, plus c'est suspect.
Les seuils ne sont pas choisis à la main : ils sont réglés sur des vols réels mis de côté (voir etude.py)."""
import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
from .lecture import V, VOIES

SUIVIES = ['volt1', 'E1 FFlow', 'E1 OilT', 'E1 OilP', 'E1 RPM', 'E1 CHT1', 'E1 EGT1', 'E1 EGT2', 'E1 EGT3', 'E1 EGT4',
           'OAT', 'IAS', 'VSpd', 'AltMSL']
# Bornes d'invraisemblance, pas limites de pilotage : une descente rapide n'est pas un défaut de données (unités de l'enregistreur : V, gal/h, °F moteur, psi, tr/min, °C air, kt, ft/min, ft)
BORNES = {'volt1': (18, 32), 'E1 FFlow': (0, 25), 'E1 OilT': (-40, 260), 'E1 OilP': (0, 120), 'E1 RPM': (0, 2900), 'E1 CHT1': (-40, 510),
          'E1 EGT1': (-40, 1750), 'E1 EGT2': (-40, 1750), 'E1 EGT3': (-40, 1750), 'E1 EGT4': (-40, 1750), 'OAT': (-45, 50),
          'IAS': (-5, 220), 'VSpd': (-12000, 8000), 'AltMSL': (-1500, 14500)}
RETARD = 2      # la vitesse verticale suit l'altitude de 2 s dans les vols réels
F = 60          # fenêtre de cohérence, en secondes


def en_vol(a):
    """Secondes de vol : vitesse OU régime moteur, pour ne pas dépendre d'un seul capteur.
    L'altitude ne convient pas : un avion posé sur un aérodrome plus haut que son départ paraîtrait en vol avec une vitesse nulle."""
    with np.errstate(invalid='ignore'):
        m = (a[:, V['IAS']] > 45) | (a[:, V['E1 RPM']] > 1900)
    return median_filter(m.astype(np.uint8), 121, mode='nearest').astype(bool)      # ignore les changements de moins d'une minute


def coeur(m, marge=60):
    """Retire la première et la dernière minute de chaque phase de vol : décollage et atterrissage bougent trop vite."""
    return minimum_filter1d(m.astype(np.uint8), 2 * marge + 1, mode='constant').astype(bool)


def plus_longue(m):
    """Longueur de la plus longue suite de vrais."""
    b = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    return int((b[1::2] - b[::2]).max()) if len(b) else 0


def boucher(x):
    ok = np.isfinite(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]) if ok.any() else np.zeros(len(x))


def ecart_altitude(a):
    """Écart (ft) entre la variation d'altitude sur une minute et l'intégrale de la vitesse verticale."""
    alt, vs = boucher(a[:, V['AltMSL']]), boucher(a[:, V['VSpd']])
    cumul = np.r_[0, np.cumsum(vs / 60)]
    n = len(alt) - F - RETARD
    if n < 1:
        return np.zeros(1)
    return (alt[F:F + n] - alt[:n]) - (cumul[F + RETARD:F + RETARD + n] - cumul[RETARD:RETARD + n])


def retard_vario(a):
    """Retard (s) de la vitesse verticale sur la dérivée de l'altitude, par corrélation croisée."""
    alt, vs = boucher(a[:, V['AltMSL']]), boucher(a[:, V['VSpd']])
    d = uniform_filter1d(np.gradient(alt) * 60, 9)
    v = uniform_filter1d(vs, 9)
    d, v = d - d.mean(), v - v.mean()
    if d.std() < 30 or v.std() < 30:
        return RETARD
    L = 30
    c = [np.dot(d[L:-L], v[L + k:len(v) - L + k]) for k in range(-L, L + 1)]
    return int(np.argmax(c)) - L


def controler(a):
    """{(règle, capteur): mesure} pour un vol (tableau secondes x 23)."""
    m = coeur(en_vol(a)); r = {}
    if m.sum() < 300:
        return r
    v = a[m]; suite = np.diff(np.flatnonzero(m)) == 1      # ne pas comparer la fin d'un vol au début du suivant
    for nom in SUIVIES:
        x = v[:, V[nom]]; ok = np.isfinite(x)
        r['trou', nom] = plus_longue(~ok)
        if ok.sum() < 60:
            continue
        b, h = BORNES[nom]
        r['hors_bornes', nom] = float(((x[ok] < b) | (x[ok] > h)).sum())
        y = boucher(x)
        r['fige', nom] = plus_longue((np.diff(y) == 0) & suite)
        r['saut', nom] = float(np.abs(np.diff(y))[suite].max())
    e = np.abs(ecart_altitude(a)); e = float(e[m[:len(e)]].max(initial=0)); d = abs(retard_vario(a) - RETARD)
    for nom in ('AltMSL', 'VSpd'):
        r['coherence_altitude', nom], r['retard', nom] = e, float(d)
    return r
