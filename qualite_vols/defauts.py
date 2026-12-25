"""Défauts injectés dans des vols réels, pour mesurer ce que chaque contrôle retrouve. Un seul défaut par vol, pendant la phase de vol."""
import numpy as np
from .lecture import V
from .regles import coeur, en_vol

# défaut -> capteurs touchés, avec l'amplitude dans l'unité du capteur
BIAIS = {'IAS': 25, 'E1 OilP': 24, 'E1 OilT': 50, 'E1 CHT1': 100, 'E1 EGT2': 240, 'E1 FFlow': 4, 'E1 RPM': 300, 'OAT': 12}
CAS = {'trou': list(BIAIS), 'pic': list(BIAIS), 'fige': ['IAS', 'AltMSL', 'E1 RPM', 'E1 OilT', 'E1 EGT2', 'E1 CHT1'],
       'biais': list(BIAIS), 'derive': list(BIAIS), 'decalage_temps': ['VSpd', 'AltMSL'], 'unite': ['OAT', 'AltMSL', 'E1 OilT']}


def injecter(a, defaut, rng, duree=300):
    """Copie du vol avec un défaut ; renvoie (vol, capteur, début, fin) ou None si le vol est trop court."""
    m = coeur(en_vol(a)); departs = np.flatnonzero(np.convolve(m, np.ones(duree), 'valid') == duree)
    if not len(departs):
        return None
    b = a.copy(); nom = str(rng.choice(CAS[defaut])); j = V[nom]
    s = int(rng.choice(departs)); t = slice(s, s + duree)
    if np.isfinite(b[t, j]).mean() < 0.9:
        return None
    signe = rng.choice([-1, 1]); amp = BIAIS.get(nom, 0)
    if defaut == 'trou':
        t = slice(s, s + 45); b[t, j] = np.nan
    elif defaut == 'pic':
        t = slice(s, s + 1); b[t, j] += signe * 2 * amp
    elif defaut == 'fige':
        b[t, j] = b[s, j]
    elif defaut == 'biais':
        b[t, j] += signe * amp
    elif defaut == 'derive':
        b[t, j] += signe * amp * np.clip(np.minimum(np.arange(duree), np.arange(duree)[::-1]) / 120, 0, 1)      # 2 min de montée, 2 min de retour
    elif defaut == 'decalage_temps':      # tout le vol : horloge d'une voie décalée de 8 s
        t = slice(0, len(b)); b[8:, j] = a[:-8, j]
    elif defaut == 'unite':
        x = b[t, j]
        b[t, j] = x * 0.3048 if nom == 'AltMSL' else (x * 1.8 + 32 if nom == 'OAT' else (x - 32) / 1.8)
    return b, nom, t.start, t.stop
