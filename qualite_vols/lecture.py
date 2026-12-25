"""Lire les vols réels du NGAFID (Zenodo 6624956, CC BY 4.0) sans exécuter le contenu du fichier pickle.

`pickle.load` peut lancer du code arbitraire. Ici, on parcourt seulement les instructions avec `pickletools`
et on ne garde que des tableaux de nombres de forme (secondes, 23). Tout autre objet arrête la lecture.
Le fichier de 2,9 Go est lu au fil de l'eau : il n'est jamais entier en mémoire ni sur le disque.
"""
import hashlib, pickletools, tarfile
import numpy as np

URL = 'https://zenodo.org/records/6624956/files/2days.tar.gz?download=1'
MD5 = '83d70602c5cda57bba3512035c8abab0'
VOIES = ['volt1', 'volt2', 'amp1', 'amp2', 'FQtyL', 'FQtyR', 'E1 FFlow', 'E1 OilT', 'E1 OilP', 'E1 RPM',
         'E1 CHT1', 'E1 CHT2', 'E1 CHT3', 'E1 CHT4', 'E1 EGT1', 'E1 EGT2', 'E1 EGT3', 'E1 EGT4',
         'OAT', 'IAS', 'VSpd', 'NormAc', 'AltMSL']
V = {n: i for i, n in enumerate(VOIES)}
AUTORISES = {'numpy.core.multiarray _reconstruct', 'numpy._core.multiarray _reconstruct', 'numpy ndarray', 'numpy dtype'}
NEUTRES = {'PROTO', 'EMPTY_DICT', 'BINPUT', 'LONG_BINPUT', 'BINGET', 'LONG_BINGET', 'MARK', 'TUPLE', 'TUPLE1', 'TUPLE2',
           'TUPLE3', 'REDUCE', 'BUILD', 'NONE', 'SHORT_BINBYTES', 'SETITEMS', 'STOP'}
ENTIERS = {'BININT', 'BININT1', 'BININT2'}


class Suivi:
    """Flux lu une seule fois, qui compte sa position (un tuyau ne sait pas la donner)."""
    def __init__(self, f):
        self.f, self.n = f, 0

    def read(self, k):
        b = self.f.read(k); self.n += len(b); return b

    def readline(self):
        b = self.f.readline(); self.n += len(b); return b

    def tell(self):
        return self.n


def vols(flux):
    """Produit (numéro de vol, tableau float16) dans l'ordre du fichier."""
    entiers, par_colonnes = [], None
    for op, arg, pos in pickletools.genops(Suivi(flux)):
        if op.name in ENTIERS:
            entiers.append(arg)
        elif op.name == 'GLOBAL':
            if arg not in AUTORISES:
                raise ValueError(f'objet refusé à la position {pos} : {arg}')
        elif op.name == 'BINUNICODE':
            if arg not in ('f2', '<'):
                raise ValueError(f'type inattendu à la position {pos} : {arg!r}')
        elif op.name == 'BINBYTES':
            # avant les octets : numéro du vol, 0 (reconstruct), 1 (version), lignes, colonnes, et pour le premier vol le dtype (3, -1, -1, 0)
            e = entiers[:-4] if entiers[-4:] == [3, -1, -1, 0] else entiers
            numero, zero, version, lignes, colonnes = e[-5:]
            if (zero, version, colonnes) != (0, 1, len(VOIES)) or len(arg) != 2 * lignes * colonnes:
                raise ValueError(f'tableau inattendu à la position {pos}')
            # le dernier booléen avant les octets dit si le tableau est rangé par colonnes : l'ignorer mélange les capteurs
            yield numero, np.frombuffer(arg, '<f2').reshape(lignes, colonnes, order='F' if par_colonnes else 'C')
            entiers, par_colonnes = [], None
        elif op.name in ('NEWTRUE', 'NEWFALSE'):
            par_colonnes = op.name == 'NEWTRUE'
        elif op.name not in NEUTRES:
            raise ValueError(f'instruction refusée à la position {pos} : {op.name}')


def md5(chemin):
    with open(chemin, 'rb') as f:
        return hashlib.file_digest(f, 'md5').hexdigest()


def extraire(archive, garder, sortie):
    """Garde les vols pour lesquels garder(numero) est vrai ; écrit un seul fichier .npz non compressé."""
    x, num = [], []
    with tarfile.open(archive, 'r|gz') as t:
        for m in t:
            if m.name.endswith('flight_data.pkl'):
                for n, a in vols(t.extractfile(m)):
                    if garder(n):
                        num.append(n); x.append(a.copy())
    np.savez(sortie, numero=np.array(num), longueur=np.array([len(a) for a in x]), mesures=np.concatenate(x))
    return len(num)


def charger(chemin):
    d = np.load(chemin)
    fins = np.cumsum(d['longueur']); m = d['mesures']
    return {int(n): m[f - l:f] for n, l, f in zip(d['numero'], d['longueur'], fins)}
