"""Référentiel commun : variables, unités, équipements, événements. Une seule définition pour tous les projets."""
EQUIPEMENTS = {'SOUFFLANTE': 'Soufflante', 'COMP_BP': 'Compresseur basse pression', 'COMP_HP': 'Compresseur haute pression',
               'TURB_BP': 'Turbine basse pression', 'EXPLOITATION': 'Conditions d’utilisation'}

# code : (colonne C-MAPSS, libellé, unité de la base, mini plausible, maxi plausible, équipement)
VARIABLES = {
    'altitude':   ('op1', 'Altitude', 'kft', -1, 45, 'EXPLOITATION'),
    'mach':       ('op2', 'Nombre de Mach', '1', -0.05, 0.95, 'EXPLOITATION'),
    'manette':    ('op3', 'Position de la manette des gaz', '%', 50, 105, 'EXPLOITATION'),
    'temp_bp':    ('s2', 'Température en sortie du compresseur basse pression', 'K', 270, 380, 'COMP_BP'),
    'temp_hp':    ('s3', 'Température en sortie du compresseur haute pression', 'K', 600, 980, 'COMP_HP'),
    'temp_turb':  ('s4', 'Température en sortie de la turbine basse pression', 'K', 500, 870, 'TURB_BP'),
    'pres_hp':    ('s7', 'Pression totale en sortie du compresseur haute pression', 'kPa', 800, 4200, 'COMP_HP'),
    'pres_stat':  ('s11', 'Pression statique en sortie du compresseur haute pression', 'kPa', 200, 360, 'COMP_HP'),
    'dilution':   ('s15', 'Taux de dilution', '1', 7, 12, 'SOUFFLANTE'),
}
# conversions vers l'unité de la base
CONVERSIONS = {('degR', 'K'): lambda v: v * 5 / 9, ('psia', 'kPa'): lambda v: v * 6.894757293168}
UNITE_CMAPSS = {'K': 'degR', 'kPa': 'psia'}      # unités d'origine du jeu NASA

SURVEILLEES = ['temp_bp', 'temp_hp', 'temp_turb', 'pres_hp', 'pres_stat', 'dilution']
EVENEMENTS = {'DERIVE_' + v.upper(): ('Dérive : ' + VARIABLES[v][1].lower(), VARIABLES[v][5]) for v in SURVEILLEES}

# ancien vocabulaire (exports de version 1) vers le vocabulaire de la base
ALIAS_V1 = {'ALT': 'altitude', 'MACH': 'mach', 'TRA': 'manette', 'T24': 'temp_bp', 'T30': 'temp_hp', 'T50': 'temp_turb',
            'P30': 'pres_hp', 'Ps30': 'pres_stat', 'BPR': 'dilution'}


def convertir(valeur, origine, cible):
    """Renvoie la valeur dans l'unité cible, ou None si l'unité d'origine est inconnue."""
    if origine == cible:
        return valeur
    f = CONVERSIONS.get((origine, cible))
    return None if f is None else f(valeur)
