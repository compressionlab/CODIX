"""Fixed configurations for the manuscript. No parameter search is performed."""
from experiments import CM, MODES

NAMES = ('CM', 'CMDM1', 'CMDM1CR', 'CMDIS', 'CMDISCR')
CONVENTIONAL = ['-lr', '0', '--hash-cache-mb', '128', '--hash-cache-ways', '4']
NEURAL = ['-lr', '0.03', '--nn-mode', 'bayes', '-hs', '40', '-hs2', '0',
          '--nn-features', 'full', '--lr-mode', 'constant',
          '--hash-cache-mb', '128', '--hash-cache-ways', '4']
COMMON = {'conventional': CONVENTIONAL, 'neural': NEURAL}
PARAMETERS = {
    'conventional': {1: '64:0.01:0.98:0.95', 2: '256:0.01:0.95:0.95', 3: '64:0.01:0.8:0.95'},
    'neural': {1: '256:0.1:0.995:0.8', 3: '1024:0.05:0.9:0.98'},
}

def model_options(mixing, name, phase='main'):
    if mixing not in COMMON or name not in NAMES:
        raise ValueError(f'Unknown mixing/configuration: {mixing}/{name}')
    if phase == 'short':
        return MODES[name].copy()
    if phase != 'main':
        raise ValueError(f'Unknown phase: {phase}')
    if name == 'CM':
        return CM.copy()
    pars = PARAMETERS[mixing]
    orders = (1,) if name.startswith('CMDM1') else tuple(pars)
    opts = CM + [v for q in orders for v in (f'-dm{q}', pars[q])]
    if name.endswith('CR'):
        opts += ['--dm-specialists', '4']
    return opts


def command_options(mixing, name, phase='main'):
    return COMMON[mixing] + model_options(mixing, name, phase)
