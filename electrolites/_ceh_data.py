"""CEH-v2 scalar and basis parameters from the verified tblite 0.8 archive."""
from functools import lru_cache
import re

import numpy as np

from . import gfn_data


def _block(source, name):
    return source.partition(':: '+name+'(')[2].partition('[')[2].partition(']')[0]


@lru_cache(maxsize=1)
def _parameters(path):
    files = gfn_data._tables(path)
    text = re.sub(r'!.*', '', files['src/tblite/ceh/ceh.f90'])
    table = {}
    for name in ('nshell', 'ang_shell', 'principal_quantum_number', 'number_of_primitives'):
        values = re.findall(r'\d+', _block(text, name))
        table[name] = np.asarray(values, int).reshape(103, -1)
    for name in ('reference_occ', 'slater_exponent', 'p_ceh_selfenergy', 'p_ceh_kcn',
                 'p_ceh_kcn_en', 'p_ceh_h0k', 'p_ceh_en_to_q', 'p_ceh_hubbard',
                 'p_ceh_hubbard_derivs', 'ceh_cov_radii', 'pauling_en_ceh'):
        table[name] = gfn_data._numbers(_block(text, name)).reshape(103, -1)
    table['ceh_cov_radii'] *= .5
    table['pauling_en_ceh'] /= 3.98
    table['kll'] = gfn_data._numbers(_block(text, 'kll')).reshape(4)
    sto = files['src/tblite/basis/slater.f90']
    for key in ('pAlpha6', 'pCoeff6'):
        table[key] = np.vstack([gfn_data._numbers(_block(sto, key+suffix)).reshape(-1, 6)
                                for suffix in ('', 's', 'p')])
    return table


def parameters():
    return _parameters(gfn_data.archive_path())


def basis(z, table):
    """Spherical STO-6G contractions ordered by increasing l."""
    i = z-1
    rows = []
    for l in range(table['nshell'][i, 0]):
        n = table['principal_quantum_number'][i, l]
        if table['ang_shell'][i, l] != l or table['number_of_primitives'][i, l] != 6:
            raise ValueError(f'unexpected CEH shell for element {z}')
        row = (0, 4, 7)[l]+n-1 if n != 6 else -2+l
        alpha = table['pAlpha6'][row]*table['slater_exponent'][i, l]**2
        coeff = table['pCoeff6'][row]
        rows.append([l, *np.stack((alpha, coeff), axis=1).tolist()])
    return rows
