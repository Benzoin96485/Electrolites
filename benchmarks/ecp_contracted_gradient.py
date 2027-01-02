"""Minimal scalar-ECP derivative check. Only NumPy and PySCF are required.

    python benchmarks/ecp_contracted_gradient.py

No SCF or molecular charge model enters this one matrix element.
"""
import math

import numpy as np
from pyscf import gto


def molecule(radius):
    return gto.M(atom=[('Xe', (0., 0., 0.)), ('H', (0., 0., radius)), ('H', (0., 0., -radius))],
                 unit='Bohr', basis={'Xe': [[0, [1., 1.]]], 'H': [[0, [2., 1.], [.3, .5]]]},
                 ecp={'Xe': 'def2-svp'}, verbose=0, parse_arg=False)


def check(mol, h=1e-4):
    """Differentiate <H(+R) | V_Xe | H(-R)> by moving the first H alone."""
    xyz = mol.atom_coords()
    step = np.zeros_like(xyz)
    step[1, 2] = h
    values = []
    for t in (2, 1, -1, -2):
        m = mol.set_geom_(xyz+t*step, unit='Bohr', inplace=False)
        values.append(m.intor('ECPscalar')[1, 2])
    finite = np.dot(values, [-1., 8., -8., 1.])/(12*h)
    direct = -mol.intor('ECPscalar_ipnuc', comp=3)[2, 1, 2]
    return finite, direct


if __name__ == '__main__':
    import pyscf
    print('PySCF', pyscf.__version__, 'r at exponent cutoff 39', math.sqrt(39/4))
    print('radius        displaced        analytic      difference')
    for r in (3., 3.12, 3.123, 3.13, 3.5):
        fd, ip = check(molecule(r))
        print(f'{r:.4f}  {fd:16.12f} {ip:16.12f}  {ip-fd:14.7e}')
