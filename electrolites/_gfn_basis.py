"""GFN valence basis, AO moments and their Cartesian pullbacks."""
from functools import lru_cache

import numpy as np
from pyscf import gto
from pyscf.data import elements

from .gfn_parameters import _data_path


@lru_cache(maxsize=6)
def _sto(ng):
    return np.load(_data_path()/'basis'/'sto-ng'/f'sto-{ng}g.npy',
                   allow_pickle=False)


def _gaussians(label, zeta, ng, expansion):
    n, ang = int(label[0]), 'spd'.index(label[1])
    if n == 6 and (ng != 6 or ang > 1):
        raise ValueError(f'no STO-{ng}G fit for {label}')
    index = (0, 4, 7)[ang] + n - 1 if n < 6 else 15 + ang
    if expansion == 'shared' and ng == 6 and n in (4, 5) and ang < 2:
        from .gfn_data import shared_expansion
        coeff, exp = shared_expansion(n, ang)
    else:
        coeff, exp = _sto(ng)[:, index]
    return np.column_stack((exp*zeta**2, coeff))


def _orthogonalize(first, second):
    # Both contractions are normalized by PySCF. Subtract the projection
    # before normalization so the two H s functions remain orthogonal.
    a, b = first[:, :1], second[:, 0]
    aa = (2*np.sqrt(a*a.T)/(a+a.T))**1.5
    ab = (2*np.sqrt(a*b)/(a+b))**1.5
    v = first[:, 1]
    w = (v@ab@second[:, 1])/(v@aa@v)
    return np.vstack((second, first*[1., -w]))


def _contractions(el, expansion):
    out = []
    for label, zeta, ng in zip(el['shells'], el['slater'], el['ngauss']):
        ang = 'spd'.index(label[1])
        primitives = _gaussians(label, zeta, ng, expansion)
        if any(row[0] == ang for row in out):
            if ang != 0 or len(out) != 1:
                raise ValueError('only the GFN1 second H s shell is supported')
            primitives = _orthogonalize(np.array(out[0][1:]), primitives)
        out.append([ang, *primitives.tolist()])
    return out


class Basis:
    """The AO order is PySCF's real spherical s, p(x,y,z), d(xy,yz,z2,xz,x2−y2)."""

    def __init__(self, numbers, xyz, charge, spin, table, expansion='separate'):
        symbols = [elements.ELEMENTS[z] for z in numbers]
        missing = set(symbols).difference(table)
        if missing:
            raise ValueError(f'no GFN parameters for {sorted(missing)}')
        basis = {s: _contractions(table[s], expansion) for s in set(symbols)}
        self.symbols = symbols
        self.center = xyz.mean(axis=0)
        self.mol = gto.M(atom=list(zip(symbols, xyz - self.center)), unit='Bohr',
                         basis=basis, charge=charge, spin=spin, verbose=0)
        order = [(i, j) for i, s in enumerate(symbols)
                 for j in sorted(range(len(basis[s])), key=lambda k: basis[s][k][0])]
        self.atom, self.slot = np.array(order).T
        self.ang = np.array([basis[symbols[i]][j][0] for i, j in order])
        if (not np.array_equal(self.mol._bas[:, gto.ATOM_OF], self.atom)
                or not np.array_equal(self.mol._bas[:, gto.ANG_OF], self.ang)):
            raise RuntimeError('unexpected GFN contraction order')
        self.shell = np.repeat(np.arange(len(order)), 2*self.ang+1)
        self.ao_atom = self.atom[self.shell]
        self.nao = len(self.shell)
        self.refs = self.shell_param(table, 'refocc')
        ne = round(self.refs.sum()) - charge
        if ne < spin or (ne-spin) % 2 or ne+spin > 2*self.nao:
            raise ValueError('charge or spin incompatible with the GFN valence space')
        self.nelec = ((ne+spin)//2, (ne-spin)//2)

    def shell_param(self, table, key):
        return np.array([table[self.symbols[i]][key][j]
                         for i, j in zip(self.atom, self.slot)])

    def moments(self, rank):
        """Overlap, first and second moments about a fixed common origin."""
        return [self.mol.intor_symmetric(name).reshape((3,)*k+(self.nao, self.nao))
                for k, name in enumerate(('int1e_ovlp', 'int1e_r', 'int1e_rr')[:rank+1])]

    def pullback(self, adjoints):
        """Contract moment derivatives at fixed origin with AO adjoints.

        The first derivative integral is a bra derivative. The other
        two are ket derivatives, with the derivative index innermost.
        Translating the AO center gives minus the spatial derivative.
        """
        grad = np.zeros((len(self.symbols), 3))
        for k, (name, adj) in enumerate(zip(('int1e_ipovlp', 'int1e_irp', 'int1e_irrp'),
                                           adjoints)):
            a = adj.reshape(3**k, self.nao, self.nao)
            ip = self.mol.intor(name).reshape(3**k, 3, self.nao, self.nao)
            bra = ip if k == 0 else ip.swapaxes(-1, -2)
            np.add.at(grad, self.ao_atom,
                      -np.einsum('kxij,kij->ix', bra, a+a.swapaxes(-1, -2)))
        return grad
