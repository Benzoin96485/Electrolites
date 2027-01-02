"""Two-photon circular dichroism in the singlet EE-ADC(2) velocity gauge.

See docs/M3_ADC_TPCD.md for the rotatory strength convention, gauge
origin, collinear geometry, signed line areas and validation.
"""
from dataclasses import dataclass, replace

import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV

from . import _adc_esa as esa, adc_polarizability as ap, adc_two_photon as tpa, vibrations
from ._population import array_module, host

__all__ = ['analyze', 'Response']

# A shared ordering for the six independent symmetric Cartesian pairs.
_I, _J = np.triu_indices(3)
_PAIR = np.empty((3, 3), dtype=int)
_PAIR[_I, _J] = _PAIR[_J, _I] = np.arange(6)
_EPS = np.zeros((3, 3, 3))
_EPS[0, 1, 2] = _EPS[1, 2, 0] = _EPS[2, 0, 1] = 1.
_EPS -= _EPS.swapaxes(1, 2).copy()
_COLLINEAR = (6., 2., -2.)


@dataclass
class Response:
    """Tensors per final state, with strengths summed over complete groups.

    All properties are in atomic units unless named otherwise. electric,
    magnetic and quadrupole are the Spp, Mp and epsilon-contracted Qpp
    tensors in the authors' responsefun example.
    """
    groups: tuple
    energy: np.ndarray
    photon: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    quadrupole: np.ndarray
    residual: np.ndarray
    final_residual: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def _starts(self):
        return np.cumsum([0]+list(map(len, self.groups[:-1])))

    @property
    def photon_ev(self):
        """Single photon energy for each final multiplet in eV."""
        return self.photon[self._starts]*HARTREE2EV

    @property
    def terms(self):
        """Unweighted B1, B2, B3 columns per group in the velocity gauge."""
        p, m, q = self.electric, self.magnetic, self.quadrupole
        a = (p*m).sum(axis=(1, 2))
        b = .5*(p*q).sum(axis=(1, 2))
        c = np.trace(m, axis1=1, axis2=2)*np.trace(p, axis1=1, axis2=2)
        terms = np.stack((a, b, c), axis=1)/self.photon[:, None]**3
        return np.add.reduceat(terms, self._starts, axis=0)

    def strength(self, coefficients=_COLLINEAR):
        """Signed two-photon rotatory strengths with specified b1, b2 and b3."""
        b = host(coefficients)
        if b.shape != (3,) or b.dtype.kind not in 'iuf' or not np.isfinite(b).all():
            raise ValueError('use three finite real coefficients')
        return self.terms @ b

    @property
    def rotatory_strength(self):
        """Collinear circularly polarized photons of the same helicity."""
        return self.strength()

    @property
    def parallel(self):
        """Ordinary two-photon strength, parallel linear velocity-gauge average."""
        p = self.electric/self.photon[:, None, None]**2
        values = (np.trace(p, axis1=1, axis2=2)**2+2.*(p*p).sum(axis=(1, 2)))/15.
        return np.add.reduceat(values, self._starts)

    @property
    def circular(self):
        """Velocity-gauge powder average of electric absorption at equal helicities."""
        p = self.electric/self.photon[:, None, None]**2
        traceless = p-np.eye(3)*np.trace(p, axis1=1, axis2=2)[:, None, None]/3.
        values = (traceless*traceless).sum(axis=(1, 2))/5.
        return np.add.reduceat(values, self._starts)

    def spectrum(self, grid_ev, *, fwhm_ev=.2, shape='lorentzian', axis='photon',
                 coefficients=_COLLINEAR):
        """Signed strength per eV using unit-area profiles on the specified axis."""
        if axis not in ('photon', 'transition'):
            raise ValueError("use axis='photon' or 'transition'")
        centers = self.photon_ev*(1. if axis == 'photon' else 2.)
        sticks = self.strength(coefficients)
        grid = vibrations._real(grid_ev, 'grid_ev')
        width = ap._positive(fwhm_ev, 'fwhm_ev')
        if shape == 'gaussian':
            result = vibrations.broaden(centers, sticks, grid, width)
        elif shape == 'lorentzian':
            if grid.ndim != 1 or not grid.size or np.any(np.diff(grid) <= 0):
                raise ValueError('use a strictly increasing energy grid')
            result = np.zeros(len(grid))
            for center, area in zip(centers, sticks, strict=True):
                result += (2.*area/(np.pi*width))/(1.+(2.*(grid-center)/width)**2)
        else:
            raise ValueError("use shape='lorentzian' or 'gaussian'")
        return dict(grid_ev=grid, centers_ev=centers, axis=axis, shape=shape,
                    fwhm_ev=width, strength=sticks, density=result)


def _operators(mol, origin):
    """Imaginary coefficients of -p, -r cross p/2 and -(r_a p_c + p_a r_c)."""
    p = -mol.intor('int1e_ipovlp', comp=3, hermi=2)
    with mol.with_common_orig(origin):
        m = .5*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        r = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    # The AO skew part includes the commutator on diagonal components.
    # Do this before the MO transformation and use only independent pairs.
    q = r[_I, _J]+r[_J, _I]
    q = .5*(q-q.swapaxes(1, 2))
    return np.concatenate((p, m, q))


def _tensors(system, vectors, shifts, index):
    """Propagate the twelve odd sources together at each distinct frequency."""
    xp = array_module(system.a)
    es = system.es
    c, s, t = esa._reference(es, xp, True, vectors)
    op = c[0].T @ xp.asarray(_operators(es.mol, system.info['origin'])) @ c[0]
    f, d = ap._vertex(es, op, antisymmetric=True)
    driven = replace(system, singles=f, doubles=d)
    metric = esa._doubles(t, t)
    shapes = tuple(u.shape for u in s)

    def root(column):
        u, double = esa._unpack(column, shapes, True, xp)
        return esa._root(u, double, t, metric, xp)

    out = xp.empty((len(vectors), 3, 3, 3))
    errors = np.empty(len(shifts))
    for a, b in lib.prange(0, len(shifts), system.batch_size):
        _, errors[a:b], solution = driven.solve(shifts[a:b])
        columns = tpa._recover(driven, shifts[a:b], solution.real)
        for k, rows in enumerate(columns, a):
            for j in np.flatnonzero(index == k):
                final = root(xp.asarray(vectors[j]))
                matrices = []
                for incoming in rows:
                    alpha, beta = esa._pair(final, root(incoming), t, s, xp)
                    matrices.append(alpha+beta)
                # F=<0|O|n> uses real skew coefficients of iO. The
                # reversed transition and i*i supply two minus signs.
                ordered = xp.stack(matrices).reshape(12, -1) @ op.reshape(12, -1).T
                pair = ordered+ordered.T
                out[j, 0] = pair[:3, :3]
                out[j, 1] = pair[:3, 3:6]
                q = pair[6:, :3][xp.asarray(_PAIR)]
                out[j, 2] = xp.einsum('bcd,acd->ab', xp.asarray(_EPS), q)
    out = host(out)
    if not np.isfinite(out).all():
        raise ArithmeticError('nonfinite two-photon circular dichroism tensor')
    return out[:, 0], out[:, 1], out[:, 2], errors[index]


def analyze(adc, indices=None, *, origin='mass', degeneracy_tol=1.e-8,
            block_size=16, batch_size=2, max_memory=None):
    """Calculate degenerate-frequency two-photon rotatory strengths.

    Supply valence singlets from adc_ee.solve. Select complete zero-based
    groups. Each photon carries half the corresponding mean excitation
    energy. Intermediate poles are rejected. origin is in bohr.
    """
    data, energy, tol = tpa._states(adc, indices, degeneracy_tol)
    photon = np.repeat([.5*energy[sl].mean() for sl in data.slices], list(map(len, data.groups)))
    shifts, index = np.unique(photon, return_inverse=True)
    o, v = data.es._nocc, data.es._nvir
    n = o*v
    nb = min(len(shifts), ap._integer(batch_size, 'batch_size'))
    # Extra odd ground-state vertices, recovered real response vectors,
    # operator matrices, and the wider complex Schur systems.
    extra = 8.e-6*((42+12*nb)*n*(n+1)+48*(o+v)**2+nb*256*(n+12))
    system, vectors, final, report = tpa._system(
        adc, data, energy, tol, len(shifts), origin, block_size, batch_size, max_memory,
        extra_mb=extra)
    system.check(shifts)
    tensors = _tensors(system, vectors, shifts, index)
    info = dict(system.info, rank_check=report, degeneracy_tol=tol, shifts=len(shifts))
    return Response(data.groups, energy, photon, *tensors, final, info)
