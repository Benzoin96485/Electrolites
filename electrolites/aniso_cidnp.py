"""Spin-resolved reaction products and flexible biradical photo-CIDNP.

All frequencies use cyclic MHz, fields tesla and rates inverse microseconds.
See docs/M3_ANISO_CIDNP.md for the spin sign and reaction conventions.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_sylvester

from . import aniso, aniso_hyperfine_epr as hf, aniso_radical_pair as rp
from ._cidnp_diffusion import Contact, FlexibleBiradical
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer

__all__ = ['CIDNP', 'Product', 'Products', 'Contact', 'FlexibleBiradical']


@dataclass(frozen=True)
class Product:
    """Nuclear density and signed <I>/I per starting pair, including yield."""
    density: np.ndarray
    spin: np.ndarray

    @property
    def probability(self):
        return float(np.trace(self.density).real)

    @property
    def polarization(self):
        """Signed Cartesian fractions conditional on this product."""
        if self.probability < 1.e-12:
            raise ValueError('product yield too small to condition on')
        return self.spin/self.probability


@dataclass(frozen=True)
class Products:
    singlet: Product
    triplet: Product
    escape: Product
    unreacted: float


def _initial(n, density):
    if density is None:
        return np.eye(n)/n
    a = np.asarray(density)
    if (a.shape != (n, n) or a.dtype.kind not in 'fcui' or not np.isfinite(a).all()
            or np.max(abs(a-a.conj().T)) > 1.e-10 or abs(a.trace()-1.) > 1.e-10
            or min(np.linalg.eigvalsh(a)) < -1.e-10):
        raise ValueError('provide a positive Hermitian nuclear density of trace one')
    return .5*(a+a.conj().T)


class CIDNP:
    """Exact static, spin-selective reactions of two rp.Radical objects.

    All nuclei are explicit, ordered left then right. Each optional
    nuclear_pairs entry (i, j, J) adds +I_i.J.I_j in MHz during the
    radical-pair stage, with zero-based indices in this combined order.
    The reaction conserves nuclear spin at the instant of transfer.
    No product evolution or relaxation after the reaction is included.
    """

    def __init__(self, left, right, *, coupling_mhz=0., separation_nm=None,
                 nuclear_pairs=(), max_states=256):
        self._pair = rp.Pair(left, right, coupling_mhz=coupling_mhz,
                             separation_nm=separation_nm, max_states=max_states)
        nuclei = (*left.nuclei, *right.nuclei)
        if not nuclei:
            raise ValueError('supply at least one nucleus')
        dims = [hf._dimension(site.spin) for site in nuclei]
        spin = np.array([[aniso._embed(x, [i], dims) for x in aniso._spin(site.spin)]
                         for i, site in enumerate(nuclei)])
        self._fractions = spin/np.array([s.spin for s in nuclei])[:, None, None, None]
        seen = set()
        for first, second, tensor in nuclear_pairs:
            i = _integer(first, 'site', 0)
            j = _integer(second, 'site', 0)
            key = min(i, j), max(i, j)
            if i == j or max(i, j) >= len(nuclei) or key in seen:
                raise ValueError('supply distinct nuclear pairs once with valid indices')
            seen.add(key)
            coupling = hf._tensor(tensor, 'nuclear coupling')
            h = np.einsum('ab,aij,bjk->ik', coupling, spin[i], spin[j])
            self._pair._h += np.kron(np.eye(4), h)

    def _product(self, matrix):
        n = len(matrix)//4
        reduced = np.einsum('aiaj->ij', matrix.reshape(4, n, 4, n))
        if not np.isfinite(reduced).all() or np.max(abs(reduced-reduced.conj().T)) > 1.e-7:
            raise ArithmeticError('ill-conditioned product density')
        rho = .5*(reduced+reduced.conj().T)
        if np.min(np.linalg.eigvalsh(rho)) < -1.e-8:
            raise ArithmeticError('negative product density')
        return Product(rho, np.einsum('ij,naji->na', rho, self._fractions).real)

    def evaluate(self, field_t, *, ks_per_us, kt_per_us=0., escape_per_us=0.,
                 initial_singlet=1., nuclear_density=None):
        """Integrate all reactions for one Cartesian field.

        The electronic precursor mixes singlet and unpolarized triplet.
        Escape is spin independent. The initial nuclear density is
        independent of the electrons and defaults to maximally mixed.
        """
        b = _real(field_t, 'field_t')
        if b.shape != (3,):
            raise ValueError('supply a Cartesian field in tesla')
        f = _scalar(initial_singlet, 'initial singlet', nonnegative=True)
        if f > 1.:
            raise ValueError('singlet fraction cannot exceed one')
        ks, kt, ke = [_scalar(x, 'rate', nonnegative=True)
                      for x in (ks_per_us, kt_per_us, escape_per_us)]
        n = self._pair.dimension//4
        electronic = f*rp._PS+(1.-f)/3*(np.eye(4)-rp._PS)
        rho = np.kron(electronic, _initial(n, nuclear_density))
        if ks == kt == ke == 0.:
            zero = self._product(np.zeros_like(rho))
            return Products(zero, zero, zero, 1.)
        ps, pt = self._pair._projectors
        h = self._pair._h+np.einsum('i,ijk->jk', b, self._pair._b)
        a = -2j*np.pi*h-.5*((ks+ke)*ps+(kt+ke)*pt)
        v = None
        dark = 0.
        if not ke and min(ks, kt) == 0.:
            v = rp._decaying_basis(h, ps if ks else pt)
            rho = v.conj().T @ rho @ v
            a = v.conj().T @ a @ v
            dark = max(0., 1.-np.trace(rho).real)
        integrated = solve_sylvester(a, a.conj().T, -rho)
        if v is not None:
            integrated = v @ integrated @ v.conj().T
        products = (self._product(ks*ps @ integrated @ ps),
                    self._product(kt*pt @ integrated @ pt),
                    self._product(ke*integrated))
        if abs(sum(p.probability for p in products)+dark-1.) > 1.e-7:
            raise ArithmeticError('ill-conditioned reaction integral')
        return Products(*products, dark)
