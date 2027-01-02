"""Indirect nuclear spin couplings of closed-shell MP2 (D04, I07)."""
from numbers import Integral

import numpy as np

from . import nmr, nuclear_isotopes as ni
from ._mp2_raman import _fit
from ._mp2_vcd import _Response
from ._mp2_vcd_hessian import Curvature, pair_matrix
from ._nuclear_response import _origin
from ._population import host
from .mp2_magnetizability import _odd_fields

__all__ = ['kernel', 'TERMS']
TERMS = ('dso', 'pso')


def _gyro(mol, g_factors):
    g = nmr.atom_gyro_list(mol)
    for i, value in (g_factors or {}).items():
        if not ni._integer(i) or not 0 <= i < mol.natm:
            raise ValueError('expected a zero-based isotope site')
        if isinstance(value, ni.Isotope):
            value = ni._check_site(mol, i, value).g_N
        if not ni._number(value):
            raise ValueError('nuclear g factors must be finite real numbers')
        g[i] = value
    return g


def _dso(r, pairs, nquad):
    """Diamagnetic term from the two Coulomb fields and the relaxed density."""
    m, c = r.mol, r.c
    ao = host(c @ r.xp.stack((r.d0+r.relaxed, r.d0)) @ c.T)
    entries = []
    for a, b in pairs:
        integrals = nmr.dso_integral(m, m.atom_coord(a), m.atom_coord(b), nquad)
        raw = np.einsum('xyij,kji->kyx', integrals, ao)
        entries.append(np.eye(3)*np.trace(raw, axis1=1, axis2=2)[:, None, None]-raw)
    return np.stack(entries, axis=1)


def _pso(r, pairs, sites):
    """Paramagnetic term from derivatives of orbitals and doubles at both sites."""
    curv = Curvature(r, complex_pairs=True)
    fields = {}
    for i in sites:
        op = r.xp.asarray(nmr._pso(r.mol, r.mol.atom_coord(i)))
        fields[i] = _odd_fields(r, curv, r.c.T @ op @ r.c)

    def mixed(a, b):
        _, u, density, t, w = fields[a]
        h, y, _, ty, _ = fields[b]
        val = pair_matrix(u, 2*h @ curv.d)+pair_matrix(w, y)
        val += 2*pair_matrix(r.weight(t), ty*r.den)
        return r.xp.stack((val, pair_matrix(density, h)))

    f = host(r.xp.stack([mixed(a, b) for a, b in pairs], axis=1))
    g = host(r.xp.stack([mixed(b, a) for a, b in pairs], axis=1)).swapaxes(-1, -2)
    return .5*(f+g), float(abs(f-g).max())


def kernel(mf, pairs=None, *, terms=TERMS, frozen=0, auxbasis=None, c_os=1., c_ss=1.,
           nquad=100, g_factors=None):
    """Orbital terms of the indirect coupling, in (pair, moment A, moment B) order.

    Supply a real canonical RHF reference. An independent correlation
    basis or 'auto' selects RI-MP2 on exact, RI-J or RI-JK orbitals.
    Optionally freeze leading occupied orbitals and specify fixed
    opposite-spin and same-spin energy weights.

    Select zero-based nuclear pairs or keep all distinct pairs. DSO
    uses nquad radial quadrature points. g_factors maps atom indices
    to nuclear g factors or isotopes. The J, K and isotropic dictionaries
    follow nmr.spin_spin (Hz and 10^19 T²/J). The total is the sum of
    the requested terms. scf and corr contain the same dictionaries for
    the reference and correction. Reciprocity errors are in raw atomic
    units before unit conversion and multiplication by g factors.
    """
    m = mf.mol
    terms = tuple(terms)
    if not terms or not set(terms) <= set(TERMS):
        raise ValueError(f'choose one or more terms from {TERMS}')
    if not ni._integer(nquad) or nquad < 1:
        raise ValueError('nquad must be a positive integer')
    if pairs is not None:
        pairs = list(pairs)
        if any(not isinstance(i, Integral) or isinstance(i, bool) for p in pairs for i in p):
            raise ValueError('use zero-based integer indices')
    pairs = nmr._pairs(m, pairs)
    if not pairs:
        raise ValueError('expected at least one pair of non-ghost nuclei')
    g = _gyro(m, g_factors)
    sites = sorted({i for p in pairs for i in p})
    parts, ref = {}, {}
    error = 0.
    with _origin(m):
        fit = _fit(mf, auxbasis, False)
        # Each stored ijab derivative holds at most n^4/16 elements.
        extra = (3*len(sites)+15)//16 if 'pso' in terms else 0
        r = _Response(mf, frozen, interactions=fit, c_os=c_os, c_ss=c_ss,
                      work_arrays=13+extra)
        if 'dso' in terms:
            parts['dso'], ref['dso'] = _dso(r, pairs, nquad)
        if 'pso' in terms:
            (parts['pso'], ref['pso']), error = _pso(r, pairs, sites)
    corr = {k: v-ref[k] for k, v in parts.items()}
    if not np.isfinite(list(corr.values())).all() or not error < 1.e-7:
        raise RuntimeError('nonfinite or asymmetric MP2 coupling response')
    return dict(**nmr._coupling_units(parts, pairs, g), pairs=pairs, g_factors=g,
                scf=nmr._coupling_units(ref, pairs, g), corr=nmr._coupling_units(corr, pairs, g),
                reciprocity_error=error, e_corr=r.emp2, frozen=r.frozen, c_os=r.c_os, c_ss=r.c_ss,
                residual=r.residual, canonical_residual=r.canonical,
                backend='cpu' if r.xp is np else 'gpu')
