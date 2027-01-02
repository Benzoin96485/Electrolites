"""Indirect nuclear spin couplings of closed-shell MP2 (D04, I07)."""
from numbers import Integral

import numpy as np

from . import nmr, nuclear_isotopes as ni
from ._mp2_nuclear_probe import exponents
from ._mp2_raman import _fit
from ._mp2_vcd import _Response, _jk_eri, _mp2_eri, _rotate, _transpose_pair
from ._mp2_vcd_hessian import Curvature, pair_matrix
from ._nuclear_response import _origin
from ._population import host
from .magnetic_pc import _field_derivative
from .mp2_magnetizability import _odd_fields

__all__ = ['kernel', 'TERMS']
TERMS = nmr.TERMS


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


def _dso(r, pairs, nquad, zeta):
    """Diamagnetic term from the two Coulomb fields and the relaxed density."""
    m, c = r.mol, r.c
    ao = host(c @ r.xp.stack((r.d0+r.relaxed, r.d0)) @ c.T)
    entries = []
    for a, b in pairs:
        integrals = nmr.dso_integral(m, m.atom_coord(a), m.atom_coord(b), nquad,
                                     zetas=(zeta[a], zeta[b]))
        raw = np.einsum('xyij,kji->kyx', integrals, ao)
        entries.append(np.eye(3)*np.trace(raw, axis1=1, axis2=2)[:, None, None]-raw)
    return np.stack(entries, axis=1)


def _pso(r, pairs, sites, zeta):
    """Paramagnetic term from derivatives of orbitals and doubles at both sites."""
    curv = Curvature(r, complex_pairs=True)
    fields = {}
    for i in sites:
        with r.mol.with_rinv_zeta(zeta[i]):
            op = r.xp.asarray(nmr._pso(r.mol, r.mol.atom_coord(i)))
        fields[i] = _odd_fields(r, curv, r.c.T @ op @ r.c)

    def mixed(a, b):
        _, u, density, t, w = fields[a]
        h, y, _, ty, _ = fields[b]
        val = pair_matrix(u, 2*h @ curv.d)+pair_matrix(w, y)
        val += 2*pair_matrix(r.weight(t), ty*r.den)
        return r.xp.stack((val, pair_matrix(density, h)))

    return _reciprocal(r, pairs, mixed)


def _reciprocal(r, pairs, mixed):
    f = host(r.xp.stack([mixed(a, b) for a, b in pairs], axis=1))
    g = host(r.xp.stack([mixed(b, a) for a, b in pairs], axis=1)).swapaxes(-1, -2)
    return .5*(f+g), float(abs(f-g).max())


def _triplet(r, curv, op):
    """Real alpha response. The beta response has the opposite sign."""
    xp, a, i, t = r.xp, r.a, r.i, r.t
    z, d, f = r.orbitals(op, triplet=True)
    # Rotate the second electron (b,j) only, for arbitrary first pair.
    g = _mp2_eri(r.g)
    leg = xp.einsum('rb,pqrj->pqbj', z[:, a], g[:, :, :, i])
    leg += xp.einsum('rj,pqbr->pqbj', z[:, i], g[:, :, a, :])
    # (alpha,beta) doubles use the difference between the two legs.
    # (alpha,alpha) doubles use their sum. The same signs apply to
    # the orbital blocks of the denominator.
    b = leg[a, i].transpose(3, 1, 2, 0)
    b = b + xp.einsum('ac,ijcb->ijab', f[a, a], t)
    b -= xp.einsum('ki,kjab->ijab', f[i, i], t)
    os = (b-_transpose_pair(b))/r.den
    ss = (b+_transpose_pair(b))/r.den

    # Start from equal signs. The W contraction for a second triplet
    # field keeps the terms where both fields act on the same electron.
    w = curv.w(op+z.T @ r.h+r.h @ z, _rotate(r.g, z))
    # For J the mixed rotations on distinct electrons cancel in the
    # spin sum. For K both electrons always have the same spin.
    j, _ = _jk_eri(r.g)

    def coulomb(x):
        return xp.einsum('pqrs,sr->pq', j, x)

    p = .5*r.d0+r.relaxed
    w -= 2*(coulomb(d) @ p + coulomb(z @ p+p @ z.T) @ r.d0)
    # For opposite-spin MP2 the mixed rotations on distinct electrons
    # reverse sign. The energy derivative and the two possible orders
    # of the electrons contribute another factor of four.
    if r.c_os:
        w[:, a] -= 8*r.c_os*xp.einsum('ijab,pibj->pa', t, leg[:, i])
        w[:, i] -= 8*r.c_os*xp.einsum('ijab,apbj->pi', t, leg[a])
    return z, d, os, ss, w


def _spin_operators(mol, site, zeta):
    if not zeta:
        with mol.with_rinv_zeta(0.):
            return nmr._spin_operators(mol, mol.atom_coord(site))
    # H = Hessian of the convolved potential. Poisson's equation gives
    # the smeared contact, and the traceless remainder is twice SD.
    f = _field_derivative(mol, site, zeta)
    h = f+f.swapaxes(-1, -2)
    fc = -np.trace(h)/3
    return np.stack([fc]+[.5*(h[u, v]+(u == v)*fc) for u, v in nmr._SD])


def _spin(r, pairs, sites, terms, zeta):
    curv = Curvature(r)
    fields = {}
    for site in sites:
        h = _spin_operators(r.mol, site, zeta[site])
        if 'sd' not in terms:
            h = h[:1]
        h = r.c.T @ r.xp.asarray(h) @ r.c
        items = zip(*(_triplet(r, curv, op) for op in h), strict=True)
        fields[site] = (h, *(r.xp.stack(row) for row in items))

    def mixed(a, b):
        _, z, d, os, ss, w = fields[a]
        h, y, _, oy, sy, _ = fields[b]
        val = pair_matrix(z, 2*h @ curv.d)+pair_matrix(w, y)
        val += 2*r.c_os*pair_matrix(os, oy*r.den)
        val += 2*r.c_ss*pair_matrix(ss-ss.swapaxes(-1, -2), sy*r.den)
        return r.xp.stack((val, pair_matrix(d, h)))

    e, err = _reciprocal(r, pairs, mixed)
    return nmr._spin_parts(e[0], terms), nmr._spin_parts(e[1], terms), err


def kernel(mf, pairs=None, *, terms=TERMS, frozen=0, auxbasis=None, c_os=1., c_ss=1.,
           nquad=100, g_factors=None, magnetization='point'):
    """Indirect nuclear coupling in (pair, moment A, moment B) order.

    Supply a real canonical RHF reference. An independent correlation
    basis or 'auto' selects RI-MP2 on exact, RI-J or RI-JK orbitals.
    Optionally freeze leading occupied orbitals and specify fixed
    opposite-spin and same-spin energy weights.

    Select zero-based nuclear pairs or keep all distinct pairs. DSO
    uses nquad radial quadrature points. Request both fc and sd to also
    obtain their cross term fc_sd. g_factors maps atom indices
    to nuclear g factors or isotopes. magnetization can be 'point', 'charge'
    for the nuclear charge model or a positive exponent in bohr**-2. A
    mapping of atom indices overrides the point default at selected sites.
    The J, K and isotropic dictionaries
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
    zeta = exponents(m, magnetization, 'magnetization')
    sites = sorted({i for p in pairs for i in p})
    parts, ref = {}, {}
    error = 0.
    with _origin(m):
        fit = _fit(mf, auxbasis, False)
        # Each stored ijab derivative holds at most n^4/16 elements.
        fields = 3 if 'pso' in terms else 0
        if 'fc' in terms or 'sd' in terms:
            fields = max(fields, 14 if 'sd' in terms else 2)
        extra = (fields*len(sites)+15)//16
        r = _Response(mf, frozen, interactions=fit, c_os=c_os, c_ss=c_ss,
                      work_arrays=13+extra)
        if 'dso' in terms:
            parts['dso'], ref['dso'] = _dso(r, pairs, nquad, zeta)
        if 'pso' in terms:
            (parts['pso'], ref['pso']), error = _pso(r, pairs, sites, zeta)
        if 'fc' in terms or 'sd' in terms:
            spin, scf, spin_error = _spin(r, pairs, sites, terms, zeta)
            parts.update(spin)
            ref.update(scf)
            error = max(error, spin_error)
    corr = {k: v-ref[k] for k, v in parts.items()}
    if not np.isfinite(list(corr.values())).all() or not error < 1.e-7:
        raise RuntimeError('nonfinite or asymmetric MP2 coupling response')
    return dict(**nmr._coupling_units(parts, pairs, g), pairs=pairs, g_factors=g,
                magnetization_exponents=zeta, scf=nmr._coupling_units(ref, pairs, g),
                corr=nmr._coupling_units(corr, pairs, g),
                reciprocity_error=error, e_corr=r.emp2, frozen=r.frozen, c_os=r.c_os, c_ss=r.c_ss,
                residual=r.residual, canonical_residual=r.canonical,
                backend='cpu' if r.xp is np else 'gpu')
