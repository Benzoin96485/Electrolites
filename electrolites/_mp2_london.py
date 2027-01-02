"""Stationary orbital response to two magnetic fields in a London basis."""
import numpy as np
from pyscf import df, gto

from ._cisd_ri import _solve
from ._mp2_ri_response import _mo
from ._mp2_vcd import _fock, _rotate, _transform
from ._mp2_vcd_hessian import pair_density, pair_matrix as _pair
from ._population import host


def _phase_second(mol, aux):
    """The nine (gg μν|P) integrals with a unit function on the last index.

    libcint provides gg1 on a pair of orbital products. Setting the last
    s Gaussian equal to one leaves a single charge function on electron 2.
    The shell slice retains three indices and never builds an AO quartet.
    """
    unit = gto.fakemol_for_charges(np.zeros((1, 3)), expnt=1.)
    unit.cart = mol.cart
    unit._env[unit._bas[0, gto.PTR_EXP]] = 0.
    unit._env[unit._bas[0, gto.PTR_COEFF]] = np.sqrt(4*np.pi)
    n, k = mol.nbas, mol.nbas+aux.nbas
    shells = (0, n, 0, n, n, k, k, k+1)
    return (mol+aux+unit).intor('int2e_gg1', comp=9, aosym='s1', shls_slice=shells)[..., 0]


def _fitted(mol, aux, fit, densities):
    """2 <B'', X Γ> - 2 <L^-1 B'/i, (L^-1 B'/i) Γ> for each Γ."""
    xp, c = fit.xp, fit.c
    phase = df.incore.aux_e2(mol, aux, intor='int3c2e_ig1', comp=3)
    db = xp.stack([_solve(fit.lower, _mo(xp.asarray(v), c).reshape(fit.x.shape), xp)
                   for v in phase])
    phase2 = xp.asarray(_phase_second(mol, aux))
    rows = []
    for gamma in densities:
        d = gamma.reshape(len(c)**2, -1)
        weight = c @ (fit.x @ d).reshape(-1, len(c), len(c)) @ c.T
        explicit = xp.einsum('xijP,Pij->x', phase2, weight).reshape(3, 3)
        rows.append(2*(explicit-_pair(db, db @ d)))
    return xp.stack(rows)


def _exact(r, densities):
    """Two symmetric placements of each same- and mixed-pair phase term."""
    xp = r.xp
    ao = xp.stack([_transform(d, [r.c.T]*4) for d in densities])
    y = xp.zeros((2, 9))
    for op in ('int2e_gg1', 'int2e_g1g2'):
        bare = xp.asarray(r.mol.intor(op, comp=9, aosym='s1'))
        y += 2*_pair(ao, bare)
        del bare
    return y.reshape(2, 3, 3)


def _second(r, curv, scf_w, ao):
    """Bare field curvature, including the second derivative of the metric."""
    xp, c, m = r.xp, r.c, r.mol
    energy = .5*c @ xp.stack((curv.w0, scf_w)) @ c.T

    def trace(name, d=ao):
        return _pair(d, xp.asarray(m.intor(name, comp=9))).reshape(2, 3, 3)

    rr = trace('int1e_rr_origj')
    out = .25*(xp.eye(3)*xp.trace(rr, axis1=1, axis2=2)[:, None, None]-rr)
    gl = trace('int1e_grjxp')
    out += .5*(gl+gl.swapaxes(1, 2))
    out += trace('int1e_ggkin')+trace('int1e_ggnuc')-trace('int1e_ggovlp', energy)
    gamma = (curv.gamma, pair_density(r, .5*r.d0, xp.zeros_like(r.t), complex_pairs=True))
    fit = r.interactions
    if fit is None:
        return out+_exact(r, gamma)
    if fit.exact:
        out += _exact(r, [d[-2] for d in gamma])
    for i, aux in ((0, fit.jk), (-1, fit.mp2)):
        if aux is not None:
            out += _fitted(m, aux, fit.fits[i], [d[i] for d in gamma])
    return out


def _response(s, u, w0, bare, full):
    # Restore the same-index derivatives counted in applying a second
    # imaginary rotation, then impose the differentiated metric constraint.
    su = _pair(u @ w0, s)
    mixed = _pair(u, bare)+_pair(full+u.swapaxes(1, 2) @ w0, u)
    return mixed-su-su.T-_pair(u @ w0, u)


def first(r, curv, ecp1=None):
    """Field derivatives of the London metric, orbitals, doubles and multipliers."""
    xp, c = r.xp, r.c
    s = -c.T @ xp.asarray(r.mol.intor('int1e_igovlp', comp=3)) @ c
    frames = []
    for ds, (op, dg) in zip(s, r.london_integrals(ecp1), strict=True):
        wbare = curv.w(op, dg)
        hfbare = 2*(op+_fock(dg, r.o, xp)) @ r.d0
        # Remove half of the overlap response to enter an orthonormal
        # frame. The remaining imaginary coefficient change is symmetric.
        u0 = -.5*ds
        h1 = op + r.h @ u0-u0.T @ r.h
        dg -= _rotate(r.g, u0, sign=-1)
        z, _, f = r.orbitals(h1+_fock(dg, r.o, xp), odd=True)
        h1 += r.h @ z-z.T @ r.h
        dg -= _rotate(r.g, z, sign=-1)
        tx = r.amplitudes(r._pair(dg), f)
        frames.append((u0+z, tx, wbare, curv.w(h1, dg), hfbare, 2*f @ r.d0))
        del dg
    return (s, *(xp.stack(v) for v in zip(*frames, strict=True)))


def curvature(r, curv):
    """Return signed explicit and response energies for MP2 and RHF."""
    ao = r.c @ r.xp.stack((curv.d, r.d0)) @ r.c.T
    ecp1 = ecp2 = None
    if r.ecp_path is not None:
        # Contract V'' against the relaxed MP2 and reference densities
        # in one pass. Both responses must use the same V' and path.
        from ._magnetic_ecp import derivatives
        ecp1, ecp2 = derivatives(r.mol, host(ao), r.ecp_path)
    s, u, t, bare, full, hfbare, hffull = first(r, curv, ecp1)
    mixed = _response(s, u, curv.w0, bare, full)
    mixed += 2*_pair(r.weight(t), t*r.den)
    scf_w = 2*r.e[:, None]*r.d0
    scf = _response(s, u, scf_w, hfbare, hffull)
    terms = _second(r, curv, scf_w, ao)
    if ecp2 is not None:
        terms += r.xp.asarray(ecp2)
    return -terms[0], -mixed, -terms[1]-scf
