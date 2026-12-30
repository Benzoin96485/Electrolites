"""Analytic total-state RI-CIS(D) gradients and static electric dipoles.

Conventional RHF (singlet or triplet) and spin-conserving UHF CIS.
The state energy includes the matching ground-state RI-MP2 correlation.
See docs/M3_CIS_D_GRAD.md and docs/M3_UCIS_D_GRAD.md.
"""
from numbers import Integral, Real

import numpy as np
from pyscf import df

from . import _td_reference, _td_response, cis_d, td_window_grad, triplet_grad
from ._cisd_pair_response import differentiate
from ._cisd_ri import Fit
from ._nuclear_response import _origin
from ._population import host
from .soc_td import _action_ab

__all__ = ['analyze', 'kernel', 'dipole']


def _cis_adjoint(td, omega, b, mask, db, xp, root_tol, min_gap):
    """Solve the normalized CIS eigenvector adjoint on the selected pairs."""
    if mask is None:
        mask = np.ones(b.shape, dtype=bool)
    keep = xp.asarray(mask)
    x, source = b[keep], db[keep]
    a, _ = _action_ab(td.gen_vind()[0], len(x), True, xp)
    if not xp.allclose(a, a.T, atol=1.e-9, rtol=0.):
        raise RuntimeError('asymmetric CIS matrix')
    err = float(abs(a @ x - omega*x).max())
    if not np.isfinite(err) or err > root_tol:
        raise RuntimeError(f'CIS eigenvector residual {err:.3g} exceeds {root_tol:.3g}')
    e, v = xp.linalg.eigh(a)
    delta = e-omega
    index = int(xp.argmin(abs(delta)))
    if float(e[0]) <= 0:
        raise ValueError('nonpositive CIS root')
    delta[index] = xp.inf
    gap = float(abs(delta).min())
    if gap <= min_gap:
        raise NotImplementedError(f'degenerate CIS root (gap {gap:.3g} Eh)')
    source = source - x*xp.dot(x, source)
    y = -v @ ((v.T @ source)/delta)
    y -= x*xp.dot(x, y)
    residual = float(abs(a @ y - omega*y + source).max())
    if not np.isfinite(residual) or residual > max(1.e-8, 5*root_tol):
        raise RuntimeError(f'unconverged CIS adjoint (residual {residual:.3g})')
    out = xp.zeros_like(b)
    out[keep] = y
    return out, dict(root_residual=err, root_gap=None if len(x) == 1 else gap,
                     cis_response_norm=float(xp.linalg.norm(y)), cis_residual=residual)


def _cis_terms(td, c, no, b, u, xp):
    """Fock and orbital derivatives of u^T A b plus the AO transitions."""
    mf, mol = td._scf, td.mol
    o, v = c[:, :no], c[:, no:]
    p = xp.stack([v @ b.T @ o.T, v @ u.T @ o.T])
    # The real spin-adapted kernel acts as 2J - K for singlets and -K
    # for triplets, on a nonsymmetric transition.
    f = -mf.get_k(mol, p, hermi=0)
    if td.singlet:
        f += mf.get_j(mol, p+p.transpose(0, 2, 1), hermi=1)
    y = xp.zeros_like(c)
    for q, t in zip(c.T @ f @ c, (u, b)):
        y[:, :no] += q.T[:, no:] @ t.T
        y[:, no:] += q[:, :no] @ t
    do = -.5*(b @ u.T + u @ b.T)
    dv = .5*(b.T @ u + u.T @ b)
    return do, dv, y, p


def _adjust(rotations, label, masks, indices, e, d, z):
    # Both the CIS mask and membership of the MP2 space matter.
    active = np.zeros(len(e), dtype=bool)
    active[indices] = True
    groups = np.column_stack((masks, active))
    # d is already the adjoint of the entire Fock block. Include
    # its orbital transformation before enforcing canonicality.
    b = .5*z + e[:, None]*d
    value = rotations._block(label, groups, e, b)
    err = float(abs(b-b.T-(e[None, :]-e[:, None])*value).max())
    return d+value, err


def _relax(td, c, eps, no, do, dv, y, selection, io, iv, gap_tol, tol, max_cycle, xp):
    """Eliminate canonical window rotations, then solve the full reference adjoint."""
    eo, ev = eps[:no], eps[no:]
    gap = ev[:, None]-eo
    if not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')
    o, v = c[:, :no], c[:, no:]
    rotations = td_window_grad._Rotations(selection, gap_tol)

    do, err_o = _adjust(rotations, 'occupied', selection, io, eo, do, y[:no, :no])
    dv, err_v = _adjust(rotations, 'virtual', selection.T, iv, ev, dv, y[no:, no:])
    response = _td_response._charge_response(td._scf)
    diff = o @ do @ o.T + v @ dv @ v.T
    field = response(diff)
    rhs = y[no:, :no] - y[:no, no:].T + 4*v.T @ field @ o
    z, vz, res = _td_response._relax(response, o, v, gap, rhs, tol, max_cycle, xp)
    relax = v @ z @ o.T
    diff += .5*(relax+relax.T)
    # T_vo is the independent rotation. T_ov = -S'_ov - T_vo^T.
    woo = .5*y[:no, :no] + do*(.5*(eo[:, None]+eo))
    woo += o.T @ (2*field+vz) @ o + 2*xp.diag(eo)
    wvv = .5*y[no:, no:] + dv*(.5*(ev[:, None]+ev))
    wvo = y[:no, no:].T + z*eo
    w = o @ woo @ o.T + v @ wvv @ v.T + v @ wvo @ o.T
    info = dict(orbital_residual=res, rotation_residual=max(err_o, err_v), **rotations.info)
    return diff, .5*(w+w.T), info


def _nuclear(td, d0, diff, w, transitions, xp):
    """Differentiate the conventional integrals and the metric at fixed densities."""
    contract = triplet_grad._cpu_integrals if xp is np else triplet_grad._gpu_integrals
    zero = xp.zeros_like(w)
    with _origin(td.mol):
        if transitions is None:
            return contract(td, d0, diff, zero, zero, w, ((1., 0.),))
        # Polarize the existing TDA contraction with sqrt(2) X = b.
        a, b = transitions
        p, q = (a+b)/np.sqrt(8.), (a-b)/np.sqrt(8.)
        grad = contract(td, d0, diff, p, p, w, ((1., 0.),))
        if float(abs(q).max()) > 0:
            grad -= contract(td, zero, zero, q, q, zero, ((1., 0.),))
            grad += td._scf.nuc_grad_method().grad_nuc()
        return grad


def _workspace(mol, aux, window, active, block_size):
    # Incremental estimate in MB. Dense active CIS response, Coulomb
    # factors with one unrestricted MO index and first-index pair strips.
    no, nv = window.shape
    n, p = mol.nao, aux.nao
    return 8.e-6*(6*int(active.sum())**2 + 14*p*n*n + 6*p*p
                  + 22*min(no, block_size)*no*nv*nv + 25*n*n)


def analyze(td, state=1, *, auxbasis=None, scaling=(1., 1., 1., 1.),
            block_size=4, denom_tol=1.e-8, root_tol=1.e-7, min_gap=1.e-6,
            gap_tol=1.e-7, canonical_tol=1.e-6, tol=1.e-10, max_cycle=80,
            max_memory=None, gradient=True, origin=None, decompose=False):
    """Differentiate E(HF) + E(RI-MP2) + omega(CIS) + delta(CIS(D)).

    The one-based root and weights refer to cis_d.analyze. CTss and CTos
    also weight the ground-state MP2 pairs in the same orbital lists.
    An optional pair mask acts on CIS only. Static dipoles include the
    nuclei and use the given origin in bohr (default coordinate origin).
    gradient=False skips all nuclear integral derivatives. Densities
    stay on the SCF backend. Other outputs are host arrays or scalars.
    decompose=True adds a 'parts' dict with the HF, MP2, CIS and
    correction contributions. For UHF see ucis_d_grad.analyze.
    Its densities contain separate alpha and beta AO matrices.
    """
    if host(td._scf.mo_occ).ndim == 2:
        from . import ucis_d_grad
        return ucis_d_grad.analyze(td, state, auxbasis=auxbasis, scaling=scaling, block_size=block_size,
                                   denom_tol=denom_tol, root_tol=root_tol, min_gap=min_gap,
                                   gap_tol=gap_tol, canonical_tol=canonical_tol, tol=tol,
                                   max_cycle=max_cycle, max_memory=max_memory, gradient=gradient,
                                   origin=origin, decompose=decompose)
    if hasattr(td._scf, 'xc') or getattr(td._scf, 'with_solvent', None) is not None:
        raise NotImplementedError('requires a conventional RHF reference in vacuum')
    return _driver(td, state, auxbasis=auxbasis, scaling=scaling, block_size=block_size,
                   denom_tol=denom_tol, root_tol=root_tol, min_gap=min_gap, gap_tol=gap_tol,
                   canonical_tol=canonical_tol, tol=tol, max_cycle=max_cycle, max_memory=max_memory,
                   gradient=gradient, origin=origin, decompose=decompose)


def _controls(scaling, block_size, denom_tol, root_tol, min_gap, gap_tol, canonical_tol, tol,
              origin, gradient, decompose):
    if any(not isinstance(v, (bool, np.bool_)) for v in (gradient, decompose)):
        raise ValueError('gradient and decompose must be boolean')
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or not isinstance(denom_tol, Real) or isinstance(denom_tol, bool)
            or not np.isfinite(denom_tol) or denom_tol < 0
            or any(not isinstance(t, Real) or isinstance(t, bool) or not np.isfinite(t) or t <= 0
                   for t in (root_tol, min_gap, gap_tol, canonical_tol, tol))):
        raise ValueError('invalid block size, gap or residual tolerance')
    origin = np.zeros(3) if origin is None else host(origin)
    if origin.dtype.kind not in 'fiu' or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must contain three finite coordinates in bohr')
    scale = cis_d._scale(scaling)
    return scale, origin


def _driver(td, state, *, auxbasis, scaling, block_size, denom_tol, root_tol, min_gap,
            gap_tol, canonical_tol, tol, max_cycle, max_memory, gradient, origin, decompose,
            dh=None):
    """Shared RI pair, canonical-orbital and observable assembly for RHF and RKS."""
    scale, origin = _controls(scaling, block_size, denom_tol, root_tol, min_gap, gap_tol, canonical_tol,
                              tol, origin, gradient, decompose)
    mf = td._scf
    grid_block = 512 if dh is None else dh.grid_block
    moving = True if dh is None else dh.moving
    full, active, w, mask = td_window_grad._lift(td, state)
    _, amps, _, work = _td_reference.prepare(full, state, grid_block, root_tol, max_memory,
                                             tda_only=dh is None, max_cycle=max_cycle)
    xp, occ, omega, _, _, tda = amps
    mol, no = mf.mol, int(np.count_nonzero(occ))
    nv = mol.nao-no
    auxbasis = cis_d._doubles_basis(mol, auxbasis)
    aux = df.make_auxmol(mol, auxbasis)
    work += _workspace(mol, aux, w, active, block_size)
    if not tda:
        work += 8.e-6*12*int(active.sum())**2
    if dh is not None and dh.rs is not None:
        work += 8.e-6*aux.nao*(aux.nao+4*mol.nao**2)
    if work > (mf.max_memory if max_memory is None else max_memory):
        raise MemoryError(f'estimated CIS(D) derivative workspace {work:.1f} MB exceeds max_memory')
    if xp is not np:
        from ._tda_gpu import check_memory
        check_memory(work)
    canonical = td_window_grad._canonical(mf, None, canonical_tol)
    occ_ids, vir_ids = np.flatnonzero(occ), np.flatnonzero(occ == 0)
    order = xp.asarray(np.r_[occ_ids, vir_ids])
    c, eps = mf.mo_coeff[:, order], xp.asarray(mf.mo_energy)[order]
    io = np.searchsorted(occ_ids, w.occupied)
    iv = np.searchsorted(vir_ids, w.virtual)
    i, a = xp.asarray(io), xp.asarray(iv)
    gap = eps[no+a][None, :] - eps[i][:, None]
    if not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')
    indices = np.r_[io, no+iv]
    fit = Fit(mol, aux, c, indices)
    b = (np.sqrt(2.)*xp.asarray(td.xy[state-1][0]) if dh is None
         else dh.project(td, state, xp, tda))
    sign = 1 if td.singlet else -1
    d0 = 2*c[:, :no] @ c[:, :no].T
    with mol.with_common_orig(origin):
        pos = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    nuclear = mol.atom_charges() @ (mol.atom_coords()-origin)

    # Keep MP2 and the excitation shift separate. A range-separated
    # compatibility control can change the latter's three-center operator.
    ground_scale = scale[:2] if dh is None else dh.ground_scale
    mp = differentiate(fit.active, gap, omega, None, sign, scale, ground_scale,
                       block_size, denom_tol)
    y0 = fit.orbitals(mp.factors)
    ri0 = fit.gradient(mp.factors) if gradient else None
    if dh is not None and dh.rs is not None:
        fit = Fit(mol, aux, c, indices, rs=dh.rs)
    pair = differentiate(fit.active, gap, omega, b, sign, scale, (0., 0.),
                         block_size, denom_tol)

    def embed(t):
        f = xp.zeros((no, nv))
        f[i[:, None], a] = t
        return f

    def evaluate(excited):
        extra = {}
        if not excited:
            do, dv = xp.zeros((no, no)), xp.zeros((nv, nv))
            transitions = None
            y = y0
        else:
            if dh is None:
                adj, extra = _cis_adjoint(td, omega, b, mask, pair.singles, xp, root_tol, min_gap)
                u = (1+pair.shift)*b + adj
                do, dv, y, transitions = _cis_terms(full, c, no, embed(b), embed(u), xp)
            else:
                do, dv, y, transitions, extra = dh.terms(td, full, c, no, d0, embed, omega,
                                                          mask, pair, xp, root_tol, min_gap)
            y += y0 + fit.orbitals(pair.factors)
            do[i[:, None], i] += pair.occupied
            dv[a[:, None], a] += pair.virtual
        do[i[:, None], i] += mp.occupied
        dv[a[:, None], a] += mp.virtual
        diff, weighted, info = _relax(full, c, eps, no, do, dv, y, active, io, iv,
                                      gap_tol, tol, max_cycle, xp)
        if not info['rotation_residual'] <= max(1.e-7, 10*root_tol):
            raise RuntimeError('nonstationary equivalent orbital rotations')
        dm = d0+diff
        moment = nuclear - host(xp.einsum('xij,ij->x', pos, dm))
        if not np.isfinite(moment).all():
            raise RuntimeError('nonfinite CIS(D) dipole')
        out = dict(density=dm, dipole=moment, **info, **extra)
        if gradient:
            ri = ri0+fit.gradient(pair.factors) if excited else ri0
            if dh is None:
                g = _nuclear(full, d0, diff, weighted, transitions, xp)
            else:
                g, out['grid'] = dh.nuclear(full, d0, diff, weighted, transitions, xp)
            g = g + ri
            if not np.isfinite(g).all():
                raise RuntimeError('nonfinite CIS(D) gradient')
            out.update(gradient=g, ri_gradient=ri)
        if excited:
            out.update(components=host(pair.components), mp2_components=host(mp.mp2),
                       min_abs_denominator=pair.closest, shift_derivative=pair.shift)
        return out

    out = evaluate(True)
    ground = evaluate(False)
    out.update({'ground_'+k: v for k, v in ground.items()})
    mp2 = float(out['mp2_components'] @ ground_scale)
    correction = float(out['components'] @ scale)
    e0 = float(mf.e_tot)+mp2
    out.update(state=int(state), singlet=bool(td.singlet), backend='cpu' if xp is np else 'gpu',
               cis=omega, correction=correction, excitation=omega+correction,
               mp2=mp2, ground_energy=e0, energy=e0+omega+correction, origin=origin.copy(),
               scaling=scale, channels=cis_d._CHANNELS, auxbasis=auxbasis, naux=aux.nao,
               occupied=w.occupied, virtual=w.virtual, pair_mask=mask, pair_count=int(active.sum()),
               canonical_residual=canonical, workspace_mb=work, difference=out['density']-ground['density'],
               excitation_dipole=out['dipole']-ground['dipole'])
    if gradient:
        out['excitation_gradient'] = out['gradient']-ground['gradient']
    if decompose:
        parent = _td_response.quadratic(full, amps, block_size=grid_block, tol=tol, max_cycle=max_cycle,
                                        root_tol=root_tol, window=td_window_grad._Rotations(active, gap_tol))
        densities = (d0, ground['density']-d0, parent.difference, out['difference']-parent.difference)
        parts = {}
        scf_key, root_key = ('rhf', 'cis') if dh is None else ('rks', 'uncorrected')
        for k, e, d in zip((scf_key, 'mp2', root_key, 'correction'),
                           (float(mf.e_tot), mp2, omega, correction), densities):
            mu = -host(xp.einsum('xij,ij->x', pos, d))
            if k == scf_key:
                mu += nuclear
            parts[k] = dict(energy=e, density=d, dipole=mu)
        if gradient:
            if dh is None:
                g0 = host(mf.nuc_grad_method().kernel())
            else:
                w0 = (2*c[:, :no]*eps[:no]) @ c[:, :no].T
                g0 = dh.nuclear(full, d0, xp.zeros_like(d0), w0, None, xp)[0]
            gw = triplet_grad._contract(full, parent, grid_block, moving)[0]-g0
            parts[scf_key]['gradient'] = g0
            parts['mp2']['gradient'] = ground['gradient']-g0
            parts[root_key]['gradient'] = gw
            parts['correction']['gradient'] = out['excitation_gradient']-gw
        out['parts'] = parts
    return out


def kernel(td, state=1, **kwargs):
    """Total state energy gradient in Eh/bohr, as a NumPy array."""
    return analyze(td, state, gradient=True, **kwargs)['gradient']


def dipole(td, state=1, **kwargs):
    """Static total dipole in e bohr. Skips nuclear derivatives."""
    return analyze(td, state, gradient=False, **kwargs)['dipole']
