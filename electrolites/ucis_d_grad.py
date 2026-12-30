"""Analytic total-state RI-CIS(D) gradients and permanent moments for UHF.

Real spin-conserving CIS on conventional UHF in vacuum. See
docs/M3_UCIS_D_GRAD.md for definitions, limits and numerical tests.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf import df

from . import _cisd_ri, _td_reference, _td_response, _utd, _utd_response
from . import cis_d, cis_d_grad, td_window_grad, utd_cpcm
from ._doubles_window import _SelectedResponse, _Selection
from ._frozen_td import core_count
from ._nuclear_response import _origin
from ._population import array_module, host, real_array
from ._ucisd_pair_response import differentiate

__all__ = ['analyze', 'kernel', 'dipole']


class _Space:
    """One spin's full orbitals and fixed window, in canonical MO order."""

    def __init__(self, c, eps, n, window, mask, xp):
        self.c, self.eps, self.n, self.xp = c, eps, n, xp
        self.o, self.v = c[:, :n], c[:, n:]
        self.io = np.asarray(window.occupied)
        self.iv = np.asarray(window.virtual)-n
        self.i, self.a = xp.asarray(self.io), xp.asarray(self.iv)
        self.active = np.zeros((n, len(eps)-n), dtype=bool)
        self.active[np.ix_(self.io, self.iv)] = mask
        self.gap = eps[n:, None]-eps[:n]
        if not bool(xp.all(self.gap > 0)):
            raise ValueError('a positive reference orbital gap is required')
        self.selected_gap = self.gap.T[self.i[:, None], self.a]

    def embed(self, b):
        out = self.xp.zeros(self.active.shape)
        out[self.i[:, None], self.a] = b
        return out


def _prepare(td, state, max_cycle, xp, dh):
    mf, mol = td._scf, td.mol
    plain = copy(getattr(td, '_td', td))
    plain.frozen = None
    nelec, nmo, tda = _utd.reference(plain)
    _td_response._check_environment(plain)
    if dh is None and (not tda or hasattr(mf, 'xc') or getattr(td, 'with_solvent', None) is not None):
        raise NotImplementedError('use spin-conserving UHF CIS (TDA) in vacuum')
    if nmo != mol.nao:
        raise NotImplementedError('requires complete unrestricted orbital bases')
    if (not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
            or mf.e_tot is None or not np.isfinite(float(mf.e_tot))):
        raise ValueError('require a positive cycle count and a finite SCF energy')
    if xp is not np:
        if any(c.device.id != xp.cuda.runtime.getDevice() for c in mf.mo_coeff):
            raise ValueError('activate the GPU holding the reference orbitals')
        if any(c.dtype != xp.float64 for c in mf.mo_coeff):
            raise NotImplementedError('GPU derivatives require double precision orbitals')
    eps = real_array(xp, mf.mo_energy, 'orbital energies')
    if eps.shape != (2, nmo):
        raise ValueError('expected one orbital energy per MO and spin')
    overlap = xp.asarray(mf.get_ovlp())
    for c in mf.mo_coeff:
        if not bool(xp.allclose(c.T @ overlap @ c, xp.eye(nmo), rtol=0., atol=1.e-8)):
            raise ValueError('nonorthonormal unrestricted reference orbitals')

    omega = _td_response._energy(td, state)
    occ = host(mf.mo_occ)
    if isinstance(td, _SelectedResponse):
        if not np.array_equal(td._occ, occ):
            raise ValueError('the occupations have changed since solving the window')
        windows, mask = td._windows, td.pair_mask
    else:
        nc = core_count(getattr(td, 'frozen', None), occ.sum(axis=0), min(nelec))
        windows = tuple(_Selection(tuple(range(nc, n)), tuple(range(n, nmo))) for n in nelec)
        mask = None
    _, x, y = _utd._existing(td, windows, tda, xp)
    metric = x @ x.T if tda else x @ x.T-y @ y.T
    if not bool(xp.allclose(metric, xp.eye(len(x)), atol=1.e-7, rtol=0.)):
        raise ValueError('alpha and beta amplitudes violate joint X,Y normalization')
    if isinstance(td, _SelectedResponse):
        td.pack(x if tda else xp.hstack((x, y)))
    masks = (True, True) if mask is None else mask
    spaces = [_Space(c, e, n, w, m, xp) for c, e, n, w, m in
              zip(mf.mo_coeff, eps, nelec, windows, masks)]
    return plain, spaces, windows, mask, omega, x[state-1], None if tda else y[state-1], overlap


def _canonical(mf, spaces, canonical_tol, xp):
    fock = mf.get_fock()
    canonical = float(np.max([float(abs(p.c.T @ f @ p.c-xp.diag(p.eps)).max())
                              for p, f in zip(spaces, fock)]))
    if not canonical <= canonical_tol:
        raise ValueError(f'canonical Fock residual {canonical:.3g} exceeds {canonical_tol:.3g}')
    return canonical


def _workspace(mf, aux, spaces, block_size, max_cycle, max_memory, xp, dh, tda):
    limit = mf.max_memory if max_memory is None else max_memory
    if not isinstance(limit, Real) or isinstance(limit, bool) or not np.isfinite(limit) or limit <= 0:
        raise ValueError('use a positive finite memory limit')
    pairs = sum(p.active.size for p in spaces)
    kind, grid_block = (None, 512) if dh is None else (dh.kind, dh.grid_block)
    if not isinstance(grid_block, Integral) or isinstance(grid_block, bool) or grid_block < 1:
        raise ValueError('use a positive integer grid_block')
    work = _td_reference._workspace(mf, pairs, kind, grid_block, False, True, max_cycle)
    n, a = mf.mol.nao, aux.nao
    count = sum(int(p.active.sum()) for p in spaces)
    strip = max(min(len(p.io), block_size)*len(p.iv)*q.selected_gap.size
                for p in spaces for q in spaces)
    work += 8.e-6*(6*count**2+28*a*n*n+10*a*a+22*strip+100*n*n)
    if not tda:
        work += 8.e-6*12*count**2
    if dh is not None and dh.rs is not None:
        work += 8.e-6*2*a*(a+4*n*n)
    if work > limit:
        raise MemoryError(f'estimated unrestricted derivative workspace {work:.1f} MB exceeds max_memory')
    if xp is not np:
        from ._tda_gpu import check_memory
        check_memory(work)
    return work, count


def _cis_terms(mf, spaces, b, u, xp):
    """Pull back u^T A b, including the cross-spin direct Coulomb terms."""
    t = xp.stack([xp.stack([p.v @ x.T @ p.o.T for p, x in zip(spaces, a)]) for a in (b, u)])
    kernel = mf.gen_response(hermi=0)(t.swapaxes(0, 1))
    do, dv, orbital = [], [], []
    for p, x, y, f in zip(spaces, b, u, kernel):
        do.append(-.5*(x @ y.T+y @ x.T))
        dv.append(.5*(x.T @ y+y.T @ x))
        z = xp.zeros_like(p.c)
        for q, v in zip(p.c.T @ f @ p.c, (y, x)):
            z[:, :p.n] += q.T[:, p.n:] @ v.T
            z[:, p.n:] += q[:, :p.n] @ v
        orbital.append(z)
    return do, dv, orbital, t


def _relax(mf, spaces, ground, do, dv, y, overlap, gap_tol, tol, max_cycle, xp, gradient):
    """Eliminate the two sets of OO/VV rotations, then solve coupled UHF or UKS."""
    diff, rhs, info = [], [], {}
    errors = []
    for label, p, a, b, z in zip(('alpha', 'beta'), spaces, do, dv, y):
        n, e = p.n, p.eps
        rotations = td_window_grad._Rotations(p.active, gap_tol)
        ao, eo = cis_d_grad._adjust(rotations, 'occupied', p.active, p.io, e[:n], a, z[:n, :n])
        av, ev = cis_d_grad._adjust(rotations, 'virtual', p.active.T, p.iv, e[n:], b, z[n:, n:])
        errors.extend((eo, ev))
        info.update({label+'_'+k: v for k, v in rotations.info.items()})
        diff.append(p.o @ ao @ p.o.T + p.v @ av @ p.v.T)
        rhs.append(z[n:, :n]-z[:n, n:].T)
    diff = xp.stack(diff)
    response = mf.gen_response(hermi=1)
    field = response(diff)
    for g, p, f in zip(rhs, spaces, field):
        g += 2*p.v.T @ f @ p.o
    z, res = _utd_response._coupled(response, [p.o for p in spaces], [p.v for p in spaces],
                                     [p.gap for p in spaces], rhs, xp, tol, max_cycle)
    diff += z
    info.update(orbital_residual=res, rotation_residual=float(np.max(errors)))
    if not gradient:
        return diff, None, info
    # The stationary MO-column derivative is symmetric. Its contraction
    # with the overlap derivative includes the full relaxed Fock source.
    w = xp.zeros_like(ground[0])
    for p, y0, f, d0, d in zip(spaces, y, field+response(z), ground, diff):
        w += p.c @ (.5*y0) @ p.c.T
        w += (p.c*p.eps) @ p.c.T @ overlap @ (d0+d)
        w += p.c @ p.c.T @ f @ d0
    return diff, .5*(w+w.T), info


def _nuclear(td, ground, diff, weighted, transitions, xp):
    """Polarize the spin-conserving UHF integral derivatives."""
    if xp is np:
        obj, contract = td._scf, utd_cpcm._cpu_integrals
    else:
        obj, contract = td, utd_cpcm._gpu_integrals
    zero = xp.zeros_like(diff)

    def term(d0, d, w, t):
        return contract(obj, d0, d, t+t.swapaxes(1, 2), t-t.swapaxes(1, 2), w, ((1., 0.),))

    with _origin(td.mol):
        if transitions is None:
            return term(ground, diff, weighted, zero)
        p, q = transitions
        g = term(ground, diff, weighted, .5*(p+q))
        if float(abs(p-q).max()) > 0:
            g -= term(zero, zero, zero[0], .5*(p-q))
            g += td._scf.nuc_grad_method().grad_nuc()
        return g


def analyze(td, state=1, *, auxbasis=None, scaling=(1., 1., 1., 1.),
            block_size=4, denom_tol=1.e-8, root_tol=1.e-7, min_gap=1.e-6,
            gap_tol=1.e-7, canonical_tol=1.e-6, tol=1.e-10, max_cycle=80,
            max_memory=None, gradient=True, origin=None, decompose=False):
    """Differentiate E(UHF) + E(RI-UMP2) + omega(CIS) + Delta(CIS(D)).

    Use the one-based spin-conserving UHF CIS root and weights of
    cis_d.analyze. CTss and CTos also weight ground RI-UMP2 over the
    same orbital lists. A pair mask only limits the response. Densities
    are alpha and beta AO matrices on the reference device. Permanent
    moments include the nuclei, with origin in bohr. gradient=False
    skips nuclear derivatives. decompose=True returns four additive
    contributions, including a separate uncorrected CIS derivative.
    """
    return _driver(td, state, auxbasis=auxbasis, scaling=scaling, block_size=block_size,
                   denom_tol=denom_tol, root_tol=root_tol, min_gap=min_gap, gap_tol=gap_tol,
                   canonical_tol=canonical_tol, tol=tol, max_cycle=max_cycle, max_memory=max_memory,
                   gradient=gradient, origin=origin, decompose=decompose)


def _driver(td, state, *, auxbasis, scaling, block_size, denom_tol, root_tol, min_gap,
            gap_tol, canonical_tol, tol, max_cycle, max_memory, gradient, origin, decompose,
            dh=None):
    """Shared spin-resolved doubles and orbital derivatives for UHF and UKS."""
    scale, origin = cis_d_grad._controls(scaling, block_size, denom_tol, root_tol, min_gap,
                                         gap_tol, canonical_tol, tol, origin, gradient, decompose)
    mf, mol = td._scf, td.mol
    if not mf.converged or mf.mo_coeff is None:
        raise ValueError('the unrestricted reference must be converged')
    xp = array_module(mf.mo_coeff[0])
    plain, spaces, windows, mask, omega, x, y, overlap = _prepare(td, state, max_cycle, xp, dh)
    tda = y is None
    auxbasis = cis_d._doubles_basis(mol, auxbasis)
    aux = df.make_auxmol(mol, auxbasis)
    work, count = _workspace(mf, aux, spaces, block_size, max_cycle, max_memory, xp, dh, tda)
    canonical = _canonical(mf, spaces, canonical_tol, xp)
    gaps = [p.selected_gap for p in spaces]

    def fit_spins(rs=None):
        return [_cisd_ri.Fit(mol, aux, p.c, np.r_[p.io, p.n+p.iv], rs=rs) for p in spaces]

    def split(t):
        return [a.reshape(w.shape) for a, w in zip(xp.split(t, [windows[0].size]), windows)]

    fits = fit_spins()
    mp = differentiate([f.active for f in fits], gaps, omega, None, scale, scale[:2],
                       block_size, denom_tol)
    y0 = [fit.orbitals(t) for fit, t in zip(fits, mp.factors)]
    if gradient:
        ri0 = _cisd_ri.gradient(fits, mp.factors)
    # A mixed interaction affects only the excitation's three-center integrals.
    if dh is not None and dh.rs is not None:
        fits = fit_spins(dh.rs)
    b = split(x if tda or dh.projection == 'x' else x+y)
    pair = differentiate([f.active for f in fits], gaps, omega, b, scale, (0., 0.),
                         block_size, denom_tol)
    if gradient:
        ri = ri0+_cisd_ri.gradient(fits, pair.factors)
    db = xp.concatenate([a.ravel() for a in pair.singles])
    keep = None if mask is None else np.concatenate([m.ravel() for m in mask])

    def embed(t):
        return [p.embed(a) for p, a in zip(spaces, split(t))]

    if dh is None:
        adj, extra = cis_d_grad._cis_adjoint(td, omega, x, keep, db, xp, root_tol, min_gap)
        z = embed(x)
        u = embed((1+pair.shift)*x + adj)
    else:
        z, u, extra = dh.adjoint(td, omega, x, y, keep, db, pair.shift, embed, xp, root_tol, min_gap)
    channels = []
    for p, a in zip(spaces, b):
        amp = a[None]
        channels.append(_utd.Channel(p.o[:, p.i], p.v[:, p.a], amp, amp, amp))
    states = _utd.States(tuple(channels), np.array([omega]), tda, np.array([extra['root_residual']]))
    spin = _utd.spin_square(mf, states)
    d0 = xp.stack([p.o @ p.o.T for p in spaces])
    with mol.with_common_orig(origin):
        pos = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    nuclear = mol.atom_charges() @ (mol.atom_coords()-origin)

    def moment(dm):
        return -host(xp.einsum('xij,ij->x', pos, dm.sum(axis=0)))

    def evaluate(mode):
        if mode == 'ground':
            do = [xp.zeros((p.n, p.n)) for p in spaces]
            dv = [xp.zeros((len(p.eps)-p.n,)*2) for p in spaces]
            orbital, trans = y0, None
        else:
            left = u if mode == 'total' else z
            if dh is None:
                do, dv, orbital, trans = _cis_terms(mf, spaces, z, left, xp)
            else:
                do, dv, orbital, trans = dh.terms(mf, spaces, d0, z, left, xp)
            if mode == 'total':
                for s, fit in enumerate(fits):
                    orbital[s] += y0[s]+fit.orbitals(pair.factors[s])
        for component in {'ground': (mp,), 'total': (mp, pair), 'cis': ()}[mode]:
            for p, a, h, da, dv_part in zip(spaces, do, dv, component.occupied, component.virtual):
                a[p.i[:, None], p.i] += da
                h[p.a[:, None], p.a] += dv_part
        diff, w, info = _relax(mf, spaces, d0, do, dv, orbital, overlap, gap_tol, tol,
                               max_cycle, xp, gradient)
        if not info['rotation_residual'] <= max(1.e-7, 10*root_tol):
            raise RuntimeError('nonstationary equivalent orbital rotations')
        dm = d0+diff
        dip = nuclear+moment(dm)
        if not np.isfinite(dip).all():
            raise RuntimeError('nonfinite unrestricted dipole')
        record = dict(density=dm, dipole=dip, **info)
        if gradient:
            if dh is None:
                g = _nuclear(plain, d0, diff, w, trans, xp)
            else:
                g, record['grid'] = dh.nuclear(plain, d0, diff, w, trans, xp)
            if mode != 'cis':
                record['ri_gradient'] = ri if mode == 'total' else ri0
                g = g+record['ri_gradient']
            if not np.isfinite(g).all():
                raise RuntimeError('nonfinite unrestricted gradient')
            record['gradient'] = g
        return record

    out, ground = evaluate('total'), evaluate('ground')
    out.update({'ground_'+k: v for k, v in ground.items()})
    mp2 = float(host(mp.mp2) @ scale[:2])
    correction = float(host(pair.components) @ scale)
    e0 = float(mf.e_tot)+mp2
    out.update(state=int(state), reference='UHF' if dh is None else 'UKS',
               singlet=None, backend='cpu' if xp is np else 'gpu',
               cis=omega, correction=correction, excitation=omega+correction, mp2=mp2,
               mp2_components=host(mp.mp2), components=host(pair.components), ground_energy=e0,
               energy=e0+omega+correction, min_abs_denominator=pair.closest, shift_derivative=pair.shift,
               s2=float(spin['s2'][0]) if tda else None, reference_s2=spin['reference_s2'],
               origin=origin.copy(),
               scaling=scale, channels=cis_d._CHANNELS, auxbasis=auxbasis, naux=aux.nao,
               occupied=tuple(w.occupied for w in windows), virtual=tuple(w.virtual for w in windows),
               pair_mask=mask, pair_count=count, canonical_residual=canonical, workspace_mb=work,
               difference=out['density']-ground['density'],
               excitation_dipole=out['dipole']-ground['dipole'], **extra)
    if gradient:
        out['excitation_gradient'] = out['gradient']-ground['gradient']
    if decompose:
        bare = evaluate('cis')
        diff = bare['density']-d0
        densities = (d0, ground['density']-d0, diff, out['difference']-diff)
        parts = {}
        scf_key, root_key = ('uhf', 'cis') if dh is None else ('uks', 'uncorrected')
        for k, e, d in zip((scf_key, 'mp2', root_key, 'correction'),
                           (float(mf.e_tot), mp2, omega, correction), densities):
            mu = moment(d)
            if k == scf_key:
                mu += nuclear
            parts[k] = dict(energy=e, density=d, dipole=mu)
        if gradient:
            if dh is None:
                g0 = host(mf.nuc_grad_method().kernel())
            else:
                w0 = sum((p.o*p.eps[:p.n]) @ p.o.T for p in spaces)
                g0 = dh.nuclear(plain, d0, xp.zeros_like(d0), w0, None, xp)[0]
            gw = bare['gradient']-g0
            parts[scf_key]['gradient'] = g0
            parts['mp2']['gradient'] = ground['gradient']-g0
            parts[root_key]['gradient'] = gw
            parts['correction']['gradient'] = out['excitation_gradient']-gw
        out['parts'] = parts
    return out


def kernel(td, state=1, **kwargs):
    """Total UHF RI-CIS(D) state gradient in Eh/bohr, as a NumPy array."""
    return analyze(td, state, gradient=True, **kwargs)['gradient']


def dipole(td, state=1, **kwargs):
    """Static total moment in e bohr, skipping nuclear derivatives."""
    return analyze(td, state, gradient=False, **kwargs)['dipole']
