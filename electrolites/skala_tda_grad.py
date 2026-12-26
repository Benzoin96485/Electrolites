"""Skala TDA energy derivatives and spin-resolved singles overlaps.

For a normalized TDA root, the Rayleigh quotient is the second
derivative along the AO density path P + z T + z² Q/2. T is the
symmetric transition density and Q the unrelaxed difference density.
Its derivative needs first-order orbitals but no eigenvector response.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf import gto

from . import _skala
from ._nuclear_response import _origin
from ._polar_response import _orbitals, static_response
from ._skala_moving_grid import _moving_features, explicit_xc
from .skala_hessian import Hessian, _j_deriv, _solve_nuclear


def _scalar(value, name, bound=np.inf):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 < value <= bound):
        raise ValueError(f'invalid {name}')
    return float(value)


def _amplitudes(td):
    x, y = zip(*td.xy)
    if np.any(y):
        raise NotImplementedError('Skala TDA derivatives require zero de-excitation amplitudes')
    if td.singlet is None:
        return tuple(np.stack(blocks) for blocks in zip(*x))
    a = np.stack(x)
    return a, a if td.singlet else -a


class _States:
    """Keep the solved orbitals and X fixed even if an SCF scanner moves."""

    def __init__(self, td):
        self.reference = Hessian(td._scf)
        self.mol = td._scf.mol.copy()
        self.singlet = td.singlet
        self.e = np.array(td.e)
        self.x = _amplitudes(td)
        self.residuals = np.array(td.residuals)
        self.min_static = td._min_static
        blocks = self.x if self.singlet is None else self.x[:1]
        self.dimension = sum(a[0].size for a in blocks)

    def orbitals(self):
        c = self.reference._coeff
        o = self.reference._occupations
        if c.ndim == 2:
            return [(c[:, o > 0], c[:, o == 0])]*2
        return [(a[:, w > 0], a[:, w == 0]) for a, w in zip(c, o)]

    def index(self, state):
        if (isinstance(state, bool) or not isinstance(state, Integral)
                or not 1 <= state <= len(self.e)):
            raise ValueError('use an available one-based Skala TDA state')
        return int(state)-1


def _states(td):
    if getattr(td, '_casida', False):
        raise NotImplementedError('Skala excited-state derivatives and tracking require TDA')
    ref = getattr(td, '_tda_states', None)
    if ref is None:
        raise RuntimeError('solve the Skala TDA roots first')
    if (td._scf is not ref.reference.base or td.singlet != ref.singlet
            or td.frozen is not None or td.wfnsym is not None
            or td.xy is None or not np.array_equal(td.e, ref.e)
            or not np.array_equal(td.residuals, ref.residuals)
            or not np.all(td.converged)
            or any(not np.array_equal(x, y) for x, y in zip(ref.x, _amplitudes(td)))):
        raise RuntimeError('stale Skala TDA roots, repeat the excitation calculation')
    return ref


def _overlap(left, right):
    """Exact overlap of normalized spin-conserving single replacements."""
    if (left.singlet != right.singlet
            or left.mol.nelec != right.mol.nelec
            or not np.array_equal(left.mol.atom_charges(), right.mol.atom_charges())):
        raise ValueError('state tracking requires matching atoms, electron counts and spin channels')
    s = gto.intor_cross('int1e_ovlp', left.mol, right.mol)
    overlap = np.zeros((len(left.e), len(right.e)))
    d1, d2 = np.zeros(len(left.e)), np.zeros(len(right.e))
    prefactor = 1.
    for (o, v), (p, w), x, y in zip(left.orbitals(), right.orbitals(), left.x, right.x):
        if not o.shape[1]:
            continue
        a = o.T @ s @ p
        if np.min(np.linalg.svd(a, compute_uv=False)) < 1.e-7:
            raise RuntimeError('singular occupied overlap, use a smaller geometry step')
        prefactor *= np.linalg.det(a)
        b, c = v.T @ s @ p, o.T @ s @ w
        # Ratios to the occupied determinant for one row or column change.
        column_ratio = np.linalg.solve(a, c)
        row_ratio = np.linalg.solve(a.T, b.T)
        d1 += np.einsum('ia,xia->x', row_ratio, x)
        d2 += np.einsum('ia,xia->x', column_ratio, y)
        # Same-spin double replacement has one extra Schur-complement term.
        schur = v.T @ s @ w-b @ column_ratio
        inv_x = np.linalg.solve(a[None], x)
        overlap += np.einsum('xjb,yjb->xy', inv_x @ schur, y)
    return prefactor*(overlap+np.outer(d1, d2))


def _isolation(td, ref, index, min_gap):
    """Check both neighbours, obtaining an extra root at a truncated upper edge."""
    gap_limit = _scalar(min_gap, 'minimum root gap')
    e, r = ref.e, ref.residuals
    if index == len(e)-1 and len(e) < ref.dimension:
        # Do not replace the caller's amplitudes, root list or checkpoint.
        mf = td._scf
        if (mf.mol is not ref.reference.mol
                or not np.array_equal(mf.mol.atom_coords(), ref.mol.atom_coords())
                or not np.array_equal(mf.mo_coeff, ref.reference._coeff)
                or not np.array_equal(mf.mo_energy, ref.reference._energy)):
            raise RuntimeError('retain an extra TDA root before changing the reference')
        guard = copy(td)
        guard.chkfile = None
        guard.kernel(nstates=len(e)+1)
        candidate = _states(guard)
        if np.max(abs(e-candidate.e[:-1])) > max(1.e-7, 5*max(r.max(), candidate.residuals.max())):
            raise RuntimeError('Skala TDA root ordering changed in the extended solve')
        e, r = candidate.e, candidate.residuals
    other = np.arange(len(e)) != index
    gaps = np.r_[e[index], abs(e[other]-e[index])]
    uncertainty = r[index]+np.r_[0., r[other]]
    if np.any(gaps <= np.maximum(gap_limit, 10*uncertainty)):
        raise RuntimeError('unresolved or nearly degenerate Skala TDA state')
    return float(gaps.min())


def state_overlap(td, other):
    return _overlap(_states(td), _states(other))


def follow_state(td, other, state, min_overlap, min_margin, min_gap, return_info):
    """Match a root to another stored spectrum, requiring a unique mutual match."""
    min_overlap = _scalar(min_overlap, 'minimum overlap', 1.)
    min_margin = _scalar(min_margin, 'minimum margin', 1.)
    left, right = _states(td), _states(other)
    i = left.index(state)
    overlap = abs(_overlap(left, right))
    j = int(np.argmax(overlap[i]))
    best = float(overlap[i, j])
    competitor = max(np.delete(overlap[i], j).max(initial=0.),
                     np.delete(overlap[:, j], i).max(initial=0.))
    if best < min_overlap or best-competitor < min_margin:
        raise RuntimeError('weak or ambiguous Skala TDA state overlap, reduce the step or add roots')
    gaps = (_isolation(td, left, i, min_gap), _isolation(other, right, j, min_gap))
    if return_info:
        return dict(state=j+1, overlap=best, margin=float(best-competitor), gaps=gaps)
    return j+1


def _densities(mf, orbitals, field, nuclear, x):
    """Return (P,T,Q) and first derivatives along the ground-state response."""
    co, cv, _, restricted, _ = orbitals
    s = mf.get_ovlp()
    size = 3*int(field is not None)+3*mf.mol.natm*int(nuclear is not None)
    s1 = np.zeros((size, *s.shape))
    if nuclear is not None:
        s1[-3*mf.mol.natm:] = nuclear.s1.reshape(-1, *s.shape)
    values, derivatives = [], []
    for spin, u in enumerate(x):
        k = 0 if restricted else spin
        o, v = co[k], cv[k]
        tangents = []
        if field is not None:
            tangents.append(v @ field['us'][k])
        if nuclear is not None:
            tangents.append(nuclear.dc[k].reshape(3*mf.mol.natm, *o.shape))
        do = np.concatenate(tangents)
        # Transport the virtual span by orthogonality, with no internal
        # skew rotation. No division by occupied or virtual splittings.
        dv = -o @ (do.swapaxes(-1, -2) @ s @ v + o.T @ s1 @ v)
        dv -= .5*v @ (v.T @ s1 @ v)
        w, y = v @ u.T, o @ u
        dw, dy = dv @ u.T, do @ u
        values.append(np.stack((o @ o.T, .5*(w @ o.T+o @ w.T), w @ w.T-y @ y.T)))
        d = np.stack((do @ o.T, .5*(dw @ o.T+do @ w.T), dw @ w.T-dy @ y.T))
        derivatives.append(d+d.swapaxes(-1, -2))
    p = np.stack(values, axis=1)
    dp = np.stack(derivatives, axis=2)
    charges = np.einsum('nxsmk,mk->nxs', dp, s)+np.einsum('nsmk,xmk->nxs', p, s1)
    if not np.max(abs(charges)) < 1.e-7:
        raise RuntimeError('inconsistent Skala TDA orbital transport')
    return p, dp


def _xc(mf, values, derivatives, nuclear):
    """d²/dz² E_xc[P+z T+z² Q/2], including density and grid response."""
    import torch
    with torch.enable_grad():
        base = torch.as_tensor(values, device=mf.device)
        shifts = torch.as_tensor(derivatives, device=mf.device)
        t = base.new_zeros(shifts.shape[1], requires_grad=True)
        z = base.new_zeros((), requires_grad=True)
        p, transition, q = base + torch.einsum('x,nxsij->nsij', t, shifts)
        density = p+z*transition+.5*z*z*q
        if nuclear is None:
            features = _skala._features(mf.mol, mf.grids, density, mf.device, mf.block_size)
        else:
            delta = t[-3*mf.mol.natm:].reshape(-1, 3)
            features = _moving_features(mf, density, delta)
        exc = mf._model.get_exc(features)
        first, = torch.autograd.grad(exc, z, create_graph=True)
        value, = torch.autograd.grad(first, z, create_graph=True)
        derivative, = torch.autograd.grad(value, t)
    return float(value.detach()), derivative.cpu().numpy()


def _rayleigh(mf, values, derivatives, r, nuclear):
    """Excitation energy and its derivatives at fixed normalized amplitudes."""
    p, transition, q = values.sum(axis=1)
    dp, dt, dq = derivatives.sum(axis=2)
    mol = mf.mol
    f = mf.get_hcore()+mf.get_j(mol, p)
    jt = mf.get_j(mol, transition)
    f1 = mf.get_j(mol, dp)
    if r is not None:
        f1[:3] += r
    value = (q*f).sum()+(transition*jt).sum()
    derivative = np.einsum('xij,ij->x', dq, f)+2*np.einsum('xij,ij->x', dt, jt)
    if nuclear is not None:
        f1[-3*mol.natm:] += nuclear.core_j.reshape(-1, mol.nao, mol.nao)
        dj = _j_deriv(mol, transition)
        derivative[-3*mol.natm:] += np.einsum('axij,ij->ax', dj, transition).ravel()
    derivative += np.einsum('xij,ij->x', f1, q)
    xc, dxc = _xc(mf, values, derivatives, nuclear)
    return float(value+xc), derivative+dxc


class Gradients:
    """Analytic total TDA gradients and optional relaxed permanent dipoles."""

    def __init__(self, td, *, tol=1.e-7, max_cycle=80, min_gap=1.e-5):
        self.base = td
        self._ref = _states(td)
        self.min_gap = _scalar(min_gap, 'minimum root gap')
        self.tol = _scalar(tol, 'response tolerance')
        if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
            raise ValueError('use a positive iteration limit')
        self.max_cycle = int(max_cycle)
        self._settings = None
        self.de = None

    def _responses(self, mf, dm, moving, electric):
        """Reuse the same first-order SCF solutions for different excited roots."""
        if self._settings != (self.tol, self.max_cycle):
            self._settings = (self.tol, self.max_cycle)
            self._field = self._nuclear = self._ground = None
        if electric and self._field is None:
            r = mf.mol.intor_symmetric('int1e_r', comp=3)
            self._field = static_response(mf, r, np, self.tol, self.max_cycle)
        if moving and self._nuclear is None:
            mixed = explicit_xc(mf, dm)[2]
            self._nuclear = _solve_nuclear(mf, dm, mixed, self.tol, self.max_cycle)
        return (self._field if electric else None, self._nuclear if moving else None)

    def _evaluate(self, state, moving, electric):
        td, mf = self.base, self.base._scf
        ref = _states(td)
        if self._ref is not ref:
            raise RuntimeError('stale Skala TDA derivative driver, construct a new one')
        dm = ref.reference._check()
        i = ref.index(state)
        if ref.min_static is not None and not ref.min_static > 1.e-7:
            raise RuntimeError('unstable or singular Skala static response in the TDA channel')
        if ref.residuals[i] > 3.e-6:
            raise RuntimeError('tighten the Skala TDA residual for derivatives')
        orbitals = _orbitals(mf, np)
        if any(np.any(g <= 1.e-7) for g in orbitals[2]):
            raise ValueError('Skala TDA derivatives require a positive orbital gap')
        if any(o.shape[1]+v.shape[1] != mf.mol.nao for o, v in zip(*orbitals[:2])):
            raise NotImplementedError('Skala TDA derivatives need a full-rank MO basis')
        gap = _isolation(td, ref, i, self.min_gap)
        result = dict(state=i+1, root_gap=gap, residual=float(ref.residuals[i]),
                      excitation_energy=float(ref.e[i]), energy=float(mf.e_tot+ref.e[i]))
        if ref.min_static is not None:
            result['min_static'] = ref.min_static
        with _origin(mf.mol):
            field, nuclear = self._responses(mf, dm, moving, electric)
            r = field['int_r'] if electric else None
            values, derivatives = _densities(mf, orbitals, field, nuclear, [x[i] for x in ref.x])
            energy, derivative = _rayleigh(mf, values, derivatives, r, nuclear)
            result['energy_error'] = abs(energy-ref.e[i])
            if (not result['energy_error'] < 2.e-6 or not np.isfinite(derivative).all()):
                raise RuntimeError('inconsistent Skala TDA Rayleigh quotient or derivative')
            if electric:
                ground = mf.dip_moment(unit='AU', verbose=0)
                result.update(field_residual=field['residual'], ground_dipole=ground,
                              difference_dipole=-derivative[:3], dipole=ground-derivative[:3])
            if moving:
                if self._ground is None:
                    self._ground = mf.nuc_grad_method().kernel()
                ground = self._ground.copy()
                excited = derivative[-3*mf.mol.natm:].reshape(-1, 3)
                total = ground+excited
                error = max(abs(total.sum(0)).max(), abs(excited.sum(0)).max())
                if not error < 2.e-5:
                    raise RuntimeError('Skala TDA gradient violates translation invariance')
                xyz = mf.mol.atom_coords()
                centered = xyz-xyz.mean(axis=0)
                result.update(nuclear_residual=nuclear.residual, translation_error=float(error),
                              ground_gradient=ground, excitation_gradient=excited, gradient=total,
                              rotation_gradient=np.cross(centered, total).sum(axis=0),
                              excitation_rotation_gradient=np.cross(centered, excited).sum(axis=0))
        return result

    def kernel(self, state=1, *, with_dipole=False, return_info=False):
        """Total excited-state gradient in Eh/bohr for a one-based root."""
        self.de = None
        self.result = None
        self.result = self._evaluate(state, True, with_dipole)
        self.de = self.result['gradient']
        return self.result if return_info else self.de

    def relaxed_dipole(self, state=1, *, return_info=False):
        """Excited-state permanent dipole including orbital relaxation, in a.u."""
        result = self._evaluate(state, False, True)
        return result if return_info else result['dipole']
