"""Skala TDA and Casida derivatives and spin-resolved root tracking.

For a metric-normalized root the Rayleigh quotient is the second
derivative along the AO density path P + z T + z² Q/2. T is the
symmetric transition density of X+Y and Q the sum of the unrelaxed
difference densities of X and Y separately. In TDA, Y vanishes.
Its derivative needs first-order orbitals but no eigenvector response.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf import gto

from . import _skala
from ._nuclear_response import _origin
from ._polar_response import _channels, _orbitals, static_response
from ._skala_moving_grid import _moving_features, explicit_xc
from .skala_hessian import Hessian, _j_deriv, _solve_nuclear


def _scalar(value, name, bound=np.inf):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 < value <= bound):
        raise ValueError(f'invalid {name}')
    return float(value)


def _amplitudes(td):
    """One array per spin, indexed by X/Y, root, occupied and virtual."""
    def spin(values):
        if td.singlet is None:
            return tuple(np.stack(blocks) for blocks in zip(*values))
        a = np.stack(values)
        return a, a if td.singlet else -a

    x, y = zip(*td.xy)
    if td._casida:
        return tuple(np.stack(blocks) for blocks in zip(spin(x), spin(y)))
    if np.any(y):
        raise RuntimeError('stale Skala TDA roots with nonzero de-excitation amplitudes')
    return tuple(a[None] for a in spin(x))


class _States:
    """Keep the solved orbitals and amplitudes fixed even if an SCF scanner moves."""

    def __init__(self, td):
        self.reference = Hessian(td._scf)
        self.mol = td._scf.mol.copy()
        self.singlet = td.singlet
        self.e = np.array(td.e)
        self.casida = td._casida
        self.vectors = _amplitudes(td)
        self.norm = np.sqrt(sum((a*a).sum(axis=(0, 2, 3)) for a in self.vectors))
        self.residuals = np.array(td.residuals)
        self.min_static = td._min_static
        blocks = self.vectors if self.singlet is None else self.vectors[:1]
        self.dimension = sum(a[0, 0].size for a in blocks)

    def orbitals(self):
        c = self.reference._coeff
        o = self.reference._occupations
        if c.ndim == 2:
            return [(c[:, o > 0], c[:, o == 0])]*2
        return [(a[:, w > 0], a[:, w == 0]) for a, w in zip(c, o)]

    def index(self, state):
        if (isinstance(state, bool) or not isinstance(state, Integral)
                or not 1 <= state <= len(self.e)):
            raise ValueError('use an available one-based Skala excitation state')
        return int(state)-1


def _states(td):
    ref = getattr(td, '_excited_states', None)
    if ref is None:
        raise RuntimeError('solve the Skala excitation roots first')
    if (td._scf is not ref.reference.base or td.singlet != ref.singlet
            or td._casida != ref.casida or td.frozen is not None or td.wfnsym is not None
            or td.xy is None or not np.array_equal(td.e, ref.e)
            or not np.array_equal(td.residuals, ref.residuals)
            or not np.all(td.converged)
            or any(not np.array_equal(x, y) for x, y in zip(ref.vectors, _amplitudes(td)))):
        raise RuntimeError('stale Skala excitation roots, repeat the excitation calculation')
    return ref


def _similarity(left, right):
    """Contract determinant overlaps separately for X and Y."""
    if left.casida != right.casida:
        raise ValueError('use the same excitation model on both sides of the match')
    if (left.singlet != right.singlet
            or left.mol.nelec != right.mol.nelec
            or left.mol.elements != right.mol.elements
            or not np.array_equal(left.mol.atom_charges(), right.mol.atom_charges())):
        raise ValueError('state tracking requires matching atoms, electron counts and spin channels')
    s = gto.intor_cross('int1e_ovlp', left.mol, right.mol)
    components = 2 if left.casida else 1
    overlap = np.zeros((components, len(left.e), len(right.e)))
    d1, d2 = np.zeros((components, len(left.e))), np.zeros((components, len(right.e)))
    prefactor = 1.
    for (o, v), (p, w), x, y in zip(left.orbitals(), right.orbitals(), left.vectors, right.vectors):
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
        d1 += np.einsum('ia,kxia->kx', row_ratio, x)
        d2 += np.einsum('ia,kxia->kx', column_ratio, y)
        # Same-spin double replacement has one extra Schur-complement term.
        schur = v.T @ s @ w-b @ column_ratio
        inv_x = np.linalg.solve(a[None, None], x)
        overlap += np.einsum('kxjb,kyjb->kxy', inv_x @ schur, y)
    overlap = prefactor*(overlap+d1[:, :, None]*d2[:, None, :])
    if not left.casida:
        return overlap[0], overlap[0]
    # Only the direct-sum Euclidean cosine is bounded. The indefinite
    # metric diagnoses normalization but must never rank competing roots.
    x, y = overlap
    cosine = (x+y)/np.outer(left.norm, right.norm)
    return cosine, x-y


def _isolation(td, ref, index, min_gap):
    """Check both neighbours, obtaining an extra root at a truncated upper edge."""
    gap_limit = _scalar(min_gap, 'minimum root gap')
    # In the doubled Casida problem the left eigenvector is (X,-Y).
    # Its Euclidean norm amplifies the residual near an instability.
    e, r = ref.e, ref.residuals*ref.norm
    if index == len(e)-1 and len(e) < ref.dimension:
        # Do not replace the caller's amplitudes, root list or checkpoint.
        mf = td._scf
        if (mf.mol is not ref.reference.mol
                or not np.array_equal(mf.mol.atom_coords(), ref.mol.atom_coords())
                or not np.array_equal(mf.mo_coeff, ref.reference._coeff)
                or not np.array_equal(mf.mo_energy, ref.reference._energy)):
            raise RuntimeError('retain an extra excitation root before changing the reference')
        guard = copy(td)
        guard.chkfile = None
        guard.kernel(nstates=len(e)+1)
        candidate = _states(guard)
        if np.max(abs(e-candidate.e[:-1])) > max(1.e-7, 5*max(r.max(), candidate.residuals.max())):
            raise RuntimeError('Skala excitation root ordering changed in the extended solve')
        e, r = candidate.e, candidate.residuals*candidate.norm
    other = np.arange(len(e)) != index
    gaps = np.r_[e[index], abs(e[other]-e[index])]
    uncertainty = r[index]+np.r_[0., r[other]]
    if np.any(gaps <= np.maximum(gap_limit, 10*uncertainty)):
        raise RuntimeError('unresolved or nearly degenerate Skala excitation state')
    return float(gaps.min())


def state_overlap(td, other):
    if td._casida or getattr(other, '_casida', False):
        raise NotImplementedError('Casida amplitudes are not CIS states, use state_similarity')
    return state_similarity(td, other)


def state_similarity(td, other, *, return_metric=False):
    values = _similarity(_states(td), _states(other))
    return values if return_metric else values[0]


def follow_state(td, other, state, min_overlap, min_margin, min_gap, return_info):
    """Match a root to another stored spectrum, requiring a unique mutual match."""
    min_overlap = _scalar(min_overlap, 'minimum overlap', 1.)
    min_margin = _scalar(min_margin, 'minimum margin', 1.)
    left, right = _states(td), _states(other)
    i = left.index(state)
    signed, metric = _similarity(left, right)
    overlap = abs(signed)
    j = int(np.argmax(overlap[i]))
    best = float(overlap[i, j])
    competitor = max(np.delete(overlap[i], j).max(initial=0.),
                     np.delete(overlap[:, j], i).max(initial=0.))
    if not (best >= min_overlap and best-competitor >= min_margin):
        raise RuntimeError('weak or ambiguous Skala excitation match, reduce the step or add roots')
    gaps = (_isolation(td, left, i, min_gap), _isolation(other, right, j, min_gap))
    if return_info:
        score = (dict(similarity=best, metric=float(metric[i, j]))
                 if left.casida else dict(overlap=best))
        return dict(state=j+1, margin=float(best-competitor), gaps=gaps, **score)
    return j+1


def _densities(mf, orbitals, field, nuclear, amplitudes):
    """Return (P,T,Q) and first derivatives along the ground-state response."""
    co, cv, _, restricted, _ = orbitals
    s = mf.get_ovlp()
    size = 3*int(field is not None)+3*mf.mol.natm*int(nuclear is not None)
    s1 = np.zeros((size, *s.shape))
    if nuclear is not None:
        s1[-3*mf.mol.natm:] = nuclear.s1.reshape(-1, *s.shape)
    values, derivatives = [], []
    for spin, u in enumerate(amplitudes):
        k = 0 if restricted else spin
        o, v = co[k], cv[k]
        # Only T couples X and Y. Q(X)+Q(Y) has no cross terms.
        w, y = v @ u.swapaxes(-1, -2), o @ u
        wt, yt = w.swapaxes(-1, -2), y.swapaxes(-1, -2)
        q = (w @ wt-y @ yt).sum(axis=0)
        w = w.sum(axis=0)
        values.append(np.stack((o @ o.T, .5*(w @ o.T+o @ w.T), q)))
        if not size:
            continue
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
        dw = dv @ u[:, None].swapaxes(-1, -2)
        dy = do @ u[:, None]
        dq = (dw @ wt[:, None]-dy @ yt[:, None]).sum(axis=0)
        dw = dw.sum(axis=0)
        d = np.stack((do @ o.T, .5*(dw @ o.T+do @ w.T), dq))
        derivatives.append(d+d.swapaxes(-1, -2))
    p = np.stack(values, axis=1)
    if not size:
        return p, None
    dp = np.stack(derivatives, axis=2)
    charges = np.einsum('nxsmk,mk->nxs', dp, s)+np.einsum('nsmk,xmk->nxs', p, s1)
    if not np.max(abs(charges)) < 1.e-7:
        raise RuntimeError('inconsistent Skala excitation orbital transport')
    return p, dp


def _xc(mf, values, derivatives, nuclear):
    """d²/dz² E_xc[P+z T+z² Q/2], including density and grid response."""
    import torch
    with torch.enable_grad():
        base = torch.as_tensor(values, device=mf.device)
        if derivatives is None:
            t = base.requires_grad_(True)
            p, transition, q = t
        else:
            shifts = torch.as_tensor(derivatives, device=mf.device)
            t = base.new_zeros(shifts.shape[1], requires_grad=True)
            p, transition, q = base + torch.einsum('x,nxsij->nsij', t, shifts)
        z = base.new_zeros((), requires_grad=True)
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


def _orbital_source(mf, values, spaces):
    """Differentiate the Rayleigh quotient with respect to vo rotations."""
    co, cv, _, restricted, _ = spaces
    p, transition, q = values.sum(axis=1)
    f = mf.get_hcore()+mf.get_j(mf.mol, p)
    jt = mf.get_j(mf.mol, transition)
    exc, adj = _xc(mf, values, None, None)
    energy = float((q*f).sum()+(transition*jt).sum()+exc)
    adj = .5*(adj+adj.swapaxes(-1, -2))
    adj[0] += mf.get_j(mf.mol, q)
    adj[1] += 2*jt
    adj[2] += f

    # For each symmetric D in P,T,Q, dD = W D + D W.T, with
    # W = (v u o.T - o u.T v.T) S. Only vo rotations are independent.
    s = mf.get_ovlp()
    kernel = (adj @ values).sum(axis=0) @ s
    if restricted:
        kernel = kernel.sum(axis=0, keepdims=True)
    blocks = [2*v.T @ (k-k.T) @ o for v, o, k in zip(cv, co, kernel)]
    return energy, np.concatenate([b.ravel() for b in blocks])


class Gradients:
    """Analytic total excited-state gradients and optional relaxed permanent dipoles."""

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

    def _prepare(self, state):
        td, mf = self.base, self.base._scf
        ref = _states(td)
        if self._ref is not ref:
            raise RuntimeError('stale Skala excitation derivative driver, construct a new one')
        dm = ref.reference._check()
        i = ref.index(state)
        if ref.min_static is not None and not ref.min_static > 1.e-7:
            raise RuntimeError('unstable or singular Skala static response in the selected spin channel')
        if ref.residuals[i] > 3.e-6:
            raise RuntimeError('tighten the Skala excitation residual for derivatives')
        orbitals = _orbitals(mf, np)
        if any(np.any(g <= 1.e-7) for g in orbitals[2]):
            raise ValueError('Skala excitation derivatives require a positive orbital gap')
        if any(o.shape[1]+v.shape[1] != mf.mol.nao for o, v in zip(*orbitals[:2])):
            raise NotImplementedError('Skala excitation derivatives need a full-rank MO basis')
        gap = _isolation(td, ref, i, self.min_gap)
        result = dict(state=i+1, root_gap=gap, residual=float(ref.residuals[i]),
                      excitation_energy=float(ref.e[i]), energy=float(mf.e_tot+ref.e[i]))
        if ref.min_static is not None:
            result['min_static'] = ref.min_static
        if ref.casida:
            result['deexcitation'] = float(sum((a[1, i]**2).sum() for a in ref.vectors))
        return result, dm, orbitals, [a[:, i] for a in ref.vectors]

    def _evaluate(self, state, moving, electric):
        result, dm, orbitals, amplitudes = self._prepare(state)
        mf = self.base._scf
        with _origin(mf.mol):
            field, nuclear = self._responses(mf, dm, moving, electric)
            r = field['int_r'] if electric else None
            values, derivatives = _densities(mf, orbitals, field, nuclear, amplitudes)
            energy, derivative = _rayleigh(mf, values, derivatives, r, nuclear)
            result['energy_error'] = abs(energy-result['excitation_energy'])
            if (not result['energy_error'] < 2.e-6 or not np.isfinite(derivative).all()):
                raise RuntimeError('inconsistent Skala excitation Rayleigh quotient or derivative')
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
                    raise RuntimeError('Skala excitation gradient violates translation invariance')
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

    def state_density(self, state=1):
        """Relaxed spin AO densities and symmetric transition for a single root.

        Each matrix has shape (2, nao, nao). For a restricted reference
        the two equal relaxed blocks describe a spin-independent probe.
        """
        result, _, spaces, amplitudes = self._prepare(state)
        mf = self.base._scf
        values, _ = _densities(mf, spaces, None, None, amplitudes)
        energy, source = _orbital_source(mf, values, spaces)
        error = abs(energy-result['excitation_energy'])
        if not error < 2.e-6 or not np.isfinite(source).all():
            raise RuntimeError('inconsistent Skala excitation Rayleigh quotient or derivative')
        data = _channels(mf, source[None], spaces, np, self.tol, self.max_cycle,
                         orbitals=True)
        # A Z-vector contracts a single vo block of a symmetric probe.
        # _channels returns both orientations multiplied by the occupancy.
        z = np.stack([d[0] for d in data['dms']])/(2*data['occ_fac'])
        if data['restricted']:
            z = np.repeat(.5*z, 2, axis=0)
        p, transition, q = values
        difference = q+z
        count = np.stack((p, transition, q, z))
        traces = np.einsum('ksij,ji->ks', count, mf.get_ovlp())
        traces[0] -= mf.mol.nelec
        trace_error = float(abs(traces).max())
        if not trace_error < 1.e-7:
            raise RuntimeError('inconsistent Skala excited-state electron counts')
        result.update(ground=p, transition=transition, unrelaxed_difference=q,
                      relaxation=z, difference=difference, total=p+difference,
                      trace_error=trace_error, response_residual=data['residual'],
                      energy_error=error)
        return result
