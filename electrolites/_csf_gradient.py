"""Analytical CSF-ROPT2 nuclear gradients on a fixed, isolated state."""
from numbers import Integral

import numpy as np
from pyscf import df

from . import _csf_projection as projection
from ._csf_numgrad import _isolated
from ._csf_response import Fitted, Inactive, Orbitals, _rotate, subset
from ._population import array_module, host


def _rotation(h, g, n, pair):
    """Change of coupling integrals under unit inactive rotation K_ij = 1."""
    block, i, j = pair
    axis = int(block == 'i')

    def change(x):
        y = array_module(x).zeros_like(x)
        a, b = x.swapaxes(0, axis), y.swapaxes(0, axis)
        b[n+i], b[n+j] = -a[n+j], a[n+i]
        return y

    v = change(g)
    return change(h), v+v.transpose(2, 3, 0, 1)


def _divided(indices, pair):
    """(D_midpoint-D)/(epsilon_j-epsilon_i), valid also for a tied pair."""
    block, i, j = pair
    labels, coeff = ('ij', -.5) if block == 'i' else ('ab', .5)
    return sum(coeff*((x == i).astype(int)-(x == j))
               for label, x in indices.items() if label in labels)


class _Doubles:
    """Ordinary closed-pair MP2 term in particle, hole, particle, hole order."""

    def __init__(self, n, h, g, ec, ev, inactive):
        self.n = n
        xp = array_module(g)
        d = (ev[:, None, None, None]-ec[None, :, None, None]
             + ev[None, None, :, None]-ec[None, None, None, :])
        v = g[n:, n:, n:, n:]
        self.weight = -2*(2*v-v.transpose(0, 3, 2, 1))/d
        self.energy = .5*float((self.weight*v).sum())
        t2 = -.5*self.weight*v/d
        self.particles = 2*t2.sum(axis=(1, 2, 3))
        self.holes = -2*t2.sum(axis=(0, 2, 3))
        self.offdiag = []
        indices = {letter: xp.arange(k).reshape((1,)*i+(k,)+(1,)*(3-i))
                   for i, (letter, k) in enumerate(zip('aibj', d.shape))}
        for pair, (gap, i, j) in inactive.pairs.items():
            _, dg = _rotation(h, g, n, pair)
            r = _divided(indices, pair)
            # The coupling derivative sums to zero when these levels are
            # replaced by their common mean. Subtract that expression
            # before taking the divided difference.
            value = xp.sum(self.weight*dg[n:, n:, n:, n:]*r/(d+gap*r))
            self.offdiag.append((i, j, value))

    def derivative(self, dg, dc, dv, f1):
        n = self.n
        return ((self.weight*dg[n:, n:, n:, n:]).sum()+self.holes @ dc+self.particles @ dv
                + sum(value*f1[i, j] for i, j, value in self.offdiag))


def _column_adjoint(raw, u, vals, keep, rotation, source):
    """Adjoint of the retained left singular subspace on a fixed rank branch.

    For H = raw @ raw.T this is a reduced resolvent in the *discarded*
    space. Its zero-eigenvalue part uses the identity minus the retained
    projector, so an economy SVD suffices also for a tall matrix.
    """
    q, drop = u[:, keep], u[:, ~keep]
    rhs = source @ rotation.T
    resolvent = (rhs-q @ (q.T @ rhs))/vals[keep]
    if drop.shape[1]:
        gap = vals[keep]-vals[~keep, None]
        resolvent += drop @ ((drop.T @ resolvent)*vals[~keep, None]/gap)
    return resolvent @ (q.T @ raw)+q @ (resolvent.T @ raw)


def _times_h(active, blocks, z):
    """H_A Z for columns stacked in spectator spin sectors."""
    hz = np.empty_like(z)
    start = 0
    for nelec, size in blocks:
        block = slice(start, start+size)
        hz[block] = active.matrix(*nelec) @ z[block]
        start += size
    return hz


class _Model:
    """Hylleraas derivatives for one equality pattern of the external labels."""

    def __init__(self, active, ci, name, same, h, g, ec, ev, inactive, threshold):
        from . import csf_ropt2 as pt

        n = active.n
        channels = pt._channels(name, same)
        nc, nv, terms, slots = pt._terms(n, channels)
        self.args = n, active.nelec, nc, nv, terms
        self.energy = 0.
        self.dimension = 0
        self.metric_margin = np.inf
        self.xp = xp = array_module(g)
        cols = pt._indices(xp, name, same, len(ec), len(ev))
        count = len(next(iter(cols.values())))
        if not count:
            return
        result = projection.raw_columns(ci, *self.args)
        if result is None:
            return
        raw, self.blocks = result
        u, singular, _ = np.linalg.svd(raw, full_matrices=False)
        keep = singular**2 > threshold
        self.metric_margin = abs(singular**2/threshold-1).min(initial=np.inf)
        if ci is not active.ci and self.metric_margin < .05:
            raise ValueError(f'{name}: near a CISD density projection rank change')
        if not np.any(keep):
            return
        q = u[:, keep]
        matrix = q.T @ _times_h(active, self.blocks, q)
        eigen, rotation = np.linalg.eigh(matrix)
        self.z = q @ rotation
        self.dimension = len(eigen)*count
        w = xp.asarray(self.z.T @ raw)
        idx = {k: v[None, :]+n for k, v in cols.items()}
        self.indices = []
        for ops, slot in zip(channels, slots):
            mo = {**idx, **{k: xp.asarray(v)[:, None] for k, v in slot.items()}}
            self.indices.append(tuple(mo[k] for k in ops))
        self.factor = .5 if same and name in ('Vij', 'Vab') else 1.
        coeff = self._values(h, g)
        source = w @ coeff
        e0 = float(ci.ravel() @ active.matrix(*active.nelec) @ ci.ravel())
        d = (xp.asarray(eigen)[:, None]-e0
             +sum(-ec[x] if k in 'ij' else ev[x] for k, x in cols.items()))
        t = -source/d
        self.energy = float(xp.sum(t*source))
        self.weight = 2*w.T @ t
        self.tt = host(t @ t.T)
        self.raw1 = None
        if ci is not active.ci:
            # For an optimized external amplitude A = Z t the normal
            # residual H A + raw @ coeff need not vanish outside span(Z).
            mixed = host(t @ coeff.T)
            residual = _times_h(active, self.blocks, self.z) @ self.tt + raw @ mixed.T
            self.raw1 = 2*(self.z @ mixed+_column_adjoint(
                raw, u, singular**2, keep, rotation, residual))
        self.levels = xp.sum(t*t, axis=0)
        self.cols = cols
        self.offdiag = []
        for pair, (gap, i, j) in inactive.pairs.items():
            if pair[0] not in name:
                continue
            dh, dg = _rotation(h, g, n, pair)
            r = _divided(cols, pair)
            value = 2*xp.sum(t*(w @ self._values(dh, dg))*r/(d+gap*r))
            self.offdiag.append((i, j, value))

    def _values(self, h, g):
        return self.factor*self.xp.concatenate([(h if len(i) == 2 else g)[i] for i in self.indices])

    def derivative(self, dh, dg, dc, dv, f1, active1, de0, dci):
        if not self.dimension:
            return 0.
        dd = sum(-dc[x] if k in 'ij' else dv[x] for k, x in self.cols.items())-de0
        projected = self.z.T @ _times_h(active1, self.blocks, self.z)
        change = 0.
        if self.raw1 is not None:
            raw, _ = projection.raw_columns(dci, *self.args)
            change = np.sum(self.raw1*raw)
        return (self.xp.sum(self.weight*self._values(dh, dg))+float(change+np.sum(self.tt*projected))
                + self.levels @ dd + sum(value*f1[i, j] for i, j, value in self.offdiag))


class _Perturbation:
    """Retain projected stationary amplitudes once for all Cartesian derivatives."""

    def __init__(self, pattern, center, inactive, h, g, ec, ev, options):
        from . import csf_ropt2 as pt

        self.pattern = pattern
        n = len(pattern)
        self.active = active = pt._Active(host(h[:n, :n]), host(g[:n, :n, :n, :n]), pattern)
        self.csf = active.ci.ravel()
        self.cepa = center['internal'] == 'cepa0'
        self.ri = options.get('auxbasis') is not None
        self.correlated = options.get('cisd_density', False)
        key = 'cepa0_first_order' if self.cepa else 'cisd_ci'
        self.state = center[key].ravel()
        self.threshold = options.get('metric_thresh', 1.e-10)
        ci = center['cisd_ci'] if self.correlated else active.ci
        if self.correlated:
            q = active._basis(self.threshold)
            vals, vectors = np.linalg.eigh(q.T @ active.matrix(*active.nelec) @ q)
            root = center['cisd_root']
            if (len(vals) != center['cisd_dimension']
                    or abs(self.state @ q @ vectors[:, root]) < 1.-1.e-9):
                raise ValueError('inconsistent CISD response subspace')
            other = np.arange(len(vals)) != root
            self.excited = q @ vectors[:, other]
            self.diff = vals[other]-vals[root]
        self.double = _Doubles(n, h, g, ec, ev, inactive)
        self.models = {}
        values = {'Vijab': self.double.energy}
        for name in center['e_class']:
            if name == 'Vijab':
                continue
            cases = (False, True) if 'j' in name or 'b' in name else (False,)
            models = [_Model(active, ci, name, same, h, g, ec, ev, inactive, self.threshold)
                      for same in cases]
            if sum(m.dimension for m in models) != center['dimensions'][name]:
                raise ValueError(f'inconsistent external projection rank in {name}')
            values[name] = sum(m.energy for m in models)
            self.models[name] = models
        self.metric_margin = min(m.metric_margin for models in self.models.values() for m in models)
        for name, value in values.items():
            if not abs(value-center['e_class'][name]) < 1.e-9:
                raise RuntimeError(f'inconsistent stationary energy for {name}')

    def derivative(self, dh, dg, dc, dv, f1, dcore, dref):
        from . import csf_ropt2 as pt

        n = len(self.pattern)
        active1 = pt._Active(host(dh[:n, :n]), host(dg[:n, :n, :n, :n]), self.pattern)
        matrix = active1.matrix(*self.active.nelec)
        de0 = self.csf @ matrix @ self.csf
        x = matrix @ self.state
        dci = None
        if self.cepa:
            shift = dref-dcore if self.ri else de0
            internal = 2*self.csf @ x+self.state @ x-shift*(self.state @ self.state)
        else:
            root = self.state @ x
            offset = dref-dcore if self.ri and '-' in self.pattern else de0
            internal = root-offset
            if self.correlated:
                dci = -(self.excited @ ((self.excited.T @ x)/self.diff))
                dci = dci.reshape(self.active.ci.shape)
                de0 = root
        result = {'Vijab': self.double.derivative(dg, dc, dv, f1)}
        for name, models in self.models.items():
            result[name] = sum(m.derivative(dh, dg, dc, dv, f1, active1, de0, dci) for m in models)
        return internal, result


def _weight_margin(center, threshold):
    """Distance to a switch of the winning CISD root or its acceptance test."""
    if center['internal'] != 'cisd' or center['cisd_dimension'] == 1:
        return np.inf
    fixed = center['cisd_fixed']
    weights = center['cisd_weights']
    weight = center['cisd_weight'] if fixed else max(weights)
    margin = abs(weight-threshold) if threshold else np.inf
    if not (fixed or center['cisd_fallback_used']):
        margin = min(margin, weight-np.delete(weights, center['cisd_root']).max())
    if margin <= 1.e-8:
        raise ValueError('near a CISD weight selection boundary')
    return margin


def gradient(mf, reference, *, atmlst=None, root_gap_tol=1.e-6, curvature_tol=1.e-7,
             stationarity_tol=1.e-7, return_info=False, blocked=None, **options):
    """Analytical CSF-ROPT2 gradient in Eh/bohr for an isolated stationary reference.

    Supply a plain PySCF molecular HF object, a CSF-ROHF reference and
    energy options accepted by ``kernel``. With a GPU4PySCF HF object
    the orbital Hessian, external projections and integral transformations
    run on the GPU. AO integral generation and small determinant spaces
    use the host. ``blocked=True`` also selects the shell-sliced algorithm
    on CPU. The CPU default preserves the dense implementation.
    ``atmlst`` selects atoms in
    the requested order. ``root_gap_tol`` guards energy denominators and
    root gaps. ``curvature_tol`` guards real orbital response eigenvalues.
    An invertible saddle is permitted. A verified axial symmetry of a
    diatomic can remove one null direction. ``return_info=True`` includes
    class derivatives, signed curvatures, residuals and branch margins.
    Use ``numerical_gradient`` to check finite displacements and overlaps.
    """
    from . import csf_ropt2 as pt

    if not 0. < root_gap_tol < np.inf or not 0. < curvature_tol < np.inf:
        raise ValueError('invalid root_gap_tol or curvature_tol')
    mol = mf.mol
    atoms = tuple(range(mol.natm) if atmlst is None else atmlst)
    if not atoms or any(not isinstance(i, Integral) or isinstance(i, bool)
                        or not 0 <= i < mol.natm for i in atoms) or len(set(atoms)) != len(atoms):
        raise ValueError('atmlst must contain distinct atom indices')
    device = type(mf).__module__.startswith('gpu4pyscf.scf.')
    if (getattr(mf, 'with_x2c', None) is not None or getattr(mf, 'with_df', None) is not None
            or not (device or type(mf).__module__.startswith('pyscf.scf.'))
            or any(k in vars(mf) for k in ('get_hcore', 'get_jk', 'get_ovlp', 'energy_nuc'))):
        raise NotImplementedError('analytical response requires a plain PySCF HF reference')
    if blocked is None:
        blocked = device
    if not isinstance(blocked, bool) or (device and not blocked):
        raise ValueError('blocked must be boolean and enabled for GPU response')
    if device:
        import cupy
        reference = dict(reference, mo_coeff=cupy.asarray(reference['mo_coeff']))
    elif array_module(reference['mo_coeff']) is not np:
        reference = dict(reference, mo_coeff=host(reference['mo_coeff']))
    center = pt.kernel(mf, reference, stationarity_tol=stationarity_tol, **options)
    internal_gap = _isolated(center, root_gap_tol)
    weight_margin = _weight_margin(center, options.get('cisd_thresh', .9))
    c = center['mo_coeff']
    xp = array_module(c)
    if c.shape[1] != mol.nao:
        raise NotImplementedError('analytical response requires a complete orbital space')
    pattern = reference['csf']
    n, frozen = len(pattern), options.get('nfrozen', 0)
    nd = (mol.nelectron-n)//2
    estimated = 2*pt._memory(pattern, nd-frozen, mol.nao-nd-n, max(1, mol.nao**3))
    if blocked:
        from ._csf_blocked import BlockedOrbitals, memory
        estimated += memory(mol, nd, n, frozen)
    else:
        estimated += 8.e-6*14*mol.nao**4
    aux = None
    if options.get('auxbasis') is not None:
        aux = df.addons.make_auxmol(mol, options['auxbasis'])
        estimated += 8.e-6*(14*mol.nao**2*aux.nao+8*aux.nao**2)
    if estimated > mf.max_memory:
        raise MemoryError(f'analytical CSF-ROPT2 estimate {estimated:.1f} MB exceeds max_memory')
    if blocked:
        orb = BlockedOrbitals(mf, c, pattern, curvature_tol, frozen, aux is None)
    else:
        orb = Orbitals(mf, c, pattern, curvature_tol)
    if not abs(orb.ref-center['e_ref']) < 1.e-8:
        raise ValueError('inconsistent orbital response reference')
    inactive = Inactive(orb, frozen, root_gap_tol)
    fitted = None if aux is None else Fitted(orb, frozen, aux)
    if fitted is None:
        h, g = subset(orb.heff, orb.g, nd, n, frozen)
    else:
        h, g = orb.heff[fitted.p][:, fitted.q], fitted.g
    pt2 = _Perturbation(pattern, center, inactive, h, g, orb.ec[frozen:], orb.ev, options)
    ref, internal = np.empty((2, len(atoms), 3))
    classes = {key: np.empty_like(ref) for key in center['e_class']}
    for atom, axis, u, f1, dh, dg, core, energy in orb.derivatives(mf, atoms):
        k = inactive.rotations(f1)
        if blocked:
            hrot = orb.heff @ k
            h1 = (dh+hrot+hrot.T)[orb.particle][:, orb.hole]
            g1 = (orb.external(dg, u+k) if fitted is None
                  else fitted.derivative(atom, axis, u+k))
        elif fitted is None:
            hrot, grot = _rotate(orb.heff, orb.g, k)
            h1, g1 = subset(dh+hrot, dg+grot, nd, n, frozen)
            del hrot, grot
        else:
            hrot = orb.heff @ k
            h1 = (dh+hrot+hrot.T)[fitted.p][:, fitted.q]
            g1 = fitted.derivative(atom, axis, u+k)
        index = (atoms.index(atom), axis)
        ref[index] = energy
        levels = xp.diag(f1)
        internal[index], parts = pt2.derivative(h1, g1, levels[frozen:nd], levels[nd+n:],
                                               f1, core, energy)
        for name, value in parts.items():
            classes[name][index] = float(value)
    external = sum(classes.values())
    total = ref+internal+external
    if not np.isfinite(total).all():
        raise RuntimeError('nonfinite analytical CSF-ROPT2 gradient')
    if not return_info:
        return total
    return dict(gradient=total, atoms=atoms, center=center, reference_gradient=ref,
                internal_gradient=internal, external_gradient=external, class_gradients=classes,
                orbital_curvatures=host(orb.curvatures), response_residual=orb.max_residual,
                axial_residual=orb.axial_residual, linearized_residual=orb.max_linearized,
                weight_margin=weight_margin, metric_margin=pt2.metric_margin,
                internal_gap=internal_gap, divided_differences=len(inactive.pairs),
                ri_condition=None if fitted is None else fitted.condition,
                estimated_memory_mb=estimated, blocked=blocked, backend='gpu' if device else 'cpu')
