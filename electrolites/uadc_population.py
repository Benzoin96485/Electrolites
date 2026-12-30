"""Spin-resolved UADC(2) populations for EE, IP, EA, CVS-IP and CVS-EE.

Use solve(adc, indices=(0, 1)) after an Electrolites or PySCF UADC kernel
with compute_properties=True and approx_trans_moments=False. Pass
relaxed=True to include orbital response in the state densities. Indices
are zero based. See docs/M3_UADC_POPULATION.md for manifold conventions.
"""
from dataclasses import dataclass, field, replace
from numbers import Integral, Real

import numpy as np
from pyscf import scf
from pyscf.adc import uadc, uadc_ea, uadc_ee, uadc_ip, uadc_ip_cvs

from . import excited_population
from ._population import array_module, host
from ._state_population import NDO, NTO, _metric, _spin, _transpose

__all__ = ['solve', 'State', 'NDO', 'NTO']


@dataclass(frozen=True)
class State:
    """A single root or an equal-weight mean over a degenerate manifold.

    Ground and final densities are full AO alpha/beta pairs. The energies
    (hartree) and changes in electron counts are means. Oscillator or pole
    strengths are sums. Ordered transitions and signed Dyson amplitudes
    are defined only for individual EE and charged roots respectively.
    """
    mol: object
    indices: tuple
    method: str
    energy: float
    excitation: float
    ground: object
    excited: object
    delta_occupations: tuple
    f: float | None = None
    pole_strength: float | None = None
    dm_0k: object = None
    dyson: object = None
    dyson_density: object = None
    _fixed_pair: tuple | None = field(default=None, repr=False, kw_only=True)

    @property
    def index(self):
        """Single root number or None for an averaged state."""
        return self.indices[0] if len(self.indices) == 1 else None

    @property
    def fixed_ground(self):
        return self.ground if self._fixed_pair is None else self._fixed_pair[0]

    @property
    def fixed_excited(self):
        return self.excited if self._fixed_pair is None else self._fixed_pair[1]

    def _select_density(self, relaxed):
        if relaxed is None:
            relaxed = self._fixed_pair is not None
        if not isinstance(relaxed, (bool, np.bool_)):
            raise ValueError('relaxed must be boolean')
        if relaxed:
            if self._fixed_pair is None:
                raise NotImplementedError('no orbital relaxation stored. For UHF call '
                                          'uadc_population.solve(adc, relaxed=True). '
                                          'For RHF use radc_grad.kernel(adc)')
            return self.ground, self.excited, 'relaxed'
        return self.fixed_ground, self.fixed_excited, 'fixed'

    @property
    def difference(self):
        """Change in alpha and beta electron density, final minus reference."""
        return self.excited - self.ground

    @property
    def dm_k0(self):
        """Reverse EE transition in the AO basis."""
        return None if self.dm_0k is None else _transpose(self.dm_0k)

    def to_cpu(self):
        """Return a state with NumPy arrays."""
        fields = ('ground', 'excited', 'dm_0k', 'dyson', 'dyson_density')
        pair = None if self._fixed_pair is None else tuple(map(host, self._fixed_pair))
        return replace(self, _fixed_pair=pair,
                       **{k: host(getattr(self, k)) for k in fields if getattr(self, k) is not None})

    def ndo(self, *, relaxed=None, spin_resolved=False):
        """Signed natural difference occupations and S-orthonormal AO columns."""
        ground, excited, _ = self._select_density(relaxed)
        _, root, inverse = _metric(self.mol, array_module(ground))
        return _natural_difference(excited-ground, spin_resolved, root, inverse)

    def nto(self, direction='0k', *, spin_resolved=False):
        """NTOs reconstruct dm_0k or dm_k0.T as particle @ diag(s) @ hole.T."""
        if self.pole_strength is not None:
            raise ValueError('NTOs require EE. Charged states have Dyson amplitudes')
        if self.dm_0k is None:
            raise ValueError('NTOs require an isolated EE root')
        if direction not in ('0k', 'k0'):
            raise ValueError("direction must be '0k' or 'k0'")
        # In real ADC the reverse transition is precisely the transpose.
        xp = array_module(self.ground)
        _, root, inverse = _metric(self.mol, xp)
        u, w, vh = xp.linalg.svd(root @ _spin(self.dm_0k, spin_resolved) @ root)
        return NTO(w, inverse @ _transpose(vh), inverse @ u)

    def analyze(self, *, methods=('mulliken', 'lowdin'), relaxed=None, spin_resolved=False,
                grids=None, level=3, proatoms='auto', block_size=32768):
        """Partition all densities on a common grid or AO metric.

        The attachment and detachment weights are separate, including for
        charged states. The optional Dyson populations integrate to the
        total pole strength. Atomic arrays are returned on the host.
        """
        ground, excited, density = self._select_density(relaxed)
        extra, names = None, ()
        if self.pole_strength is not None:
            extra, names = self.dyson_density, ('dyson',)
        elif self.dm_0k is not None:
            extra = .5*(self.dm_0k+self.dm_k0)
            names = ('transition_0k', 'transition_k0')
        out = _tables(self.mol, ground, excited, methods, spin_resolved, grids,
                      level, proatoms, block_size, extra=extra, names=names)
        out.update(method=self.method, index=self.index, indices=self.indices,
                   energy=self.energy, excitation=self.excitation, density=density,
                   backend='cpu' if array_module(self.ground) is np else 'gpu',
                   delta_occupations=self.delta_occupations)
        if self.pole_strength is not None:
            out['pole_strength'] = self.pole_strength
        else:
            out.update(f=self.f, weight=out['attachment_weight'])
        return out


def _natural_difference(difference, spin_resolved, root, inverse):
    xp = array_module(difference)
    d = root @ _spin(difference, spin_resolved) @ root
    w, v = xp.linalg.eigh(.5 * (d + _transpose(d)))
    return NDO(w, inverse @ v)


def _tables(mol, ground, excited, methods, spin_resolved, grids, level, proatoms, block_size,
            *, extra=None, names=()):
    """Partition fixed or relaxed spin pairs with the same atomic conventions."""
    methods = excited_population._methods(methods, block_size)
    xp = array_module(ground)
    overlap, root, inverse = _metric(mol, xp)
    ndo = _natural_difference(excited-ground, spin_resolved, root, inverse)
    a, d = ndo.split()
    if not spin_resolved:
        a, d = a[None], d[None]
    blocks = [ground, excited, a, d]
    if extra is not None:
        blocks.append(extra)
    out = dict(spin_resolved=spin_resolved,
               attachment_weight=float(ndo.occupations.clip(min=0).sum()),
               detachment_weight=float((-ndo.occupations).clip(min=0).sum()))
    stack = xp.concatenate(blocks)
    z = mol.atom_charges()
    for method, p, model in excited_population._partitions(
            mol, stack, xp, methods, lambda: overlap, grids, level, block_size,
            proatoms, root=root):
        g, e = p[:4].reshape(2, 2, -1)
        end = 4 + 2*len(a)
        pos, neg = p[4:end].reshape(2, len(a), -1)
        sg, se = g[0]-g[1], e[0]-e[1]
        table = dict(ground_charges=z-g.sum(0), charges=z-e.sum(0),
                     delta_charges=(g-e).sum(0), ground_spin=sg, spin=se,
                     delta_spin=se-sg, attachment=pos.sum(0), detachment=neg.sum(0))
        if spin_resolved:
            table.update(attachment_spin=pos[0]-pos[1], detachment_spin=neg[0]-neg[1])
        if len(p) > end:
            alpha, beta = p[end:]
            for name in names:
                table[name] = alpha + beta
                table[name+'_spin'] = alpha - beta
        if method == 'hirshfeld':
            table['proatoms'] = model
        out[method] = table
    return out


def _groups(energies, indices, group_degenerate, tol):
    if not isinstance(group_degenerate, (bool, np.bool_)):
        raise ValueError('group_degenerate must be boolean')
    if (isinstance(tol, bool) or not isinstance(tol, Real)
            or not np.isfinite(tol) or tol < 0):
        raise ValueError('use a finite nonnegative degeneracy tolerance in hartree')
    try:
        indices = tuple(indices)
    except TypeError as exc:
        raise ValueError('provide a sequence of zero-based ADC indices') from exc
    if not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                          or not 0 <= i < len(energies) for i in indices):
        raise ValueError('select computed zero-based ADC root indices')
    selected = set(indices)
    if len(selected) != len(indices):
        raise ValueError('select each index once')
    order = np.argsort(energies, kind='stable')
    groups = {}
    for cluster in np.split(order, np.where(np.diff(energies[order]) > tol)[0]+1):
        group = tuple(sorted(map(int, cluster)))
        if len(group) > 1 and selected.intersection(group):
            if not group_degenerate or not selected.issuperset(group):
                raise ValueError(f'select an isolated root or all degenerate roots {group} '
                                 'with group_degenerate=True')
        groups.update(dict.fromkeys(group, group))
    return tuple(dict.fromkeys(groups[i] for i in indices))


def _backend(adc, *, allow_ee_df=False, allow_charged_df=False, energy_only=False):
    if isinstance(adc, uadc.UADC):
        xp = np
        es = getattr(adc, '_adc_es', None)
        ip_cvs = isinstance(es, uadc_ip_cvs.UADCIPCVS)
        cvs = ip_cvs or hasattr(es, 'cvs_core_orbitals')
        modules = {'ip': uadc_ip_cvs if ip_cvs else uadc_ip, 'ea': uadc_ea, 'ee': uadc_ee}
    elif getattr(adc, 'device', None) == 'gpu':
        import cupy as xp
        from .uadc_gpu import UADC, _equations
        from .uadc_cvs import _CVS
        if not isinstance(adc, UADC):
            raise TypeError('expected an unrestricted ADC solver')
        es = adc._adc_es
        cvs = isinstance(adc, _CVS)
        modules = _equations()[1]  # CVS vectors already use full active coordinates.
    else:
        raise TypeError('expected an unrestricted ADC solver')
    if es is None or es.E is None:
        raise RuntimeError('run the UADC kernel first')
    if es is adc:
        raise TypeError('pass the parent UADC solver after kernel()')
    if not adc._scf.converged:
        raise RuntimeError('converge the UHF reference first')
    if (not isinstance(adc._scf, scf.uhf.UHF) or adc._scf.istype('KohnShamDFT')
            or hasattr(es.mol, 'lattice_vectors')):
        raise NotImplementedError('use a molecular UHF reference')
    # The device solver retains residuals in the solved Hamiltonian. A
    # CPU residual check below must not rebuild a different fit.
    allow_fit = allow_ee_df if es.method_type == 'ee' else allow_charged_df
    if (xp is np and not energy_only and not allow_fit
            and (getattr(adc, 'with_df', None) is not None
                 or getattr(adc._scf, 'with_df', None) is not None)):
        raise NotImplementedError('CPU UADC populations require conventional integrals')
    kind = es.method_type
    if (es.method != 'adc(2)' or kind not in modules or str(adc.method).lower() != es.method
            or str(adc.method_type).lower() != kind):
        raise NotImplementedError('use a completed UADC(2) IP, EA or EE solve')
    if not energy_only and (es.P is None or es.X is None or es.approx_trans_moments
                            or es.t1[0][0] is None or es.t1[0][1] is None):
        raise ValueError('run with compute_properties=True and approx_trans_moments=False')
    label = ('CVS-' if cvs else '') + kind.upper() + '-UADC(2)'
    return xp, es, modules[kind], label


def _check_roots(adc, xp, es, selected):
    v = es.U[:, selected]
    if (any(a.dtype.kind == 'c' or not bool(xp.isfinite(a).all())
            for a in (v, es.P, *es.X)) or not bool(xp.allclose(
                v.T @ v, xp.eye(len(selected)), rtol=0., atol=1.e-7))):
        raise ValueError('expected finite real UADC moments and orthonormal eigenvectors')
    if hasattr(es, 'triplet_dimension'):
        from .radc_triplet import _check_vectors
        _check_vectors(adc, xp, v)
    if xp is np:
        # PySCF 2.13 logs Davidson convergence without retaining the flags.
        eris = es.transform_integrals()
        if es.method_type == 'ee':
            from . import _uadc_ee
            sigma = _uadc_ee.matvec(es, es.get_imds(eris), eris)
        else:
            sigma, _ = es.gen_matvec(eris=eris)
        keep = adc.configuration_indices if hasattr(es, 'cvs_core_orbitals') else slice(None)
        residual = np.array([np.linalg.norm((sigma(u.copy()) - e*u)[keep])
                             for u, e in zip(v.T, es.E[selected])])
    else:
        if not adc.conv[selected].all() or not bool(es.conv[selected].all()):
            raise RuntimeError('selected UADC roots did not converge')
        residual = np.maximum(adc.residual[selected], host(es.residual[selected]))
    if (not np.isfinite(es.tol_residual) or es.tol_residual <= 0
            or not np.isfinite(residual).all() or np.any(residual > es.tol_residual)):
        raise RuntimeError('selected UADC roots exceed the residual tolerance')


def solve(adc, indices=(0,), *, group_degenerate=False, degeneracy_tol=1.e-8, relaxed=False):
    """Analyze converged roots in requested order without modifying the solve.

    By default require isolated roots. To average complete clusters, select
    every member and set group_degenerate=True. Consecutive energies within
    degeneracy_tol hartree belong to one cluster. Only the computed window
    can be checked. Request a buffer root above the group of interest.
    Set relaxed=True for matched MP2 and state energy-derivative densities
    in addition to the fixed pair. Transition and Dyson amplitudes keep
    their original ISR definitions.
    """
    if not isinstance(relaxed, (bool, np.bool_)):
        raise ValueError('relaxed must be boolean')
    xp, es, module, method = _backend(adc, allow_ee_df=True)
    if xp is np and es.with_df is not adc.with_df:
        raise ValueError('density fitting changed after the ADC solve')
    e = host(es.E)
    if e.ndim != 1 or not np.isrealobj(e) or not np.isfinite(e).all():
        raise ValueError('expected finite real UADC energies')
    groups = _groups(e, indices, group_degenerate, degeneracy_tol)
    selection = [i for group in groups for i in group]
    if (hasattr(es, 'triplet_dimension') and np.argmax(e) in selection
            and es.next_energy-e.max() <= degeneracy_tol):
        raise ValueError('increase nroots to include the complete triplet group')
    _check_roots(adc, xp, es, selection)
    if xp is np:
        ref = adc.make_ref_rdm1(with_frozen=False)
    else:
        from .uadc_gpu import _reference_density
        ref = _reference_density(es)

    # Only frozen occupied columns contribute. Active MOs can be noncontiguous,
    # with different counts of both occupied and virtual orbitals in each spin.
    core = []
    for c, n, active in zip(es.mo_coeff_hf, adc.mo_occ, adc.get_frozen_mask()):
        if c.dtype.kind == 'c':
            raise NotImplementedError('use real UHF orbitals')
        frozen = c[:, xp.asarray(np.flatnonzero((n == 1) & ~active))]
        core.append(frozen @ frozen.T)

    def ao(density):
        return xp.stack([f + c @ d @ c.T for f, c, d in zip(core, es.mo_coeff, density)])

    ground = ao(ref)
    overlap = xp.asarray(es.mol.intor_symmetric('int1e_ovlp'))
    if not bool(xp.allclose(xp.einsum('spq,pq->s', ground, overlap),
                            xp.asarray(adc._scf.nelec), rtol=0., atol=1.e-7)):
        raise ValueError('inconsistent UADC ground electron counts')
    mol = es.mol.copy()
    shift = float(adc.scf_energy) + float(es.e_corr)
    if not np.isfinite(shift):
        raise ValueError('nonfinite UADC reference energy')
    states = []
    delta = {'ee': 0, 'ip': -1, 'ea': 1}[es.method_type]
    for group in groups:
        ix = list(group)
        vectors = es.U[:, ix]
        excited = sum(ao(module.make_rdm1_eigenvectors(es, v, v))
                      for v in vectors.T) / len(group)
        counts = host(xp.einsum('spq,pq->s', excited-ground, overlap))
        if (not np.isfinite(counts).all() or abs(counts.sum()-delta) > 1.e-7
                or (delta == 0 and np.max(abs(counts)) > 1.e-7)
                or (delta != 0 and min(delta*counts) < -1.e-7)):
            raise ValueError('inconsistent UADC state electron counts')
        omega = float(e[ix].mean())
        strength = float(es.P[ix].sum())
        if delta == 0:
            td = None
            if len(group) == 1:
                td = xp.stack([c @ x[group[0]].T @ c.T for c, x in zip(es.mo_coeff, es.X)])
                if not bool(xp.allclose(xp.einsum('spq,pq->s', td, overlap),
                                        0., atol=1.e-7, rtol=0.)):
                    raise ValueError('nonzero EE transition electron count')
            properties = dict(f=strength, dm_0k=td)
        else:
            dyson = xp.stack([c @ x[:, ix] for c, x in zip(es.mo_coeff, es.X)])
            density = dyson @ _transpose(dyson)
            norm = float(xp.einsum('spq,pq->', density, overlap))
            if not np.isclose(norm, strength, atol=1.e-8, rtol=1.e-7):
                raise ValueError('inconsistent Dyson norm and pole strength')
            properties = dict(pole_strength=strength, dyson_density=density,
                              dyson=dyson[:, :, 0] if len(group) == 1 else None)
        state = State(mol, group, method, shift+omega, omega, ground, excited,
                      tuple(map(float, counts)), **properties)
        if relaxed:
            from . import uadc_grad
            r = uadc_grad.kernel(adc, group[0], gradient=False,
                                 group_degenerate=group_degenerate, degeneracy_tol=degeneracy_tol)
            if r.indices != group or not np.allclose(r.delta_occupations, counts, atol=1.e-7, rtol=0.):
                raise ValueError('inconsistent relaxed UADC root or spin sector')
            state = replace(state, ground=xp.asarray(r.reference_dm1), excited=xp.asarray(r.dm1),
                            _fixed_pair=(ground, excited))
        states.append(state)
    return tuple(states)
