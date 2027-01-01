"""Pure electronic dephasing in an interacting, initially unpolarized spin bath.

Conditional hyperfine fields, internuclear interactions and quadrupole tensors
in cyclic MHz. Times are total free evolution in microseconds. See
docs/M3_ANISO_NUCLEAR_BATH.md for the projection and cluster diagnostics.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from math import prod
import warnings

import numpy as np
from pyscf.data import nist

from . import aniso
from . import aniso_hyperfine_epr as hf
from .aniso_zeem import _check_real

MU_N_MHZ_T = nist.NUC_MAGNETON/nist.PLANCK*1.e-6


@dataclass(frozen=True)
class Site:
    """Conditional nuclear frequency shifts (2,3), excluding nuclear Zeeman.

    Each row multiplies (Ix, Iy, Iz) in a common Cartesian frame. The
    optional q_mhz is a tensor in I.Q.I, common to both branches.
    """
    spin: float
    g_n: float
    shifts_mhz: np.ndarray
    q_mhz: np.ndarray | None = None


@dataclass(frozen=True)
class Projection:
    """Bare electron energies, selected indices and a first-order mixing diagnostic."""
    energies_mhz: np.ndarray
    states: tuple
    gaps_mhz: np.ndarray
    transverse_bound_mhz: np.ndarray

    @property
    def ratios(self):
        return self.transverse_bound_mhz/self.gaps_mhz


def _real(value, shape, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'expected real finite {label} of shape {shape}')
    return a.astype(float)


def _integer(value, name, minimum=1):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def dipolar_pairs(g_n, positions_angstrom, *, cutoff_angstrom=None, secular_axis=None):
    """Generate nuclear I_i.J.I_j tensors in MHz for a finite set of sites.

    secular_axis retains the average under common rotation about this
    unit vector, including flip-flops. Default is the full dipolar tensor.
    """
    g_n = _real(g_n, (len(g_n),), 'nuclear g factors')
    xyz = _real(positions_angstrom, (len(g_n), 3), 'positions in angstrom')
    if cutoff_angstrom is not None:
        _check_real(cutoff_angstrom)
        if cutoff_angstrom <= 0.:
            raise ValueError('cutoff_angstrom must be positive')
    if secular_axis is not None:
        axis = _real(secular_axis, (3,), 'secular axis')
        if abs(np.linalg.norm(axis)-1.) > 1.e-10:
            raise ValueError('secular axis must be a unit vector')
    factor = aniso.DIPOLAR*hf.MHZ_PER_CM*hf.MU_N_OVER_MU_B**2*nist.BOHR**3
    out = []
    for i, j in combinations(range(len(g_n)), 2):
        dr = xyz[i]-xyz[j]
        r = np.linalg.norm(dr)
        if r < 1.e-8 or not np.isfinite(r):
            raise ValueError('use distinct finite nuclear coordinates')
        if cutoff_angstrom is not None and r > cutoff_angstrom:
            continue
        tensor = factor*g_n[i]*g_n[j]*(np.eye(3)-3*np.outer(dr/r, dr/r))/r**3
        if secular_axis is not None:
            tensor = (axis @ tensor @ axis)*(3*np.outer(axis, axis)-np.eye(3))/2
        out.append((i, j, tensor))
    return tuple(out)


def _components(neighbors):
    unseen = set(range(len(neighbors)))
    while unseen:
        seed = unseen.pop()
        component, frontier = {seed}, {seed}
        while frontier:
            frontier = set.union(*(neighbors[i] for i in frontier))-component
            component.update(frontier)
        unseen.difference_update(component)
        yield component


def _exponents(neighbors, order, limit, max_states):
    """Compress the CCE product into integer powers of raw cluster traces.

    Only connected subsets contribute. Descending subset inversion cancels
    zero powers before evaluating traces, including at coherence zeros.
    """
    result = {}
    count = 0
    for component in _components(neighbors):
        # Every admitted spin has at least two levels. Reject an
        # impossible largest cluster before enumerating its subsets.
        if min(len(component), order) >= max_states.bit_length():
            raise ValueError('requested cluster size exceeds max_states')
        if len(component) <= order:
            result[tuple(sorted(component))] = 1
            count += 1
            if count > limit:
                raise ValueError('cluster count exceeds max_clusters')
            continue
        level = {(i,) for i in component}
        levels = []
        for size in range(1, order+1):
            count += len(level)
            if count > limit:
                raise ValueError('cluster count exceeds max_clusters')
            levels.append(sorted(level))
            result.update(dict.fromkeys(level, 1))
            if size == order:
                break
            extended = set()
            for group in level:
                adjacent = set.union(*(neighbors[i] for i in group))
                for new in adjacent.difference(group):
                    extended.add(tuple(sorted((*group, new))))
                    if len(extended)+count > limit:
                        raise ValueError('cluster count exceeds max_clusters')
            level = extended
        for level in reversed(levels):
            for group in level:
                power = result[group]
                if power:
                    for size in range(1, len(group)):
                        for sub in combinations(group, size):
                            if sub in result:
                                result[sub] -= power
    return {group: power for group, power in result.items() if power}


def _trace(h, t, pulses):
    """Trace U1† U0 for free induction or a train of ideal pi flips."""
    e, u = np.linalg.eigh(h)
    # Each exp below describes a half-spacing for N > 0, or the full FID.
    dt = t if not pulses else t/(2*pulses)
    phases = np.exp(-2j*np.pi*dt[:, None]*e[:, None, :])
    a, b = (u[:, None]*phases[:, :, None]) @ u.conj().transpose(0, 2, 1)[:, None]
    if pulses:
        ab, ba = a @ b, b @ a
        if pulses == 1:
            a, b = ba, ab
        else:
            a = np.linalg.matrix_power(ab @ ba, pulses//2)
            b = np.linalg.matrix_power(ba @ ab, pulses//2)
            if pulses % 2:
                a, b = ba @ a, ab @ b
    return np.einsum('tij,tij->t', b.conj(), a)/h.shape[-1]


class Bath:
    """Two conditional spin Hamiltonians at one fixed field in tesla.

    pairs is an iterable of (i,j,J) with distinct zero-based nuclear
    indices. J is the scalar, diagonal or full tensor in I_i.J.I_j.
    """

    def __init__(self, field_t, sites, *, pairs=()):
        self.field_t = _real(field_t, (3,), 'field')
        self.sites = tuple(sites)
        if not self.sites:
            raise ValueError('supply nuclear sites')
        self.projection = None
        self._spins, self._local = [], []
        for s in self.sites:
            hf._dimension(s.spin)
            _check_real(s.g_n)
            delta = _real(s.shifts_mhz, (2, 3), 'conditional shifts')
            spin = aniso._spin(s.spin)
            z = delta-s.g_n*MU_N_MHZ_T*self.field_t
            local = np.einsum('ua,aij->uij', z, spin) + hf._quadratic(spin, s.q_mhz, 'Q')
            self._spins.append(spin)
            self._local.append(local)
        self.pairs = {}
        self._neighbors = [set() for _ in self.sites]
        seen = set()
        for i, j, tensor in pairs:
            aniso._check_pair(i, j, len(self.sites), seen, 'nuclear coupling')
            tensor = hf._tensor(tensor, 'J')
            if not np.any(tensor):
                continue
            if i > j:
                i, j, tensor = j, i, tensor.T
            self.pairs[i, j] = tensor
            self._neighbors[i].add(j)
            self._neighbors[j].add(i)

    @classmethod
    def _project(cls, h, field, nuclei, states, pairs, max_mixing):
        states = tuple(states)
        if len(states) != 2:
            raise ValueError('select two electronic states')
        aniso._check_pair(*states, len(h), set(), 'electron branches')
        e, u = np.linalg.eigh(h)
        gaps = np.array([min(abs(np.delete(e, k)-e[k])) for k in states])
        if min(gaps) < max(1.e-8, 100*np.finfo(float).eps*max(abs(e))):
            raise ValueError('a selected electronic state is degenerate')
        bound = np.zeros(2)
        sites = []
        for nucleus in nuclei:
            hf._dimension(nucleus.spin)
            a = aniso._vector(nucleus.a_mhz, len(e), 'A')
            a = u.conj().T @ a @ u
            diag = np.diagonal(a, axis1=-2, axis2=-1).real[:, states].T
            for branch, k in enumerate(states):
                transverse = np.delete(a[:, :, k], k, axis=1)
                bound[branch] += nucleus.spin*np.linalg.norm(transverse, axis=1).sum()
            sites.append(Site(nucleus.spin, nucleus.g_n, diag, nucleus.q_mhz))
        projection = Projection(e, states, gaps, bound)
        if max_mixing is not None:
            _check_real(max_mixing)
            if max_mixing < 0 or max(projection.ratios) > max_mixing:
                raise ValueError('transverse coupling exceeds max_mixing relative to a bare gap')
        bath = cls(field, sites, pairs=pairs)
        bath.projection = projection
        return bath

    @classmethod
    def from_states(cls, model, nuclei, field_t, *, states=(0, 1), pairs=(), max_mixing=None):
        """Project hf.Nucleus operators in a single spin-orbit manifold.

        Select two distinct nondegenerate roots in ascending field-energy
        order. Inspect bath.projection before relying on pure dephasing.
        """
        if len(model.parts) != 1 or model.parts[0][0] != 1:
            raise ValueError('use a single electronic manifold')
        b = _real(field_t, (3,), 'field')
        h = np.diag(model.energies_cm)+aniso.MUB_CM*np.einsum('a,aij->ij', b, model.moment)
        return cls._project(h*hf.MHZ_PER_CM, b, nuclei, states, pairs, max_mixing)

    @classmethod
    def from_tensors(cls, spin, nuclei, field_t, *, states=(0, 1), g=aniso.GE, d_cm=None,
                     pairs=(), max_mixing=None):
        """Electronic S.D.S and B.g.S with hf.Nucleus tensors in S.A.I."""
        hf._dimension(spin)
        b = _real(field_t, (3,), 'field')
        s = aniso._spin(spin)
        h = hf._quadratic(s, d_cm, 'D') + aniso.MUB_CM*np.einsum(
            'a,ab,bij->ij', b, hf._tensor(g, 'g'), s)
        ops = [hf.Nucleus(n.spin, n.g_n,
                          np.einsum('ab,aij->bij', hf._tensor(n.a_mhz, 'A'), s), n.q_mhz)
               for n in nuclei]
        return cls._project(h*hf.MHZ_PER_CM, b, ops, states, pairs, max_mixing)

    @classmethod
    def from_qdpt(cls, interaction, isotopes, field_t, *, states=(0, 1), cutoff_angstrom=None,
                  secular_axis=None, max_mixing=None, origin=None):
        """CAS/RAS hyperfine operators and nuclear dipoles in mapping order.

        Map atom numbers to records with spin, g_n and optional q_mhz,
        or the isotope properties I and g_N. A bare quadrupole moment
        alone does not specify an I.Q.I tensor.
        """
        from .pnmr import cas_hyperfine
        if not isinstance(isotopes, Mapping) or not isotopes:
            raise TypeError('map atom indices to nuclear spins and g factors')
        mol = interaction.mol
        nuclei, xyz = [], []
        for atom, iso in isotopes.items():
            atom = _integer(atom, 'atom', 0)
            if atom >= mol.natm or not mol.atom_charge(atom):
                raise ValueError('select a real atom')
            if hasattr(iso, 'I') and hasattr(iso, 'g_N'):
                if iso.Z != mol.atom_charge(atom)+mol.atom_nelec_core(atom):
                    raise ValueError('isotope does not match the selected atom')
                spin, g = iso.I, iso.g_N
            elif hasattr(iso, 'spin') and hasattr(iso, 'g_n'):
                spin, g = iso.spin, iso.g_n
            else:
                raise TypeError('supply nuclear spin and g factor records')
            hf._dimension(spin)
            op = cas_hyperfine(interaction, atom, g)
            nuclei.append(hf.Nucleus(spin, g, op, getattr(iso, 'q_mhz', None)))
            xyz.append(mol.atom_coord(atom)*nist.BOHR)
        pairs = dipolar_pairs([n.g_n for n in nuclei], xyz, cutoff_angstrom=cutoff_angstrom,
                               secular_axis=secular_axis)
        model = aniso.SpinOrbitModel.from_qdpt(interaction, origin=origin)
        return cls.from_states(model, nuclei, field_t, states=states, pairs=pairs,
                               max_mixing=max_mixing)

    def _hamiltonian(self, group, max_states):
        dims = [self._local[i].shape[1] for i in group]
        n = prod(dims)
        if n > max_states:
            raise ValueError(f'cluster {group} needs {n} states, exceeds max_states')
        h = np.zeros((2, n, n), complex)
        for k, i in enumerate(group):
            for branch in range(2):
                h[branch] += aniso._embed(self._local[i][branch], [k], dims)
            for index in range(k):
                j = group[index]
                if (j, i) in self.pairs:
                    pair = np.einsum('ab,akl,bmn->kmln', self.pairs[j, i],
                                     self._spins[j], self._spins[i])
                    h += aniso._embed(pair.reshape((dims[index]*dims[k],)*2), [index, k], dims)
        return h

    def coherence(self, total_us, *, pulses=1, order=2, max_states=256,
                  max_clusters=100000, denominator_tol=1.e-12):
        """Complex normalized bath coherence at total free-evolution times.

        pulses=0 is free induction, 1 is Hahn, N>1 uses ideal CPMG timing.
        Use order=None for a single dense full-bath reference. A finite
        order uses the ensemble cluster-correlation expansion (CCE).
        """
        pulses = _integer(pulses, 'pulses', 0)
        max_states = _integer(max_states, 'max_states')
        max_clusters = _integer(max_clusters, 'max_clusters')
        _check_real(denominator_tol)
        if denominator_tol < 0:
            raise ValueError('denominator_tol cannot be negative')
        time = _real(total_us, np.shape(total_us), 'times')
        if not time.size or np.any(time < 0.):
            raise ValueError('use nonempty nonnegative times')
        t = time.ravel()
        if order is None:
            terms = {tuple(range(len(self.sites))): 1}
        else:
            terms = _exponents(self._neighbors, _integer(order, 'order'), max_clusters, max_states)
        logabs = np.zeros_like(t)
        phase = np.zeros_like(t)
        for group, power in terms.items():
            h = self._hamiltonian(group, max_states)
            batch = max(1, 2**18//h.shape[-1]**2)
            for start in range(0, len(t), batch):
                sl = slice(start, start+batch)
                trace = _trace(h, t[sl], pulses)
                mag = abs(trace)
                if power < 0 and np.any(mag <= denominator_tol):
                    raise ArithmeticError(f'near-zero CCE denominator at cluster {group}, '
                                          'raise the order or use a full bath')
                with np.errstate(divide='ignore'):
                    logabs[sl] += power*np.log(mag)
                phase[sl] += power*np.angle(trace)
        if np.max(logabs) > 1.e-7:
            warnings.warn('nonphysical |coherence| > 1, increase the cluster order and check '
                          'convergence near coherence zeros', RuntimeWarning, stacklevel=2)
        with np.errstate(over='raise', invalid='raise'):
            return np.exp(logabs+1j*phase).reshape(time.shape)
