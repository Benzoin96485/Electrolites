"""Spin-adapted block2 active-space solver with the PySCF fcisolver interface.

The optional block2 Python package is used in a separate process. See
docs/M4_DMRG.md for conventions, approximation checks and examples.
"""
from dataclasses import dataclass, field, replace
import json
from math import comb
from numbers import Integral
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from pyscf import ao2mo, lib
from pyscf.lib import logger

from electrolites._population import host, real_array

__all__ = ['DMRGCI', 'MPS', 'RootMatch', 'SweepHistory', 'fiedler_order']


@dataclass(frozen=True)
class SweepHistory:
    """One entry per sweep. Energies include the input core constant."""
    bond_dims: np.ndarray
    discarded: np.ndarray
    energies: np.ndarray
    two_site_sweeps: int
    restarted: bool
    errors: np.ndarray

    @property
    def discarded_weight(self):
        """Largest discarded weight on the *last two-site* sweep."""
        return float(self.discarded[self.two_site_sweeps - 1])


@dataclass
class _Batch:
    """Files and density matrices shared by the roots from one solve."""
    files: TemporaryDirectory
    space: tuple
    tags: tuple
    d1: np.ndarray
    d2: np.ndarray
    integrals: tuple = field(repr=False)
    transitions: dict = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class MPS:
    """A normalized spin-adapted matrix product state with private scratch files.

    Keep this handle alive for restarts, transitions and higher RDMs.
    The state is specific to the active orbital basis used to obtain it.
    """
    energy: float
    spin_square: float
    root: int
    converged: bool
    _batch: _Batch = field(repr=False)
    phase: int = 1

    @property
    def norb(self):
        return self._batch.space[0]

    @property
    def nelec(self):
        return self._batch.space[1]

    @property
    def spin(self):
        """Twice the total spin."""
        return self._batch.space[2]

    @property
    def tag(self):
        return self._batch.tags[self.root]


@dataclass(frozen=True)
class RootMatch:
    """Root indices, applied signs and aligned states in the reference order."""
    overlap: np.ndarray
    permutation: tuple
    phases: tuple
    states: tuple


def _as_roots(group):
    v = (group,) if isinstance(group, MPS) else tuple(group)
    if not v or not all(isinstance(x, MPS) for x in v):
        raise ValueError('provide one or more MPS roots')
    if not all(x.phase in (-1, 1) for x in v):
        raise ValueError('a real MPS phase must be +1 or -1')
    return v


def _int(x, name, lo=1):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x < lo:
        raise ValueError(f'{name} must be an integer >= {lo}')
    return int(x)


def _positive(x, name, zero=False):
    if not np.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError(f'invalid {name}')
    return float(x)


def _electrons(nelec, spin):
    if isinstance(nelec, Integral):
        n = _int(nelec, 'nelec')
        m = n % 2 if spin is None else _int(spin, 'spin', 0)
        if n < m or (n-m) % 2:
            raise ValueError('incompatible active electron count and spin')
        return (n+m)//2, (n-m)//2
    a, b = nelec
    return _int(a, 'nalpha', 0), _int(b, 'nbeta', 0)


def _space(norb, nelec, spin, nroots):
    n = _int(norb, 'norb', 2)
    a, b = pair = _electrons(nelec, spin)
    s = abs(a-b) if spin is None else _int(spin, 'spin', 0)
    if (max(a, b) > n or not 0 < a+b < 2*n or not abs(a-b) <= s <= min(a+b, 2*n-a-b)
            or (a+b-s) % 2):
        raise ValueError('incompatible active space, electron count or spin')
    u, v = (a+b+s)//2, (a+b-s)//2
    size = comb(n, u)*comb(n, v) - (comb(n, u+1)*comb(n, v-1) if v else 0)
    if _int(nroots, 'nroots') > size:
        raise ValueError('more roots requested than spin-adapted basis states')
    return n, pair, s


def _integrals(h1e, eri, n, approximate):
    h = real_array(np, host(h1e), 'one-electron integrals')
    g = real_array(np, host(eri), 'two-electron integrals')
    if h.shape != (n, n):
        raise ValueError('wrong one-electron integral shape')
    g = ao2mo.restore(1, np.ascontiguousarray(g, dtype=np.float64), n)
    if not approximate and not all(np.allclose(a, b, rtol=1e-10, atol=1e-10)
                                   for a, b in ((h, h.T), (g, g.swapaxes(0, 1)),
                                                (g, g.transpose(2, 3, 0, 1)))):
        raise ValueError('expected real symmetric h and eightfold Coulomb integrals')
    # The approximate rotated integrals in a CASSCF microiteration can
    # carry unsymmetrized contributions.
    h = .5 * (h + h.T)
    g = .5 * (g + g.swapaxes(0, 1))
    g = .5 * (g + g.swapaxes(2, 3))
    return h, .5 * (g + g.transpose(2, 3, 0, 1))


def fiedler_order(h1e, eri, *, one_electron=1e-7, edge_tol=0., eigen_tol=1e-10):
    """An optional active-orbital permutation computed before starting DMRG.

    Use the block2 exchange graph with weights |(ij|ji)| + one_electron
    times |h_ij|. Edges at or below edge_tol in Eh are removed. Order
    connected components by their first input index. Retain the input
    order within components with an unresolved second eigenvalue.
    Apply the returned indices once to the active MO columns. The solver
    never applies the permutation or changes a saved MPS implicitly.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    one_electron = _positive(one_electron, 'one-electron weight', zero=True)
    edge_tol = _positive(edge_tol, 'edge tolerance', zero=True)
    eigen_tol = _positive(eigen_tol, 'relative eigenvalue tolerance')
    h1e = real_array(np, host(h1e), 'one-electron integrals')
    if h1e.ndim != 2 or not h1e.size:
        raise ValueError('expected a nonempty one-electron integral matrix')
    h, g = _integrals(h1e, eri, len(h1e), False)
    w = np.abs(np.einsum('ijji->ij', g)) + one_electron*np.abs(h)
    np.fill_diagonal(w, 0.)
    w[w <= edge_tol] = 0.
    ncomp, labels = connected_components(csr_matrix(w), directed=False)
    order = []
    for k in range(ncomp):
        indices = np.flatnonzero(labels == k)
        if len(indices) <= 2:
            order.extend(indices)
            continue
        sub = w[np.ix_(indices, indices)]
        values, vectors = np.linalg.eigh(np.diag(sub.sum(axis=1)) - sub)
        gap = min(values[1]-values[0], values[2]-values[1])
        if gap <= eigen_tol*values[-1]:
            order.extend(indices)
            continue
        # Resolve the arbitrary eigenvector sign. Sort indistinguishable
        # coordinates by the input indices, including symmetry partners.
        x = vectors[:, 1]
        tol = min(.5*np.max(abs(x)), 32*np.finfo(float).eps*values[-1]/gap)
        if x[np.flatnonzero(abs(x) > tol)[0]] > 0:
            x = -x
        rank = np.argsort(x, kind='stable')
        for group in np.split(rank, np.flatnonzero(np.diff(x[rank]) > tol) + 1):
            order.extend(indices[np.sort(group)])
    return np.asarray(order, dtype=int)


def _tagged(name, tag):
    return name == tag + '-mps_info.bin' or (name.startswith('F.') and f'.{tag}.' in name)


def _operate(solver, space, memory, settings, sources=(), integrals=None):
    """Run a private, serial block2 driver. Never mutate a saved MPS in place."""
    n, ab, spin = space
    threads = _int(solver.n_threads, 'n_threads')
    settings.update(norb=n, nelec=sum(ab), spin=spin, threads=threads,
                    stack_mem=int(.6e6 * memory))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    script = Path(__file__).with_name('_dmrg_worker.py').resolve()
    executable = solver.executable or sys.executable
    scratch = solver.scratch or os.environ.get('PYSCF_TMPDIR')
    if scratch is not None:
        scratch = Path(scratch).resolve()
    with TemporaryDirectory(prefix='el-dmrg-', dir=scratch) as work:
        path = Path(work)
        for batch, tag in sources:
            for entry in Path(batch.files.name).iterdir():
                if _tagged(entry.name, tag):
                    shutil.copyfile(entry, path / entry.name)
        if integrals is not None:
            np.savez(path / 'integrals.npz', h=integrals[0], g=integrals[1], ecore=integrals[2])
        (path / 'settings.json').write_text(json.dumps(settings))
        run = subprocess.run([executable, str(script)], cwd=path, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors='replace')
        if run.returncode:
            if "No module named 'pyblock2" in run.stdout:
                raise ImportError('install the optional block2 package in the DMRG interpreter')
            raise RuntimeError(f'block2 worker exited with {run.returncode}\n{run.stdout[-3000:]}')
        if settings.get('iprint'):
            solver.stdout.write(run.stdout)
        with np.load(path / 'result.npz', allow_pickle=False) as data:
            out = dict(data)
        if not all(np.isfinite(x).all() for x in out.values()):
            raise ArithmeticError('block2 returned non-finite values')
        if settings['action'] == 'solve':
            saved = TemporaryDirectory(prefix='el-mps-', dir=scratch)
            tags = ['KET', *settings['tags']]
            for entry in path.iterdir():
                if any(_tagged(entry.name, tag) for tag in tags):
                    entry.rename(Path(saved.name) / entry.name)
            if not all((Path(saved.name) / (tag+'-mps_info.bin')).is_file() for tag in tags):
                raise RuntimeError('incomplete block2 MPS checkpoint')
            out['files'] = saved
        return out


def _verify(result, ab, spin, h, g, ecore):
    """Cross-check final MPS energy, S^2, orthogonality and RDM sum rules."""
    n = sum(ab)
    d1, d2 = result['d1'], result['d2']
    ss = spin*(spin+2)/4
    def check(x, target, name):
        if not np.allclose(x, target, rtol=2e-9, atol=2e-8):
            raise ArithmeticError(f'inconsistent block2 {name}')

    check(result['overlap'], np.eye(len(d1)), 'root overlaps')
    check(result['spin'], ss, 'spin sector')
    check(d1.trace(axis1=1, axis2=2), n, 'electron count')
    check(np.einsum('ipqrr->iqp', d2), (n-1)*d1, 'RDM contraction')
    check(n*(4-n)/4 - .5*np.einsum('ipqqp->i', d2), ss, 'spin from the 2-RDM')
    e = np.einsum('pq,iqp->i', h, d1) + .5*np.einsum('pqrs,ipqrs->i', g, d2) + ecore
    check(e, result['energy'], 'RDM energy')


class DMRGCI(lib.StreamObject):
    """Real C1, spin-adapted, shared-memory DMRG solver for CASCI and CASSCF.

    Set `mc.fcisolver = DMRGCI(mc.mol, bond_dim=128)`. A sequence for
    `bond_dim` specifies a sweep schedule with its last value extended.
    `spin` is twice S, defaulting to |N_alpha-N_beta| for explicit counts.
    `max_memory` is an approximate budget in MB. `executable` may name
    a Python interpreter with block2 installed in a separate environment.
    """
    _keys = {
        'mol', 'bond_dim', 'nroots', 'spin', 'n_threads', 'max_memory', 'scratch',
        'max_cycle', 'one_site', 'noises', 'cutoff', 'conv_tol', 'davidson_tol',
        'seed', 'discarded_tol', 'strict', 'executable', 'weights', 'wfnsym', 'orbsym',
        'converged', 'history', 'ci', 'e_tot',
    }

    def __init__(self, mol=None, *, bond_dim=128, nroots=1, spin=None, weights=None,
                 n_threads=1, max_memory=1024, scratch=None, max_cycle=12, one_site=4,
                 noises=(1e-4, 1e-5, 1e-6, 0.), cutoff=1e-18, conv_tol=1e-8,
                 davidson_tol=1e-15, seed=1234, discarded_tol=None, strict=True,
                 executable=None):
        self.mol = mol
        self.verbose = getattr(mol, 'verbose', logger.WARN)
        self.stdout = getattr(mol, 'stdout', sys.stdout)
        self.bond_dim = bond_dim
        self.nroots = nroots
        self.spin = spin
        self.weights = weights
        self.n_threads = n_threads
        self.max_memory = max_memory
        self.scratch = scratch
        self.max_cycle = max_cycle
        self.one_site = one_site
        self.noises = noises
        self.cutoff = cutoff
        self.conv_tol = conv_tol
        self.davidson_tol = davidson_tol
        self.seed = seed
        self.discarded_tol = discarded_tol
        self.strict = strict
        self.executable = executable
        self.wfnsym = self.orbsym = None
        self.converged = False
        self.history = self.ci = self.e_tot = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('block2 SU(2) DMRG, M = %s, sweeps = %d, roots = %d',
                 self.bond_dim, self.max_cycle, self.nroots)
        return self

    def _schedule(self, nr, cycles):
        n = _int(self.max_cycle if cycles is None else cycles, 'max_cycle', 3)
        switch = n - _int(self.one_site, 'one_site', 2)
        if switch < 1:
            raise ValueError('need at least one two-site sweep')
        bonds = [self.bond_dim] if np.isscalar(self.bond_dim) else list(self.bond_dim)
        bonds = [_int(m, 'bond dimension', max(2, nr)) for m in bonds]
        noises = [_positive(x, 'noise', zero=True) for x in self.noises]
        if not bonds or len(bonds) > switch or max(bonds) >= 65536:
            raise ValueError('provide one bond dimension per two-site sweep or fewer, below 65536')
        if not noises or len(noises) > n:
            raise ValueError('invalid noise schedule')
        bonds.extend([bonds[-1]] * (n-len(bonds)))
        noises.extend([noises[-1]] * (n-len(noises)))
        if any(noises[switch-1:]):
            raise ValueError('last two-site and all one-site sweeps must have zero noise')
        weights = getattr(self, 'weights', None)
        w = np.ones(nr)/nr if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (nr,) or not (w > 0).all() or abs(w.sum()-1) > 1e-10:
            raise ValueError('use one positive weight per root, summing to one')
        return dict(bonds=bonds, noises=noises, weights=w.tolist(), switch=switch,
                    davidson_tol=_positive(self.davidson_tol, 'davidson_tol'),
                    cutoff=_positive(self.cutoff, 'cutoff', zero=True),
                    seed=_int(self.seed, 'seed', 0))

    def _start(self, ci0, space, nr):
        if ci0 is None:
            return None
        # PySCF sends Boolean restart hints after a CASSCF macroiteration.
        vecs = list(ci0) if isinstance(ci0, (tuple, list)) else [ci0]
        if all(isinstance(v, (bool, np.bool_)) for v in vecs):
            if not all(vecs) or self.ci is None:
                return None
            vecs = self.ci if isinstance(self.ci, list) else [self.ci]
        if len(vecs) != nr or not all(isinstance(v, MPS) for v in vecs):
            raise ValueError('ci0 must be the complete list of prior DMRG roots')
        batch = vecs[0]._batch
        if batch.space != space or len(batch.tags) != nr or not all(
                v._batch is batch and v.root == i for i, v in enumerate(vecs)):
            raise ValueError('incompatible DMRG restart space, root count or order')
        return batch

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0., nroots=None,
               tol=None, max_cycle=None, max_memory=None, verbose=None, **kwargs):
        """Return final MPS expectation value(s) including ecore and root handle(s)."""
        return self._kernel(h1e, eri, norb, nelec, ci0, ecore, nroots, tol, max_cycle,
                            max_memory, verbose, False, **kwargs)

    def approx_kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0., nroots=None,
                      tol=None, max_memory=None, verbose=None, **kwargs):
        """Solve the approximate Hamiltonian provided by a CASSCF microiteration."""
        return self._kernel(h1e, eri, norb, nelec, ci0, ecore, nroots, tol, None,
                            max_memory, verbose, True, **kwargs)

    def _kernel(self, h1e, eri, norb, nelec, ci0, ecore, nroots, tol, max_cycle,
                max_memory, verbose, approximate, wfnsym=None, orbsym=None):
        self.converged = False
        if (wfnsym not in (None, 0) or self.wfnsym not in (None, 0)
                or any(x is not None and np.any(x) for x in (orbsym, self.orbsym))):
            raise NotImplementedError('only C1 symmetry is supported')
        nr = _int(self.nroots if nroots is None else nroots, 'nroots')
        space = _space(norb, nelec, self.spin, nr)
        n, ab, spin = space
        memory = _positive(self.max_memory, 'max_memory')
        if max_memory is not None:
            memory = min(memory, _positive(max_memory, 'max_memory'))
        if memory < 128 or (6+3*nr) * n**4 * 8e-6 > .4*memory:
            raise MemoryError('insufficient max_memory for DMRG stack, integral and RDM buffers')
        if not np.isrealobj(ecore) or not np.isfinite(ecore):
            raise ValueError('ecore must be real and finite')
        tolerance = _positive(self.conv_tol if tol is None else tol, 'convergence tolerance')
        settings = self._schedule(nr, max_cycle)
        if n == 2 and settings['switch'] % 2 == 0:
            # Both ends of a two-orbital chain have centre index zero
            # for dot=2. In block2 0.5.4 the forward one-site switch can
            # give a nonfinite state or crash. Start that sweep backward.
            t = settings['switch']
            if t + 2 < len(settings['bonds']):
                settings['switch'] += 1
            elif settings['noises'][t-2] == 0 and settings['bonds'][t-2] == settings['bonds'][-1]:
                settings['switch'] -= 1
            else:
                raise ValueError('two orbitals require an odd number of two-site sweeps')
        prior = self._start(ci0, space, nr)
        tags = tuple('R'+uuid4().hex[:16] for _ in range(nr))
        log = logger.new_logger(self, verbose)
        settings.update(action='solve', tags=tags, restart=prior is not None,
                        iprint=int(log.verbose >= logger.DEBUG))
        h, g = _integrals(h1e, eri, n, approximate)
        result = _operate(self, space, memory, settings,
                          [(prior, 'KET')] if prior else [], (h, g, ecore))
        _verify(result, ab, spin, h, g, ecore)
        e = result['energy']
        sweeps = result['sweeps']
        if sweeps.shape != (len(settings['bonds']), nr):
            raise ArithmeticError('incomplete block2 sweep history')
        errors = np.maximum(abs(e - sweeps[-1]), abs(sweeps[-1] - sweeps[-2]))
        history = SweepHistory(result['bonds'], result['discarded'], sweeps,
                               settings['switch'], prior is not None, errors)
        converged = errors <= tolerance
        if self.discarded_tol is not None:
            converged &= history.discarded_weight <= _positive(self.discarded_tol, 'discarded_tol')
        # Keep the symmetrized active Hamiltonian once per solve. Energies
        # alone cannot detect stale orbitals in a density contraction.
        batch = _Batch(result['files'], space, tags, result['d1'], result['d2'], (h, g))
        states = [MPS(float(e[i]), float(result['spin'][i]), i, bool(converged[i]), batch)
                  for i in range(nr)]
        self.ci = states[0] if nr == 1 else states
        self.e_tot = float(e[0]) if nr == 1 else e
        self.converged = bool(converged.all())
        self.history = history
        log.info('DMRG energy %s, final change %.3g Eh, last two-site discarded weight %.3g',
                 e, errors.max(), history.discarded_weight)
        if not self.converged:
            message = (f'DMRG failed convergence checks (last change {errors.max():.3g} Eh, '
                       f'discarded weight {history.discarded_weight:.3g})')
            if self.strict:
                raise RuntimeError(message)
            log.warn(message)
        return self.e_tot, self.ci

    @staticmethod
    def _check_state(state, norb, nelec):
        if not isinstance(state, MPS):
            raise TypeError('a DMRG MPS root is required')
        if (not isinstance(state.root, (int, np.integer)) or isinstance(state.root, bool)
                or not 0 <= state.root < len(state._batch.tags) or state.phase not in (-1, 1)):
            raise ValueError('expected a valid MPS root with a real unit phase')
        if state.norb != norb or state.nelec != _electrons(nelec, state.spin):
            raise ValueError('MPS and requested orbital or electron counts disagree')

    def spin_square(self, ci, norb, nelec):
        """Measured physical spin expectation and the SU(2) multiplicity."""
        self._check_state(ci, norb, nelec)
        return ci.spin_square, ci.spin + 1

    def overlap(self, bra, ket):
        """Contract normalized MPS in a common ordered spatial orbital basis.

        The caller supplies that same basis on both sides. With two single
        states return a scalar, otherwise a matrix in the two input orders.
        """
        left, right = _as_roots(bra), _as_roots(ket)
        space = left[0]._batch.space
        if any(v._batch.space != space for v in left + right):
            raise ValueError('MPS overlaps require the same active space and spin')
        sources = {v.tag: (v._batch, v.tag) for v in left + right}
        settings = dict(action='overlap', left=[v.tag for v in left], right=[v.tag for v in right])
        out = _operate(self, space, self.max_memory, settings, sources.values())
        s = out['overlap'] * np.outer([v.phase for v in left], [v.phase for v in right])
        if np.max(np.abs(s)) > 1 + 1e-8:
            raise ArithmeticError('MPS overlap exceeds one')
        return float(s[0, 0]) if isinstance(bra, MPS) and isinstance(ket, MPS) else s

    def match_roots(self, previous, current, *, min_overlap=.7, min_margin=.05, gap_tol=1e-7):
        """Maximize total absolute overlap in the *same* ordered orbital basis.

        Reject poorly separated, unconverged or ambiguous assignments. New
        handles carry the phase alignment. The original solver state, energy
        ordering, checkpoint and state-average weights are unchanged.
        """
        from scipy.optimize import linear_sum_assignment

        old, new = _as_roots(previous), _as_roots(current)
        if len(old) != len(new):
            raise ValueError('root groups must have equal lengths')
        min_overlap = _positive(min_overlap, 'minimum overlap')
        min_margin = _positive(min_margin, 'minimum assignment margin')
        gap_tol = _positive(gap_tol, 'gap tolerance')
        for group in (old, new):
            batch = group[0]._batch
            if (not all(v._batch is batch and v.converged for v in group)
                    or len(set(v.tag for v in group)) != len(group)
                    or len(group) != len(batch.tags)):
                raise ValueError('each group must contain every converged root once')
            if np.any(np.diff(np.sort([v.energy for v in group])) <= gap_tol):
                raise ValueError('unresolved energy gap within the root group')
        s = self.overlap(old, new)
        a = np.abs(s)
        i, j = linear_sum_assignment(-a)
        matched = a[i, j]
        if np.min(matched) < min_overlap:
            raise ValueError('insufficient overlap for root tracking')
        if len(old) > 1:
            a[i, j] = 0.
            competitor = np.maximum(a.max(axis=1)[i], a.max(axis=0)[j])
            if np.min(matched - competitor) < min_margin:
                raise ValueError('ambiguous root assignment')
        phases = tuple(int(np.sign(x)) for x in s[i, j])
        aligned = tuple(replace(new[k], phase=p*new[k].phase) for k, p in zip(j, phases))
        return RootMatch(s, tuple(map(int, j)), phases, aligned)

    def _rdms(self, bra, ket, norb, nelec, order, reorder):
        self._check_state(bra, norb, nelec)
        self._check_state(ket, norb, nelec)
        if bra.spin != ket.spin:
            raise ValueError('spin-free transition densities require the same total spin')
        a, b = bra._batch, ket._batch
        phase = bra.phase * ket.phase
        n = bra.norb
        if n**(2*order) * 8e-6 * 8 > self.max_memory:
            raise MemoryError(f'dense {order}-RDM and workspace exceed max_memory')
        same = a is b and bra.root == ket.root
        key = (bra.root, ket.root)
        if same:
            dm = [a.d1[bra.root], a.d2[bra.root]]
        elif a is b and key in a.transitions:
            dm = list(a.transitions[key])
        else:
            dm = []
        if len(dm) < order:
            orders = list(range(len(dm)+1, order+1))
            if not same and not dm and order == 1:
                orders.append(2)
            need = [k for k in orders if k <= sum(bra.nelec)]
            result = {}
            if need:
                settings = dict(action='rdm', left=[bra.tag], right=[ket.tag], orders=need)
                files = [(a, bra.tag)] if same else [(a, bra.tag), (b, ket.tag)]
                result = _operate(self, a.space, self.max_memory, settings, files)
            for k in orders:
                dm.append(result[f'd{k}'] if k in need else np.zeros((n,)*(2*k)))
            if a is b and not same:
                a.transitions[key] = tuple(dm[:2])
                a.transitions[key[::-1]] = (dm[0].T, dm[1].transpose(1, 0, 3, 2))
        values = [phase * x for x in dm[:order]]
        if not reorder:
            _products(values)
        return tuple(values)

    def make_rdm1(self, ci, norb, nelec, link_index=None):
        return self._rdms(ci, ci, norb, nelec, 1, True)[0]

    def make_rdm12(self, ci, norb, nelec, link_index=None, reorder=True):
        return self._rdms(ci, ci, norb, nelec, 2, reorder)

    def make_rdm2(self, ci, norb, nelec, link_index=None, reorder=True):
        return self._rdms(ci, ci, norb, nelec, 2, reorder)[1]

    def trans_rdm1(self, bra, ket, norb, nelec, link_index=None):
        return self._rdms(bra, ket, norb, nelec, 1, True)[0]

    def trans_rdm12(self, bra, ket, norb, nelec, link_index=None, reorder=True):
        return self._rdms(bra, ket, norb, nelec, 2, reorder)

    def make_rdm123(self, ci, norb, nelec, link_index=None, reorder=True):
        return self._rdms(ci, ci, norb, nelec, 3, reorder)

    def make_rdm1234(self, ci, norb, nelec, link_index=None, reorder=True):
        return self._rdms(ci, ci, norb, nelec, 4, reorder)

    def trans_rdm123(self, bra, ket, norb, nelec, link_index=None, reorder=True):
        return self._rdms(bra, ket, norb, nelec, 3, reorder)

    def trans_rdm1234(self, bra, ket, norb, nelec, link_index=None, reorder=True):
        return self._rdms(bra, ket, norb, nelec, 4, reorder)

    def make_rdm1s(self, ci, norb, nelec, link_index=None):
        return self._spin_density(ci, ci, norb, nelec)

    def trans_rdm1s(self, bra, ket, norb, nelec, link_index=None):
        return self._spin_density(bra, ket, norb, nelec)

    def _spin_density(self, bra, ket, norb, nelec):
        d, pair = self._rdms(bra, ket, norb, nelec, 2, True)
        a, b = bra.nelec
        # For M=S the spin difference follows by commuting S+ through
        # an annihilator in sum_r Gamma[p,r,r,q]. Scale by M/S otherwise.
        q = ((2-(a+b)/2)*d - np.einsum('prrq->qp', pair)) / (1+bra.spin/2)
        q *= (a-b)/bra.spin if bra.spin else 0
        return (d+q)*.5, (d-q)*.5


def _partitions(k):
    if k == 0:
        yield []
        return
    for part in _partitions(k-1):
        yield part + [[k-1]]
        for i, block in enumerate(part):
            yield part[:i] + [block + [k-1]] + part[i+1:]


def _products(dm):
    """Replace normal tensors by ordered products of unitary generators E_pq."""
    # Each block corresponds to a chain of contractions ending with
    # the creation index of the first and annihilation index of the last.
    # Populate equal-index slices as writable views, without dense deltas.
    for k in range(len(dm), 1, -1):
        for part in _partitions(k):
            if len(part) == k:
                continue
            labels = list(range(2*k))
            for block in part:
                for u, v in zip(block, block[1:]):
                    labels[2*v] = 2*u+1
            free = [i for block in part for i in (2*block[0], 2*block[-1]+1)]
            lower = dm[0].T if len(part) == 1 else dm[len(part)-1]
            constrained = sorted(set(labels)-set(free))
            block = np.einsum(dm[k-1], labels, constrained+free)
            block += lower
