"""RHF STEOM and IH-FSMR from pair amplitudes, without a dense singles matrix.

Keep the charged roots in their local coordinates. The neutral transformation,
transpose, CIS selection and transition densities use the same fitted Hamiltonian
and pair T amplitudes. See docs/M3_LOCAL_STEOM_PAIR.md.
"""
from functools import partial

import numpy as np

from . import local_eom_pair as pair, local_steom, steom
from . import _local_steom_pair_solver as solver
from ._local_eom_space import LocalSpace, _array
from ._local_steom_pair_action import Action
from ._local_steom_pair_charged import History, follow

__all__ = ['prepare', 'History', 'Model']


def _method(method):
    if not isinstance(method, str) or method.lower() not in ('steom', 'ih-fsmr'):
        raise ValueError("method must be 'steom' or 'ih-fsmr'")
    return method.lower()


class Model:
    """Two reduced charged histories and matrix-free neutral problems."""

    def __init__(self, h, ip, ea, occupations, core, cache, xp):
        self._h, self._cache, self._actions = h, cache, {}
        self._xp, self._device = xp, None
        self.ip, self.ea, self.core = ip, ea, core
        self.active_occ, self.active_vir = ip.active, ea.active
        self.hole_occupations, self.particle_occupations = occupations
        self.e_reference = h.reference.e_reference

    def _operator(self, triplet):
        spin = bool(triplet)
        if spin not in self._actions:
            h, ip, ea = self._h, self.ip, self.ea
            if self._xp is not np and self._device is None:
                from ._local_steom_pair_device import Device
                self._device = Device(h, self._xp)
            self._actions[spin] = Action(h, h.u.T @ ip.active, ea.active,
                                         h.u.T @ ip.correction, ea.correction,
                                         ip.doubles, ea.doubles, spin, self._cache, self._device)
        return self._actions[spin]

    @property
    def cache_bytes(self):
        """Retained neutral link payload across spin blocks, excluding RI factors."""
        return sum(a.cache_bytes for a in self._actions.values())

    def clear_cache(self):
        """Discard any cached neutral links. Rebuild on the next action."""
        self._actions.clear()
        self._device = None

    def matvec(self, vectors, *, triplet=False, method='steom', left=False):
        """Full singles action on (o,v) or (batch,o,v), before any CVS selection."""
        ih = _method(method) == 'ih-fsmr'
        x = _array(vectors, 'singles vectors')
        if x.ndim not in (2, 3) or x.shape[-2:] != self._h.t.shape or not x.size:
            raise ValueError('expected (nocc,nvir) or rows of singles matrices')
        y = self._operator(triplet).apply(x.reshape(-1, *self._h.t.shape), left, ih)
        return y.reshape(x.shape)

    def _roots(self, nroots, triplet, method, valence, conv_tol, max_cycle, left=False):
        op = self._operator(triplet)
        action = partial(op.apply, left=left, ih=method == 'ih-fsmr')
        diag = solver.diagonal(self._h, triplet)
        return solver.roots(action, diag, nroots, self.core, valence, conv_tol, max_cycle,
                            self._h.reference.cc.max_memory)

    def solve(self, nroots=5, *, triplet=False, method='steom', valence=False,
              conv_tol=1e-8, max_cycle=200):
        """Return a steom.Result from Davidson, optionally with CVS-valence mixing."""
        method = _method(method)
        e, x, r = self._roots(nroots, triplet, method, valence, conv_tol, max_cycle)
        act = self.active_occ.T @ x @ self.active_vir
        return steom.Result(e, x, np.sum(act*act, axis=(1, 2)), r, bool(triplet),
                            method, bool(valence))

    def total_energies(self, result):
        return self.e_reference+result.energies

    def densities(self, result, *, left='exact', l2=True):
        """STEOM singlet densities with the same approximations as steom.densities."""
        from ._local_steom_pair_density import densities
        return densities(self, result, left, l2)

    def properties(self, result, *, left='exact', l2=True):
        """STEOM singlet transition and permanent dipoles, oscillator strengths."""
        from ._local_steom_pair_density import properties
        return properties(self, result, left, l2)

    def simple_strengths(self, result):
        """CIS-like strengths using normalized singles only."""
        from ._local_steom_pair_density import simple_strengths
        return simple_strengths(self, result)


def prepare(reference, nroots=5, *, spaces=None, full=False, target=None, add=1,
            max_steps=10, charged_solver='davidson', charged_indices=None, active=None,
            average='singlet', othresh=1e-3, vthresh=1e-3, min_singles=.8,
            exclusion='project', core=None, conv_tol=1e-8, max_cycle=100,
            mode='direct', tile=32, backend='cpu', cache=False):
    """Prepare from a local_eom_pair.PairReference.

    Default to strong-pair IP and diagonal-pair EA domains. Pass explicit
    spaces=(ip, ea) in the same occupied frame or full=True for complete
    charged spaces at the given T. Charged root following, active orbitals
    and thresholds follow local_steom.prepare. CVS requires separated core
    and valence LMOs. target controls all selected right residual norms.

    mode='projected' caches the charged operator during each sector's solve
    and enables backend='gpu' for charged and neutral actions. Active link
    construction, CIS selection, Davidson subspaces and densities run on CPU.
    cache=True stores neutral links for each requested spin. They can exceed
    the cost of a dense singles matrix if the active space is large.
    """
    if not isinstance(reference, pair.PairReference):
        raise TypeError('use local_eom_pair.from_dlpno on a restricted DLPNO reference')
    local_steom._validate(nroots, max_cycle, add, max_steps, charged_solver, full,
                          charged_indices, exclusion, average, othresh, vthresh, min_singles,
                          conv_tol, target)
    if not isinstance(cache, bool):
        raise ValueError('cache must be a bool')
    if full and spaces is not None:
        raise ValueError('choose explicit spaces or full=True')
    if spaces is None:
        build = reference.full_space if full else reference.local_space
        spaces = build('IP'), build('EA')
    if not isinstance(spaces, (tuple, list)) or len(spaces) != 2:
        raise ValueError('spaces must contain IP and EA domains')
    for s, sec in zip(spaces, ('IP', 'EA')):
        if (not isinstance(s, LocalSpace) or s.sector != sec
                or (s.nocc, s.nvir) != reference.singles.shape):
            raise ValueError(f'incompatible {sec} domain')
    create = partial(pair.Problem, reference, mode=mode, tile=tile, backend=backend)
    problem = create('IP')
    h = problem._dressed(spaces[0])
    qo, qv, occ, holes = solver.select(h, nroots, active, average, othresh, vthresh,
                                       core, conv_tol, max_cycle)
    charge = partial(follow, tol=conv_tol, max_cycle=max_cycle, solver=charged_solver,
                     target=target, add=add, max_steps=max_steps, indices=charged_indices or {},
                     min_singles=min_singles, exclusion=exclusion)
    ip = charge(problem, spaces[0], qo, holes)
    # Discard the projected IP operator and its Wovoo before dressing the EA
    # leg. Both sectors and the neutral action use the same fitted factors.
    del problem, h.y
    h.c = h.vv-h.t.T @ h.ov
    problem = create('EA')
    problem._h = h
    ea = charge(problem, spaces[1], qv, None)
    return Model(h, ip, ea, occ, holes, cache, problem._xp)
