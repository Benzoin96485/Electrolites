"""MOIST solute potentials with the same auxiliary basis as RI-J.

For a variational full-density fit use moist.attach(..., esp='ri').
orca_report implements incremental potential and Fock updates from an
explicit initial density. The native energy and gradient conventions
are distinct. The latter is a reported value, not an energy derivative.
"""
import numpy as np

from . import moist
from ._population import host, real_array


def _exact(solvent):
    settings = solvent.settings()
    settings.update(esp=None, ri_auxbasis=None, point_potential=True)
    return type(solvent)(solvent.mol, **settings)


class _Incremental:
    """Exact rebuilds plus RI-J updates of both the field and the AO matrix."""

    def __init__(self, solvent, frequency):
        self.exact = _exact(solvent)
        self.frequency = frequency
        self.updates = 0
        self.rebuilds = []

    def evaluate(self, solvent, dm, *, advance=True):
        if solvent.model is None:
            solvent.build()
        d = solvent._total(dm)
        if advance and self.updates % self.frequency == 0:
            self.rebuilds.append(self.updates+1)
            self.reference = d.copy()
            self.v0 = self.exact._solute(d)[0]
            self.q0 = solvent._matrix @ self.v0
            self.f0 = self.exact._fock(self.q0[None])[0]
        delta = d-self.reference
        v = self.v0+solvent._potential(delta[None])[0][0]
        q = solvent._matrix @ v
        fock = self.f0+solvent._fock((q-self.q0)[None])[0]
        solvent._fields = (v, None)
        if advance:
            self.updates += 1
        return .5*float(v @ q), fock


def _restart_diis(wet, state):
    """The affine offset in the Fock map changes at an intermediate reset."""
    if state.frequency == 1 or not wet.diis:
        return

    original = wet.DIIS

    class DIIS(original):
        _reference = None

        def update(self, *args, **kwargs):
            index = state.rebuilds[-1]
            if self._reference != index:
                self._reference = index
                self._current = original(wet, None)
                for key in ('space', 'rollback', 'damp', 'Corth'):
                    if hasattr(self, key):
                        setattr(self._current, key, getattr(self, key))
            return self._current.update(*args, **kwargs)

    wet.DIIS = DIIS


def orca_report(mf, dm0, method='C-PCM', eps=78.3553, *, reset_frequency=20,
                gradient=True, **settings):
    """Run one incremental solvent calculation from a supplied AO density.

    Pass an RI-J reference as for moist.attach(..., esp='ri'), with its
    SCF tolerances already set, and a real initial density in the same AO
    basis. The first evaluation and every reset_frequency updates thereafter
    recompute the exact point potential and AO matrix. Between rebuilds RI
    is applied only to density and surface-weight increments. A frequency
    of 1 recovers the exact point calculation. Intermediate resets
    restart the built-in DIIS history. A post-SCF orbital check that
    fails at such a reset can continue within the remaining cycle budget.

    The output is a summary, for comparison to ORCA 7 using the same seed
    and reset settings. SCF algorithms may visit different densities at an
    intermediate reset. Use reset_frequency above the total update count
    to keep a single reference throughout.

    reported_gradient is the native convention evaluated with the converged
    orbitals and orbital energies but fully rebuilt point integrals. It need
    not differentiate the reported total energy. Use the separate variational
    solvent driver for optimization, forces or an energy derivative.
    """
    if (isinstance(reset_frequency, (bool, np.bool_))
            or not isinstance(reset_frequency, (int, np.integer)) or reset_frequency < 1):
        raise ValueError('reset_frequency must be a positive integer')
    if not isinstance(gradient, (bool, np.bool_)):
        raise ValueError('gradient must be boolean')
    if dm0 is None:
        raise ValueError('supply an explicit initial density')
    if 'esp' in settings:
        raise ValueError('orca_report determines the ESP setting')
    if getattr(mf, 'max_cycle', 0) < 1:
        raise ValueError('orca_report needs an iterative reference')
    wet = moist.attach(mf, method, eps, esp='ri', **settings)
    solvent = wet.with_solvent
    xp = solvent._xp
    if xp is np and not mf.direct_scf:
        raise ValueError('the incremental protocol requires direct SCF')
    seed = real_array(xp, dm0, 'initial density')
    spin = any('UHF' in c.__name__ or 'UKS' in c.__name__ for c in type(mf).__mro__)
    shape = (mf.mol.nao, mf.mol.nao)
    if seed.shape != ((2, *shape) if spin else shape):
        raise ValueError('expected a density matrix matching the reference spin and AO dimensions')
    if not xp.allclose(seed, seed.swapaxes(-1, -2), rtol=0., atol=1.e-10):
        raise ValueError('expected a symmetric initial density')
    state = _Incremental(solvent, int(reset_frequency))
    solvent._ri_state = state
    wet.chkfile = wet.diis_file = None
    _restart_diis(wet, state)
    try:
        while True:
            wet.kernel(dm0=seed.copy())
            if wet.converged:
                break
            # A post-convergence orbital check may coincide with an
            # exact reset and invalidate the just-converged density.
            # Resume from that density within the original cycle limit.
            if (state.frequency == 1 or state.updates != state.rebuilds[-1]
                    or not 0 < wet.cycles < wet.max_cycle):
                raise RuntimeError('incremental MOIST SCF did not converge')
            wet.max_cycle -= wet.cycles
            seed = wet.make_rdm1()
        dm = wet.make_rdm1()
        e, f = state.evaluate(solvent, dm, advance=False)
        v, _ = solvent._fields
        q = solvent._matrix @ v
        d = solvent._total(dm)
        adjoint = solvent._fock(state.q0[None])[0]
        correction = float(((state.f0-adjoint)*(d-state.reference)).sum())
        out = dict(energy=float(wet.e_tot), medium=e+solvent._terms()['energy'],
                   density=host(dm), reference_density=host(state.reference),
                   coords=solvent._host['grid_coords'].copy(), areas=solvent._host['area'].copy(),
                   potential=host(v),
                   weights=host(q), charges=host(solvent.model.charges(v, None)),
                   fock=host(f), reset_frequency=state.frequency, updates=state.updates,
                   rebuilds=tuple(state.rebuilds), linear_correction=correction)
        if gradient:
            # Keep the orbital energies from this SCF for the Pulay term.
            # Only the explicit solvent gradient is rebuilt at the final density.
            exact = moist.attach(wet.undo_solvent(), **state.exact.settings())
            out['reported_gradient'] = host(exact.nuc_grad_method().kernel())
        return out
    finally:
        del solvent._ri_state
