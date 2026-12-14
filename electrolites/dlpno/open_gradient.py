"""Relaxed high-spin DLPNO gradients, dense host reference implementation."""
from copy import copy

import numpy as np

from .open_adjoint import OpenAdjoint
from .reference_cpu import stationary_boys
from .setup import asnumpy


def _validate(mf, localizer):
    mol = mf.mol
    if not mf.converged:
        raise RuntimeError('A converged ROHF or UHF reference is required')
    if (hasattr(mf, 'xc') or mol.ecp or getattr(mf, 'with_x2c', None)
            or getattr(mf, 'with_solvent', None) or hasattr(mol, 'pbc_intor')):
        raise NotImplementedError('Open-shell response requires nonrelativistic '
                                  'all-electron molecular HF in vacuum')
    if localizer.lower() not in ('boys', 'fb'):
        raise NotImplementedError('Open-shell response requires Boys localization')
    if np.iscomplexobj(mf.mo_coeff) or mol.spin <= 0:
        raise NotImplementedError('Open-shell response requires real high-spin ROHF or UHF')
    occ = asnumpy(mf.mo_occ)
    na, nb = mol.nelec
    expected = np.asarray([np.arange(occ.shape[-1]) < n for n in (na, nb)], dtype=int)
    if not np.array_equal(occ, expected if occ.ndim == 2 else expected.sum(axis=0)):
        raise NotImplementedError('Expected integer occupations in occupied-first order '
                                  '(doubly, singly, virtual for ROHF)')
    if (getattr(mf, 'with_df', None) is not None and
            getattr(mf, 'only_dfj', False)):
        raise NotImplementedError('Mixed DF-J and exact exchange response is unsupported')


def _host_inputs(solver):
    """Keep the energy driver's domains and the selected localization basin."""
    base = copy(solver)
    base.orb = copy(solver.orb)
    l = base.orb.C_lmo
    base.orb.C_lmo = np.hstack([stationary_boys(base.mol, block)
                                for block in (l[:, :base.nda], l[:, base.nda:])])
    # Rebuild in PySCF AO ordering, independent of device storage/parking.
    base.J2c = base.auxmol.intor('int2c2e')
    return base


def _check_selection(solver, response, level):
    if (not np.array_equal(solver.pl.pairs, response.pl.pairs)
            or not np.array_equal(solver.strong, response.strong)):
        raise RuntimeError('Pair selection changed in the open-shell response replay')
    # A CC parent no longer holds the first-generation LMP2 PNOs.
    if level != 'mp2' or getattr(solver, 'stop_after', None) == 'mp2':
        for p in range(len(solver.pl)):
            if solver.Xpno[p].shape[1] != response.Xpno[p].shape[1]:
                raise RuntimeError(f'PNO rank changed for pair {solver.pl.pairs[p]}')
    if level in ('t0', 't1') and not np.array_equal(solver.trip, response.trip):
        raise RuntimeError('Triplet selection changed in the open-shell response replay')
    if level == 't1' and not np.array_equal(solver.tno_scale, response.tno_scale):
        raise RuntimeError('Triplet classification changed in the open-shell response replay')


class OpenShellGradients:
    """Dense CPU adjoint for high-spin ROHF and UHF-derived QRO energies.

    By default follow the converged parent, including its choice of MP2
    singles. A CC parent's level='mp2' is always its doubles-only LMP2
    stage. Return total nuclear energy derivatives in Hartree/Bohr.
    """

    def __init__(self, base, level='auto', backend='numpy', energy_tolerance=2e-8):
        if level not in ('auto', 'mp2', 'ccsd', 't0', 't1', 't'):
            raise ValueError("Expected 'auto', 'mp2', 'ccsd', 't0', 't' or 't1'")
        if backend != 'numpy':
            raise NotImplementedError('Open-shell gradients currently run on the CPU (numpy)')
        if not np.isfinite(energy_tolerance) or energy_tolerance < 0:
            raise ValueError('energy_tolerance must be finite and nonnegative')
        self.base, self.level, self.backend = base, level, backend
        self.energy_tolerance = energy_tolerance
        self.energy = self.de = None
        self.diagnostics = {}

    def kernel(self, atmlst=None):
        parent = self.base
        self.energy = self.de = None
        self.diagnostics = {}
        wrapped = hasattr(parent, 'build_solver')
        localizer = parent.opts.get('localizer', 'boys') if wrapped else parent.localizer
        _validate(parent.mf, localizer)
        natm = parent.mf.mol.natm
        atoms = list(range(natm)) if atmlst is None else list(atmlst)
        if (not atoms or any(not isinstance(a, (int, np.integer)) or
                            isinstance(a, (bool, np.bool_)) or a < 0 or a >= natm
                            for a in atoms) or len(set(atoms)) != len(atoms)):
            raise ValueError('atmlst must contain distinct valid atom indices')
        if 'tot' not in parent.e or (wrapped and parent.solver is None):
            parent.kernel()
        solver = parent.solver if wrapped else parent
        if wrapped:
            _validate(solver.mf, solver.localizer)
        if solver.reference not in ('rohf', 'qro'):
            raise NotImplementedError('Expected an ROHF or QRO reference')
        standalone = getattr(solver, 'stop_after', None) == 'mp2'
        level = self.level
        if level == 'auto':
            level = 'mp2' if standalone else (solver.triples or 'ccsd')
        if level == 't':
            level = 't1'
        target = {'mp2': 'lmp2', 'ccsd': 'ccsd', 't0': 't0', 't1': 't'}.get(level)
        if target not in solver.e or (level == 't1' and 't_iter' not in solver.e):
            raise ValueError(f'The parent energy did not compute level {level!r}')
        singles = standalone and getattr(parent, 'singles', False)
        expected = solver.e['ref'] + solver.e[target]
        if level in ('t0', 't1'):
            expected += solver.e['ccsd']
        if standalone or self.level == 'auto':
            expected = parent.e['tot']
        self.diagnostics.update(reference=solver.reference, level=level, singles=singles)
        response = OpenAdjoint(_host_inputs(solver), level, self.diagnostics)
        energy = response.total_energy(singles=singles)
        _check_selection(solver, response, level)
        error = float(energy.v-expected)
        self.diagnostics['energy_error'] = error
        if not np.isfinite(error) or abs(error) > self.energy_tolerance:
            raise RuntimeError(f'Open-shell response energy differs by {error:.3e} Eh. '
                               'Check convergence, cutoffs and the localization basin')
        result = response.gradient(energy, atoms)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite open-shell DLPNO gradient')
        self.energy = float(energy.v)
        self.de = result
        return result

    run = kernel
