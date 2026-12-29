"""Adaptive charged solves on a GPU and on the same pair reference on CPU."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from test_local_eom_gpu import mf
from test_local_eom_pair_gpu import solver as rhf_solver
from test_local_ueom_pair_gpu import solver as uhf_solver

# Fixtures made available to pytest, including their dependencies.
__all__ = ['mf', 'rhf_solver', 'uhf_solver']


def _device(ref, sector, spin):
    if spin is None:
        model, sp = pair.Problem, ref.local_space(sector)
    else:
        model, sp = upair.Problem, ref.local_space(spin, sector=sector)
    paths = []
    for backend in ('cpu', 'gpu'):
        p = model(ref, sector, mode='projected', backend=backend, tile=5)
        path = p.refine_local(sp, 2, method='davidson', target=.005, coverage=.9,
                              weight='amplitude', add=3, max_steps=3, max_space=60,
                              max_cycle=160)
        paths.append(path)
    cpu, gpu = paths
    assert len(cpu.steps) == len(gpu.steps) > 1
    for x, y in zip(cpu.steps, gpu.steps):
        assert_array_equal(x.space.ranks, y.space.ranks)
        assert_allclose(x.energies, y.energies, atol=1e-8, rtol=0.)
        assert_allclose(x.external.block_shifts, y.external.block_shifts, atol=1e-8, rtol=0.)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-8, rtol=0.)
        print('adaptive', sector, spin, x.space.size, 'energy', np.max(abs(x.energies-y.energies)),
              'shift', np.max(abs(x.external.shift-y.external.shift)),
              'residual', np.max(abs(x.full_residual-y.full_residual)))
    for a, b in zip(cpu.matches, gpu.matches):
        assert_array_equal(a.order, b.order)
        assert_allclose(a.scores, b.scores, atol=1e-8, rtol=0.)
    assert cpu.warnings == gpu.warnings


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_closed(rhf_solver, sector):
    _device(pair.from_dlpno(rhf_solver, missing='mp2'), sector, None)


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_open(uhf_solver, sector, spin):
    _device(upair.from_dlpno(uhf_solver, missing='mp2'), sector, spin)
