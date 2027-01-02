"""Static analytic Raman versus displaced SCF, finite fields and ORCA 7."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import scf_raman as bench
from electrolites import multipole, scf_raman as ram, vibrations


@pytest.mark.parametrize('group,name', [
    ('direct', 'water'), ('direct', 'nh2-pcm'), ('direct', 'pbe0'), ('direct', 'tpssh'),
    ('rij', 'water'), ('rij', 'cam'), ('rij', 'pbe'),
    ('rijk', 'pbe0'), ('rijk', 'nh2-pcm'), ('rijk', 'cam'),
    ('pcm', 'COSMO-direct'), ('pcm', 'IEF-PCM-ri-j'), ('pcm', 'SS(V)PE-ri-jk'),
    ('pcm', 'cam'), ('pcm', 'tpssh'), ('ecp', 'rhf'), ('ecp', 'tpssh-pcm')])
def test_displaced_and_cubic(group, name):
    row = bench.check(group, name)
    assert row['derivative'] < 1.e-7
    assert row['beta'] < 1.e-7
    assert row['translation'] < 5.e-8 and row['beta_symmetry'] < 1.e-8
    assert row['stencil_evaluations'] == 0
    assert row['field_residual'] < 1.e-8 and row['second_residual'] < 1.e-8


def test_strongly_polarizable_radical():
    row = bench.check('ecp', 'cam-pcm')
    assert row['scale'] > 60.
    assert row['derivative'] < 2.e-5
    assert row['translation'] < 1.e-7 and row['beta_symmetry'] < 1.e-6
    assert row['beta'] < 1.e-6


def test_independent_dipoles():
    row = bench.check('ecp', 'rhf-pcm', field=.001, h=.002)
    assert row['derivative'] < 5.e-6


@pytest.mark.parametrize('group,name', [('direct', 'pbe0'), ('rijk', 'nh2-pcm'),
                                         ('pcm', 'IEF-PCM-ri-j'), ('ecp', 'rhf-pcm')])
def test_reuse_and_cartesian_tensor(group, name):
    mf = bench.SOLVE[group](name)
    summary = dict(mf.scf_summary)
    before = [x.copy() for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1())]
    fit = getattr(mf, 'with_df', None)
    model = getattr(mf, 'with_solvent', None)
    if model is not None:
        q = model._intermediates['q_sym'].copy()
        equilibrium = model.equilibrium_solvation
    opts = dict(laser_nm=532., mass=[20., 2., 1.])
    data = ram.raman(mf, **opts)
    h = vibrations.ir(mf)['hessian']
    ext = ram.raman(mf, h, block_size=613, **opts)
    for key in ('derivative', 'frequency', 'activity', 'depolarization', 'stokes',
                'polarizability', 'hyperpolarizability'):
        assert_allclose(data[key], ext[key], atol=1.e-8, rtol=1.e-9)
    assert data['backend'] == 'cpu'
    assert data['derivative'].shape == (3, 3, 3, 3)
    assert data['activity'].shape == data['stokes'].shape == (3,)
    assert (data['depolarization'] <= .75).all()
    assert mf.scf_summary == summary and mf.converged
    for x, prev in zip((mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1()), before):
        np.testing.assert_array_equal(x, prev)
    assert getattr(mf, 'with_df', None) is fit
    if model is not None:
        assert model.equilibrium_solvation == equilibrium
        np.testing.assert_array_equal(q, model._intermediates['q_sym'])
    else:
        assert_allclose(data['hyperpolarizability'], multipole.hyperpolarizability(mf),
                        atol=1.e-8, rtol=0.)
    da = vibrations.raman_derivative(mf, step=.001 if group == 'ecp' else .004)
    assert_allclose(data['derivative'], da, atol=1.e-5, rtol=1.e-6)


@pytest.mark.parametrize('name', ['h2o-rhf-gas', 'nh2-uhf-gas'])
def test_orca(name):
    row = bench.orca(name)
    assert row['energy'] < 1.e-8
    assert row['derivative'] < 3.e-7
    assert row['activity'] < 1.e-5 and row['fixed_activity'] < 1.e-5
    assert row['frequency'] < .001


def test_guards():
    mf = bench.SOLVE['direct']('water')
    for key in ('tol', 'max_cycle', 'block_size'):
        with pytest.raises(ValueError):
            ram.raman_response(mf, **{key: 0})
    mf.mo_energy[-1] += .01
    with pytest.raises(ValueError, match='stale'):
        ram.raman_response(mf)
    with pytest.raises(NotImplementedError, match='two electrons'):
        ram.raman_response(bench.SOLVE['direct']('core'))
    mf = bench.SOLVE['direct']('water-pcm')
    mf.with_solvent.eps *= .5
    with pytest.raises(ValueError, match='stale'):
        ram.raman_response(mf)


def test_pair_raman():
    from benchmarks import two_electron_tpss
    data = ram.raman_response(two_electron_tpss.solve('na'))
    assert data['translation'] < 1.e-8 and data['beta_symmetry'] < 1.e-8
