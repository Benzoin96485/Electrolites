"""Complex dielectrics and London EPR, including the spin-current response."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import epr_pcm as bench
from benchmarks.nmr_ri import _basis, _coeff, _reaction
from tests.test_epr_current import FittedEnergy, Perturbed, check_response, epr


KS = [('point', 'direct', 'tpss'), ('C-PCM', 'direct', 'camb3lyp'),
      ('COSMO', 'ri-j', 'pbe0'), ('IEF-PCM', 'ri-jk', 'tpssh'),
      ('SS(V)PE', 'ri-j', 'r2scan')]


@pytest.mark.parametrize('model,fit', bench.CASES)
def test_london_phase(model, fit):
    row = bench.check(model, fit)
    assert row['fock'] < 1.e-10 and row['density'] < 1.e-7
    assert row['soc'] < 1.e-4 and row['no_phase'] > 1.


def _solver(mf, point):
    # Rebuild the scalar field from complex Cartesian London integrals
    # on each SCF iteration. The unrestricted gas solver supplies the
    # complex current functional and exact or fitted four-index ERIs.
    mol = mf.mol
    aug = _basis(mol)
    surface = _reaction(mf, aug, 'point' if point else 'gaussian')
    bare = mf.undo_solvent()
    obj = FittedEnergy(bare) if getattr(bare, 'with_df', None) is not None else Perturbed(bare)
    gas = obj.hamiltonian

    def hamiltonian(field, operator):
        metric, fock = gas(field, operator)
        reaction = surface(np.vstack(_coeff(mol, aug, np.asarray(field))))
        return metric, lambda dm: fock(dm)+reaction(dm.sum(0))

    obj.hamiltonian = hamiltonian
    return obj


@pytest.mark.parametrize('model,fit,xc', KS)
def test_current_and_gauge(model, fit, xc):
    mf = bench.solve(model, fit, xc=xc)
    q = mf.with_solvent._intermediates['q_sym'].copy()
    row = check_response(mf, _solver(mf, model == 'point'))
    print(row)
    assert row['london'] < 2.e-4 and row['common'] < 2.e-4
    assert row['orbital'] < 1.e-5 and row['gauge'] < 1.e-5
    assert row['induced'] > 1.e-5
    np.testing.assert_array_equal(q, mf.with_solvent._intermediates['q_sym'])


@pytest.mark.parametrize('model,fit,xc', KS)
def test_translation_and_unit_limit(model, fit, xc):
    mf = bench.solve(model, fit, xc=xc)
    atom = [(mf.mol.atom_symbol(i), xyz+[3., -2., 1.])
            for i, xyz in enumerate(mf.mol.atom_coords())]
    other = bench.solve(model, fit, xc=xc, atom=atom)
    for soc in ('exact', 'spin-resolved'):
        a, b = (epr.g_tensor(ref, 'giao', soc=soc) for ref in (mf, other))
        assert_allclose(a.shift_ppm, b.shift_ppm, atol=2.e-3, rtol=0.)
    unit = bench.solve(model, fit, xc=xc, eps=1.)
    for origin in ('spin', 'giao'):
        a, b = (epr.g_tensor(ref, origin) for ref in (unit, unit.undo_solvent()))
        assert_allclose(a.shift_ppm, b.shift_ppm, atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('fn', [epr.hyperfine_soc, epr.hyperfine_gauge, epr.g_tensor])
def test_check_solvent(fn):
    mf = bench.solve('IEF-PCM', 'direct', xc='pbe')
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        fn(mf)
    mf.with_solvent.frozen = False
    mf.with_solvent.method = 'SS(V)PE'
    with pytest.raises(ValueError, match='method'):
        fn(mf)
