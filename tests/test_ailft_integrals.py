"""Multistate fields with an independent X2C projection and explicit ERIs."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import ailft_integrals as bench
from electrolites import ailft, ailft_multistate as am


@pytest.mark.parametrize('fitted,x2c', [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('model,options', [
    ('dcd-cas2', {}), ('dcd-cas2', dict(order=0, nfrozen=1)),
    ('qd-nevpt2', {}), ('qd-nevpt2', dict(contraction='fic', nfrozen=1))])
def test_explicit(fitted, x2c, model, options):
    errors = bench.control(fitted, x2c, model, **options)
    assert max(errors.values()) < 2.e-8


def test_no_core():
    # Without core orbitals the fitted and exact one-body matrices agree.
    mf, mo = bench.system(True, False, core=0)
    other = mf.undo_df()
    r, rr = [ailft.ailft(ref, 2, spins=(1.,), mo_coeff=mo, optimize=False)
             for ref in (mf, other)]
    assert_allclose(r.h1, rr.h1, atol=1.e-13)
    assert np.max(abs(r.h2-rr.h2)) > 1.e-5
    for wrong in (rr, replace(r, h2=r.h2+np.nan), replace(r, h2=r.h2[0])):
        with pytest.raises(ValueError, match='reference'):
            am.multistate(mf, wrong)
    with pytest.raises(ValueError, match='reference'):
        am.multistate(other, r, model='dcd-cas2')


def test_scalar_reference():
    mf, mo = bench.system(True, True)
    r = ailft.ailft(mf, 2, spins=(1.,), mo_coeff=mo, optimize=False)
    with pytest.raises(ValueError, match='reference'):
        am.multistate(mf.undo_x2c(), r)
    mf.with_x2c = object()
    with pytest.raises(NotImplementedError, match='spin-free'):
        am.multistate(mf, r)


@pytest.mark.parametrize('contraction', ['sc', 'fic'])
def test_gpu_fitted_x2c(contraction):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    errors = bench.control(True, True, 'qd-nevpt2', backend='gpu', contraction=contraction)
    assert max(errors.values()) < 2.e-8
