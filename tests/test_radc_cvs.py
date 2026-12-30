"""CPU checks of the orthonormal restricted CVS space and spin references."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import scf
from pyscf.adc import radc, radc_ee, radc_ip

from benchmarks.radc_cvs import (device_result, errors, independent, native_ip,
                                reference, WATER)


@pytest.fixture(scope='module')
def water():
    return reference(WATER)


def test_pyscf_specialized_ip(water):
    for approx in (False, True):
        ref = independent(water, 'ip', nroots=4, approximate=approx)
        # Roots two and three form a complete degenerate doublet pair.
        assert abs(ref.energy[1] - ref.energy[2]) < 1.e-12
        native = native_ip(water, nroots=4, approximate=approx)
        assert max(errors(ref, native).values()) < 2.e-9


def test_all_small_core_masks():
    """Include disjoint sets, all holes selected and empty doubles spaces."""
    pytest.importorskip('cupy')
    from electrolites.radc_cvs import _Space

    rng = np.random.default_rng(8164)
    for no in range(1, 7):
        for nv in range(1, 6):
            for bits in range(1, 1 << no):
                selected = (bits >> np.arange(no) & 1).astype(bool)
                c = selected.sum()
                for both in (False, True):
                    h = 2*c*(no-c) + both*c*c
                    for kind in ('ip', 'ee'):
                        s = _Space(kind, selected, nv, both)
                        size = c + nv*h if kind == 'ip' else c*nv + (nv**2*h + both*c*nv)//2
                        assert s.size == size
                        x = rng.normal(size=size)
                        y = s.expand(x)
                        assert np.max(abs(s.reduce(y)-x)) < 1.e-13
                        if kind == 'ip':
                            single, d = y[:no], y[no:].reshape(nv, no, no)
                            g = 2*d - d.swapaxes(1, 2)
                        else:
                            single, d = y[:no*nv], y[no*nv:].reshape(no, no, nv, nv)
                            assert np.array_equal(d, d.transpose(1, 0, 3, 2))
                            g = d - .5*d.swapaxes(2, 3)
                        assert abs((single @ single + np.vdot(d, g))/(x @ x)-1) < 1.e-13


@pytest.mark.parametrize('kind', ('ip', 'ee'))
@pytest.mark.parametrize('corr,both', [(False, False), (False, True), (True, False), (True, True)])
def test_full_space_spin_projection(water, kind, corr, both):
    pytest.importorskip('cupy')
    from electrolites.radc_cvs import _Space

    ref = independent(water, kind, correlate_core=corr, include_double_core=both)
    parent = radc.RADC(water)
    parent.method_type = kind
    eri = parent.transform_integrals()
    # CPU PySCF 2.13 uses a function as the integral container. copy()
    # would alias the original and remove a CIS term from the action.
    ground = SimpleNamespace(**vars(eri))
    if not corr:
        ground.ovvo = ground.ovvo.copy()
        ground.ovvo[0] = 0.
        ground.ovvo[..., 0] = 0.
    parent.t1, parent.t2, _ = parent.compute_amplitudes(ground)
    if not corr:
        parent.t1[0][0] = 0.
        if kind == 'ee':
            parent.t2[1][0] = parent.t2[1][:, 0] = 0.
    parent.e_corr = parent.compute_energy(parent.t2, eri)
    es = (radc_ee.RADCEE if kind == 'ee' else radc_ip.RADCIP)(parent)
    sigma, diag = es.gen_matvec(eris=eri)
    sp = _Space(kind, np.arange(parent._nocc) == 0, parent._nvir, both)
    assert sp.size == len(ref.energy) and sp.full == len(diag)
    embedded = np.column_stack([sp.expand(x) for x in np.eye(sp.size)])
    action = np.column_stack([sp.reduce(sigma(x.copy())) for x in embedded.T])
    assert_allclose(action, action.T, atol=2.e-12, rtol=0.)
    assert_allclose(np.column_stack([sp.reduce(x) for x in embedded.T]),
                    np.eye(sp.size), atol=1.e-14, rtol=0.)
    es.E, u = np.linalg.eigh(action)
    es.U = embedded @ u
    parent.E = es.E
    parent.P, parent.X = es.get_properties(sp.size)
    assert max(errors(ref, device_result(parent)).values()) < 1.e-9


def test_input_guards(water):
    pytest.importorskip('cupy')
    from electrolites.adc_gpu import RADC
    from electrolites.radc_cvs import CVSIP, CVSEE

    for cls in (CVSIP, CVSEE):
        for kw in ({}, dict(ncvs=1, core_orbitals=[0]), dict(ncvs=0),
                   dict(ncvs=6), dict(ncvs=True), dict(core_orbitals=[]),
                   dict(core_orbitals=[5]), dict(core_orbitals=[0, 0]),
                   dict(core_orbitals=([0], [0])), dict(core_orbitals=[-1]),
                   dict(core_orbitals=[True]), dict(ncvs=1, frozen=[0]),
                   dict(ncvs=1, frozen=1), dict(ncvs=1, frozen=[6, 6]),
                   dict(ncvs=1, correlate_core=1), dict(ncvs=1, include_double_core='n')):
            with pytest.raises(ValueError):
                cls(water, **kw)
        with pytest.raises(TypeError, match='RHF'):
            cls(water.to_uhf(), ncvs=1)
        with pytest.raises(RuntimeError, match='converge'):
            cls(scf.RHF(water.mol), ncvs=1)
        with pytest.raises(NotImplementedError, match='adc'):
            cls(water, ncvs=1, method='adc(2)-x')
        a = cls(water, core_orbitals=[1], frozen=1)
        assert a.core_orbitals == (1,)
        with pytest.raises(ValueError, match='dimension'):
            a.kernel(nroots=a.dimension+1)
        with pytest.raises(NotImplementedError, match='device'):
            a.kernel(eris=object())
        with pytest.raises(NotImplementedError, match='kernel'):
            a.ip_cvs_adc()
        with pytest.raises(NotImplementedError, match='adc_population'):
            a.make_rdm1()
        a.if_heri_eris = True
        with pytest.raises(NotImplementedError, match='return MO'):
            a.kernel()
        a.if_heri_eris = False
        with pytest.raises(RuntimeError, match='kernel'):
            a.spectrum([100.], 1.)
        a.ncvs = 1
        with pytest.raises(ValueError, match='selection'):
            a.kernel()
        a.ncvs = None
        a.method_type = 'ea'
        with pytest.raises(NotImplementedError, match='only'):
            a.kernel()
    plain = RADC(water)
    plain.ncvs = 1
    with pytest.raises(NotImplementedError, match='CVSIP'):
        plain.kernel()
    with pytest.raises(NotImplementedError, match='CVSIP'):
        plain.ip_cvs_adc()
