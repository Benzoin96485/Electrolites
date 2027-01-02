"""DKH hyperfine with a spin-resolved Dobson current in meta-GGAs."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import dkh_hfc_current as demo
from electrolites import dkh_hfc


@pytest.mark.parametrize('xc,fit', [('tpss', None), ('tpssh', 'ri-jk'), ('r2scan', 'ri-j')])
def test_complex_uks(xc, fit):
    row = demo.check(xc, fit)
    assert row['reciprocity'] < 1.e-8
    assert max(row['soc'], row['noc']) < 1.e-6


@pytest.mark.parametrize('label', demo.CASES)
def test_reoptimized(label):
    row = demo.grad.check(steps=(1,), **demo.CASES[label])
    assert row['residual'] < 1.e-8 and row['spin_crosscheck'] < 5.e-8
    assert max(row['1'].values()) < 1.e-6


def test_cartesian(monkeypatch):
    mf = demo.grad.solve(xc='tpssh')
    opts = dict(atoms=[2, 0], conv_tol=1.e-11)
    a = dkh_hfc.analyze(mf, **opts)
    b = dkh_hfc.analyze(mf, response='nucorb', **opts)
    assert_allclose(a['A_orb'], b['A_orb'], atol=1.e-8, rtol=0.)
    g = dkh_hfc.gradients(mf, **opts)
    generator = np.array([[0., -.7, .2], [.7, 0., -.4], [-.2, .4, 0.]])
    rotation = mf.mol.atom_coords() @ generator.T
    directions = np.stack([rotation, demo.grad.sc.ref.DIRECTION, 3.*rotation])
    d = dkh_hfc.gradients(mf, directions=directions, **opts)
    # Atomic grids translate with their sites while the finite angular
    # quadrature stays in the laboratory axes. Use the same quadrature in
    # displaced SCFs for this infinitesimal rotation.
    monkeypatch.setattr(demo.grad.sc.ref, 'DIRECTION', rotation)
    h = .0005
    shifted = {k: dkh_hfc.analyze(demo.grad.solve(k*h, xc='tpssh'), **opts)
               for k in (-2, -1, 1, 2)}
    for key in demo.grad.KEYS:
        v = g['d'+key]
        assert_allclose(v.sum(axis=1), 0., atol=1.e-7, rtol=0.)
        assert_allclose(np.einsum('dax,saxij->sdij', directions, v), d['d'+key],
                        atol=1.e-7, rtol=0.)
        numeric = (8*(shifted[1][key]-shifted[-1][key])
                   - shifted[2][key]+shifted[-2][key])/(12*h)
        assert_allclose(d['d'+key][:, 0], numeric, atol=2.e-6, rtol=0.)


def test_laplacian_guard(monkeypatch):
    from pyscf.dft import libxc

    mf = demo.grad.solve(xc='tpssh')
    monkeypatch.setattr(libxc, 'needs_laplacian', lambda xc: True)
    with pytest.raises(NotImplementedError, match='tau only'):
        dkh_hfc.analyze(mf, [0])
