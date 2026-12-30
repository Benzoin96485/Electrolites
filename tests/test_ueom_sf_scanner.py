"""HF and state history on the host. Replace only the GPU calculations."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import gto, lib, scf

from electrolites import ueom_sf_scanner as scanner
from test_ueom_sf_tracking import example


def reference():
    return scf.UHF(example(.12)[0].mol)


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(failure=None)

    def correlate(mf, frozen, auxbasis, conv_tol, norm_tol, max_cycle):
        if state.failure == 'cc':
            raise RuntimeError('CC failure')
        x = mf.mol.atom_coords(unit='Angstrom')[2, 0]
        cc, d = example(x)
        if x > .2:
            d = replace(d, dm_0k=d.dm_0k[1:]+d.dm_0k[:1], dm_k0=d.dm_k0[1:]+d.dm_k0[:1])
        cc.props = d
        cc.t1 = (np.zeros((2, 1)), np.zeros((1, 1)))
        return cc

    def densities(cc, nroots, delta_ms, conv_tol, degeneracy_tol):
        assert (nroots, delta_ms) == (3, -1)
        d = cc.props
        if state.failure == 'solver':
            raise RuntimeError('roots failure')
        if state.failure == 'tracking':
            return replace(d, dm_k0=tuple(np.zeros_like(x) for x in d.dm_k0))
        return d

    def response(cc, pairs, index, z_tol, gap_tol):
        if state.failure == 'response':
            raise ArithmeticError('response failure')
        assert pairs is cc.props.pairs
        g = np.arange(9.).reshape(3, 3)
        if state.failure == 'nan':
            g[0, 0] = np.nan
        return SimpleNamespace(index=index, delta_ms=-1, energy=-1.+index*.1, gradient=g)

    monkeypatch.setattr(scanner, '_correlate', correlate)
    monkeypatch.setattr(scanner.sf, 'kernel', densities)
    monkeypatch.setattr(scanner, '_response', response)
    return state


def test_pyscf_protocol_and_mutable_geometry(backend, tmp_path):
    mf = reference().density_fit()
    destination = tmp_path / 'input-df.h5'
    mf.with_df._cderi_to_save = str(destination)
    scan = scanner.Scanner(mf, index=1)
    assert isinstance(scan, lib.GradScanner) and scan.base.with_df is not mf.with_df
    assert scan.base.chkfile is None
    assert scan.result is scan.selection is scan.e_tot is None and not scan.converged
    mol = mf.mol.copy()
    scan.atmlst = np.array([2, 0])
    e, g = scan(mol)
    assert scan.converged and scan.e_tot == e == -.9
    assert_array_equal(g, [[6., 7., 8.], [0., 1., 2.]])
    g.fill(-1.)
    assert_array_equal(scan.result.gradient, np.arange(9.).reshape(3, 3))
    old = scan.base
    assert old.mol is scan.mol and old.with_df is not mf.with_df
    assert mf.mo_coeff is None and mf.with_df._cderi is None
    xyz = mol.atom_coords(unit='Angstrom')
    xyz[2, 0] = .31
    mol.set_geom_(xyz)
    assert_allclose(scan.mol.atom_coords(), mf.mol.atom_coords())
    scan.atmlst = None
    e, g = scan(xyz)
    assert scan.converged and scan.e_tot == e == -1.
    assert scan.selection.index == scan.result.index == 0
    assert g.shape == (3, 3)
    assert_allclose(scan.mol.atom_coords(), mol.atom_coords())
    assert_allclose(old.mol.atom_coords(), mf.mol.atom_coords())
    assert scan.base.with_df is not old.with_df
    assert not destination.exists() and mf.with_df._cderi_to_save == str(destination)


def test_failed_initial_call_is_unseeded(backend):
    scan = scanner.Scanner(reference(), 1)
    backend.failure = 'response'
    with pytest.raises(ArithmeticError):
        scan(scan.mol)
    assert not scan.converged and scan.e_tot is scan.result is scan.selection is None
    assert not scan.base.converged and scan.base.mo_coeff is None
    backend.failure = None
    scan(example(.31)[0].mol)
    assert scan.selection.index == 1 and scan.selection.scores is None


def test_whole_step_rollback_and_retry(backend, monkeypatch):
    scan = scanner.Scanner(reference(), 1)
    scan(scan.mol)
    old, mol, result, selected = scan.base, scan.mol, scan.result, scan.selection
    dm = old.make_rdm1().copy()
    changed = example(.31)[0].mol

    def hf_failure(self, dm0):
        assert self is not old and self.mol is not mol
        assert_allclose(dm0, dm)
        self.converged = False

    with monkeypatch.context() as patch:
        patch.setattr(type(old), 'kernel', hf_failure)
        with pytest.raises(RuntimeError, match='HF did not converge'):
            scan(changed)
    assert not scan.converged and old.converged
    for failure, message in [('cc', 'CC failure'), ('solver', 'roots failure'),
                             ('tracking', 'rejected'), ('response', 'response failure'),
                             ('nan', 'invalid spin-flip')]:
        backend.failure = failure
        with pytest.raises((ArithmeticError, RuntimeError), match=message):
            scan(changed)
        assert not scan.converged and scan.result is result and scan.e_tot == -.9
        assert scan.base is old and scan.mol is mol and scan.selection is selected
        assert_allclose(scan.base.make_rdm1(), dm)

    backend.failure = None
    scan.atmlst = [3]
    with pytest.raises(IndexError):
        scan(changed)
    assert not scan.converged and scan.base is old and scan.result is result
    scan.atmlst = None
    scan(mol)
    assert scan.converged and scan.selection.index == 1
    assert_allclose(scan.selection.scores[1], 1., atol=1.e-13, rtol=0.)
    scan(changed)
    assert scan.selection.index == 0


def test_early_rejections():
    mf = reference()
    for kw in (dict(index=-1), dict(index=1, nroots=1), dict(nroots=True),
               dict(delta_ms=0), dict(delta_ms=True), dict(threshold=0.),
               dict(conv_tol=0.), dict(z_tol=np.nan), dict(gap_tol=-1.),
               dict(frozen=[1]), dict(frozen=1), dict(frozen=True)):
        with pytest.raises(ValueError):
            scanner.Scanner(mf, **kw)
    for method in (scf.RHF(gto.M(atom='H 0 0 0; H 0 0 1', verbose=0)), mf.to_uks()):
        with pytest.raises(TypeError):
            scanner.Scanner(method)
    with pytest.raises(NotImplementedError):
        scanner.Scanner(mf.x2c())
    with pytest.raises(ValueError, match='occupied and virtual'):
        scanner.Scanner(scf.UHF(gto.M(atom='H 0 0 0', spin=1, verbose=0)))
    with pytest.raises(ValueError, match='core count'):
        scanner.Scanner(scf.ROHF(mf.mol), frozen=[0])
    frozen = [[0], []]
    s = scanner.Scanner(mf, frozen=frozen)
    frozen[0].clear()
    assert s.frozen == ((0,), ())
    with pytest.raises(ValueError, match='same atoms'):
        s(gto.M(atom='He 0 0 0; H 0 0 1', spin=1, basis='6-31g', verbose=0))
    s.cc_max_cycle = 0
    with pytest.raises(ValueError, match='cc_max_cycle'):
        s(mf.mol)


def test_no_persistent_extrapolation_or_additive_dispersion():
    mf = reference()
    mf.diis = lib.diis.DIIS()
    with pytest.raises(NotImplementedError, match='DIIS'):
        scanner.Scanner(mf)
    mf.diis, mf.disp = True, 'd3bj'
    with pytest.raises(NotImplementedError, match='HF'):
        scanner.Scanner(mf)
    diffuse = gto.M(atom='H 0 0 0; H 0 0 1; H .1 1 0', spin=1, nucmod='gauss', verbose=0)
    with pytest.raises(NotImplementedError, match='point nuclei'):
        scanner.Scanner(scf.UHF(diffuse))
