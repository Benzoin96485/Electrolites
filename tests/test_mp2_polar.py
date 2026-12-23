"""Finite fields, exact limits, PySCF relaxed densities and ORCA 7 for D04."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf
from pyscf.mp import dfmp2_native, dfump2_native

from benchmarks.mp2_polar import DATA, KEYS, compare
from benchmarks.triplet_grad import _polish
from electrolites import mp2_polar, multipole
from electrolites.dhdft import PARAMETERS

AUX = 'def2-svp-ri'
TPSS = '0.6*HF + 0.4*MGGA_X_TPSS, 0.7*MGGA_C_TPSS'


def _run(xc=None, spin=0, atom=None, basis='6-31g', charge=0):
    atom = atom or ('N' if spin else 'O')+' .1 .05 0; H .08 .82 .55; H .13 -.76 .59'
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    else:
        mf = (scf.uhf.UHF if spin else scf.RHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.converged
    return mf


def _derivative(mf, evaluate, steps=(1e-3, 5e-4), axes=np.eye(3)):
    """Richardson-extrapolated field derivative, and the raw one at the smaller step."""
    dm, out = mf.make_rdm1(), []
    for h in steps:
        rows = []
        for axis in axes:
            values = []
            for sign in (1, -1):
                f = multipole.with_field(mf, efield=sign*h*axis)
                f.set(max_cycle=200).kernel(dm)
                assert f.converged
                _polish(f)
                values.append(evaluate(f))
            rows.append((values[0]-values[1])/(2*h))
        out.append(np.array(rows))
    return (4*out[1]-out[0])/3, out[1]


@pytest.mark.parametrize('xc,spin,c_os,c_ss,frozen', [
    (None, 0, 1., 1., None), (None, 0, 1.3, 0., 1), (None, 1, 1.2, 1/3, 1),
    (None, 1, 1., 1., ([1], [0])),
    (PARAMETERS['B2PLYP'][0], 0, .27, .27, 1), (PARAMETERS['B2PLYP'][0], 1, .27, .27, 1),
    ('0.5*HF + 0.5*LDA, VWN', 1, .3, .2, 1), (TPSS, 0, .3, .2, 1), (TPSS, 1, .3, .2, 1),
    (PARAMETERS['RSX-QIDH'][0], 0, .33, .33, 1)])
def test_finite_fields(xc, spin, c_os, c_ss, frozen):
    mf = _run(xc, spin)
    _polish(mf)
    options = dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=AUX)
    result = mp2_polar.polarizability(mf, **options)

    def evaluate(f):
        r = mp2_polar.polarizability(f, **options)
        return np.r_[r['dipole'], r['e_tot']]

    extrapolated, raw = _derivative(mf, evaluate)
    alpha = result['polarizability']
    assert abs(result['corr_polarizability']).max() > .02
    np.testing.assert_allclose(extrapolated[:, :3], alpha, atol=1e-7, rtol=0)
    np.testing.assert_allclose(raw[:, :3], alpha, atol=2e-4, rtol=0)
    np.testing.assert_allclose(extrapolated[:, 3], -result['dipole'], atol=1e-7, rtol=0)


@pytest.mark.parametrize('spin', [0, 1])
def test_pyscf_relaxed_dipoles(spin, monkeypatch):
    """Differentiate the independent PySCF densities, with frozen core and SCS."""
    krylov = lib.krylov

    def refined(aop, b, **kwargs):
        """Its Z-vector solver stops when a new direction has a norm of 3e-7."""
        x = krylov(aop, b, **kwargs)
        for _ in range(2):
            r = b-x-aop(x.reshape(-1, b.shape[-1])).reshape(b.shape)
            norm = np.linalg.norm(r)
            if norm > 1e-13:
                x = x+norm*krylov(aop, r/norm, **kwargs)
        return x

    monkeypatch.setattr(lib, 'krylov', refined)
    mf = _run(spin=spin, basis='sto-3g' if spin else '6-31g')
    _polish(mf)
    cls = dfump2_native.SCSDFUMP2 if spin else dfmp2_native.SCSDFRMP2
    with mf.mol.with_common_orig((0, 0, 0)):
        r = mf.mol.intor_symmetric('int1e_r')
    result = mp2_polar.polarizability(mf, c_os=1.2, c_ss=.4, frozen=1, auxbasis=AUX)

    def evaluate(f):
        with cls(f, ps=1.2, pt=.4, frozen=1, auxbasis=AUX) as pt:
            pt.kernel()
            dm = pt.make_rdm1(relaxed=True, ao_repr=True)
            dm = dm.sum(axis=0) if spin else dm
            return np.r_[-np.einsum('xij,ji->x', r, dm), pt.e_corr]

    value = evaluate(mf)
    nuclear = mf.mol.atom_charges() @ mf.mol.atom_coords()
    np.testing.assert_allclose(value[:3]+nuclear, result['dipole'], atol=1e-8, rtol=0)
    assert abs(value[3]-result['e_corr']) < 1e-10
    axes = np.array([[.6, -.48, .64]]) if spin else np.eye(3)
    alpha, _ = _derivative(mf, evaluate, axes=axes)
    np.testing.assert_allclose(alpha[:, :3], axes @ result['polarizability'], atol=2e-7, rtol=0)


def test_limits_and_invariance(monkeypatch):
    mf = _run()
    options = dict(c_os=1.1, c_ss=.7, frozen=1, auxbasis=AUX)
    a = mp2_polar.polarizability(mf, **options)
    alpha = a['polarizability']
    # no MP2 part, and additivity of the two scaled parts
    zero = mp2_polar.polarizability(mf, **{**options, 'c_os': 0., 'c_ss': 0.})
    reference = multipole.polarizability(mf, velocity=False)['dipole_dipole']
    np.testing.assert_allclose(zero['polarizability'], reference, atol=1e-8)
    parts = [mp2_polar.polarizability(mf, **{**options, k: 0.})['corr_polarizability']
             for k in ('c_os', 'c_ss')]
    np.testing.assert_allclose(sum(parts), a['corr_polarizability'], atol=1e-8)
    # the unrestricted code for a closed shell
    b = mp2_polar.polarizability(mf.to_uhf(), **options)
    np.testing.assert_allclose(b['polarizability'], alpha, atol=1e-8)
    np.testing.assert_allclose(b['corr_dm'].sum(axis=0), a['corr_dm'], atol=1e-8)
    # one occupied and one virtual orbital per batch
    monkeypatch.setattr(mp2_polar, '_WORDS', 1)
    b = mp2_polar.polarizability(mf.to_uhf(), **options)
    np.testing.assert_allclose(b['polarizability'], alpha, atol=1e-8)
    # rotate and translate the molecule
    q = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    x = mf.mol.atom_coords() @ q.T+[4., -7., 2.]
    atom = [(mf.mol.atom_symbol(i), p*.529177210903) for i, p in enumerate(x)]
    c = mp2_polar.polarizability(_run(atom=atom), **options)
    np.testing.assert_allclose(c['polarizability'], q @ alpha @ q.T, atol=2e-7)


def test_distant_molecules():
    """The dimer deviates from the sum by the dipole interaction of order R^-3."""
    water = 'O 0 0 0; H 0 .76 .59; H 0 -.76 .59'
    parts = [_run(atom=water), _run(atom='H 0 0 0; F 0 .3 .88')]
    total = sum(mp2_polar.polarizability(m, auxbasis=AUX)['polarizability'] for m in parts)
    error = []
    for distance in (100., 200.):
        atom = water+f'; H {distance} 0 0; F {distance} .3 .88'
        dimer = mp2_polar.polarizability(_run(atom=atom), auxbasis=AUX)
        error.append(abs(dimer['polarizability']-total).max())
    assert error[1] < 1e-5
    assert 7 < error[0]/error[1] < 9


def test_open_shell_edge_cases():
    # one electron has no MP2 energy, and Li has empty beta pairs only
    h = mp2_polar.polarizability(_run(atom='H 0 0 0', spin=1, basis='6-31g**'), auxbasis=AUX)
    assert h['e_corr'] == 0 and not h['corr_polarizability'].any()
    li = _run(atom='Li 0 0 0', spin=1)
    a = mp2_polar.polarizability(li, frozen=([0], []), auxbasis=AUX)['polarizability']
    np.testing.assert_allclose(a, np.eye(3)*np.trace(a)/3, atol=1e-7)


def test_r2scan_low_density():
    """Third r2SCAN derivatives overflow on empty grid points."""
    xc, c_os, c_ss = PARAMETERS['PR2SCAN50']
    options = dict(c_os=c_os, c_ss=c_ss, auxbasis=AUX, frozen=1)
    mf = _run(xc)
    _polish(mf)
    alpha, _ = _derivative(mf, lambda f: mp2_polar.polarizability(f, **options)['dipole'],
                           (2e-4, 1e-4))
    np.testing.assert_allclose(alpha, mp2_polar.polarizability(mf, **options)['polarizability'],
                               atol=1e-7, rtol=0)


@pytest.mark.parametrize('name', ['h2o-scs-fc', 'nh2-ump2-ae', 'h2o-pbe0dh'])
def test_orca(name):
    case = json.loads(DATA.read_text())[name]
    error, _ = compare(case)
    limits = dict(zip(KEYS, (1e-8, 1e-8, 1e-7, 1e-7, 1e-6, 1e-6)))
    if 'pbe0dh' in name:
        limits = dict(zip(KEYS, (1e-6, 1e-7, 1e-5, 1e-5, 5e-5, 5e-5)))
    assert all(error[k] < limits[k] for k in KEYS), error


def test_unsupported():
    mf = _run(basis='sto-3g')
    for options in (dict(frozen=5), dict(frozen=[7]), dict(frozen=-1), dict(frozen=1.5),
                    dict(c_os=np.nan), dict(c_ss='1'), dict(tol=0)):
        with pytest.raises((ValueError, TypeError)):
            mp2_polar.polarizability(mf, auxbasis=AUX, **options)
    mixed = mf.copy()
    mixed.mo_coeff = mf.mo_coeff.copy()
    c, s = np.cos(.1), np.sin(.1)
    mixed.mo_coeff[:, 1:3] = mf.mo_coeff[:, 1:3] @ np.array([[c, s], [-s, c]])
    with pytest.raises(ValueError, match='canonical'):
        mp2_polar.polarizability(mixed, auxbasis=AUX)
    with pytest.raises(NotImplementedError):
        mp2_polar.polarizability(scf.ROHF(_run(spin=1).mol).run(), auxbasis=AUX)


@pytest.mark.parametrize('name,spin', [('MP2', 0), ('MP2', 1), ('B2PLYP', 0), ('B2PLYP', 1),
                                       ('PR2SCAN50', 0), ('RSX-QIDH', 1)])
def test_gpu(name, spin):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from electrolites.dhdft import DoubleHybrid
    from gpu4pyscf.mp import dfmp2, dfump2
    mol = _run(spin=spin).mol
    if name == 'MP2':
        mf = (scf.UHF if spin else scf.RHF)(mol).to_gpu()
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
        obj = (dfump2.DFUMP2 if spin else dfmp2.DFMP2)(mf, frozen=1, auxbasis=AUX)
        obj.kernel()
        scale, e_corr = (1., 1.), float(obj.e_corr)
    else:
        obj = DoubleHybrid(mol, name, density_fit=False, ri_auxbasis=AUX, frozen=1)
        mf = obj._scf
        mf.grids.level = 3
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        obj.kernel()
        scale, e_corr = (obj.c_os, obj.c_ss), obj.e_corr
    a = mp2_polar.polarizability(obj)
    b = mp2_polar.polarizability(mf, c_os=scale[0], c_ss=scale[1], frozen=1, auxbasis=AUX)
    assert a['backend'] == 'gpu' and abs(a['e_corr']-e_corr) < 1e-9
    np.testing.assert_allclose(a['polarizability'], b['polarizability'], atol=1e-9)
    ref = (scf.UHF if spin else scf.RHF)(mol)
    if name != 'MP2':
        ref = (dft.UKS if spin else dft.RKS)(mol, xc=PARAMETERS[name][0])
        ref.grids.level = 3
    ref.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    c = mp2_polar.polarizability(ref, c_os=scale[0], c_ss=scale[1], frozen=1, auxbasis=AUX)
    for key in ('polarizability', 'corr_polarizability', 'dipole', 'corr_dm'):
        np.testing.assert_allclose(a[key], c[key], atol=1e-6, rtol=0, err_msg=key)
