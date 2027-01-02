"""Scalar-ECP RI-MP2 length-gauge electric response, independently differenced."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, scf
from pyscf.mp import dfmp2_native, dfump2_native
from scipy.spatial.transform import Rotation

from benchmarks._mp2_floquet import PeriodicMP2
from benchmarks import mp2_ecp_dynamic as native
from benchmarks.triplet_grad import _polish
from electrolites import mp2_dynamic, mp2_magnetic, mp2_polar
from test_magnetic_ecp import molecule
from test_mp2_ecp_magnetizability import cluster

V = np.array([.6, -.48, .64])
FREQ = [0., .028, .088j]
SCS = dict(auxbasis='def2-svp-ri', c_os=1.2, c_ss=1/3)


def reference(spin, mol=None, *, gpu=False, fit=False):
    if mol is None:
        mol = molecule(small=True, spin=spin) if spin else cluster()
    mf = (scf.UHF if spin else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
    assert mf.converged and mol.atom_nelec_core(0) == 2
    _polish(mf)
    return mf


@pytest.mark.parametrize('spin', [0, 1])
def test_periodic(spin):
    mf = reference(spin)
    opts = dict(frozen=0 if spin else 1, **SCS)
    static = mp2_polar.polarizability(mf, **opts)
    result = mp2_polar.polarizability(mf, freq=FREQ, **opts)
    for key in ('dipole', 'corr_dm', 'e_corr', 'e_tot'):
        assert_allclose(result[key], static[key], rtol=0, atol=1.e-9)
    ref = PeriodicMP2(mf, **opts)
    keys = ('scf_polarizability', 'corr_polarizability')
    for key in (*keys, 'polarizability'):
        assert_allclose(result[key][0], static[key], rtol=0, atol=1.e-9)
    for i, w in enumerate(FREQ[1:], start=1):
        analytic = V @ np.stack([result[key][i] for key in keys]) @ V
        numeric = ref.derivative(V, w, step=.001, k=3)
        print('Floquet', spin, w, analytic, numeric-analytic)
        assert_allclose(numeric[-1], analytic, rtol=0, atol=4.e-7)


@pytest.mark.parametrize('spin', [0, 1])
def test_field_energies(spin):
    """Differentiate independent PySCF SCS-MP2 energies, including the ionic term."""
    mf = reference(spin)
    m, dm = mf.mol, mf.make_rdm1()
    cls = dfump2_native.SCSDFUMP2 if spin else dfmp2_native.SCSDFRMP2
    result = mp2_polar.polarizability(mf, **SCS)
    hcore = mf.get_hcore()
    h1 = np.einsum('x,xij->ij', V, m.intor_symmetric('int1e_r'))
    ion = (m.atom_charges() @ m.atom_coords()) @ V

    def energy(field):
        f = (scf.UHF if spin else scf.RHF)(m)
        f.get_hcore = lambda *args: hcore + field*h1
        f.run(dm0=dm, conv_tol=1.e-12, conv_tol_grad=1.e-8)
        assert f.converged
        _polish(f)
        with cls(f, ps=SCS['c_os'], pt=SCS['c_ss'], auxbasis=SCS['auxbasis']) as pt:
            pt.kernel()
            return np.array([f.e_tot-field*ion, pt.e_corr])

    step = .001
    energies = np.array([energy(i*step) for i in range(-3, 4)])
    mu = np.array([1, -9, 45, 0, -45, 9, -1]) @ energies / (60*step)
    alpha = np.array([-2, 27, -270, 490, -270, 27, -2]) @ energies / (180*step**2)
    for i, key in enumerate(('scf_', 'corr_')):
        print('field', spin, key, mu[i]-result[key+'dipole'] @ V,
              alpha[i]-V @ result[key+'polarizability'] @ V)
        assert abs(mu[i]-result[key+'dipole'] @ V) < 2.e-9
        assert abs(alpha[i]-V @ result[key+'polarizability'] @ V) < 4.e-7


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_frame(spin, fit):
    mf = reference(spin, fit=fit)
    m = mf.mol
    rotation = -Rotation.from_rotvec([.17, -.31, .26]).as_matrix()
    shift = np.array([2., -3., .8])
    with m.with_common_orig(shift):
        before = m._env.copy()
        a = mp2_dynamic.polarizability(mf, FREQ, **SCS)
        np.testing.assert_array_equal(m._env, before)
    moved = m.set_geom_(m.atom_coords() @ rotation+shift, unit='Bohr', inplace=False)
    b = mp2_dynamic.polarizability(reference(spin, moved, fit=fit), FREQ, **SCS)
    for key in ('dipole', 'corr_dipole'):
        assert_allclose(a[key] @ rotation, b[key], rtol=0, atol=5.e-9)
    for key in ('scf_polarizability', 'corr_polarizability', 'polarizability'):
        assert_allclose(rotation.T @ a[key] @ rotation, b[key], rtol=0, atol=5.e-8)


def test_unsupported(monkeypatch):
    mf = reference(0)
    with pytest.raises(NotImplementedError, match='all-electron'):
        mp2_magnetic.shielding(mf, **SCS)
    for freq in (None, FREQ):
        with pytest.raises(NotImplementedError, match='all-electron'):
            mp2_polar.polarizability(dft.RKS(mf.mol), freq=freq, **SCS)
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    for freq in (None, FREQ):
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            mp2_polar.polarizability(mf, freq=freq, **SCS)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_gpu(spin, fit):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from gpu4pyscf.mp import dfmp2, dfump2

    opts = dict(auxbasis=SCS['auxbasis'], frozen=0 if spin else 1)
    cpu = reference(spin, fit=fit)
    gpu = reference(spin, fit=fit, gpu=True)
    pt = (dfump2.DFUMP2 if spin else dfmp2.DFMP2)(gpu, **opts)
    pt.kernel()
    for freq in (None, FREQ):
        a = mp2_polar.polarizability(cpu, freq=freq, **opts)
        b = mp2_polar.polarizability(pt, freq=freq)
        assert b['backend'] == 'gpu' and b['residual'] < 1.e-7
        assert abs(b['e_corr']-float(pt.e_corr)) < 1.e-9
        for key in ('scf_polarizability', 'corr_polarizability', 'dipole', 'corr_dm'):
            assert_allclose(a[key], b[key], rtol=0, atol=1.e-7)


def test_native_record():
    data = json.loads(native.DATA.read_text())
    assert data['program'] == 'ORCA 7.0.0'
    assert len(data['runs']) == 6*len(native.CASES)
    for key, expected in native.inputs():
        row = data['runs'][key]
        name, tag = key.split('-')
        assert row['input'] == expected
        if tag in ('mpr', 'mpi'):
            assert row['error'] == native.controls.UNAVAILABLE and 'alpha_au' not in row
            continue
        assert row['nelectron'] == dict(hi=26, rbh=10, rbh_cat=9)[name]
        alpha = np.array(row['alpha_au'])
        assert alpha.shape == (3, 3) and np.isfinite(alpha).all()
        assert_allclose(alpha, alpha.T, rtol=0, atol=1.e-7)
        if tag == 'mp0':
            assert np.isfinite(row['dipole']).all()
            hf = data['runs'][name+'-hf0']
            assert row['energy'] < hf['energy']-.01
            assert abs(alpha-hf['alpha_au']).max() > .01


@pytest.mark.parametrize('name', native.CASES)
def test_native_compare(name):
    from pathlib import Path
    import sys

    aux = Path(sys.prefix)/'share/psi4/basis/def2-svp-ri.gbs'
    if not aux.exists():
        pytest.skip('needs the full Psi4 def2-svp-ri.gbs')
    result = native.compare(name, json.loads(native.DATA.read_text()), aux)
    for key in ('mp0', 'hf0', 'hfr', 'hfi'):
        assert result[key] < 1.e-7
    for key in ('static', 'dipole', 'energy', 'residual'):
        assert abs(result[key]) < 1.e-8


def test_translation_of_charged_state():
    m = cluster()
    m.charge, m.spin = 1, 1
    m.build()
    shift = np.array([.68, -.4, .93])
    moved = m.set_geom_(m.atom_coords()+shift, unit='Bohr', inplace=False)
    a, b = [mp2_dynamic.polarizability(reference(1, mol), FREQ, **SCS) for mol in (m, moved)]
    assert_allclose(b['dipole']-a['dipole'], m.charge*shift, rtol=0, atol=1.e-9)
    assert_allclose(a['corr_dipole'], b['corr_dipole'], rtol=0, atol=1.e-9)
    assert_allclose(a['polarizability'], b['polarizability'], rtol=0, atol=5.e-8)
