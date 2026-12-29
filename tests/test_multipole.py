"""Energy derivatives, explicit A/B response, and ORCA 7 field conventions."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf, tdscf

from benchmarks.multipole import DATA, compare
from benchmarks.triplet_grad import _polish
from electrolites import multipole as mp

ORIGIN = np.array([.42, -.25, .16])
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def _small(xc=None, spin=0):
    atom = 'N' if spin else 'O'
    mol = gto.M(atom=atom+' .1 .05 0; H .08 .82 .55; H .13 -.76 .59',
                spin=spin, verbose=0, basis='sto-3g')
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


def _matrix(result):
    return np.block([[result['dipole_dipole'], result['dipole_quadrupole']],
                     [result['quadrupole_dipole'], result['quadrupole_quadrupole']]])


def _moments(mf, origin=None):
    m = mp.moments(mf, origin=origin)
    return np.hstack((m['dipole'], m['quadrupole']))


@pytest.mark.parametrize('spin', [0, 1])
def test_energy_and_moment_derivatives(spin):
    mf = _small(spin=spin)
    _polish(mf)
    m = _moments(mf, ORIGIN)
    a = _matrix(mp.polarizability(mf, origin=ORIGIN))
    initial = mf.e_tot
    for j in range(9):
        differences = []
        for step in (4e-5, 2e-5):
            values = []
            for field in (step*np.eye(9)[j], -step*np.eye(9)[j]):
                trial = mp.with_field(mf, field[3:], efield=field[:3], origin=ORIGIN)
                assert not trial.converged
                trial.set(max_cycle=180).kernel()
                assert trial.converged
                _polish(trial)
                values.append(np.r_[-trial.e_tot, _moments(trial)])
            differences.append((values[0]-values[1])/(2*step))
        expected = np.r_[m[j], a[:, j]]
        np.testing.assert_allclose(differences[1], expected, atol=3e-7, rtol=0)
        np.testing.assert_allclose((4*differences[1]-differences[0])/3, expected,
                                   atol=1e-7, rtol=0)
    assert mf.e_tot == initial and mf.converged


def _explicit(mf):
    """Build PySCF A/B matrices in occupied-virtual order, independent of gen_response."""
    mol = mf.mol
    with mol.with_common_orig(ORIGIN):
        r = mol.intor('int1e_r')
        rr = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
    ops = np.concatenate((r, [rr[i, j] for i, j in PAIRS], mol.intor('int1e_ipovlp')))
    if mol.spin:
        def pack(blocks):
            aa, ab, bb = blocks
            a, b = np.prod(aa.shape[:2]), np.prod(bb.shape[:2])
            cross = ab.reshape(a, b)
            return np.block([[aa.reshape(a, a), cross], [cross.T, bb.reshape(b, b)]])
        a, b = map(pack, tdscf.uhf.get_ab(mf))
        orbitals = zip(mf.mo_coeff, mf.mo_occ)
        factor = 2
    else:
        a, b = [x.reshape(np.prod(x.shape[:2]), -1) for x in tdscf.rhf.get_ab(mf)]
        orbitals = [(mf.mo_coeff, mf.mo_occ)]
        factor = 4
    h = np.hstack([(c[:, occ > 0].T @ ops @ c[:, occ == 0]).reshape(len(ops), -1)
                   for c, occ in orbitals])
    return a, b, h[:9], h[9:], factor


@pytest.mark.parametrize('xc,spin', [(None, 0), (None, 1), ('pbe', 1), ('pbe0', 0),
                                    ('cam-b3lyp', 1), ('tpss', 0)])
def test_explicit_response(xc, spin):
    mf = _small(xc, spin)
    a, b, h, momentum, factor = _explicit(mf)
    for w in (0., .06, .13j):
        r = mp.polarizability(mf, w, origin=ORIGIN)
        shift = w*np.eye(len(a))
        mat = np.block([[a-shift, b], [b, a+shift]])
        probe = np.hstack((h, h))
        response = .5*factor*probe @ np.linalg.solve(mat, probe.T)
        np.testing.assert_allclose(_matrix(r), response, rtol=0, atol=2e-8)
        assert r['reciprocity_error'] < 1e-8 and r['residual'] < 1e-8
        if w:
            assert 'velocity' not in r
        else:
            v = factor*momentum @ np.linalg.solve(a-b, momentum.T)
            np.testing.assert_allclose(r['velocity'], v, rtol=0, atol=1e-8)
            assert r['velocity_residual'] < 1e-8


@pytest.mark.parametrize('name', ['h2o-rhf-q', 'nh2-uhf-both', 'h2op-pbe0-both',
                                  'nh2-uhf-stat', 'h2o-rhf-imag', 'nh2-uhf-real'])
def test_orca(name):
    cases = json.loads(DATA.read_text())['cases']
    assert len(cases) == 33
    row = compare(name, cases[name])
    e = row['errors']
    assert e['energy'] < (5e-8 if 'pbe0' in name else 1e-9)
    assert e['dipole'] < 3e-6 and e['quadrupole'] < 6e-6
    if row['residual'] is not None:
        assert row['residual'] < 1e-8 and row['reciprocity'] < 1e-8
        assert max(e.values()) < 2e-5
        if 'velocity' in e:
            assert e['velocity'] < 1e-7


@pytest.mark.parametrize('w', [0., .07, .2j])
def test_origin_transform(w):
    mol = gto.M(atom='O 0 0 .1; H .04 .8 .68; H 0 -.72 .6', charge=1, spin=1,
                basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    offset = np.array([.64, -.23, -.32])
    # Translate the multipole operator basis. The remaining constant
    # multiplies the fixed net charge and drops out of the response.
    t = np.eye(9)
    for k, (i, j) in enumerate(PAIRS):
        t[k+3, i] -= offset[j]
        t[k+3, j] -= offset[i]
    constant = np.r_[-offset, [offset[i]*offset[j] for i, j in PAIRS]]
    np.testing.assert_allclose(_moments(mf, offset), t@_moments(mf)+mol.charge*constant,
                               atol=2e-12, rtol=0)
    a = mp.polarizability(mf, w)
    b = mp.polarizability(mf, w, origin=offset)
    np.testing.assert_allclose(_matrix(b), t@_matrix(a)@t.T, atol=2e-8, rtol=0)
    np.testing.assert_allclose(b['traceless_dipole_quadrupole'][:, :3].sum(axis=1), 0, atol=1e-12)
    q = b['traceless_quadrupole_quadrupole']
    np.testing.assert_allclose(q[:, :3].sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(q[:3].sum(axis=0), 0, atol=1e-12)
    if not w:
        field = np.arange(1, 10)*1e-4
        shifted = mp.with_field(mf, field[3:], efield=field[:3], origin=offset).run()
        other = t.T@field
        original = mp.with_field(mf, other[3:], efield=other[:3]).run()
        assert abs(shifted.e_tot-original.e_tot+mol.charge*(field@constant)) < 1e-10


def test_small_and_rank_deficient():
    # Only one occupied-virtual pair for nine fields, many exactly zero.
    mol = gto.M(atom='H 0 0 -.37; H 0 0 .37', basis='sto3g', verbose=0)
    mf = scf.RHF(mol).run()
    for freq in (0., .2, .2j):
        r = mp.polarizability(mf, freq)
        assert r['dipole_dipole'][2, 2] > 0
        np.testing.assert_allclose(_matrix(r)[3:], 0, atol=1e-12)


def test_invalid():
    mf = _small()
    for kw in [dict(qfield=np.eye(3)), dict(efield=[1., 0.]),
               dict(origin=[0., 1., np.nan]), dict(qfield=[np.inf]*6)]:
        with pytest.raises(ValueError):
            mp.with_field(mf, **kw)
    for kw in [dict(freq=1+.1j), dict(freq=np.nan), dict(freq=True), dict(freq=[1.]),
               dict(max_cycle=0), dict(tol=-1), dict(velocity=1, freq=.1)]:
        with pytest.raises(ValueError):
            mp.polarizability(mf, **kw)
    trial = mp.with_field(mf, [0., 0., 0., .003, 0., 0.])
    with pytest.raises(ValueError, match='converge'):
        mp.polarizability(trial)
    with pytest.raises(ValueError, match='once'):
        mp.with_field(trial)
    with pytest.raises(NotImplementedError, match='nuclear derivatives'):
        trial.nuc_grad_method()
    mf.mo_occ[0] = 1.
    with pytest.raises(NotImplementedError, match='integer'):
        mp.polarizability(mf)


@pytest.mark.parametrize('xc,spin', [(None, 0), ('lda,vwn', 1), ('pbe0', 0),
                                    ('cam-b3lyp', 0), ('cam-b3lyp', 1),
                                    ('tpss', 0), ('tpss', 1), ('tpssh', 0), ('tpssh', 1)])
def test_beta_from_polarizability(xc, spin):
    mf = _small(xc, spin)
    _polish(mf)
    beta = mp.hyperpolarizability(mf, origin=ORIGIN, block_size=307)
    for axis in (1, 2):
        np.testing.assert_allclose(beta, beta.swapaxes(0, axis), atol=1e-10, rtol=0)
    for k in range(3):
        derivatives = []
        for step in (4e-4, 2e-4):
            alphas = []
            for sign in (1, -1):
                trial = mp.with_field(mf, efield=sign*step*np.eye(3)[k], origin=ORIGIN)
                trial.set(max_cycle=180).kernel()
                assert trial.converged
                _polish(trial)
                # Explicit A+B from independent two-electron and XC integrals.
                a, b, h, _, scale = _explicit(trial)
                alphas.append(scale*h[:3] @ np.linalg.solve(a+b, h[:3].T))
            derivatives.append((alphas[0]-alphas[1])/(2*step))
        extrapolated = (4*derivatives[1]-derivatives[0])/3
        np.testing.assert_allclose(beta[:, :, k], extrapolated, atol=2e-6, rtol=0)


def test_rotation_covariance():
    mf = _small()
    _polish(mf)
    # Rotate the nuclei, origin and operators together. The six quadratic
    # monomials transform with two contributions for each mixed component.
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec([.72, -.21, .36]).as_matrix()
    mol = mf.mol.set_geom_(mf.mol.atom_coords() @ rotation.T, unit='Bohr', inplace=False)
    rotated = scf.RHF(mol).run(conv_tol=1e-12)
    _polish(rotated)
    other = rotation @ ORIGIN
    t = np.zeros((9, 9))
    t[:3, :3] = rotation
    for a, (i, j) in enumerate(PAIRS):
        for b, (k, m) in enumerate(PAIRS):
            t[3+a, 3+b] = rotation[i, k]*rotation[j, m]
            if k != m:
                t[3+a, 3+b] += rotation[i, m]*rotation[j, k]
    np.testing.assert_allclose(_moments(rotated, other), t@_moments(mf, ORIGIN), atol=1e-10, rtol=0)
    for w in (0., .05, .11j):
        a = mp.polarizability(mf, w, origin=ORIGIN)
        b = mp.polarizability(rotated, w, origin=other)
        np.testing.assert_allclose(_matrix(b), t@_matrix(a)@t.T, atol=2e-8, rtol=0)
        if not w:
            np.testing.assert_allclose(b['velocity'], rotation@a['velocity']@rotation.T,
                                       atol=2e-8, rtol=0)
    beta = mp.hyperpolarizability(mf, origin=ORIGIN)
    transformed = np.einsum('ia,jb,kc,abc->ijk', rotation, rotation, rotation, beta)
    np.testing.assert_allclose(mp.hyperpolarizability(rotated, origin=other), transformed,
                               atol=2e-8, rtol=0)


def test_unconverged_response(monkeypatch):
    from electrolites import _polar_response

    mf = _small()
    with pytest.raises(ValueError, match='block_size'):
        mp.hyperpolarizability(mf, block_size=0)
    monkeypatch.setattr(_polar_response, '_solve', lambda a, b, *args: np.zeros_like(b))
    for func in (mp.polarizability, mp.hyperpolarizability):
        with pytest.raises(RuntimeError, match='residual'):
            func(mf)


@pytest.mark.parametrize('name', ['h2o-rhf', 'h2o-tpssh', 'nh2-tpss', 'nh2-tpssh'])
def test_orca_beta(name):
    data = json.loads(DATA.with_name('hyperpolar_orca7.json').read_text())['cases']
    row = compare(name, data[name])
    assert row['permutation'] < 1e-10
    if name.startswith('nh2'):
        # Use the dipole stencil for these two anomalous ORCA analytic tensors.
        assert row['errors']['beta_fd'] < .003
    else:
        assert row['errors']['beta'] < (1e-6 if name == 'h2o-rhf' else 5e-5)


@pytest.mark.parametrize('xc,spin', [(None, 0), (None, 1), ('pbe', 1), ('pbe0', 0),
                                    ('cam-b3lyp', 1), ('tpss', 0)])
def test_velocity_by_spectral_decomposition(xc, spin):
    """Complete SOS from the Hermitian Casida problem, including very small shifts."""
    mf = _small(xc, spin)
    a, b, h, p, factor = _explicit(mf)
    chol = np.linalg.cholesky(a-b)
    omega2, modes = np.linalg.eigh(chol.T @ (a+b) @ chol)
    assert omega2.min() > 0
    d = h[:3] @ chol @ modes
    # _explicit packs <i|grad_bra|a>, which is the negative of p_ai/i.
    t = -np.linalg.solve(chol, p.T).T @ modes
    static = factor*t @ t.T
    for z in [0., 1.e-10, 1.e-10j, -.06, .13j, 1.8j]:
        v = mp.velocity_polarizability(mf, z, origin=ORIGIN)
        assert v['velocity_residual'] < 1.e-8
        weight = factor/(omega2-(z*z).real)
        expected = {'velocity_static': static, 'velocity': (t*(omega2*weight)) @ t.T,
                    'modified_velocity': (t*weight) @ t.T, 'length_velocity': (d*weight) @ t.T}
        for key, reference in expected.items():
            np.testing.assert_allclose(v[key], reference, atol=4.e-8, rtol=3.e-9, err_msg=key)
        np.testing.assert_allclose(v['velocity'], static+(z*z).real*v['modified_velocity'],
                                   atol=3.e-8, rtol=0)
        assert v['sum_rule_error'] == pytest.approx(abs(static-mf.mol.nelectron*np.eye(3)).max())
        if z == -.06:
            all_tensors = mp.polarizability(mf, .06, velocity=True, origin=[2., -1., 3.])
            for key in expected:
                np.testing.assert_allclose(all_tensors[key], v[key], atol=1.e-8, rtol=0)
            assert 'velocity' not in mp.polarizability(mf, velocity=False)


def test_velocity_single_channel():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    a, b, _, p, factor = _explicit(mf)
    omega2 = ((a-b) @ (a+b)).item()
    k0 = factor*p @ p.T/(a-b).item()
    for z in [0., .15, -.34j, 1.e-14, 1.e3j]:
        v = mp.velocity_polarizability(mf, z)
        ref = k0/(omega2-(z*z).real)
        np.testing.assert_allclose(v['velocity'], omega2*ref, rtol=1.e-8, atol=1.e-12)
        np.testing.assert_allclose(v['modified_velocity'], ref, rtol=1.e-8, atol=1.e-12)
        assert v['modified_velocity'][2, 2] > 0


@pytest.mark.parametrize('freq', [1.+.02j, float('inf'), True, [1.]])
def test_bad_velocity_frequency(freq):
    with pytest.raises(ValueError, match='frequency'):
        mp.velocity_polarizability(_small(), freq)


@pytest.mark.parametrize('factory', [scf.UHF, scf.RHF])
def test_hydrogen_exact_response(factory):
    # The hydrogen 1s first-order dipole perturbation spans the p space.
    # Use uncontracted even-tempered s,p primitives without a fitted ECP.
    basis = [[ell, [float(x), 1.]] for ell in (0, 1) for x in np.geomspace(.01, 1.e6, 36)]
    mol = gto.M(atom='H 0 0 0', basis={'H': basis}, spin=1, verbose=0)
    mf = factory(mol).run()
    a = mp.polarizability(mf, velocity=True)
    assert abs(mf.e_tot+.5) < 1.e-8
    assert a['sum_rule_error'] < 1.e-7
    for k in ('dipole_dipole', 'modified_velocity', 'length_velocity'):
        np.testing.assert_allclose(a[k], 4.5*np.eye(3), atol=3.e-7, rtol=0)
    b = mp.velocity_polarizability(mf, .1)
    np.testing.assert_allclose(b['modified_velocity'], b['length_velocity'], atol=3.e-7, rtol=0)


@pytest.mark.parametrize('name,z', [('water-def2-SVP', .04), ('amid-sto-3g', .13j),
                                    ('pbe0-sto-3g', .04), ('tpss-sto-3g', .13j)])
def test_orca_full_sos(name, z):
    from benchmarks import velocity_response as ref

    row = json.loads(ref.DATA.read_text())[name]
    mf = ref.reference(row, level=4)
    direct = mp.polarizability(mf, z, velocity=True)
    expected = ref.sos(row, z)
    tol = 3.e-5 if hasattr(mf, 'xc') else 2.e-6
    for key, value in expected.items():
        np.testing.assert_allclose(direct[key], value, atol=tol, rtol=0)
    if name == 'water-def2-SVP':
        short = ref.sos(row, z, nroots=10)
        assert abs(short['velocity_static']-expected['velocity_static']).max() > 1.


@pytest.mark.parametrize('driver', [scf.RHF, scf.UHF, scf.uhf.UHF])
def test_one_electron_beta_from_core_only(driver):
    """Generalized core diagonalization at each field, with no SCF response kernel."""
    from scipy.linalg import eigh

    mol = gto.M(atom='He 0 .1 0; H .6 -.2 .8', charge=2, spin=1, basis='def2-svp', verbose=0)
    h0 = scf.hf.get_hcore(mol)
    s = mol.intor_symmetric('int1e_ovlp')
    r = mol.intor_symmetric('int1e_r', comp=3)
    mf = driver(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    assert mf.converged
    beta = mp.hyperpolarizability(mf)
    assert abs(beta).max() > .1

    def alpha(field):
        e, c = eigh(h0 + field, s)
        d = c[:, :1].T @ r @ c[:, 1:]
        return (2*d[:, 0]/(e[1:]-e[0])) @ d[:, 0].T

    np.testing.assert_allclose(mp.polarizability(mf)['dipole_dipole'], alpha(0), atol=1.e-8)
    for k in range(3):
        h = 1.e-4
        a = [(alpha(t*r[k])-alpha(-t*r[k]))/(2*t) for t in [h, h/2]]
        np.testing.assert_allclose(beta[:, :, k], (4*a[1]-a[0])/3, atol=1.e-7, rtol=1.e-8)


def test_unrestricted_orca_export_controls():
    from benchmarks import velocity_conversion as conv

    archive = json.loads(conv.DATA.read_text())
    cases = json.loads(conv.v.DATA.read_text())
    assert set(archive) == set(cases) and len(archive) == 12
    for name, data in archive.items():
        inp = cases[name]['input']
        mol = conv.v.molecule(inp, inp.split()[2])
        assert data['gbw'] == data['mo_only']
        assert data['gbw']['returncode'] == 0
        assert data['gbw']['mos'] == mol.nao*(2 if mol.spin else 1)
        if mol.spin:
            error = data['both']
            occ = mol.nelec[0]
            assert error['returncode'] and error['matrix'] == [occ, mol.nao-occ]
            assert error['elements'] == len(cases[name]['energy']) > occ*(mol.nao-occ)
        else:
            assert data['both'] == data['gbw']


def test_grid_and_functional_controls():
    from benchmarks import velocity_grids as g

    a = json.loads(g.DATA.read_text())
    assert set(a['orca']) == set(dict(g.inputs()))
    assert len(a['orca']) == 24 and len(a['cpu']) == 16
    base, mu, beta, both, lib = [a['orca'][g.FOCUS+'-'+k] for k in
                                 ('16', 'mu-16', 'beta-16', 'mu-beta-16', 'lib-16')]
    assert all(r['points'] == [375771]*2 for r in (base, mu, beta, both, lib))
    fine = a['cpu']['fine-3470']
    idx = g.KEYS.index('modified_velocity')
    diffs = [g.errors(row, fine)[idx] for row in (base, mu, beta, both, lib)]
    assert diffs[0] > .0008 and diffs[2] > .0008
    assert max(diffs[i] for i in (1, 3, 4)) < .00005
    assert g.errors(both, lib).max() < 1.e-9
    assert g.errors(fine, a['cpu']['fine-2030'])[idx] < 1.e-6
