"""Independent nonlinear checks of full X,Y excited-state transitions."""
from copy import copy

import numpy as np
import pytest
from pyscf import dft, gto, scf, tdscf
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from electrolites import _td_esa, _td_response, ops, soc_td

H4 = 'H 0 0 0; H .71 .13 .16; H 1.2 1.12 1.2; H 1.35 1.52 1.81'


def _roots(xc='rhf', singlet=True):
    mol = gto.M(atom=H4, basis='sto-3g', verbose=0)
    if xc == 'rhf':
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 0
    mf.run(conv_tol=1e-13)
    channels, _ = soc_td._solve_channels(mf, 4, False, 'dense', 1e-9, 80, None,
                                          singlet_only=singlet, triplet_only=not singlet)
    return next(t for t in channels if t is not None)


def _comm(a, b):
    return a @ b - b @ a


def _realtime(td, i, j, step):
    """Propagate four spin-resolved Slater determinants and isolate a beat.

    At t=0 a real anti-Hermitian rotation starts equal positive- and
    negative-frequency components. The mixed derivative contains both
    sum/difference frequencies and homogeneous singlet oscillations.
    No quadratic response kernels or response linear solves are used.
    """
    mf, n = td._scf, td.mol.nao
    no = td.mol.nelectron//2
    c = mf.mo_coeff
    eri = np.einsum('pqrs,pi,qj,rk,sl->ijkl', td.mol.intor('int2e'), c, c, c, c,
                    optimize=True)
    p0 = np.diag(mf.mo_occ/2)
    spin = np.array([1, 1 if td.singlet else -1])[:, None, None]

    def rotation(nstate):
        x, y = td.xy[nstate]
        r = np.zeros_like(p0)
        r[no:, :no] = (x+y).T
        return spin*(r-r.T)

    weights = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    start = []
    for s, t in weights:
        u = expm(step*(s*rotation(i) + t*rotation(j)))
        start.append(u @ p0 @ u.swapaxes(1, 2))
    start = np.asarray(start, dtype=complex)

    def evolve(time, value):
        p = value.reshape(start.shape)
        change = p-p0
        direct = np.einsum('pqrs,xsr->xpq', eri, change.sum(axis=1))
        exchange = np.einsum('pqrs,xyqr->xyps', eri, change)
        f = np.diag(mf.mo_energy) + direct[:, None] - exchange
        return -1j*_comm(f, p).ravel()

    times = np.linspace(0, 80, 321)
    traj = solve_ivp(evolve, (0, times[-1]), start.ravel(), t_eval=times,
                     method='DOP853', rtol=2e-12, atol=1e-14)
    assert traj.success
    mixed = traj.y.T.reshape(len(times), 4, 2, n*n).sum(axis=2)
    mixed = np.einsum('a,tab->tb', weights.prod(axis=1), mixed)/(4*step**2)
    a, b = [z.reshape(no*(n-no), -1) for z in tdscf.rhf.get_ab(mf)]
    w = np.linalg.eigvals(np.block([[a, b], [-b, -a]]))
    delta, total = td.e[j]-td.e[i], td.e[j]+td.e[i]
    freqs = np.r_[delta, -delta, total, -total, w]
    design = np.exp(-1j*np.outer(times, freqs))
    assert np.linalg.cond(design) < 10
    amplitudes = np.linalg.lstsq(design, mixed, rcond=None)[0]
    return c @ amplitudes[0].reshape(n, n) @ c.T


@pytest.mark.parametrize('singlet', [True, False])
def test_nonlinear_realtime(singlet):
    td = _roots(singlet=singlet)
    r = ops.transient(td, 1, method='quadratic', return_density=True)
    coarse = _realtime(td, 0, 2, .001)
    fine = _realtime(td, 0, 2, .0005)
    dm = (4*fine-coarse)/3
    np.testing.assert_allclose(r['transition_density'][1], dm, atol=2e-8, rtol=0)
    assert np.linalg.norm(dm-dm.T) > .1


def _driven(td, i, j):
    """Take two simultaneous complex-frequency residues with real finite differences.

    Evaluate F(P) using explicit UHF/UKS potentials. The Jacobian and mixed
    derivatives of the nonlinear commutator cover *all* MO blocks, including
    the diagonals. This check uses no analytic response or XC kernels.
    """
    mf = td._scf
    u = mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf()
    c = mf.mo_coeff
    p0 = np.diag(mf.mo_occ/2)
    n = len(p0)
    potential = u.get_veff(dm=u.make_rdm1())[0]
    exchange = u._numint.hybrid_coeff(u.xc) if hasattr(u, 'xc') else 1.

    def nonlinear(p, spin):
        d = np.stack((p0+p, p0+spin*p))
        # The UKS quadrature expects a symmetric density even if get_veff
        # is asked to evaluate exchange with hermi=0. Add skew K explicitly.
        dm = c @ d @ c.T
        v = u.get_veff(dm=.5*(dm+dm.swapaxes(1, 2)))[0]
        if exchange:
            v -= exchange*u.get_k(dm=.5*(dm[0]-dm[0].T), hermi=0)
        return _comm(np.diag(mf.mo_energy) + c.T @ (v-potential) @ c, p0+p)

    def jacobian(spin):
        eps = 1.e-5
        basis = np.eye(n*n).reshape(-1, n, n)*eps
        columns = [nonlinear(x, spin)-nonlinear(-x, spin) for x in basis]
        return np.stack(columns).reshape(n*n, n*n).T/(2*eps)

    spin = 1 if td.singlet else -1
    charge = jacobian(1)
    first = charge if td.singlet else jacobian(spin)

    def mixed(a, b):
        def derivative(step):
            p, m = step*(a+b), step*(a-b)
            return (nonlinear(p, spin)-nonlinear(m, spin)
                    -nonlinear(-m, spin)+nonlinear(-p, spin))/(4*step**2)

        return (4*derivative(.00015)-derivative(.0003))/3

    def solve(liouvillian, z, rhs):
        return np.linalg.solve(z*np.eye(n*n)-liouvillian, rhs.ravel()).reshape(n, n)

    # Two independent Hermitian external fields. Include OO and VV components.
    rng = np.random.default_rng(12345)
    a, b = rng.normal(size=(2, n, n))
    a, b = a+a.T, b+b.T

    def coupling(field, index):
        x, y = td.xy[index]
        no = x.shape[0]
        return 2*np.sum(field[:no, no:]*(x+y))

    scale = -coupling(a, i)*coupling(b, j)
    assert abs(scale) > .01

    def residue(eta):
        za, zb = -td.e[i]+1j*eta, td.e[j]+1j*eta
        da = 1j*eta*solve(first, za, _comm(a, p0))
        db = 1j*eta*solve(first, zb, _comm(b, p0))
        # Continue the real mixed derivative complex-bilinearly.
        rhs = mixed(da.real, db.real)-mixed(da.imag, db.imag)
        rhs = rhs + 1j*(mixed(da.real, db.imag)+mixed(da.imag, db.real))
        rhs += 1j*eta*(_comm(a, db)+_comm(b, da))
        return (2/scale)*c @ solve(charge, za+zb, rhs).real @ c.T

    return (4*residue(1.e-4)-residue(2.e-4))/3


@pytest.mark.parametrize('xc', ['rhf', 'lda,vwn', 'pbe', 'pbe0', 'tpss'])
@pytest.mark.parametrize('singlet', [True, False])
def test_driven_double_residue(xc, singlet):
    td = _roots(xc, singlet)
    r = ops.transient(td, 1, method='quadratic', return_density=True)
    exact = _driven(td, 0, 2)
    np.testing.assert_allclose(r['transition_density'][1], exact, atol=5e-7, rtol=0)


@pytest.mark.parametrize('xc', ['rhf', 'lda,vwn', 'pbe', 'pbe0', 'camb3lyp', 'tpss'])
@pytest.mark.parametrize('singlet', [True, False])
def test_zero_gap_relaxed_difference(xc, singlet):
    # At zero frequency, the very same mixed equation must give the
    # Lagrangian difference density, including orbital relaxation.
    td = _roots(xc, singlet)
    indices = np.array([0, 2])
    d, info = _td_esa.density(td, 2, td.e, indices, indices, 'quadratic', 1e-7, 1e-5, 512)
    assert max(info['response_residual']) < 1e-11
    for k, state in enumerate(indices):
        ref = _td_response.solve(td, state+1)
        np.testing.assert_allclose(d[k], ref.difference, atol=3e-10, rtol=0)
        np.testing.assert_allclose(d[k], d[k].T, atol=5e-13, rtol=0)


@pytest.mark.parametrize('method', ['quadratic', 'unrelaxed'])
def test_reordered_roots_phase_and_operators(method):
    td = _roots()
    r = ops.transient(td, 'all', method=method, multipoles=True, return_density=True,
                      semiclassical=True, angular_points=26, origin=[.5, 2., -1.])
    assert r['method'] == method and r['backend'] == 'cpu' and r['tda'] is False
    assert len(r['initial']) == 6 and np.all(np.diff(r['energy']) > 0)
    assert ('pole_distance' in r) == (method == 'quadratic')
    np.testing.assert_allclose(np.einsum('ij,nji->n', td._scf.get_ovlp(), r['transition_density']),
                               0., atol=1e-12)
    with td.mol.with_common_orig(r['origin']):
        for key, name in [('dipole', 'int1e_r'), ('angular_momentum', 'int1e_cg_irxp')]:
            ints = td.mol.intor(name, comp=3)
            expected = np.einsum('xij,nji->nx', ints, r['transition_density'])
            np.testing.assert_allclose(r[key], expected, atol=2e-12, rtol=0)
    index, sign = np.array([3, 0, 2, 1]), np.array([-1, -1, 1, -1])
    other = copy(td)
    other.e = td.e[index]
    other.xy = [tuple(a*sign[k] for a in td.xy[k]) for k in index]
    t = ops.transient(other, 'all', method=method, multipoles=True, return_density=True,
                      semiclassical=True, angular_points=26, origin=[-2., .2, 1.])
    phase = sign[r['initial']-1]*sign[r['final']-1]
    for key in ('initial', 'final'):
        np.testing.assert_array_equal(index[t[key]-1], r[key]-1)
    for key in ('f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical', 'R_velocity'):
        np.testing.assert_allclose(t[key], r[key], atol=2e-12, rtol=0)
    for key in ('dipole', 'velocity'):
        np.testing.assert_allclose(t[key], phase[:, None]*r[key], atol=2e-12, rtol=0)
    expected = phase[:, None, None]*r['transition_density']
    np.testing.assert_allclose(t['transition_density'], expected, atol=2e-12, rtol=0)
    grid = np.linspace(-1, 15, 1001)
    values = ops.spectrum(t, grid, fwhm_ev=.1)
    assert np.sum(values)*(grid[1]-grid[0]) == pytest.approx(t['f_length'].sum(), abs=1e-10)


def test_unrelaxed_and_cis_blocks():
    td = _roots()
    tda = td._scf.TDA().set(nstates=4, conv_tol=1e-11, lindep=1e-17).run()
    for roots, method in ((tda, 'cis'), (td, 'unrelaxed')):
        r = ops.transient(roots, 'all', method=method, return_density=True)
        c = roots._scf.mo_coeff
        for n, (i, j) in enumerate(zip(r['initial'], r['final'])):
            x, y = roots.xy[i-1]
            p, q = roots.xy[j-1]
            if method == 'cis':
                y, q = np.zeros_like(x), np.zeros_like(x)
            d = np.zeros((4, 4))
            d[:2, :2] = -2*(x @ p.T + q @ y.T)
            d[2:, 2:] = 2*(p.T @ x + y.T @ q)
            np.testing.assert_allclose(r['transition_density'][n], c @ d @ c.T, atol=1e-11)
        v = -td.mol.intor('int1e_ipovlp', comp=3)
        expected = np.einsum('xij,nji->nx', v, r['transition_density'])
        np.testing.assert_allclose(r['velocity'], expected, atol=1e-11)


@pytest.mark.parametrize('xc', ['rhf', 'pbe', 'pbe0'])
@pytest.mark.parametrize('singlet', [True, False])
def test_iterative_roots(xc, singlet):
    # A pure KS solver usually supplies X,Y from a squared-frequency problem.
    ref = _roots(xc, singlet)
    solver = ref._scf.TDHF() if xc == 'rhf' else ref._scf.TDDFT()
    td = solver.set(nstates=3, singlet=singlet, conv_tol=1e-10, lindep=1e-17).run()
    if xc == 'pbe':
        assert isinstance(td, tdscf.rks.CasidaTDDFT)
    r = ops.transient(td, 1, method='quadratic')
    actual = ops.transient(ref, 1, method='quadratic')
    for key in ('energy', 'f_length', 'f_velocity', 'nearest_pole'):
        np.testing.assert_allclose(r[key], actual[key][:2], atol=2e-10, rtol=0)


def test_triplet_intermediate_poles_and_omitted_roots():
    singlets, td = _roots(), _roots(singlet=False)
    # Only two *triplet* roots are supplied. All intermediate poles are singlets.
    td.nstates = 2
    td.xy, td.e, td.converged = td.xy[:2], td.e[:2], td.converged[:2]
    r = ops.transient(td, 1, method='quadratic')
    delta = td.e[1]-td.e[0]
    assert r['nearest_pole'][0] == pytest.approx(singlets.e[0], abs=1e-11)
    d = min(abs(singlets.e-delta))
    assert r['pole_distance'][0] == pytest.approx(d, abs=1e-11)
    with pytest.raises(ValueError, match='pole near 1->2'):
        ops.transient(td, method='quadratic', pole_tol=d+1e-7)
    assert 'pole_distance' not in ops.transient(td, method='unrelaxed', pole_tol=d+1e-7)


@pytest.mark.parametrize('changes', [
    {'pole_tol': np.nan}, {'pole_tol': 0.}, {'pole_tol': 1.e-12}, {'pole_tol': False},
    {'block_size': True}, {'block_size': 0}, {'block_size': .5}, {'return_density': 1},
    {'initial': 4}, {'initial': 0}, {'initial': True}, {'initial': 'every'},
    {'method': 'unknown'},
])
def test_invalid_controls(changes):
    with pytest.raises(ValueError):
        ops.transient(_roots(), **({'method': 'quadratic'} | changes))


def test_invalid_inputs():
    td = _roots()
    with pytest.raises(NotImplementedError, match='CIS/TDA'):
        ops.transient(td)
    with pytest.raises(NotImplementedError, match='full X,Y'):
        ops.transient(td._scf.TDA(), method='quadratic')
    with pytest.raises(ValueError, match='run the response'):
        ops.transient(td._scf.to_uhf().TDHF(), method='quadratic')
    with pytest.raises(NotImplementedError, match='frozen'):
        ops.transient(copy(td).set(frozen=1), method='quadratic')
    with pytest.raises(ValueError, match='converged'):
        ops.transient(copy(td).set(converged=[True, False, True, True]), method='unrelaxed')
    with pytest.raises(ValueError, match='normalization'):
        ops.transient(copy(td).set(xy=[td.xy[0], *td.xy[:-1]]), method='quadratic')
    with pytest.raises(ValueError, match='residual'):
        ops.transient(copy(td).set(e=td.e+.01), method='quadratic')
    with pytest.raises(NotImplementedError, match='real X,Y'):
        ops.transient(copy(td).set(xy=[(1j*x, 1j*y) for x, y in td.xy]), method='quadratic')


def test_lih_near_pole():
    from benchmarks.td_esa_pole import detuning, solve
    # The fourth singlet crosses twice the first around 2.643 A at this level.
    td = solve(2.643085, 2, False)
    assert abs(detuning(td)) < 1e-5
    with pytest.raises(ValueError, match='pole near 1->4'):
        ops.transient(td, 1, method='quadratic')
    assert np.isfinite(ops.transient(td, 1, method='unrelaxed')['f_length']).all()
    near = solve(2.644085, 2, False)
    with pytest.raises(ValueError, match='pole near 1->4'):
        ops.transient(near, 1, method='quadratic')
    with pytest.warns(RuntimeWarning, match='Intensities may diverge'):
        r = ops.transient(near, 1, method='quadratic', pole_tol=1e-5)
    assert abs(r['dipole'][-1, 2]) > 100
    assert r['pole_distance'][-1] == pytest.approx(abs(detuning(near)), abs=1e-9)


@pytest.mark.parametrize('xc', ['hf', 'pbe', 'pbe0'])
def test_dalton_double_residues(xc):
    from benchmarks import td_esa
    mf = td_esa.dalton_reference(xc, level=3)
    for singlet in (True, False):
        td = td_esa.roots(mf, 3, singlet)
        qr = ops.transient(td, 'all', method='quadratic')
        raw = ops.transient(td, 'all', method='unrelaxed')
        name = xc if singlet else xc+'-t'
        err = td_esa.errors(qr, name)
        assert err['energy'] < 4e-7
        assert err['dipole'] < 1e-5 and err['velocity'] < 2e-6
        assert max(err['f_length'], err['f_velocity']) < 6e-7
        assert td_esa.errors(raw, name)['dipole'] > .01
        # Keep the external same-state velocity anomaly separate from ESA.
        if xc == 'pbe':
            assert err['dalton_diagonal_velocity'] > .8
            states = np.arange(3)
            dm, _ = _td_esa.density(td, 5, td.e, states, states, 'quadratic', 1e-7, 1e-5, 4096)
            v = -td.mol.intor('int1e_ipovlp', comp=3)
            np.testing.assert_allclose(np.einsum('xij,nji->nx', v, dm), 0., atol=1e-12)


def test_native_dotrans_controls():
    from hashlib import sha256
    import json
    from benchmarks import td_esa_native
    archive = json.loads(td_esa_native.DATA.read_text())
    cases = archive['orca']
    for name, deck in td_esa_native.orca_cases():
        row = cases[name]
        assert row['input_sha256'] == sha256(deck.encode()).hexdigest()
        if name.endswith('-tda'):
            assert row['tda'] == 'operative' and row['excited_rows'] >= 10
        else:
            assert row['tda'] == 'deactivated' and row['rpa_densities']
            assert row['transient_headers'] == row['excited_rows'] == 0
            assert row['energy'] == cases[name.split('-')[0]+'-full']['energy']


def test_pi_manifold_rotation():
    from benchmarks import td_esa
    mf = td_esa.reference('Li 0 0 0; H 0 0 1.6', 'sto-3g', 'Angstrom', 'hf', False, 0)
    td = td_esa.roots(mf, 4, True)
    r = ops.transient(td, 'all', method='quadratic')
    rot = np.array([[.8, -.6], [.6, .8]])
    other = copy(td)
    other.xy = list(td.xy)
    other.xy[1:3] = [tuple(pair) for pair in np.einsum('ab,bxij->axij', rot, td.xy[1:3])]
    s = ops.transient(other, 'all', method='quadratic')
    np.testing.assert_array_equal(np.sort(r['skipped_pairs']), [[2, 3]])
    for key in ('f_length', 'f_velocity'):
        for index, label in [('initial', 1), ('final', 4)]:
            assert sum(r[key][r[index] == label]) == pytest.approx(
                sum(s[key][s[index] == label]), abs=1e-11)


def test_grid_and_pair_batches():
    from benchmarks import td_esa
    atom = 'O 0 0 0; H .08 1.45 1.14; H 0 -1.54 1.06'
    mf = td_esa.reference(atom, 'sto-3g', 'Bohr', 'pbe0', False, 0)
    td = td_esa.roots(mf, 10, True)
    r = ops.transient(td, 'all', method='quadratic', return_density=True)
    assert len(r['initial']) == 45
    s = ops.transient(td, 1, method='quadratic', return_density=True, block_size=223)
    for key in ('energy', 'transition_density', 'f_length', 'f_velocity'):
        np.testing.assert_allclose(r[key][r['initial'] == 1], s[key], atol=2e-11, rtol=0)
