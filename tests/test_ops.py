"""Multipole strengths, plane-wave limits and covariance of absorption."""
import copy

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data.nist import ALPHA

from benchmarks.ops import CASES, build_reference, calculate, deviations, response
from electrolites import ops, xas


@pytest.mark.parametrize('name', [
    'water-o-rhf-tda', 'h2co-oc-rhf-td', 'tiocl2-ti-rhf-tda',
    'h2co-c-pbe0-td', 'water-o-pbe0-td-valence',
])
def test_orca_multipoles(name):
    ref = CASES[name]
    a = calculate(build_reference(ref), ref)
    err = deviations(a, ref)
    assert err['energy'] < 5e-6
    for k in ('f_magnetic', 'f_quadrupole_length', 'f_quadrupole_velocity',
              'f_adjusted_magnetic', 'f_adjusted_quadrupole'):
        assert err[k] < 5e-9
    for k in ('f_combined_length', 'f_combined_velocity', 'f_adjusted', 'f_semiclassical'):
        assert err[k] < 1e-6
    # Compare the extra intensity independently of the bare velocity dipole.
    np.testing.assert_allclose(a['f_semiclassical']-a['f_velocity'],
                               np.subtract(ref['f_semiclassical'], ref['f_velocity']),
                               atol=3e-9, rtol=0)
    assert np.all(a['f_adjusted'] <= a['f_combined_length']+1e-14)


@pytest.mark.parametrize('tda', [True, False])
def test_analytic_gaussian(tda):
    # On-center s -> p. The part transverse to k has the Fourier factor
    # exp[-k^2 / (4*(alpha_s + alpha_p))] for every propagation direction.
    s, p = 1.8, .9
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [s, 1]], [1, [p, 1]]]}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    td = (mf.TDA() if tda else mf.TDHF()).set(nstates=1, conv_tol=1e-10)
    win = (0, 0, 1, 1)
    a = xas.analyze(td, win, multipoles=True, semiclassical=True)
    u = (a['energy']*ALPHA)**2/(2*(s+p))
    assert a['f_velocity'][0] > .1
    assert a['f_magnetic'][0] < 1e-24 and a['f_quadrupole_velocity'][0] < 1e-24
    np.testing.assert_allclose(a['f_semiclassical'], a['f_velocity']*np.exp(-u),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(a['f_second_velocity'], a['f_velocity']*(1-u),
                               rtol=0, atol=1e-12)
    b = xas.analyze(td, win, origin=[2., 3., -4.], multipoles=True)
    assert b['f_combined_velocity'][0] > a['f_velocity'][0]
    for key in ('f_second_velocity', 'f_adjusted'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-13, rtol=0)
    np.testing.assert_allclose(b['adjusted_origin'], 0, atol=1e-12, rtol=0)


@pytest.mark.parametrize('phase', [False, True])
def test_small_k_fourier_components(phase):
    """Exact intercentre s/s currents, both directions, through the k switch."""
    a = .75
    xyz = np.array([[.1, .7, 1.], [1.2, .4, .6], [-.4, -.1, .2], [.1, -.2, -.9]])
    mol = gto.M(atom=[('He', r) for r in xyz], unit='Bohr', verbose=0,
                basis={'He': [[0, [a, 1.]]]})
    n = np.array([[2., -2., 1.], [1., 2., 2.]])/3
    n = np.vstack((n, -n))
    dm = np.zeros((4, 4), complex)
    dm[0, 1], dm[2, 3] = .75, .6j if phase else -.6
    r = xyz[1::2]-xyz[::2]
    centre = .5*(xyz[1::2]+xyz[::2])
    # Integration of s_i grad(s_j) leaves a*(r_j-r_i)*S_ij plus
    # a longitudinal term which drops out in the cross product.
    current = (a*dm[[0, 2], [1, 3]]*np.exp(-a*(r*r).sum(axis=1)/2))[:, None]*r
    step = ops._wave_step(mol)
    for ratio in (1.e-6, .01, .37, .999999, 1., 1.000001, 12.):
        k = step*ratio
        exact = np.exp(-k*k/(8*a)-1j*k*(n @ centre.T)) @ current
        expected = 1j*np.cross(n, exact).T
        with mol.with_common_orig((3., 5., -9.)):
            limit = ops._wave_limit(mol, dm.ravel(), np) if k < step else None
            amp = ops._wave_amplitude(mol, n, k, dm.ravel(), np, step, limit)/k
        np.testing.assert_allclose(amp, expected, atol=2.e-12, rtol=0.)
        if not phase:
            # R depends on the small in-phase part even when the total
            # intensity looks accurate. Resolving that part is essential.
            np.testing.assert_allclose(amp.real/k, expected.real/k, atol=2.e-9, rtol=0.)
            np.testing.assert_allclose(amp[:, 2:], amp[:, :2].conj(), atol=2.e-14)
            helicity = np.sum(n*np.cross(amp.real.T, amp.imag.T), axis=1)/k
            assert abs(helicity[0]) > 1.e-4
            np.testing.assert_allclose(helicity[:2], helicity[2:], atol=1.e-13)


def test_dark_quadrupole():
    # A 1s -> d transition has zero dipole and angular momentum at the
    # nucleus. Rank-deficient origin adjustment must preserve the line.
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [2., 1]], [2, [.9, 1]]]}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    td = mf.TDA().set(nstates=1, conv_tol=1e-10)
    r = xas.analyze(td, (0, 0, 1, 1), multipoles=True, semiclassical=True)
    assert r['f_length'][0] < 1e-24 and r['f_velocity'][0] < 1e-24
    assert r['f_quadrupole_length'][0] > 1e-7
    np.testing.assert_allclose(r['f_adjusted'], r['f_quadrupole_length'], rtol=1e-12)
    np.testing.assert_allclose(r['f_semiclassical'], r['f_quadrupole_velocity'],
                               rtol=2e-4, atol=0)


def test_shift_rotation_and_reference_difference():
    case = CASES['water-o-rhf-tda']
    mf = build_reference(case)
    r = calculate(mf, case)
    shift = CASES['water-o-rhf-tda-shift']
    shifted = calculate(mf, shift)
    # ORCA 7.0.0's printed "Origin Independent, Velocity" changes under
    # this shift even though the same five excited states were selected.
    assert max(abs(np.subtract(case['f_second_velocity'], shift['f_second_velocity']))) > 9e-6
    assert max(abs(shifted['f_combined_velocity']-r['f_combined_velocity'])) > 1e-3
    for k in ('f_adjusted', 'f_semiclassical', 'f_second_velocity'):
        np.testing.assert_allclose(r[k], shifted[k], atol=1e-13, rtol=0)
    np.testing.assert_allclose(r['adjusted_origin'], shifted['adjusted_origin'], atol=1e-12, rtol=0)
    rot = CASES['water-o-rhf-tda-rotate']
    rotated = calculate(build_reference(rot), rot)
    for k in ('f_adjusted', 'f_semiclassical', 'f_second_velocity'):
        np.testing.assert_allclose(r[k], rotated[k], atol=1e-9, rtol=0)


def test_existing_response_and_spectra():
    case = CASES['water-o-rhf-tda-valence']
    mf = build_reference(case)
    td = response(mf, case).set(lindep=1e-18, max_cycle=150)
    # Supply reproducible starting vectors for this small spectrum.
    # With orbital gaps alone PySCF sometimes loses a root on restart.
    a, _ = td.get_ab()
    n = a.shape[0]*a.shape[1]
    td.kernel(x0=np.linalg.eigh(a.reshape(n, n))[1][:, :td.nstates].T.copy())
    a = ops.analyze(td, semiclassical=True)
    neg = copy.copy(td)
    neg.xy = [(-x, y) for x, y in td.xy]
    b = ops.analyze(neg, semiclassical=True)
    for k in a:
        if k.startswith('f_'):
            np.testing.assert_allclose(a[k], b[k], atol=1e-13, rtol=0)
    grid = np.linspace(a['energy_ev'].min()-4, a['energy_ev'].max()+4, 3001)
    for model,key in [('second', 'f_second_velocity'), ('semiclassical', 'f_semiclassical'),
                      ('adjusted', 'f_adjusted'), ('combined', 'f_combined_velocity')]:
        curve = ops.spectrum(a, grid, model=model, gauge='velocity')
        assert np.trapezoid(curve, grid) == pytest.approx(a[key].sum(), abs=1e-12)
    dip = ops.analyze(td, multipoles=False)
    assert 'f_magnetic' not in dip and 'f_semiclassical' not in dip
    with pytest.raises(ValueError, match='strengths'):
        ops.spectrum(dip, grid, model='combined')
    with pytest.raises(ValueError, match='Lebedev'):
        ops.analyze(td, semiclassical=True, angular_points=17)
    with pytest.raises(ValueError, match='booleans'):
        ops.analyze(td, multipoles='yes')
    with pytest.raises(NotImplementedError, match='window'):
        ops.analyze(copy.copy(td).set(frozen=1))
    with pytest.raises(ValueError, match='residual'):
        ops.analyze(copy.copy(td).set(e=td.e+.1))


def test_transverse_current_on_real_space_grid():
    # Build a single-pair TDHF transition current from orbital values and
    # derivatives on a molecular quadrature grid. This avoids both the
    # Fourier AO kernel and the Cartesian multipole integrals under test.
    from pyscf import dft, tdscf

    mf = build_reference(CASES['water-o-rhf-td'])
    mol = mf.mol
    td = mf.TDHF().set(nstates=1, conv_tol=1e-10)
    result = xas.analyze(td, (0, 0, 5, 5), origin=[1.3, -.7, 2.4],
                         multipoles=True, semiclassical=True)
    a, b = [m[0, 0, 0, 0] for m in tdscf.rhf.get_ab(mf)]
    omega = np.sqrt(a*a-b*b)
    x_minus_y = np.sqrt((a+b)/(2*omega))
    grids = dft.gen_grid.Grids(mol).set(level=4).build()
    mo = dft.numint.eval_ao(mol, grids.coords, deriv=1) @ mf.mo_coeff[:, [0, 5]]
    current = (mo[0, :, 0]*mo[1:, :, 1]-mo[0, :, 1]*mo[1:, :, 0]).T
    current *= x_minus_y*grids.weights[:, None]
    coords = grids.coords-result['origin']
    v0 = current.sum(axis=0)
    full = second = 0.
    # Product quadrature over the sphere, summing two transverse
    # polarizations with the projector I - n n^T.
    for u, weight in zip(*np.polynomial.legendre.leggauss(6)):
        phi = 2*np.pi*np.arange(12)/12
        s = np.sqrt(1-u*u)
        n = np.column_stack((s*np.cos(phi), s*np.sin(phi), np.full(12, u)))
        phase = ALPHA*omega*(n @ coords.T)
        wave = np.exp(1j*phase) @ current
        v1, v2 = phase @ current, phase**2 @ current
        full += weight*np.sum(abs(np.cross(n, wave))**2)
        second += weight*(np.sum(np.cross(n, v1)**2)-np.sum(np.cross(n, v2)*np.cross(n, v0)))
    v_dipole = (2./3)*(v0@v0)/omega
    assert result['f_velocity'][0] == pytest.approx(v_dipole, abs=1e-9)
    assert result['f_second_velocity'][0] == pytest.approx(v_dipole+second/(24*omega), abs=1e-9)
    assert result['f_semiclassical'][0] == pytest.approx(full/(24*omega), abs=1e-9)


def test_complex_moments_root_phases():
    """A different complex phase for each transition leaves every strength fixed."""
    mol = gto.M(atom="Li 0 .1 0; H .3 .4 1.8", basis="sto-3g", verbose=0)
    rng = np.random.default_rng(4102)
    shape = (3, mol.nao, mol.nao)
    dm = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    e = np.array([.13, .28, 1.3])

    def evaluate(tdm):
        def contract(ints, odd):
            return np.einsum("xpq,npq->nx", ints, tdm)
        return ops._properties(mol, e, np.zeros(3), np, contract, None, True, False, 0)

    ref = evaluate(dm)
    phase = np.exp(1j * np.array([.81, 2.3, -1.7]))
    rot = evaluate(dm * phase[:, None, None])
    for k in ref:
        if k.startswith(("f_", "R_")) or k == "adjusted_origin":
            assert np.isrealobj(rot[k]), k
            np.testing.assert_allclose(rot[k], ref[k], atol=2e-13, rtol=2e-13, err_msg=k)
    # Independent Cartesian squared norms, including purely imaginary terms.
    for key, factor in (("dipole", e), ("velocity", 1 / e)):
        strength = "f_length" if key == "dipole" else "f_velocity"
        expected = 2 / 3 * factor * np.linalg.norm(ref[key], axis=1)**2
        np.testing.assert_allclose(ref[strength], expected, rtol=2e-14)
    for key in ("f_quadrupole_length", "f_quadrupole_velocity", "f_magnetic",
                "f_adjusted_magnetic", "f_adjusted_quadrupole"):
        assert (rot[key] >= 0).all(), key
    assert (rot["f_adjusted"] <= rot["f_combined_length"] + 1e-12).all()


def test_complex_target_real_adjusted_origin():
    # A real origin cannot cancel the imaginary part of the magnetic moment,
    # even when the real least-squares problem is rank deficient.
    e, d, v = np.ones(1), np.zeros((1, 3)), np.array([[0., 0., 1.]])
    m = np.array([[2. + 3j, 1. - 4j, 5. + 6j]])
    point, fm, fq = ops._adjusted(e, d, v, np.zeros((1, 3, 3)), m, np.zeros(3))
    assert np.isrealobj(point)
    np.testing.assert_allclose(point, [[-1., 2., 0.]], atol=1e-13)
    np.testing.assert_allclose(fm, ALPHA**2 * (9 + 16 + 25 + 36) / 6)
    np.testing.assert_allclose(fq, 0.)
