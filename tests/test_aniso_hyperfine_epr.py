"""Independent spin products, spectroscopy and isotope controls."""
from functools import reduce
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.data import nist
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import softmax

from benchmarks import aniso_hyperfine_epr as bench
from electrolites import aniso, aniso_cw_epr as cw, aniso_hyperfine_epr as hf

Z = np.array([0., 0., 1.])
X = np.array([1., 0., 0.])
MU_N = nist.NUC_MAGNETON/nist.BOHR_MAGNETON
HALF = .5*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
ONE = np.array([[[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                [[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]],
                np.sqrt(2)*np.diag([1, 0, -1])])/np.sqrt(2)


@pytest.mark.parametrize('a,gn', [(1420.405751768, 5.58569468), (-80., -.56637768), (28., 0.)])
def test_breit_rabi(a, gn):
    ge = 2.0023
    h = hf.from_tensors(.5, [hf.Nucleus(.5, gn, a)], g=ge)
    n = np.array([2., -1., 3.])/np.sqrt(14.)
    q = a*.001
    for b in [0., 1.e-9, .051, -.339, 2.2, 17.]:
        x, y = cw.MUB_GHZ*b*np.array([ge, gn*MU_N])
        delta = .5*np.hypot(q, x+y)
        energies = np.array([.25*q-.5*(x-y), .25*q+.5*(x-y), -.25*q-delta, -.25*q+delta])
        ref = np.sort(energies)-min(-.75*q, .25*q)
        assert_allclose(h.model.levels(b*n)*cw.GHZ_PER_CM, ref, rtol=3.e-13, atol=5.e-14)


def test_coherent_electronic_and_nuclear_drives():
    gn, ge = 5.58569468, 2.0023
    h = hf.from_tensors(.5, [hf.Nucleus(.5, gn, 1420.)], g=ge)
    assert_allclose(h.model.moment, h.electron+h.nuclear[0], atol=2.e-15)
    for probe, scale in [(None, ge+gn*MU_N), (h.electron, ge), (h.nuclear[0], gn*MU_N),
                         (h.electron-h.nuclear[0], ge-gn*MU_N)]:
        sticks = cw.lines(h.model, 0., 2., orientation=Z, polarization=X, drive=probe)
        assert_array_equal(sticks.sizes, [[1, 3]])
        assert_allclose(sticks.frequency_ghz, [1.42])
        assert_allclose(sticks.strength_mu_b2, [scale**2/4], rtol=1.e-13)
        r = np.exp(-1.42/(cw.KB_GHZ*2))
        assert_allclose(sticks.population_difference, [(1-r)/(1+3*r)], rtol=1.e-13)


def test_two_equivalent_nuclei_without_flip_flop():
    n = hf.Nucleus(.5, 5.58569, [0., 0., 60.])
    h = hf.from_tensors(.5, [n, n], g=2.)
    r = cw.lines(h.model, .34, 40., orientation=Z, drive=h.electron)
    keep = r.strength_mu_b2 > 1.e-12
    order = np.argsort(r.frequency_ghz[keep])
    assert_allclose(r.frequency_ghz[keep][order], .68*cw.MUB_GHZ+np.array([-.06, 0., .06]))
    assert_allclose(r.strength_mu_b2[keep][order], [1., 2., 1.], atol=1.e-13)
    assert_array_equal(r.sizes[keep][order], [[1, 1], [2, 2], [1, 1]])


@pytest.mark.parametrize('a_zx', [0., 4.])
def test_nominally_forbidden_sidebands(a_zx):
    # Sz commutes with H. The two conditional nuclear axes need not coincide.
    b, gn = .34, 5.58569468
    a = np.outer(Z, [a_zx, 0., 2.])
    h = hf.from_tensors(.5, [hf.Nucleus(.5, gn, a)], g=2.)
    r = cw.lines(h.model, b, 293., orientation=Z, drive=h.electron, polarization=X)
    q = np.outer([-.5, .5], a[2])-Z*(1000*cw.MUB_GHZ*b*gn*MU_N)
    norm = np.linalg.norm(q, axis=1)
    cosine = (q[0] @ q[1])/np.prod(norm)
    strong = r.frequency_ghz > 1.
    assert strong.sum() == 4
    for sign in (-1, 1):
        for final in (-1, 1):
            f = 2*cw.MUB_GHZ*b+.0005*(final*norm[1]-sign*norm[0])
            k = np.argmin(abs(r.frequency_ghz-f))
            assert_allclose(r.frequency_ghz[k], f, atol=1.e-13)
            assert_allclose(r.strength_mu_b2[k], (1+sign*final*cosine)/2, atol=1.e-12)
    assert np.sum(r.strength_mu_b2 > .001) == (4 if a_zx else 2)


def test_quadrupole_normalization_and_axes():
    eta, cq = .63, -4.92
    op = hf.quadrupole(1., cq, eta)
    reference = cq/4*(3*ONE[2]@ONE[2]-2*np.eye(3)+eta*(ONE[0]@ONE[0]-ONE[1]@ONE[1]))
    assert_allclose(np.einsum('ij,iab,jbc->ac', op, ONE, ONE), reference, atol=1.e-14)
    r = -Rotation.random(random_state=521).as_matrix()
    v = r @ np.diag([(eta-1)/2, -(1+eta)/2, 1.]) @ r.T
    for spin in [1., 1.5, 2.5]:
        q = hf.quadrupole(spin, cq, eta, axes=r)
        principal = cq/(4*spin*(2*spin-1))*np.diag([eta-1, -1-eta, 2])
        assert_allclose(q, r @ principal @ r.T, atol=1.e-15)
        efg = hf.quadrupole_from_efg(spin, v, cq/hf.AU_BARN_TO_MHZ)
        assert_allclose(q, efg, atol=1.e-15)


def independent_system():
    g = np.array([[2.4, .1, .52], [.08, 1.8, -.32], [.18, -.13, 2.3]])
    a = np.array([[11., 3., 7.], [-3., 9., -8.], [4., -4., 22.]])
    d = np.array([[.02, .004, -.003], [.004, -.01, .001], [-.003, .001, .04]])
    q = np.array([[.32, .21, -.11], [.21, -.13, .32], [-.11, .32, -.19]])
    return g, d, [hf.Nucleus(1., .40376, a, q), hf.Nucleus(.5, -.56637, -2.4*a.T)]


def test_independent_kronecker_and_spectral_response():
    g, d, sites = independent_system()
    system = hf.from_tensors(1., sites, g=g, d_cm=d)
    ops = (ONE, ONE, HALF)

    def component(k, axis):
        return reduce(np.kron, [m[axis] if i == k else np.eye(len(m[0])) for i, m in enumerate(ops)])

    s, i, j = [[component(k, axis) for axis in range(3)] for k in range(3)]
    h = np.zeros((18, 18), complex)
    for a in range(3):
        for b in range(3):
            h += d[a, b]*cw.GHZ_PER_CM*(s[a] @ s[b])
            h += .001*sites[0].q_mhz[a, b]*(i[a] @ i[b])
            for site, op in zip(sites, (i, j)):
                h += .001*site.a_mhz[a, b]*(s[a] @ op[b])
    n, p = np.array([1., -3., 2.])/np.sqrt(14.), np.array([2., 3., -1.])/np.sqrt(14.)
    field, t = .083, 1.8
    electronic = np.einsum('ab,bij->aij', g, s)
    nuclear = [-site.g_n*MU_N*np.array(op) for site, op in zip(sites, (i, j))]
    total = electronic+sum(nuclear)
    k = cw.MUB_GHZ*np.einsum('x,xab->ab', n, total)
    e, u = np.linalg.eigh(h+field*k)
    assert_allclose(system.model.levels(field*n)*cw.GHZ_PER_CM,
                    e-np.linalg.eigvalsh(h)[0], atol=1.e-13, rtol=0.)
    for probe, vector in [(None, total), (system.electron, electronic),
                          (system.nuclear[0], nuclear[0]), (system.nuclear[1], nuclear[1])]:
        sticks = cw.lines(system.model, field, t, drive=probe, orientation=n, polarization=p)
        pop = softmax(-e/(cw.KB_GHZ*t))
        left, right = np.triu_indices(len(e), 1)
        true = abs(u.conj().T @ np.einsum('x,xab->ab', p, vector) @ u)**2
        assert_allclose(sticks.frequency_ghz, e[right]-e[left], atol=1.e-13, rtol=0.)
        assert_allclose(sticks.population_difference, pop[left]-pop[right], atol=1.e-15, rtol=0.)
        assert_allclose(sticks.strength_mu_b2, true[left, right], atol=1.e-10*true.max(), rtol=0.)


def test_rotation_covariance_with_improper_lab_frame():
    g, d, sites = independent_system()
    r = -Rotation.random(random_state=143).as_matrix()
    b, p = np.array([.1, -.7, .3]), np.array([.81, .35, -.2])
    def sample(r):
        def tensor(a):
            return r @ a @ r.T if a is not None else None
        rotated = [hf.Nucleus(n.spin, n.g_n, tensor(n.a_mhz), tensor(n.q_mhz)) for n in sites]
        h = hf.from_tensors(1., rotated, g=tensor(g), d_cm=tensor(d))
        axial = np.linalg.det(r)*r
        return cw.lines(h.model, -.257, 20., orientation=axial@b, polarization=axial@p)
    ref, actual = sample(np.eye(3)), sample(r)
    assert_allclose(actual.frequency_ghz, ref.frequency_ghz, atol=4.e-14, rtol=0.)
    assert_allclose(actual.strength_mu_b2, ref.strength_mu_b2, atol=1.e-10, rtol=0.)


def test_nuclear_sweep_derivative_and_modulation():
    s = bench.nv_center()
    b, f = .0509, np.array([.00263, .00479, .00510])
    opt = dict(hwhm_ghz=.000025, drive=s.nuclear[0], orientation=Z)
    h = 2.e-7
    def response(x):
        return cw.spectrum(s.model, x, f, 2.5, **opt)
    r = response(b)
    numeric = (response(b+h).absorption-response(b-h).absorption)/(2*h)
    assert np.all(r.absorption > 0.)
    assert_allclose(numeric, r.field_derivative, rtol=3.e-5)
    for mod in (0., h):
        actual = cw.first_harmonic(s.model, b, f, 2.5, modulation_t=mod, **opt)
        assert_allclose(actual, r.field_derivative, rtol=3.e-5)
    assert_allclose(cw.spectrum(s.model, b, f, 2.5, hwhm_ghz=.000025, orientation=Z,
                                drive=np.zeros_like(s.electron)).absorption, 0.)


def test_operator_form_in_arbitrary_electronic_basis():
    g, d, sites = independent_system()
    s = np.array(ONE)
    e, v = np.linalg.eigh(np.einsum('ij,iab,jbc->ac', d, s, s))
    v = v*np.exp(1j*np.array([.24, .64, -.5]))[None, :]
    spin = v.conj().T @ s @ v
    model = aniso.SpinOrbitModel(e, spin, np.einsum('ij,jab->iab', g-aniso.GE*np.eye(3), spin))
    ops = [hf.Nucleus(n.spin, n.g_n, np.einsum('ij,iab->jab', n.a_mhz, spin), n.q_mhz)
           for n in sites]
    full = hf.from_states(model, iter(ops))
    reference = hf.from_tensors(1., iter(sites), g=g, d_cm=d)
    for a, b in [(full.electron, reference.electron), (full.nuclear[0], reference.nuclear[0])]:
        def lines(system, drive):
            return cw.lines(system.model, .17, 3.4, orientation=[.4, .7, .6], drive=drive)
        r = lines(full, a)
        check = lines(reference, b)
        assert_allclose(r.frequency_ghz, check.frequency_ghz, rtol=0., atol=2.e-14)
        assert_allclose(r.strength_mu_b2, check.strength_mu_b2, rtol=0.,
                        atol=2.e-10*check.strength_mu_b2.max())


def test_cas_hydroxyl_doublet_against_direct_operators():
    """The Kramers tensor uses I.A.S, with the opposite index order."""
    from pyscf import gto, scf
    from electrolites.cas_magnetic import CASReference
    from electrolites.kramers import hyperfine_integrals, kramers_tensors, spin_operator

    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-11)
    r = CASReference(mf, 4, 5, {.5: 3, 1.5: 1}).interaction('cas')
    km = kramers_tensors(r, 0, atoms=[1])
    gn = km.isotopes[1][1]
    reference = hf.from_tensors(.5, [hf.Nucleus(.5, gn, km.hyperfine[1].matrix.T)], g=km.g.matrix)
    pso, dip, fc = hyperfine_integrals(mol, 1, r.active)
    field = dip+np.einsum('kl,pq->klpq', np.eye(3), fc)*(8*np.pi/3)
    unit = gn*nist.ALPHA**2*.5*nist.E_MASS/nist.PROTON_MASS*nist.HARTREE2J/nist.PLANCK*1.e-6
    op = unit*(r.one_body(-1j*pso)+.5*nist.G_ELECTRON*r.transform(spin_operator(r, field)))
    m = aniso.SpinOrbitModel.from_qdpt(r)
    doublet = hf.from_states(m.truncated(2), [hf.Nucleus(.5, gn, op[:, :2, :2])])
    all_states = hf.from_states(m, [hf.Nucleus(.5, gn, op)])
    assert len(all_states.model.energies_cm) == 2*len(m.energies_cm)
    for b in [.31, 2.5]:
        def lines(system):
            return cw.lines(system.model, b, 2.3, orientation=[.7, -.8, 1.])
        r1, r2 = lines(doublet), lines(reference)
        assert_allclose(r1.frequency_ghz, r2.frequency_ghz, rtol=0., atol=2.e-8)
        assert_allclose(r1.strength_mu_b2, r2.strength_mu_b2, rtol=0., atol=2.e-8)
        extended = lines(all_states)
        assert np.max(abs(extended.frequency_ghz[extended.final < 4]-r1.frequency_ghz)) > 1.e-7


@pytest.fixture(scope='module')
def rows():
    return json.loads(bench.DATA.read_text())


def test_native_termination_and_component_switches(rows):
    assert set(rows) == set(bench.CASES)
    assert all(x['status'] == 0 for x in rows.values())
    assert [k for k, v in rows.items() if not v.get('soc_converged_marker', True)] == ['nhrot']
    assert rows['nhrot']['soc_iteration'] == 127 and rows['nhrot']['soc_last'] > 1.e-8
    with pytest.raises(ValueError, match='convergence'):
        bench.system(rows['nhrot'])
    assert rows['nhrot']['input'].replace('1e-8', '1e-6') == rows['nh_rot']['input']
    checks = dict(bench.native(rows))
    for k, values in checks.items():
        assert values['trace'] < 1.e-12
        assert values.get('Q', 0.) < 2.4e-6
        assert values.get('rescaled', 0.) < 5.e-14
    for k in ('nh', 'nh2'):
        on, off, selective, reverse = (rows[k+suffix] for suffix in ('', '_off', '_n', '_nucorb'))
        n = len(on['A'])
        assert on['input'].replace(', aorb', '') == off['input']
        assert on['input'].replace('all H {aiso, adip, aorb}', 'all H {aiso, adip}') == selective['input']
        assert reverse['input'].replace(' AvoidSOC0Resp true\n', '') == on['input']
        assert on['method'] == 'SOC0' and reverse['method'] == 'NucOrb'
        assert (on['count'], off['count'], selective['count'], reverse['count']) == (n, 0, 1, n)
        assert on['orb'] == off['orb'] == selective['orb'] == [False]*n
        assert reverse['orb'] == [True]*n
        assert np.all(np.abs(on['ORB']) > .02)
        only, rev_only = (rows[k+suffix] for suffix in ('-only', '_nucorb-only'))
        assert on['input'].replace('aiso, adip, aorb', 'aorb') == only['input']
        assert reverse['input'].replace('aiso, adip, aorb', 'aorb') == rev_only['input']
        assert only['orb'] == [False]*n and rev_only['orb'] == [True]*n
        assert checks[k]['only_orbital'] < 1.e-12
        assert checks[k]['reverse_only'] < 2.1e-9
        assert checks[k]['soc0_vs_nucorb'] < 2.1e-9
        assert checks[k]['off'] > .1 and checks[k]['N_only'] < 1.e-12
        assert checks[k]['orbital_sum'] < 5.e-5


def test_isotope_spin_prefactor_and_efg_controls(rows):
    original, labeled, explicit = [rows[k] for k in ('h', 'h2', 'h2_fixed')]
    assert original['input'].replace('aiso}', 'aiso, ist=2}') == labeled['input']
    assert labeled['input'].replace('ist=2}', 'ist=2, III=1.0, PPP=81.9033932688}') == explicit['input']
    assert [r['isotope'][0] for r in (original, labeled, explicit)] == [1, 2, 2]
    assert [r['I'][0] for r in (original, labeled, explicit)] == [.5, .5, 1.]
    assert original['prefactor'] == labeled['prefactor'] and original['A'] == labeled['A']
    assert_allclose(original['aiso'], [1201.2843], atol=5.e-5, rtol=0.)
    assert_allclose(explicit['aiso'], [184.4045], atol=5.e-5, rtol=0.)
    for row, gn, gap, sizes in ((labeled, bench.GN[1], 1201.2843, [1, 3]),
                                 (explicit, bench.GN[2], 276.6067, [2, 4])):
        atom = hf.from_tensors(.5, [hf.Nucleus(row['I'][0], gn, row['A'][0])])
        sticks = cw.lines(atom.model, 0., 1., orientation=Z)
        assert_allclose(sticks.frequency_ghz*1000, [gap], atol=5.e-5, rtol=0.)
        assert_array_equal(sticks.sizes, [sizes])
    for k in ('nh', 'nh2'):
        base, iso, labels, fixed = [rows[k+s] for s in ('-base', '-iso', '-labels', '-manual')]
        def strip(text):
            return text.replace(', ist=15', '').replace(', ist=2', '')
        assert strip(iso['input']) == base['input'] and strip(labels['input']) == rows[k]['input']
        assert labels['isotope'] == iso['isotope'] == fixed['isotope'] == [15]+[2]*(len(iso['I'])-1)
        for key in ('A', 'I', 'prefactor'):
            assert iso[key] == base[key] == labels[key] == rows[k][key]
        assert labels['efg'][0]['isotope'] == 15
        for key in ('I', 'q', 'cq', 'V'):
            assert labels['efg'][0][key] == rows[k]['efg'][0][key]
        assert labels['efg'][0]['q'] == .02044 and labels['efg'][0]['I'] == 1.
        assert fixed['I'] == [.5]+[1.]*(len(fixed['I'])-1)
        assert fixed['prefactor'][0] < 0 and fixed['aiso'][0] < 0
        assert_allclose(np.array(fixed['prefactor'])/original['prefactor'][0],
                        [bench.GN[m]/bench.GN[1] for m in fixed['isotope']], rtol=1.e-11)
        for bad in (labels, iso, base):
            with pytest.raises(ValueError, match='isotope|spin'):
                bench.system(bad)
        bench.system(fixed)
    assert rows['nh-reversed']['A'] == rows['nh-iso']['A'] == rows['nh-spin']['A']
    assert rows['nh-spin']['I'] == rows['nh-manual']['I']
    assert rows['nh-pref']['I'] == rows['nh-iso']['I']
    assert rows['nh-pref']['A'] == rows['nh-manual']['A']
    q, doubled = [rows[k]['efg'][0] for k in ('nh', 'nh-qqq')]
    assert doubled['V'] == q['V'] and doubled['q'] == 2*q['q']
    assert abs(doubled['cq']-2*q['cq']) < 1.1e-6
    zero = rows['nh-quad-zero']['efg'][0]
    assert zero['q'] == 0. and zero['I'] == .5 and 'cq' not in zero


def test_cage_hydrogen_and_seven_nv_measurements():
    fields = bench.hydrogen()
    assert_allclose(np.diff(fields)*1000, 50.7, atol=.05, rtol=0.)
    errors = list(bench.nv_measurements())
    assert max(bench._max(raw) for _, raw, _, _ in errors) < 244.
    calibrated = np.array([res for _, _, _, res in errors])
    assert_allclose(calibrated[:, 0], 0., rtol=0., atol=3.e-5)
    assert bench._max(calibrated[1, 1:]) < 1.84
    assert bench._max(calibrated[[0, 2, 3, 4], 1:]) < 29.13
    assert 220 < bench._max(calibrated[5:, 1:]) < 221.
    stripped = bench.nv_frequencies(bench.nv_center(False), errors[1][2])
    assert bench._max(stripped-bench.NV_HZ[1]) > 4000.


@pytest.mark.parametrize('spin,sites,options', [
    (.25, [hf.Nucleus(.5, 1., 1.)], {}), (1., [], {}), (1., [hf.Nucleus(0., 1., 1.)], {}),
    (1., [hf.Nucleus(.5, np.nan, 1.)], {}), (1., [hf.Nucleus(.5, 1., 1j)], {}),
    (.5, [hf.Nucleus(.5, 1., 1.)], dict(g=[1., 2.])),
    (.5, [hf.Nucleus(.5, 1., 1.)], dict(d_cm=[0., 0., 1.])),
    (1., [hf.Nucleus(.5, 1., 1., [0., 1., 2.])], {}),
    (1., [hf.Nucleus(1., 1., 1., np.triu(np.ones((3, 3))))], {}),
    (1., [hf.Nucleus(.5, 1., 1.)]*10, {}), (1., [hf.Nucleus(.5, 1., 1.)], dict(max_states=5)),
])
def test_invalid_tensor_or_basis(spin, sites, options):
    with pytest.raises(ValueError):
        hf.from_tensors(spin, sites, **options)


def test_invalid_axes_and_operators():
    for args in ((.5, 1.), (1., 1., 1.1), (1., 1., -.1), (1., np.inf)):
        with pytest.raises(ValueError):
            hf.quadrupole(*args)
    with pytest.raises(ValueError):
        hf.quadrupole(1., 1., axes=2*np.eye(3))
    m = aniso.SpinOrbitModel([0., 0.], HALF, np.zeros_like(HALF))
    for a in (np.ones((3, 3)), 1j*HALF):
        with pytest.raises(ValueError):
            hf.from_states(m, [hf.Nucleus(.5, 1., a)])
        with pytest.raises(ValueError):
            cw.lines(m, 1., 3., orientation=X, drive=a)
        with pytest.raises(ValueError):
            cw.spectrum(m, 1., 3., 2., hwhm_ghz=.01, drive=a)
