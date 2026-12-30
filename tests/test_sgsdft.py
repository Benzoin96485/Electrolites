"""SGS-DFT X-ray lines: exact atoms, sum rules, invariances and RIXS sums."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import sgsdft

H2S = 'S 0.1 0.2 0.3; H 0.9 -0.5 1.1; H -0.9 -0.4 0.9'
STRENGTHS = ('f_length', 'f_velocity', 'f_magnetic', 'f_quadrupole_length',
             'f_combined_velocity', 'f_adjusted', 'f_second_length', 'f_second_velocity')


@pytest.fixture(scope='module')
def radical():
    mol = gto.M(atom=H2S, basis='6-31g', charge=1, spin=1, verbose=0)
    mf = dft.UKS(mol, xc='pbe0').set(conv_tol=1e-11, conv_tol_grad=1e-7).run()
    assert mf.converged and abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max() < 1e-6
    return mf


@pytest.fixture(scope='module')
def closed():
    mol = gto.M(atom='Cl 0 0 0; H .3 .8 .95', basis='6-31g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)


def _hydrogenic(z):
    """Two independent electrons at a bare nucleus."""
    exps = z*z*.01*1.8**np.arange(24)
    mol = gto.M(atom=[[z, (0, 0, 0)]], charge=z-2, verbose=0,
                basis=[[ell, [float(a), 1.]] for ell in (0, 1) for a in exps])
    mf = scf.RHF(mol)
    mf.get_veff = lambda mol=None, dm=None, *a, **k: np.zeros((mol or mf.mol, dm)[1].shape)
    mf.max_cycle = 5
    return mf.run()


def test_hydrogenic_lyman_and_spin_orbit_doublet():
    z = 10
    mf = _hydrogenic(z)
    r = sgsdft.analyze(mf, [0])['xas']
    two_p = abs(r['energy']-.375*z*z) < .01
    # Exact 1s -> 2p strength 0.416197 per electron.
    assert abs(r['f_length'][two_p].sum()-2*2**13/3**9) < 2e-4
    assert abs(r['f_velocity'][two_p].sum()-2*2**13/3**9) < 2e-4
    # A weak coupling isolates the first order of the singular operator.
    x = sgsdft.spin_orbit(mf, [0, 1], method='1e', soc_scale=.01)['xas']
    line = (abs(x['energy']-.375*z*z) < .01) & (x['f_length'] > 1e-3)
    e, f = x['energy'][line], x['f_length'][line]
    low = e < e.mean()
    # First-order splitting alpha^2 Z^4/32 and a 1:2 intensity ratio.
    split = e[~low].mean()-e[low].mean()
    assert abs(split/(.01*nist.ALPHA**2*z**4/32)-1) < 5e-3
    assert abs(f[~low].sum()/f[low].sum()-2) < 1e-2


def test_soc_levels_match_two_component_integrals(radical):
    """sigma.p V sigma.p in the spinor basis contains the same operator."""
    mol = radical.mol
    x = sgsdft.spin_orbit(radical, [0, 1], method='1e', xas=False)
    ca, cb = mol.sph2spinor_coeff()
    s = mol.intor_symmetric('int1e_ovlp')
    f = radical.get_fock()
    soc = mol.intor('int1e_spnucsp_spinor')-mol.intor('int1e_pnucp_spinor')
    h = ca.conj().T @ f[0] @ ca+cb.conj().T @ f[1] @ cb+nist.ALPHA**2/4*soc
    m = ca.conj().T @ s @ ca+cb.conj().T @ s @ cb
    from scipy.linalg import eigh
    assert abs(eigh(h, m, eigvals_only=True)-x['orbital_energy']).max() < 1e-6


@pytest.mark.parametrize('soc', (False, True))
def test_orbital_sum_and_origin(radical, soc):
    def lines(origin):
        kw = dict(origin=origin, multipoles=True)
        if soc:
            return sgsdft.spin_orbit(radical, [0, 1], **kw)
        return sgsdft.analyze(radical, ([0], [0]), **kw)
    a, b = lines((0, 0, 0)), lines((.7, -.9, .6))
    for kind in ('xes', 'xas'):
        for key in ('f_length', 'f_velocity', 'f_adjusted', 'f_second_velocity'):
            assert abs(a[kind][key]-b[kind][key]).max() < 1e-10, key
        assert abs(a[kind]['f_combined_length']-b[kind]['f_combined_length']).max() > 1e-6
    # Filled and empty orbitals together resolve <i|r S^-1 r|i>.
    mol = radical.mol
    r = mol.intor('int1e_r')
    op = np.einsum('xij,jk,xkl->il', r, np.linalg.inv(mol.intor('int1e_ovlp')), r)
    if soc:
        v = a['vectors'][:, 0]
        n = len(v)//2
        c = [radical.mo_coeff[0] @ v[:n], radical.mo_coeff[1] @ v[n:]]
    else:
        c = [radical.mo_coeff[0][:, 0]]
    exact = sum((x.conj() @ op @ x).real for x in c)
    total = np.sum(abs(sum(np.einsum('i,xij,j->x', x.conj(), r, x) for x in c))**2)
    for kind in ('xes', 'xas'):
        x = a[kind]
        keep = (x['core'] == 0) & (soc or x['spin'] == 0)
        total += (abs(x['dipole'][keep])**2).sum()
    assert abs(total-exact) < 1e-9


def test_zero_soc_and_restricted_limits(radical, closed):
    kw = dict(multipoles=True, semiclassical=True, angular_points=26)
    a = sgsdft.analyze(radical, ([0], [0]), **kw)
    b = sgsdft.spin_orbit(radical, [0, 1], soc_scale=0., **kw)
    for kind in ('xes', 'xas'):
        x, y = a[kind], b[kind]
        assert set(np.round(x['energy'], 9)) <= set(np.round(y['energy'], 9))
        for key in (*STRENGTHS, 'f_semiclassical'):
            assert abs(x[key].sum()-y[key].sum()) < 1e-10, key
    # A closed shell has equal alpha and beta lines and matches UHF.
    r = sgsdft.analyze(closed, [0], multipoles=True)
    u = sgsdft.analyze(closed.to_uhf(), ([0], [0]), multipoles=True)
    assert r['xes']['f_length'][::2] == pytest.approx(r['xes']['f_length'][1::2], abs=1e-14)
    for key in STRENGTHS:
        assert abs(r['xas'][key].sum()-u['xas'][key].sum()) < 1e-12


def test_soc_invariance_to_rotation_and_level_basis(closed):
    """Summed Kramers pairs do not depend on the frame or eigenvectors."""
    from scipy.spatial.transform import Rotation
    mol = closed.mol
    rot = Rotation.from_rotvec((.4, -.7, 1.1)).as_matrix()
    other = scf.RHF(mol.set_geom_(mol.atom_coords() @ rot.T, unit='Bohr', inplace=False))
    other.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    kw = dict(multipoles=True, semiclassical=True)
    a, b = (sgsdft.spin_orbit(m, [0, 1], xas=False, **kw)['xes'] for m in (closed, other))
    assert abs(a['energy']-b['energy']).max() < 1e-7
    for key in (*STRENGTHS, 'f_semiclassical', 'R_velocity'):
        # Two core and two donor spinors share each energy.
        x, y = (r[key][4*np.arange(len(r[key])//4)[:, None]+np.arange(4)].sum(1) for r in (a, b))
        assert abs(x-y).max() < 1e-7, key


def test_second_order_approaches_plane_wave(closed):
    x = sgsdft.spin_orbit(closed, [0, 1], xas=False, multipoles=True, semiclassical=True)['xes']
    error = abs(x['f_second_velocity']-x['f_semiclassical'])
    assert error.max() < .05*abs(x['f_velocity']-x['f_semiclassical']).max()


def test_rixs_sums_over_states(radical):
    x = sgsdft.spin_orbit(radical, [0, 1], donors=range(4, 10))
    grid, loss, gamma, width = np.linspace(2392, 2402, 4), np.linspace(150, 162, 5), .6, .9
    out = sgsdft.rixs(x, grid, loss, gamma_ev=gamma, fwhm_ev=width)
    ev = nist.HARTREE2EV
    n = len(x['orbital_energy'])
    d = np.zeros((3, 2, n), dtype=complex)
    for lines in (x['xes'], x['xas']):
        d[:, lines['core'], lines['partner']] = lines['dipole'].T
    e = x['orbital_energy']
    w, y = grid[:, None]/ev, loss/ev
    total, direct = np.zeros((4, 5)), np.zeros((4, 5))
    for j in x['donors']:
        for a in x['acceptors']:
            final = width/ev/((e[a]-e[j]-y)**2+(.5*width/ev)**2)
            amp = [np.einsum('r,s->rs', d[:, i, j], d[:, i, a].conj())[..., None]
                   / (e[a]-e[i]-w[:, 0]-.5j*gamma/ev) for i in (0, 1)]
            total += (abs(amp[0]+amp[1])**2).sum((0, 1))[:, None]*final
            direct += sum((abs(q)**2).sum((0, 1))[:, None]*final for q in amp)
    factor = 8*np.pi/9*nist.ALPHA**4*w*(w-y)**3
    assert abs(out['total']/(total*factor)-1).max() < 1e-10
    assert abs(out['direct']/(direct*factor)-1).max() < 1e-10
    # Spin-free channels do not interfere for one core orbital per spin.
    x = sgsdft.analyze(radical, ([0], [0]))
    out = sgsdft.rixs(x, grid, loss, gamma_ev=gamma, fwhm_ev=width)
    assert abs(out['interference']).max() < 1e-12*out['total'].max()


def test_broadening_and_windows(radical):
    r = sgsdft.analyze(radical, ([0], []), donors=([2, 3, 4], []), acceptors=([9, 10], []))
    assert set(r['xes']['partner']) == {2, 3, 4} and set(r['xas']['partner']) == {9, 10}
    e = r['xes']['energy_ev']
    grid = np.linspace(e.min()-40, e.max()+40, 4001)
    f = sgsdft.spectrum(r['xes'], grid, fwhm_ev=2.)
    assert abs(np.trapezoid(f, grid)-r['xes']['f_length'].sum()) < 1e-10
    wide = np.linspace(e.min()-2000, e.max()+2000, 40001)
    s = np.trapezoid(sgsdft.cross_section(r['xes'], wide, gamma_ev=1.), wide)
    exact = 2*np.pi**2*nist.ALPHA*nist.HARTREE2EV*r['xes']['f_length'].sum()
    assert abs(s/exact-1) < 2e-3
    x = r['xes']
    assert np.allclose(x['rate'], 2*nist.ALPHA**3*x['energy']**2*x['f_length'], rtol=1e-12)


def test_rejects_invalid_input(radical, closed):
    for call, error in (
            (lambda: sgsdft.analyze(closed, []), ValueError),
            (lambda: sgsdft.analyze(closed, [12]), ValueError),
            (lambda: sgsdft.analyze(closed, [0, 0]), ValueError),
            (lambda: sgsdft.analyze(radical, [0]), ValueError),
            (lambda: sgsdft.analyze(closed, [0], donors=[12]), ValueError),
            (lambda: sgsdft.analyze(closed, [0], acceptors=[1]), ValueError),
            (lambda: sgsdft.spin_orbit(closed, [0, 1], soc_scale=-1), ValueError),
            (lambda: sgsdft.spin_orbit(closed, [0, 1], method='none'), ValueError),
            (lambda: sgsdft.analyze(scf.ROHF(radical.mol).run(), [0]), NotImplementedError),
            (lambda: sgsdft.analyze(scf.RHF(closed.mol), [0]), ValueError)):
        with pytest.raises(error):
            call()


def test_complex_rephasing(radical):
    """A phase change can move the *entire* velocity moment into Im."""
    r = sgsdft.spin_orbit(radical, [0, 1], donors=range(4, 10), multipoles=True,
                          semiclassical=True, angular_points=26)
    c, e, _, _ = sgsdft._reference(radical)
    angle = np.random.default_rng(271).uniform(-np.pi, np.pi, len(e))
    phase = np.exp(1j*angle)
    z = c @ (r['vectors']*phase)
    alt = sgsdft._spectra(radical, z, r['orbital_energy'], None,
                          (r['core'], r['donors'], r['acceptors']), True,
                          'charge', (True, True, 26))
    alt['spin_free'] = False
    for name in ('xes', 'xas'):
        a, b = r[name], alt[name]
        factor = phase[a['core']].conj()*phase[a['partner']]
        for key in ('dipole', 'velocity', 'angular_momentum'):
            np.testing.assert_allclose(b[key], a[key]*factor[:, None], atol=2.e-13)
        for key in (*STRENGTHS, 'f_semiclassical', 'f_quadrupole_velocity', 'rate'):
            if key in a:
                np.testing.assert_allclose(b[key], a[key], atol=1.e-13, rtol=1.e-10)
        np.testing.assert_allclose(b['f_combined_velocity']-b['f_magnetic']
                                   - b['f_quadrupole_velocity'], b['f_velocity'], atol=1.e-15)
        real_only = 2/3*(b['velocity'].real**2).sum(axis=1)/b['energy']
        assert abs(real_only-b['f_velocity']).max() > 1.e-7
    opts = dict(incident_ev=[2394., 2398.], loss_ev=[151., 158.], gamma_ev=.6, fwhm_ev=.8)
    a, b = (sgsdft.rixs(x, **opts) for x in (r, alt))
    for key in ('total', 'direct', 'interference'):
        np.testing.assert_allclose(b[key], a[key], atol=1.e-13*a['total'].max(), rtol=1.e-10)


def test_core_width_order_and_collision():
    # Exactly coincident poles for different hole/spectator pairs can
    # carry different core lifetimes. Both widths belong to their holes.
    lines = dict(core=np.array([0, 1]), dipole=np.eye(3)[:2])
    r = dict(core=np.array([1, 0]), donors=np.array([2]), acceptors=np.array([3, 4]),
             orbital_energy=np.array([-5., -4., -1., 0., 1.]), spin_free=False,
             xas=dict(lines, partner=np.array([3, 4])),
             xes=dict(lines, partner=np.array([2, 2])), backend='cpu')
    opts = dict(incident_ev=[5*nist.HARTREE2EV], loss_ev=[27., 54.], fwhm_ev=1.)
    a = sgsdft.rixs(r, gamma_ev=[.3, .6], **opts)['total']
    b = sgsdft.rixs(dict(r, core=r['core'][::-1]), gamma_ev=[.6, .3], **opts)['total']
    np.testing.assert_allclose(a, b, atol=0., rtol=1.e-14)
    assert not np.allclose(a, sgsdft.rixs(r, gamma_ev=[.6, .3], **opts)['total'],
                           atol=0., rtol=1.e-3)
    r['orbital_energy'][1] = -5.
    with pytest.raises(ValueError, match='degenerate'):
        sgsdft.rixs(r, gamma_ev=[.6, .3], **opts)


@pytest.mark.parametrize('axis', ['loss_ev', 'emission_ev'])
@pytest.mark.parametrize('soc', [False, True])
@pytest.mark.parametrize('width_axis', ['loss', 'emission'])
def test_gaussian_direct_map(radical, axis, soc, width_axis):
    if soc:
        result = sgsdft.spin_orbit(radical, [0, 1], donors=range(4, 8))
    else:
        result = sgsdft.analyze(radical, ([0], [0]), donors=([2, 3], [2, 3]))
    x = np.linspace(2390., 2416., 15)
    y = np.linspace(144., 181., 20) if axis == 'loss_ev' else np.linspace(2237., 2246., 21)
    opts = dict(incident_fwhm_ev=3.2, final_fwhm_ev=1.7, width_axis=width_axis, **{axis: y})
    data = sgsdft.gaussian_rixs(result, x, block_size=3, **opts)
    ref = np.zeros_like(data['density'])
    for i, a in enumerate(result['xas']['energy_ev']):
        for j, d in enumerate(result['xes']['energy_ev']):
            t, b = result['xas'], result['xes']
            if t['core'][i] != b['core'][j] or (not soc and t['spin'][i] != b['spin'][j]):
                continue
            mu = np.vdot(t['dipole'][i], t['dipole'][i]).real
            nu = np.vdot(b['dipole'][j], b['dipole'][j]).real
            center = a-d if width_axis == 'loss' else d
            vertical = y if axis == width_axis+'_ev' else x[:, None]-y
            exponent = ((x[:, None]-a)/3.2)**2 + ((vertical-center)/1.7)**2
            ref += mu*nu*4*np.log(2.)/(np.pi*3.2*1.7)*np.exp(-4*np.log(2.)*exponent)
    assert ref.max() > 0
    np.testing.assert_allclose(data['density'], ref, atol=1.e-13*ref.max(), rtol=2.e-12)
    scatter = x[:, None]-y if axis == 'loss_ev' else y
    expected = ref*x[:, None]*scatter**3/nist.HARTREE2EV**4
    np.testing.assert_allclose(data['intensity'], expected, atol=1.e-13*expected.max(), rtol=2.e-12)
    with pytest.raises(ValueError):
        sgsdft.gaussian_rixs(result, x, **dict(opts, final_fwhm_ev=np.inf))


def test_gaussian_single_pole():
    # The final state is 1 Eh above the reference. Integrating over
    # both energies recovers the product of the two squared dipoles.
    line = dict(core=np.array([0]))
    r = dict(core=np.array([0]), donors=np.array([1]), acceptors=np.array([2]),
             orbital_energy=np.array([-5., -1., 0.]), spin_free=False, backend='cpu',
             xas=dict(line, partner=np.array([2]), dipole=np.array([[1., 2.j, 0.]])),
             xes=dict(line, partner=np.array([1]), dipole=np.array([[0., 3., 4.]])))
    delta = np.linspace(-9, 9, 301)
    x, y = delta+5*nist.HARTREE2EV, delta+nist.HARTREE2EV
    out = sgsdft.gaussian_rixs(r, x, y, incident_fwhm_ev=2., final_fwhm_ev=1.)
    np.testing.assert_allclose(np.trapezoid(np.trapezoid(out['density'], y), x), 125.)
    clipped = sgsdft.gaussian_rixs(r, x, [150.], incident_fwhm_ev=2., final_fwhm_ev=200.)
    assert clipped['density'].min() > 0 and clipped['intensity'].max() == 0

def test_orbital_and_scalar_guards(closed, radical):
    for key, val in (('mo_energy', closed.mo_energy[:-1]),
                     ('mo_coeff', closed.mo_coeff[:-1]),
                     ('mo_occ', np.zeros_like(closed.mo_occ)),
                     ('mo_energy', 1j*closed.mo_energy),
                     ('mo_energy', np.full_like(closed.mo_energy, np.nan))):
        bad = closed.copy()
        setattr(bad, key, val)
        with pytest.raises(ValueError):
            sgsdft.analyze(bad, [0])
    for core in (None, 1, [1, 2]):
        with pytest.raises(ValueError):
            sgsdft.analyze(radical, core)
    for kwargs in (dict(method='zeff'), dict(zeff=[1, 1]), dict(method='bad', soc_scale=0)):
        with pytest.raises(ValueError):
            sgsdft.spin_orbit(closed, [0, 1], **kwargs)
    a = sgsdft.spin_orbit(closed, [0, 1], method='zeff', zeff=closed.mol.atom_charges())
    b = sgsdft.spin_orbit(closed, [0, 1], method='1e')
    np.testing.assert_allclose(a['orbital_energy'], b['orbital_energy'], atol=1.e-12)
    for width in (np.nan, np.inf, -1, [1.], True, 1+1j):
        with pytest.raises(ValueError):
            sgsdft.cross_section(b['xes'], [2500.], gamma_ev=width)
    with pytest.raises(ValueError):
        sgsdft.cross_section(b['xes'], np.array([2500.+1j]), gamma_ev=.5)

def test_gpu_matches_cpu(radical):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs a GPU')
    from gpu4pyscf import dft as gdft
    gpu = gdft.UKS(radical.mol, xc='pbe0').set(conv_tol=1e-11, conv_tol_grad=1e-7).run()
    kw = dict(multipoles=True, semiclassical=True, angular_points=26)
    a, b = (sgsdft.spin_orbit(m, [0, 1], donors=range(4, 10), **kw) for m in (gpu, radical))
    assert a['backend'] == 'gpu' and b['backend'] == 'cpu'
    for kind in ('xes', 'xas'):
        assert abs(a[kind]['energy']-b[kind]['energy']).max() < 1e-6
        for key in (*STRENGTHS, 'f_semiclassical'):
            assert abs(a[kind][key]-b[kind][key]).max() < 1e-6, key
    grid, loss = np.linspace(2392, 2402, 4), np.linspace(150, 162, 5)
    x, y = (sgsdft.rixs(r, grid, loss, gamma_ev=.6, fwhm_ev=.9) for r in (a, b))
    assert x['backend'] == 'gpu'
    assert abs(x['total']-y['total']).max() < 1e-4*y['total'].max()
    for axis in ('loss_ev', 'emission_ev'):
        yaxis = loss if axis == 'loss_ev' else grid.mean()-loss
        opts = dict(incident_fwhm_ev=2., final_fwhm_ev=1., block_size=7, **{axis: yaxis})
        x, y = (sgsdft.gaussian_rixs(a, grid, device=device, **opts) for device in ('gpu', 'cpu'))
        assert x['backend'] == 'gpu' and y['backend'] == 'cpu'
        np.testing.assert_allclose(x['intensity'], y['intensity'], atol=1.e-20, rtol=2.e-12)
