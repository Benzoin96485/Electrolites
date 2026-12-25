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
