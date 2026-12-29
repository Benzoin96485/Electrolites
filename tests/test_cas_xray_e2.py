"""Cartesian electric moments and one-photon CAS/RAS spectra."""
import numpy as np
import pytest
from pyscf import fci, gto, scf
from pyscf.data.nist import ALPHA

from electrolites import cas_xray as cx


@pytest.fixture(scope='module')
def nh2():
    mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H .06 -.803 .617', spin=1, basis='6-31g',
                verbose=0)
    return scf.ROHF(mol).run(conv_tol=1.e-12)


def _states(mf, *, ionized=False, space='ras', **kwargs):
    roots = {0.: None, 1.: None} if ionized else {.5: None, 1.5: None}
    return cx.states(mf, 0, range(2, 6), 5, roots, ionized=ionized, space=space, **kwargs)


def _translate_ket(mol):
    """Velocity moments from displacing all ket AOs. No gradient integrals."""
    h = .00002
    v, q = [], []
    for s in h*np.eye(3):
        def displaced(x):
            other = mol.copy()
            other.set_geom_(mol.atom_coords()+x, unit='Bohr')
            return (gto.intor_cross('int1e_ovlp', mol, other),
                    gto.intor_cross('int1e_r', mol, other, comp=3))

        (sp, rp), (sm, rm) = displaced(s), displaced(-s)
        v.append((sp-sm)/(2*h))
        q.append((rp-rm)/(2*h))
    q = np.array(q)+np.swapaxes(q, 0, 1)
    return np.array(v), .5*(q-q.swapaxes(-1, -2))


@pytest.mark.parametrize('space', ['cvs', 'ras', 'cas'])
def test_soc_operators_by_explicit_transition_densities(nh2, space):
    m = _states(nh2, space=space)
    r = cx.couple(m, quadrupole=True, velocity=True, origin='edge')
    np.testing.assert_array_equal(r['origin'], [0., 0., 0.])
    mol = m.mol
    v, w = _translate_ket(mol)
    q = mol.intor('int1e_rr', comp=9).reshape(3, 3, mol.nao, mol.nao)
    fixed = np.einsum('i,ix,iy->xy', mol.atom_charges(), mol.atom_coords(), mol.atom_coords())
    inactive = m.mo[:, :m.sizes[0]]
    fixed -= 2*np.einsum('xyab,ak,bk->xy', q, inactive, inactive)
    # Back-transform to SOC basis labels. For spin scalars, only states
    # of the same S and Ms couple. Check all roots in each M=S block.
    u = r['vectors']
    moments = [u @ r[key] @ u.conj().T
               for key in ('quadrupoles', 'velocities', 'velocity_quadrupoles')]
    for spin, sec in m.sectors.items():
        ci = sec['ci']
        idx = np.array([k for k, (_, s, z) in enumerate(r['labels']) if s == z == spin])
        others = np.setdiff1d(np.arange(len(u)), idx)
        for a in moments:
            assert abs(a[..., idx[:, None], others]).max() < 1.e-11
        for i, bra in zip(idx, ci):
            for j, ket in zip(idx, ci):
                t = fci.direct_spin1.trans_rdm1(bra, ket, m.norb, sec['nelec'])
                t = m.active @ t @ m.active.T
                ref = (-np.einsum('xyab,ba->xy', q, t)+fixed*(i == j),
                       np.einsum('xab,ba->x', v, t), np.einsum('xyab,ba->xy', w, t))
                for a, b in zip(moments, ref):
                    np.testing.assert_allclose(a[..., i, j], b, atol=5.e-8, rtol=1.e-8)


@pytest.mark.parametrize('ionized', [False, True])
def test_moving_the_origin(nh2, ionized):
    m = _states(nh2, ionized=ionized)
    a = cx.couple(m, quadrupole=True, velocity=True, origin='mass')
    s = np.array([.5, -.25, .75])
    b = cx.couple(m, quadrupole=True, velocity=True, origin=a['origin']+s)
    n = len(a['energies'])
    charge = m.mol.charge+int(ionized)
    for d, q, c in (('dipoles', 'quadrupoles', charge),
                    ('velocities', 'velocity_quadrupoles', 0)):
        delta = np.einsum('i,jab->ijab', s, a[d])
        want = a[q]-delta-delta.swapaxes(0, 1)+c*np.einsum('i,j,ab->ijab', s, s, np.eye(n))
        np.testing.assert_allclose(b[q], want, atol=5.e-12)
        np.testing.assert_allclose(b[d], a[d]-c*s[:, None, None]*np.eye(n), atol=5.e-12)
    assert np.max(abs(a['f_quadrupole_length']-b['f_quadrupole_length'])) > 1.e-10


def solid_angles():
    """Normalized weights. GL(3) in cosine, five equally spaced azimuths."""
    z, w = np.polynomial.legendre.leggauss(3)
    for az in 2*np.pi*np.arange(5)/5:
        for x, a in zip(z, w):
            r = np.sqrt(1-x*x)
            n = np.array([r*np.cos(az), r*np.sin(az), x])
            e = np.array([-np.sin(az), np.cos(az), 0.])
            yield a/10, n, np.stack([e, np.cross(n, e)])


@pytest.mark.parametrize('ionized', [False, True])
def test_polarization_sums(nh2, ionized):
    r = cx.couple(_states(nh2, ionized=ionized), quadrupole=True, velocity=True,
                  temperature=300., origin='charge')
    if ionized:
        r = cx.emission(r, populations=np.arange(1, 1+np.count_nonzero(r['core_hole'] > .5)))
        for key in ('quadrupole', 'electric'):
            want = (2*ALPHA**3*r['energy']**2)*r['f_'+key+'_length']
            np.testing.assert_allclose(r['rate_'+key], want, atol=1.e-22)
    assert np.isrealobj(r['f_velocity']) and np.all(r['f_velocity'] >= 0.)
    # Sum two circular channels independently for each direction.
    sums = {}
    for w, n, (e, t) in solid_angles():
        both = cx.polarized(r, n)
        channels = [cx.polarized(r, n, (e+sign*1j*t)/np.sqrt(2.)) for sign in (1, -1)]
        for k, v in both.items():
            if k.startswith('f_') or k.endswith('_per_sr'):
                scale = 1. if k.endswith('_per_sr') else .5
                np.testing.assert_allclose(v, scale*(channels[0][k]+channels[1][k]),
                                           rtol=1.e-11, atol=1.e-16)
                sums[k] = sums.get(k, 0.)+w*v
    for k, v in sums.items():
        if k == 'rate_interference_per_sr':
            assert abs(v).max() < 1.e-17
            continue
        if k.endswith('_per_sr'):
            np.testing.assert_allclose(4*np.pi*v, r[k[:-7]], atol=1.e-17, rtol=1.e-11)
        elif k.startswith('f_interference'):
            assert abs(v).max() < 1.e-16
        else:
            np.testing.assert_allclose(v, r[k], atol=1.e-16, rtol=1.e-11)


def test_xes_rate_area_and_analyzer(nh2):
    m = _states(nh2, ionized=True)
    r = cx.emission(cx.couple(m, quadrupole=True))
    a = cx.polarized(r, [0., 0., 1.], [1., 0., 0.])
    grid = np.linspace(r['energy_ev'].min()-5., r['energy_ev'].max()+5., 2001)
    for source, suffix in ((r, ''), (a, '_per_sr')):
        y = cx.spectrum(source, grid, model='electric', quantity='rate')
        np.testing.assert_allclose(y.sum()*(grid[1]-grid[0]),
                                   source['rate_electric'+suffix].sum(), rtol=1.e-10)
    with pytest.raises(ValueError, match='emission'):
        cx.spectrum(r, grid, quantity='rate', gauge='velocity')
    with pytest.raises(ValueError, match='quantity'):
        cx.spectrum(r, grid, quantity='probability')


def test_polarized_amplitude_and_spectrum(nh2):
    r = cx.couple(_states(nh2), quadrupole=True, velocity=True)
    n = np.array([0., 0., 1.])
    e = np.array([1., 1j, 0.])/np.sqrt(2.)
    a, b = cx.polarized(r, n, e), cx.polarized(r, -n, e)
    grid = np.linspace(395., 420., 100)
    for key, op in (('length', 'dipole'), ('velocity', 'velocity')):
        q = r['quadrupole_'+key]
        d = r[op]
        amp = np.einsum('na,a->n', d.conj(), e)
        amp += .5j*ALPHA*r['energy']*np.einsum('nab,a,b->n', q.conj(), e, n)
        scale = r['energy'] if key == 'length' else 1./r['energy']
        np.testing.assert_allclose(a['f_electric_'+key], 2*scale*abs(amp)**2*r['line_population'],
                                   atol=1.e-17)
        cross = a['f_interference_'+key]
        assert abs(cross).max() > 1.e-10
        np.testing.assert_allclose(cross, -b['f_interference_'+key], atol=1.e-19)
        full = cx.spectrum(a, grid, model='electric', gauge=key)
        assert full.max() > 1.e-5
        parts = sum(cx.spectrum(a, grid, model=k, gauge=key)
                    for k in ('dipole', 'quadrupole', 'interference'))
        np.testing.assert_allclose(full, parts, atol=1.e-17)


def test_spherical_k_edge():
    # 1s^2 -> 1s 3d at a d^0 centre. No dipole intensity. Unitarity
    # implies closure of the energy-reduced E2 sum over all SOC levels.
    mol = gto.M(atom='Ti', charge=4, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    m = cx.states(mf, 0, range(9, 14), 0, {0.: None, 1.: None}, space='ras')
    ref = cx.couple(m, quadrupole=True, velocity=True, soc_scale=0.)
    r = cx.couple(m, quadrupole=True, velocity=True)
    assert len(r['energy']) == 20
    assert r['f_length'].sum() < 1.e-18
    for gauge, power in (('length', 3), ('velocity', 1)):
        key = 'f_quadrupole_'+gauge
        assert r[key].sum() > 1.e-6
        np.testing.assert_allclose(sum(ref[key]/ref['energy']**power),
                                   sum(r[key]/r['energy']**power), rtol=1.e-11)
    xi = [4979.4, 4979.45]
    opts = dict(operators='E2', elastic=True, gamma_ev=.8, fwhm_ev=.1)
    a = cx.rixs(r, xi, [0.], **opts)
    assert np.all(a['total'] > 0)
    with pytest.raises(ValueError, match='final states'):
        cx.rixs(r, xi, [0.], operators='E2', gamma_ev=.8, fwhm_ev=.1)


def test_legacy_and_bad_options(nh2):
    m = _states(nh2)
    d = cx.couple(m)
    v = cx.couple(m, velocity=True)
    np.testing.assert_allclose(d['f_length'], v['f_length'])
    assert 'quadrupoles' not in v and 'velocities' not in d
    assert 'velocity' in cx.emission(v)
    for k in ('quadrupole', 'velocity'):
        with pytest.raises(ValueError, match=k):
            cx.couple(m, **{k: 'yes'})
    for origin in ([0., 1j, 2.], [0., 0., np.inf]):
        with pytest.raises(ValueError, match='origin'):
            cx.couple(m, origin=origin)
    with pytest.raises(ValueError, match='quadrupole'):
        cx.spectrum(d, [400.], model='quadrupole')
    with pytest.raises(ValueError, match='direction'):
        cx.polarized(d, [1., 1., 0.])
    with pytest.raises(ValueError, match='polarization'):
        cx.polarized(d, [1., 0., 0.], [1., 0., 0.])


def test_rigid_rotation_of_sample_and_beams(nh2):
    rotation, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(3, 3)))
    rotation *= np.linalg.det(rotation)
    n, e = np.eye(3)[2], np.array([1., 1j, 0.])/np.sqrt(2.)
    sample = nh2.mol.copy()
    sample.set_geom_(nh2.mol.atom_coords() @ rotation.T, unit='Bohr')
    values = []
    for mol, turn in ((nh2.mol, np.eye(3)), (sample, rotation)):
        mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
        r = cx.couple(_states(mf), origin='edge', quadrupole=True, velocity=True)
        x = np.linspace(395., 415., 41)
        sticks = cx.polarized(r, turn @ n, turn @ e)
        y = [cx.spectrum(sticks, x, model='quadrupole', gauge=g) for g in ('length', 'velocity')]
        kwargs = dict(gamma_ev=.3, fwhm_ev=.4, operators='E1+E2', directions=(turn @ n, turn[:, 0]),
                      polarization=(turn @ e, None))
        y.append(cx.rixs(r, x, np.linspace(1., 20., 21), **kwargs)['total'])
        values.append(y)
    for a, b in zip(*values):
        assert a.max() > 0. and np.max(abs(a-b)) < 1.e-5*a.max()
