"""Analytic curvature of an isodensity surface, before any orbital relaxation."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import drop, isodensity_hessian as iso

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
FIELDS = dict(coords='grid_coords', normals='norm_vec', exponent='charge_exp',
              switch='switch_fun', area='area', curvature='mean_curvature')


def test_spherical_volume():
    """A single normalized s primitive gives a sphere with known d²V/dN²."""
    a, n, rho0 = .8, 2., 2.e-3
    mol = gto.M(atom='He 1 2 3', unit='Bohr', basis={'He': [[0, [a, 1.]]]}, verbose=0)
    r = np.sqrt(np.log(n*(2*a/np.pi)**1.5/rho0)/(2*a))
    s = drop.for_molecule(mol, 50, method='ISODENSITY', dm=np.array([[n]]), rho0=rho0)
    response = iso.volume_derivatives(s)
    assert response['volume'] == pytest.approx(4*np.pi*r**3/3, rel=1.e-12)
    assert response['fock'][0, 0] == pytest.approx(np.pi*r/(a*n), rel=1.e-11)
    exact = np.pi*(1./(4.*a*r)-r)/(a*n**2)
    assert response['response'](np.ones((1, 1)))[0, 0] == pytest.approx(exact, rel=1.e-11)
    for name in ('gradient', 'hessian', 'fock1'):
        assert abs(response[name]).max() < 2.e-11
    assert response['multiple'] == 0
    with pytest.raises(MemoryError, match='memory'):
        iso.volume_derivatives(s, max_memory=1.e-5)
    with pytest.raises(ValueError, match='weight'):
        iso.surface_derivatives(s, area=np.ones(3))
    with pytest.raises(TypeError, match='isodensity'):
        iso.surface_derivatives(drop.for_molecule(mol, 50))
    with pytest.raises(NotImplementedError, match='real'):
        response['response'](np.full((1, 1), 2.j))


def joint(out, x, p):
    """Test both off-diagonal derivatives of a scalar function of R and P."""
    hv = np.einsum('abxy,by->ax', out['hessian'], x)+np.einsum('axij,ij->ax', out['fock1'], p)
    df = np.einsum('axij,ax->ij', out['fock1'], x)+out['response'](p)
    return np.r_[hv.ravel(), df.ravel()]


@pytest.mark.parametrize('scheme', ['DROP', 'ORCA7', 'MOIST2'])
@pytest.mark.parametrize('volume', [False, True])
def test_joint_hessian(scheme, volume):
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    rng = np.random.default_rng(88)
    dx = rng.normal(size=(3, 3))*.3
    p = rng.normal(size=dm.shape)*.05

    def build(delta):
        moved = mol.set_geom_(mol.atom_coords()+delta*dx, unit='Bohr', inplace=False)
        return drop.for_molecule(moved, 50, method='ISODENSITY', dm=dm+delta*p, scheme=scheme)

    s = build(0.)
    w = {k: rng.normal(size=s[v].shape) for k, v in FIELDS.items()}
    if volume:
        out = iso.volume_derivatives(s)
    else:
        out = iso.surface_derivatives(s, **w)
        i, j = np.tril_indices(mol.nao)
        packed = np.r_[dx.ravel(), (p[i, j]+p[j, i])/(1.+(i == j))]
        up, down = build(2.e-5), build(-2.e-5)
        for key, name in FIELDS.items():
            fd = (up[name]-down[name])/4.e-5
            np.testing.assert_allclose(out['jacobian'][key] @ packed, fd, rtol=1.e-6, atol=3.e-8)
    fock = out['response'](np.stack([p, p.T, p-p.T]))
    np.testing.assert_allclose(fock[1], fock[0])
    np.testing.assert_allclose(fock[2], 0., atol=1.e-13)
    assert abs(out['hessian'].sum(axis=0)).max() < 1.e-9
    assert abs(out['fock1'].sum(axis=0)).max() < 1.e-9

    def first(t):
        q = build(t)
        np.testing.assert_array_equal(q['anchor'], s['anchor'])
        g = q.volume_gradient() if volume else q.pullback(**w)
        f = q.response(**(q.volume_terms() if volume else w))
        return np.r_[g.ravel(), f.ravel()]

    np.testing.assert_allclose(np.r_[out['gradient'].ravel(), out['fock'].ravel()],
                               first(0.), rtol=1.e-10, atol=3.e-10)
    exact = joint(out, dx, p)
    errors = [(first(h)-first(-h))/(2*h)-exact for h in (.0008, .0004)]
    assert abs(errors[1]).max() <= .26*abs(errors[0]).max()+1.e-9
    assert abs((4.*errors[1]-errors[0])/3.).max() < 2.e-8


@pytest.mark.parametrize('scheme', ['DROP', 'ORCA7', 'MOIST2'])
def test_two_branches(scheme):
    """Two diffuse spheres with competing minima and a partly open focal gate."""
    mol = gto.M(atom='He 0 0 0; He .1 .32 5.025', unit='Bohr',
                basis={'He': [[0, [.33, 1.]]]}, verbose=0)
    rng = np.random.default_rng(89)
    x = rng.normal(size=(2, 3))*.3
    p = rng.normal(size=(2, 2))*.1

    def build(t):
        other = mol.set_geom_(mol.atom_coords()+t*x, unit='Bohr', inplace=False)
        return drop.for_molecule(other, 110, method='ISODENSITY', dm=2.*np.eye(2)+t*p,
                                 scheme=scheme)

    s = build(0.)
    out = iso.volume_derivatives(s)
    assert out['multiple'] > 0
    assert np.any((s._state['gate'] > 0.) & (s._state['gate'] < 1.))
    exact = joint(out, x, p)

    def first(t):
        other = build(t)
        assert np.array_equal(other._state['branches']['anchor'], s._state['branches']['anchor'])
        return np.r_[other.volume_gradient().ravel(), other.response(**other.volume_terms()).ravel()]

    errors = [(first(h)-first(-h))/(2*h)-exact for h in (.0001, .00005)]
    assert abs(errors[1]).max() < .26*abs(errors[0]).max()+1.e-9
    assert abs((4.*errors[1]-errors[0])/3.).max() < 1.e-6
