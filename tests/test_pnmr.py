"""Paramagnetic shieldings against finite-field Boltzmann averages and closed limits."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import nmr, pnmr

G = np.array([[2.05, .01, -.02], [.03, 2.10, .015], [-.01, .02, 2.30]])
D = np.array([[-2., .7, .3], [.7, -1., -.4], [.3, -.4, 3.]])
A = np.array([[[10., 2, -3], [1, 20, 4], [-2.5, 5, -30]], [[5, 1, -2], [0, -8, 3], [2, 1, 12]]])
GN = np.array([5.58569468, -.757516])
CM = nist.PLANCK*nist.LIGHT_SPEED_SI*100/nist.HARTREE2J       # hartree per cm^-1
MHZ = nist.PLANCK*1e6/nist.HARTREE2J
MU_B = nist.BOHR_MAGNETON/nist.HARTREE2J                      # hartree per tesla
MU_N = nist.NUC_MAGNETON/nist.HARTREE2J
KB = nist.BOLTZMANN/nist.HARTREE2J


def iso(t):
    return np.trace(t, axis1=-2, axis2=-1)/3


def finite_field(spin, g, d, a, gn, t, step):
    """sigma = d2F/dB dI / (g_N mu_N) from the free energy of the complete spin Hamiltonian."""
    m = spin-np.arange(int(2*spin+1))
    up = np.diag(np.sqrt(spin*(spin+1)-m[1:]*(m[1:]+1)), 1)
    s = np.array([(up+up.T)/2, (up-up.T)/2j, np.diag(m)])
    h0 = CM*np.einsum('ij,iab,jbc->ac', d, s, s)
    zeeman, nuclear = MU_B*np.einsum('ij,jab->iab', g, s), MHZ*np.einsum('ij,iab->jab', a, s)
    beta = 1/(KB*t)
    db = step/(beta*MU_B)
    dn = step/(beta*MHZ*abs(a).max())

    def free(h):
        e = np.linalg.eigvalsh(h)
        return e[0]-np.log(np.exp(-beta*(e-e[0])).sum())/beta
    out = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            x, y = db*zeeman[i], dn*nuclear[j]
            out[i, j] = (free(h0+x+y)-free(h0+x-y)-free(h0-x+y)+free(h0-x-y))/(4*db*dn)
    return out/(gn*MU_N)*1e6


@pytest.mark.parametrize('spin, t', [(.5, 300.), (1., 3.), (1.5, 20.), (2., 1.5), (2.5, 300.)])
def test_finite_field(spin, t):
    r = pnmr.from_tensors(A, GN, t, spin, g=G, d=D)
    for k in range(2):
        a, b = (finite_field(spin, G, D, A[k], GN[k], t, h) for h in (4e-2, 2e-2))
        assert np.allclose(r.spin[0, k], (4*b-a)/3, rtol=2e-5, atol=2e-5*abs(b).max())
    assert np.allclose(r.total, r.spin)


def test_doublet_and_zero_splitting():
    r = pnmr.from_tensors(A, GN, 300., .5, g=G, d=D)
    assert np.allclose(r.dyadic, np.eye(3), atol=1e-12)
    for k in range(2):
        x = nmr.paramagnetic_shielding(A[k], GN[k], 300., spin=.5, g=G)
        assert np.allclose(r.spin[0, k], x, rtol=1e-12)
    # isotropic doublet: sigma = -(g mu_B S(S+1) / 3 kT g_N mu_N) A
    x = pnmr.from_tensors([50*np.eye(3)], [GN[0]], 300., .5)
    value = -nist.G_ELECTRON*MU_B*.25*50*MHZ/(KB*300*GN[0]*MU_N)*1e6
    assert np.allclose(x.isotropic, value, rtol=1e-10)
    assert np.allclose(x.pseudocontact, 0) and np.allclose(x.spin, x.contact)


def test_high_temperature():
    """Z = 1 - (2S-1)(2S+3) D / 10 kT for a traceless D (Bleaney), next order 1/T^2."""
    kt = pnmr.KT_CM
    for spin in (1., 1.5, 2., 3.5):
        errors = []
        for t in (2000., 4000.):
            z = pnmr.spin_dyadic(spin, D, t)
            errors.append(abs(z-np.eye(3)+(2*spin-1)*(2*spin+3)/10*D/(kt*t)).max())
        assert np.isclose(errors[0]/errors[1], 4, rtol=.05)
    # low temperature, D > 0 and S = 1: temperature-independent mixing with M = 0
    d = 5.
    z = pnmr.spin_dyadic(1., np.diag([-d/3, -d/3, 2*d/3]), .2)
    assert np.allclose(z, np.diag([3*kt*.2/d, 3*kt*.2/d, 0]), atol=1e-9)


def test_near_degeneracy_is_smooth():
    z = [pnmr.spin_dyadic(1.5, D*x, 10.) for x in (0., 1e-13, 1e-9, 1e-6)]
    assert all(np.allclose(x, np.eye(3), atol=1e-5) for x in z)
    d = np.diag([-1., -1, 2])
    e = [pnmr.spin_dyadic(2., d+np.diag([x, -x, 0]), 1.) for x in (0., 1e-10, 1e-7)]
    assert np.allclose(e[0], e[1], atol=1e-8) and np.allclose(e[0], e[2], atol=1e-6)


@pytest.mark.parametrize('gap', [0., 1e-15, 9e-13, 1e-8, 1., 700., 1000.])
def test_two_level_thermal_response(gap):
    # With a purely off-diagonal moment the Kubo sum reduces to tanh(x)/x.
    matrix = np.array([[[0., -1j], [1j, 0.]]])
    e = [0., gap*pnmr.KT_CM*100.]
    q = pnmr.thermal_response(e, matrix, matrix, [100.])
    ref = np.tanh(gap/2)/(gap/2) if gap else 1.
    np.testing.assert_allclose(q, [[ref]], atol=0., rtol=2e-15)


def test_thermal_input_validation():
    x = np.eye(2)[None]
    for energies, op in [([], np.empty((3, 0, 0))), ([0., np.nan], x),
                         ([0., 1.], np.full_like(x, np.inf)), ([0., 1.], x[0])]:
        with pytest.raises(ValueError, match='finite'):
            pnmr.thermal_response(energies, op, op, 300.)
    with pytest.raises(ValueError, match='single temperature'):
        pnmr.susceptibility(1., [100., 300.])
    with pytest.raises(ValueError, match='atom index'):
        pnmr.from_tensors(A, GN, 300., 1., atoms=[0])



def test_rotation_and_parts():
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    fields = dict(orbital=np.array([np.diag([1., 2, 3])]*2))
    r = pnmr.from_tensors(dict(x=A/3, y=2*A/3), GN, [5., 50.], 1.5,
                          g=dict(free=2*np.eye(3), shift=G-2*np.eye(3)), d=D, **fields)
    t = pnmr.from_tensors(q @ A @ q.T, GN, [5., 50.], 1.5, g=q @ G @ q.T, d=q @ D @ q.T)
    assert np.allclose(t.spin, q @ r.spin @ q.T)
    assert np.allclose(sum(r.terms.values()), r.spin)
    assert np.allclose(r.contact+r.pseudocontact, r.spin)
    assert np.allclose(r.total-r.spin, np.diag([1., 2, 3]))
    assert r.isotropic.shape == (2, 2)
    # an isotropic g without splitting has no isotropic pseudocontact part
    s = pnmr.from_tensors(A, GN, 100., 1.5)
    assert np.allclose(iso(s.pseudocontact), 0, atol=1e-9)


def test_states_of_a_wave_function():
    """The energies and matrices of the multiplet in an arbitrary basis give the same tensor."""
    s = pnmr.spin_matrices(1.5)
    e, c = np.linalg.eigh(np.einsum('ij,iab,jbc->ac', D, s, s))
    s = c.conj().T @ s @ c
    x = pnmr.state_shielding(e+100, np.einsum('ij,jab->iab', G, s),
                             np.einsum('ij,iab->jab', A[0], s), GN[0], 7.)
    assert np.allclose(x, pnmr.from_tensors(A, GN, 7., 1.5, g=G, d=D).spin[0, 0], rtol=1e-10)
    with pytest.raises(ValueError, match='average'):
        pnmr.state_shielding(e[:1], s[:, :1, :1]+np.eye(1), s[:, :1, :1], 1., 7.)


def test_point_dipole():
    """The hyperfine tensor of a distant point spin gives the shift of its susceptibility."""
    r = np.array([5., -8., 11.])
    n, x = np.linalg.norm(r), r/np.linalg.norm(r)
    unit = pnmr.MU0/(4*np.pi)*nist.BOHR_MAGNETON*GN[0]*nist.NUC_MAGNETON/(n*nist.BOHR_SI)**3
    a = unit/nist.PLANCK*1e-6*G.T @ (3*np.outer(x, x)-np.eye(3))
    full = pnmr.from_tensors([a], GN[:1], 30., 1.5, g=G, d=D).spin[0, 0]
    chi = pnmr.susceptibility(1.5, 30., G, D)
    assert np.allclose(chi, chi.T)
    assert np.allclose(pnmr.point_dipole(chi, r)[0], full, rtol=1e-8)
    # Curie constant of S = 1/2: chi T = 0.375 (g/2)^2 cm^3 K/mol
    c = pnmr.susceptibility(.5, 100.)[0, 0]*100*nist.AVOGADRO*1e6/(4*np.pi)
    assert np.isclose(c, .3751*(nist.G_ELECTRON/2)**2, rtol=1e-3)


@pytest.fixture(scope='module')
def ch2():
    mol = gto.M(atom='C 0 0 0; H 0 .99 .42; H .2 -.96 .45', basis='6-31g', spin=2, verbose=0)
    return dft.UKS(mol, xc='pbe0').run(conv_tol=1e-11, conv_tol_grad=1e-7)


def test_reference(ch2):
    from electrolites import efg_hfc
    from electrolites import epr_response as epr
    r = pnmr.shielding(ch2, [1, 0], [100., 300.])
    assert r.atoms == [1, 0] and r.S == 1
    assert np.allclose(r.orbital, nmr.shielding(ch2, [1, 0])['total'], atol=1e-5)
    a = np.array([x['A'] for x in efg_hfc.hfc(ch2, [1, 0])])
    a += epr.hyperfine_soc(ch2, [1, 0]).A+epr.hyperfine_gauge(ch2, [1, 0]).A
    assert np.allclose(r.A_MHz, a, atol=1e-6)
    assert np.allclose(r.D_cm, epr.zfs(ch2).tensor_cm, atol=1e-8)
    again = pnmr.shielding(ch2, [1, 0], [100., 300.], g=r.g, d=r.D_cm, hyperfine=r.A_MHz)
    assert np.allclose(again.total, r.total)
    # the isotope cancels
    d = pnmr.shielding(ch2, [1], 300., g=r.g, d=r.D_cm, g_factors={1: .8574382})
    assert np.allclose(d.spin[0, 0], r.spin[1, 0], rtol=1e-6)


def test_cas_states():
    """All states of a CAS spin-orbit calculation. At low temperature the g and A of the
    ground doublet give the 1/T term and the rest does not depend on the temperature."""
    from electrolites.cas_magnetic import CASReference
    from electrolites.kramers import kramers_tensors
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    r = CASReference(mf, 4, 5, {.5: 3, 1.5: 1}).interaction('cas')
    k = kramers_tensors(r, 0, atoms=[0, 1])
    gap = np.unique(np.round(r.relative_energies*nist.HARTREE2WAVENUMBER, 6))[1]
    t = np.array([.02, .01])*gap/pnmr.KT_CM
    full = pnmr.cas_shielding(r, [0, 1], t)
    rest = []
    for i, x in enumerate(t):
        low = [pnmr.from_tensors([k.hyperfine[a].matrix.T], [k.isotopes[a][1]], x, .5,
                                 g=k.g.matrix).spin[0, 0] for a in (0, 1)]
        rest.append(full[i]-low)
    assert np.allclose(rest[0], rest[1], atol=1e-6*abs(full).max())
    assert abs(rest[0]).max() > 1

    # a shift of the gauge origin along z leaves the response to B_z unchanged
    a = pnmr.cas_shielding(r, [0], 300., origin=(0, 0, 0))[0, 0]
    b = pnmr.cas_shielding(r, [0], 300., origin=(0, 0, 1.))[0, 0]
    assert np.isfinite(a).all() and np.allclose(a[2], b[2], atol=1e-6*abs(a).max())
    with pytest.raises(ValueError, match='range'):
        pnmr.cas_shielding(r, [2], 300.)


def test_errors(ch2):
    with pytest.raises(ValueError, match='temperatures'):
        pnmr.from_tensors(A, GN, -1., .5)
    with pytest.raises(ValueError, match='symmetric'):
        pnmr.from_tensors(A, GN, 1., 1., d=G-2)
    with pytest.raises(ValueError, match='half-integer'):
        pnmr.from_tensors(A, GN, 1., .7)
    with pytest.raises(ValueError, match='shape'):
        pnmr.from_tensors(A[0], GN, 1., .5)
    with pytest.raises(ValueError, match='closed-shell'):
        pnmr.shielding(SimpleNamespace(mol=SimpleNamespace(spin=0)))


def test_orbital_shielding(ch2):
    mol = gto.M(atom='O 0 0 .12; H 0 .75 -.47; H .1 -.75 -.47', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    total = nmr.shielding(mf)['total']
    r = nmr.orbital_shielding(mf)
    assert np.allclose(r['total'].sum(axis=1), total, atol=1e-8)
    assert np.allclose(r['pairs'].sum(axis=(1, 2)), total, atol=1e-8)
    assert np.allclose(r['total'][:, ~r['occupied']], 0, atol=1e-8)
    p = r['pairs']
    x = p[:, 0, 0]+(p[:, 0, 1:5]+p[:, 1:5, 0]).sum(axis=1)/2+(p[:, 0, 5:]+p[:, 5:, 0]).sum(axis=1)
    assert np.allclose(r['total'][:, 0], x, atol=1e-8)
    # rotations inside the occupied and the virtual space
    rng = np.random.default_rng(3)
    c, q = mf.mo_coeff.copy(), np.linalg.qr(rng.normal(size=(4, 4)))[0]
    c[:, 1:5] = c[:, 1:5] @ q
    c[:, 5:] = c[:, 5:] @ np.linalg.qr(rng.normal(size=(8, 8)))[0]
    s = nmr.orbital_shielding(mf, c)
    assert np.allclose(s['total'][:, 0], r['total'][:, 0], atol=1e-8)
    assert np.allclose(s['total'].sum(axis=1), total, atol=1e-8)
    assert abs(s['total']-r['total']).max() > 1
    # moving the molecule is the same as moving the origin; the default moves along
    shift = np.array([1., -2., 1.5])
    moved = scf.RHF(mol.set_geom_(mol.atom_coords()+shift, unit='B', inplace=False))
    moved.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    zero = [nmr.orbital_shielding(x, origin=(0, 0, 0)) for x in (mf, moved)]
    back = nmr.orbital_shielding(mf, origin=-shift)
    assert abs(zero[0]['total']-zero[1]['total']).max() > 1
    for key in ('dia', 'para_oo', 'para_ov', 'total'):
        assert np.allclose(back[key], zero[1][key], atol=1e-4)
        assert np.allclose(nmr.orbital_shielding(moved)[key], r[key], atol=1e-4)
    # one spin block of a closed shell is half of the total; an open shell
    u = nmr.orbital_shielding(mf.to_uhf())
    assert np.allclose(u['total'], r['total']/2, atol=1e-6)
    o = nmr.orbital_shielding(ch2, points=[[0., 0, 3]])
    assert np.allclose(o['total'].sum(axis=(0, 2)),
                       nmr.shielding(ch2, points=[[0., 0, 3]])['total'], atol=1e-7)
    with pytest.raises(ValueError, match='orthonormal'):
        nmr.orbital_shielding(mf, 1.1*mf.mo_coeff)
    c[:, [0, 12]] = c[:, [0, 12]] @ np.array([[.8, .6], [-.6, .8]])
    with pytest.raises(ValueError, match='mix occupied'):
        nmr.orbital_shielding(mf, c)
