"""Independent HJS, screened exchange, Table S2, gCP and device checks."""
from math import erfc, exp, expm1, pi, sqrt

import numpy as np
import pytest
from pyscf import dft, gto
from scipy.integrate import quad

pytest.importorskip('pyscf.dispersion')

from electrolites import composite_3c as c  # noqa: E402

WATER = 'O 0 0 0; H .3 .8 .4; H -.2 -.7 .6'
NH2 = 'N 0 0 0; H .3 .8 .4; H -.2 -.7 .6'


def molecule(atom=WATER, spin=0):
    return gto.M(atom=atom, spin=spin, basis={'default': [[0, [1., 1.]]]}, verbose=0)


def tight(mf):
    mf.grids.atom_grid, mf.grids.prune = (50, 194), None
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
    mf.kernel()
    assert mf.converged
    return mf


def _hole_integral(s, kf):
    """Integrate and normalize the exchange hole itself, not Libxc's Eq. 43."""
    # Table S1, with the denominator constant from HJS Eq. 42.
    aa = (.0000008986, .0822661747, -.1405847975, .1488803147, -.1058446440, .0497445704)
    bb = (8.2051102554, -13.1479358747, 11.7388225392, -4.6420352940,
          1.5681751604, -.6467545549, .4096383705, -.0591716296, .0274713086)
    h = sum(a*s**i for i, a in enumerate(aa, 2))/(1+sum(b*s**i for i, b in enumerate(bb, 1)))
    z = max(s*s*h, 1e-10)  # Libxc's small-gradient safeguard
    a, b, d = .757211, -.106364, .609650
    f = -.118649 - s*s/(27*(1+s*s/4)) - z/2

    def base(y):
        x = y*y
        return (exp(-d*x)*(2.25*a+x*(b+x*f))+2.25*expm1(-a*x)/x) * exp(-z*x)

    def integrate(fun):
        # The normalization tail extends to order 1/sqrt(z) near s = 0.
        parts = [0., 1., 10.]
        while parts[-1]*sqrt(z) < 9:
            parts.append(parts[-1]*10)
        return sum(quad(fun, left, right, epsabs=1e-12, epsrel=1e-12)[0]
                   for left, right in zip(parts, parts[1:]))

    # HJS Eqs. 35, 36, 39. Evaluate y**2 J to avoid cancellation at the origin.
    def shape(y):
        return y**6*exp(-(z+d)*y*y)

    weight = (-3*pi/4-integrate(base))/integrate(shape)
    return -8/9*integrate(lambda y: (base(y)+weight*shape(y))*(1-.42*erfc(.11*y/kf))/y)


def test_hjs_from_normalized_hole_and_pbe_correlation():
    mf = c.composite(molecule(), 'HSE3C')
    assert mf._numint.rsh_and_hybrid_coeff(mf.xc) == pytest.approx((.11, 0, .42))
    s = np.array([.01, .1, .25, .5, 1., 2., 3., 4., 8.])
    n = np.array([.1, .3, 1., .02, .02, .3, .3, .1, .01])
    kf = (3*pi*pi*n)**(1/3)
    g = 2*kf*n*s
    rho = np.array([n, g, g*0, g*0])
    exc = dft.libxc.eval_xc(mf.xc, rho, deriv=0)[0]
    beta, gamma = .03, (1-np.log(2))/pi**2
    uniform = dft.libxc.eval_xc(',PW_MOD', n, deriv=0)[0]
    t2 = pi*g**2/(16*kf*n**2)
    q = beta/gamma*t2/np.expm1(-uniform/gamma)
    ec = uniform + gamma*np.log1p(beta/gamma*t2*(1+q)/(1+q+q*q))
    fx = np.array([_hole_integral(x, k) for x, k in zip(s, kf)])
    assert max(abs(exc-ec+3*kf*fx/(4*pi))) < 2e-10


@pytest.mark.parametrize('atom,spin', [(WATER, 0), (NH2, 1)])
def test_exact_exchange_erfc_integral(atom, spin):
    """Reassemble the electronic energy with full minus erf ERIs."""
    mf = tight(c.composite(molecule(atom, spin), 'hse_3c'))
    mol, dm = mf.mol, mf.make_rdm1()
    if spin:
        d, spins = dm.sum(axis=0), dm
        xc = mf._numint.nr_uks(mol, mf.grids, mf.xc, dm)[1]
    else:
        d, spins = dm, (dm/2, dm/2)
        xc = mf._numint.nr_rks(mol, mf.grids, mf.xc, dm)[1]
    eri = mol.intor('int2e')
    with mol.with_range_coulomb(.11):
        sr = eri - mol.intor('int2e')
    j = .5*np.einsum('pqrs,pq,rs->', eri, d, d)
    k = -.5*sum(np.einsum('pqrs,pr,qs->', sr, ds, ds) for ds in spins)
    one = np.einsum('pq,pq->', mf.get_hcore(), d)
    e = mol.energy_nuc()+one+j+.42*k+xc
    assert abs(e-mf.components_3c()['scf']) < 3e-9
    assert mf.nuc_grad_method().grid_response


def test_benzene_table_s2():
    # Expand the gas coordinates of SI p. S5 using reflection and inversion.
    a = 1.201622903718, .693757306926
    b = 2.138625514345, 1.234736016402
    atoms = [(el, [u, v, 0.]) for el, (x, y) in [('C', a), ('H', b)]
             for u, v in [(x, y), (0., 2*y), (-x, y), (-x, -y), (0., -2*y), (x, -y)]]
    mol = molecule(atoms)
    mf = c.composite(mol, 'HSE-3c')
    assert mol.nao == 12 and mf.mol.nao == 102 and not mf.mol.cart
    assert c.basis_3c(['H', 'C'], 'HSE-3c') == c.basis_3c(['H', 'C'], 'PBEh-3c')
    parts = c.corrections(mol, 'HSE-3c')
    assert abs(parts['d3']+.0068628129) < 5e-10
    assert abs(parts['gcp']-.0148400663) < 1e-9
    assert parts['srb'] == 0.
    assert abs(c.corrections(mol, 'PBEh-3c')['gcp']-parts['gcp']) > 1e-4


@pytest.mark.parametrize('pair', ['C Si', 'Zn C', 'Ge F', 'Br H', 'I H', 'Ti F'])
def test_gcp_derivative_and_order(pair):
    i, j = pair.split()
    mol = molecule(f'{i} 0 0 0; {j} 0 0 1.85', spin=(gto.charge(i)+gto.charge(j)) % 2)
    e, g = c.corrections(mol, 'HSE-3c', grad=True)['gcp']
    rev = molecule(f'{j} 0 0 1.85; {i} 0 0 0', mol.spin)
    other, gg = c.corrections(rev, 'HSE-3c', grad=True)['gcp']
    assert e > 0 and abs(e-other) < 5e-12 and abs(g-gg[::-1]).max() < 1e-10
    x = mol.atom_coords()
    h = 3e-3
    samples = []
    for t in (1, -1, 2, -2):
        z = x.copy()
        z[1, 2] += h*t
        work = mol.set_geom_(z, unit='Bohr', inplace=False)
        samples.append(c.corrections(work, 'HSE-3c')['gcp'])
    fd = np.dot([8., -8., -1., 1.], samples)/(12*h)
    assert abs(g[1, 2]-fd) < 5e-9


def test_single_center_and_version_guard():
    from pyscf.dispersion.dftd3 import libdftd3
    e, g = c.corrections(molecule('H', 1), 'HSE-3c', grad=True)['gcp']
    assert e == 0. and np.all(g == 0.)
    lih = molecule('Li 0 0 0; H 0 0 1.6')
    if libdftd3.dftd3_get_version() < 10600:
        with pytest.raises(RuntimeError, match='1.7'):
            c.corrections(lih, 'HSE-3c')
    else:
        assert c.corrections(lih, 'HSE-3c')['gcp'] > 0.
    with pytest.raises(ValueError, match='unrestricted'):
        c.composite(molecule(NH2, 1), 'HSE-3c', unrestricted=False)
    with pytest.raises(ValueError, match='ghost'):
        c.composite(molecule('X-H 0 0 0; He 0 0 2'), 'HSE-3c')


def test_hse_range_and_alias_guard(monkeypatch):
    mf = c.composite(molecule(), 'HSE-3c')
    mf.omega = .2
    with pytest.raises(ValueError, match='omega'):
        mf.do_disp()
    with pytest.raises(ValueError, match='omega'):
        mf.nuc_grad_method()
    mf.omega, mf.xc = .11, 'HSE06'
    with pytest.raises(ValueError, match='original XC'):
        mf.components_3c()
    monkeypatch.setitem(dft.libxc.XC_ALIAS, 'HSE3C', 'PBE')
    with pytest.raises(RuntimeError, match='conflicting'):
        c.composite(molecule(), 'HSE-3c')


@pytest.mark.parametrize('atom,spin', [(WATER, 0), (NH2, 1)])
def test_gpu(atom, spin):
    cupy = pytest.importorskip('cupy')
    if not cupy.is_available():
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    from electrolites import xc_omega
    from gpu4pyscf.dft import numint
    mol = molecule(atom, spin)
    cpu = tight(c.composite(mol, 'HSE-3c'))
    gpu = c.composite(mol, 'HSE-3c', gpu=True)
    xc_omega.apply()
    wrapper = numint._init_xcfuns
    c._register_device_functionals()
    assert numint._init_xcfuns is wrapper
    tight(gpu)
    assert abs(cpu.e_tot - float(gpu.e_tot)) < 1e-8
    g = cupy.asnumpy(gpu.nuc_grad_method().kernel())
    assert abs(cpu.nuc_grad_method().kernel() - g).max() < 2e-7
    assert abs(g.sum(axis=0)).max() < 1e-9
    assert abs(tight(gpu.to_cpu()).e_tot - cpu.e_tot) < 1e-8
    funcs = gpu._numint._init_xcfuns(gpu.xc, spin)
    assert all(f.on_gpu for f, _ in funcs)
    assert {f.func_id: f._electrolites_fixed_omega for f, _ in funcs
            if f.func_id != 130} == {525: 0., 526: .11}
    xc_omega.check_device(gpu._numint, gpu.xc, spin)
    # The general RSH fix continues to apply to unmarked functions,
    # including a different use of the same Libxc HJS kernel.
    for xc in ('0.47*ITYH+0.53*HF+0.47*LR_HF(0.3),0.73*LYP',
               '525+LR_HF(0.31),130'):
        fs = gpu._numint._init_xcfuns(xc, spin)
        assert all(not hasattr(f, '_electrolites_fixed_omega') for f, _ in fs)
        xc_omega.check_device(gpu._numint, xc, spin)
