"""DRACO radii: reference charges, exact switching, finite differences of radii, surfaces, SCF."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.solvent.pcm import gen_surface, modified_Bondi
from scipy.spatial.transform import Rotation

from electrolites import _eeq, draco, drop, moist, pressure

# Invented parameters: they test the equations and have no physical meaning.
TEST = {'H': (.7, .25, -.15), 'C': (.4, -.2, .1), 'O': (.5, .3, .12, .4), 'N': (.3, .1, .05)}
FORMATE = 'C .1 0 0; O 1.13 .55 .05; O -1.05 .72 0; H -.02 -1.12 .1'

# Structure 01 of the MB16-43 set (mstore) and its EEQ charges (multicharge), both Apache 2.0.
MB_Z = [11, 1, 8, 1, 9, 1, 1, 8, 7, 1, 1, 17, 5, 5, 7, 13]
MB_X = np.array('''
-1.85528263484662  3.58670515364616 -2.41763729306344  4.40178023537845  0.02338844412653
-4.95457749372945 -2.98706033463438  4.76252065456814  1.27043301573532  0.79980886075526
 1.41103455609189 -5.04655321620119 -4.20647469409936  1.84275767548460  4.55038084858449
-3.54356121843970 -3.18835665176557  1.46240021785588  2.70032160109941  1.06818452504054
-1.73234650374438  3.73114088824361 -2.07001543363453  2.23160937604731 -1.75306819230397
 0.35951417150421  1.05323406177129  5.41755788583825 -1.57881830078929  1.75394002750038
-2.23462868255966 -2.13856505054269  4.10922285746451  1.01565866207568 -3.21952154552768
-3.36050963020778  2.42119255723593  0.26626435093114 -3.91862474360560 -3.02526098819107
 2.53667889095925  2.31664984740423 -2.00438948664892 -2.29235136977220  2.19782807357059
 1.12226554109716 -1.36942007032045  0.48455055461782'''.split(), float).reshape(-1, 3)
MB_Q = [.773347759615437, .107626897257271, -.366999554268267, .0492833775451616,
        -.183332153007808, .233302084420314, .0661837602813735, -.543944147972069,
        -.270264297953247, .266618970100409, .262725030332215, -.0715315061940473,
        -.373300836681036, .0384585142200261, -.505851076468890, .517677178773158]


def slope(f, x, step=1e-4):
    """Five-point derivative of an array function of the coordinates, (atoms, 3, ...)."""
    out = []
    for i in np.ndindex(x.shape):
        d = np.zeros_like(x)
        d[i] = step
        out.append((8.*(f(x+d)-f(x-d))-f(x+2.*d)+f(x-2.*d))/(12.*step))
    return np.array(out).reshape(x.shape+np.shape(out[0]))


def test_charges_and_coordination():
    q, pull = _eeq.charges(MB_Z, MB_X)
    assert abs(q-MB_Q).max() < 1e-10
    bar = np.random.default_rng(1).normal(size=len(q))
    ref = slope(lambda x: _eeq.charges(MB_Z, x)[0], MB_X) @ bar
    assert abs(pull(bar)-ref).max() < 1e-9
    assert _eeq.charges(MB_Z, MB_X, -2)[0].sum() == pytest.approx(-2., abs=1e-12)
    for kind in ('exp', 'erf'):
        cn, pull = _eeq.coordination(MB_Z, MB_X, kind)
        ref = slope(lambda x, k=kind: _eeq.coordination(MB_Z, x, k)[0], MB_X) @ bar
        assert abs(pull(bar)-ref).max() < 1e-8
    # One bond at the sum of the scaled covalent radii counts one half times 1/(1+exp(-40/r)).
    r = 4./3.*2.*_eeq.COVALENT[5]
    cn = _eeq.coordination([6, 6], [[0, 0, 0], [0, 0, r]])[0]
    assert cn == pytest.approx(.5/(1.+np.exp(-40./r)), abs=1e-14)


def test_radii():
    mol = gto.M(atom=FORMATE, charge=-1, verbose=0)
    model = draco.Draco(TEST, acidity=.1)
    r, pull = model(mol)
    x = mol.atom_coords()
    z = mol.atom_charges()
    # Written out for the first oxygen atom.
    q, cn = _eeq.charges(z, x, -1)[0], _eeq.coordination(z, x)[0]
    from math import erf
    f = 1.+erf(.5*(q[1]*(1.+.12*cn[1])-.3))+.4*(.43-.1)
    assert r[1] == pytest.approx(1.2*modified_Bondi[8]*f, abs=1e-13)
    bar = np.array([.3, -1.2, .7, .4])
    ref = slope(lambda y: model.evaluate(z, y, -1)[0], x) @ bar
    assert abs(pull(bar)-ref).max() < 1e-9
    assert abs(ref).max() > 1e-2
    # Translation and rotation.
    rot = Rotation.from_euler('xyz', [.4, 1., -.3]).as_matrix()
    turned, other = model.evaluate(z, x @ rot.T+[1., 2., 3.], -1)
    assert abs(turned-r).max() < 1e-13 and abs(other(bar)-pull(bar) @ rot.T).max() < 1e-13
    # No scaling at a = 0 or for elements with static radii.
    static = draco.Draco({'H': (0., 1., 1.), 'C': None, 'O': None})(mol)[0]
    assert static == pytest.approx(1.2*modified_Bondi[z], abs=1e-14)
    # The oxygen term ends at the acidity 0.43.
    assert draco.Draco(TEST, acidity=.82)(mol)[0][1] < r[1]


@pytest.mark.parametrize('method', ['DROP', 'ISWIG'])
def test_surface_derivatives_with_respect_to_radii(method):
    x = gto.M(atom=FORMATE, charge=-1, verbose=0).atom_coords()
    r0 = np.array([3.6, 2.7, 2.9, 2.5])
    make = {'DROP': drop.build, 'ISWIG': drop.spheres}[method]
    rng = np.random.default_rng(3)
    c = rng.normal(size=(2, 3))

    def value(r, bars=False):
        s = make(x, r, 50)
        g, n, a, f, e, k = (s[i] for i in ('grid_coords', 'norm_vec', 'area', 'switch_fun',
                                           'charge_exp', 'mean_curvature'))
        # Every term carries a power of the area, so that the points fade in and out.
        t1, t2, t3 = np.sin(g @ c[0]), n @ c[1], k*e
        if not bars:
            return (a*(t1+t2+t3)+f*f*a).sum()
        return s.adjoint(coords=(a*np.cos(g @ c[0]))[:, None]*c[0], normals=a[:, None]*c[1],
                         area=t1+t2+t3+f*f, switch=2.*f*a, exponent=a*k, curvature=a*e)[1]
    ref = [slope(lambda r: value(r), r0, h) for h in (2e-4, 1e-4)]
    assert abs(ref[0]-ref[1]).max() < 1e-6
    assert abs(value(r0, True)-ref[1]).max() < 1e-6


def test_spheres_are_those_of_pyscf():
    mol = gto.M(atom=FORMATE, charge=-1, verbose=0)
    table = 1.2*modified_Bondi
    a = drop.for_molecule(mol, 110, method='ISWIG', radii=table[mol.atom_charges()])
    b = gen_surface(mol, 110, table, 'ISWIG')
    # PySCF sets switching factors below 1e-8 to zero.
    assert a['area'].sum() == pytest.approx(b['area'].sum(), abs=1e-6)
    i, j = a['area'] > 1e-6, b['area'] > 1e-6
    for key in ('area', 'charge_exp', 'grid_coords', 'weights', 'R_vdw'):
        assert abs(a[key][i]-b[key][j]).max() < 1e-12


@pytest.mark.parametrize('cavity, method', [('DROP', 'C-PCM'), ('ISWIG', 'C-PCM'),
                                            ('DROP', 'IEF-PCM')])
def test_scf_gradient(cavity, method):
    mol = gto.M(atom=FORMATE, charge=-1, basis='sto-3g', verbose=0)
    settings = dict(radii=draco.Draco(TEST, acidity=.1), cavity=cavity, lebedev_order=11)

    def run(m):
        mf = moist.attach(scf.RHF(m), method, 78.4, **settings)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        mf.kernel()
        assert mf.converged
        return mf
    mf = run(mol)
    g = mf.nuc_grad_method().kernel()
    assert abs(g.sum(axis=0)).max() < 1e-8
    x = mol.atom_coords()
    rng = np.random.default_rng(5)
    v = rng.normal(size=x.shape)
    v /= np.linalg.norm(v)
    ref = []
    for h in (4e-3, 2e-3):
        e = [run(mol.set_geom_(x+k*h*v, unit='Bohr', inplace=False)).e_tot for k in (-2, -1, 1, 2)]
        ref.append((8.*(e[2]-e[1])-e[3]+e[0])/(12.*h))
    assert abs(ref[0]-ref[1]) < 1e-6
    assert (g*v).sum() == pytest.approx(ref[1], abs=1e-6)
    # The response of the radii is not negligible here.
    solvent = mf.with_solvent
    keep, solvent._radii_pull = solvent._radii_pull, lambda bar: np.zeros((4, 3))
    frozen = solvent.grad(mf.make_rdm1())
    solvent._radii_pull = keep
    assert abs(solvent.grad(mf.make_rdm1())-frozen).max() > 1e-3


def test_elements_that_are_not_scaled():
    """The article scales H, C, N, O, F, S, Cl and Br and keeps the other radii."""
    mol = gto.M(atom='Si 0 0 0; H 0 0 1.48; H 1.4 0 -.5; H -.7 1.2 -.5; H -.7 -1.2 -.5', verbose=0)
    r, pull = draco.Draco(TEST, acidity=.1)(mol)
    assert r[0] == pytest.approx(1.2*modified_Bondi[14], abs=1e-14)
    assert abs(r[1:]/(1.2*modified_Bondi[1])-1.).min() > 1e-3
    assert abs(pull(np.eye(5)[0])).max() == 0.
    for symbol in ('H', 'C', 'N', 'O', 'F', 'S', 'Cl', 'Br'):
        with pytest.raises(ValueError, match='no DRACO parameters'):
            draco.Draco({})(gto.M(atom=f'{symbol} 0 0 0', spin=None, verbose=0))


def test_static_radii_of_the_article():
    """Figure 1 of the article draws 1.32 Angstrom for H and 1.82 for O."""
    table = draco.Draco({}).table*.529177210903
    assert table[[1, 8]] == pytest.approx([1.32, 1.824], abs=1e-3)


def test_smd():
    mol = gto.M(atom='H 0 0 -1.07; C 0 0 0; N 0 0 1.16', verbose=0)
    for solvent, eps, acidity in (('water', 78.355, .82), ('dimethylsulfoxide', 46.826, 0.)):
        out = draco.smd(mol, solvent)
        assert (out['eps'], out['acidity']) == (eps, acidity)
        # Original SMD; the same oxygen radius in all solvents.
        assert out['table'][[1, 6, 7, 8, 35, 53]]*.529177210903 == pytest.approx(
            [1.2, 1.85, 1.89, 1.52, 3.06, 1.98], abs=1e-6)
    # Printed by ORCA 7 for HCN in water.
    assert draco.smd(mol, 'water')['e_cds'] == pytest.approx(.00799486279898, abs=1e-8)
    with pytest.raises(ValueError, match='descriptors'):
        draco.smd(mol, 'nothing')


def test_input():
    mol = gto.M(atom=FORMATE, charge=-1, verbose=0)
    with pytest.raises(ValueError, match='no DRACO parameters'):
        draco.Draco({'H': (1., 0., 0.)})(mol)
    with pytest.raises(ValueError, match='acidity'):
        draco.Draco(TEST)
    with pytest.raises(ValueError, match='three finite'):
        draco.Draco({'H': (1., 2.)})
    model = draco.Draco(TEST, acidity=.82)
    with pytest.raises(ValueError, match='replaces'):
        moist.attach(scf.RHF(mol), radii=model, vdw_scale=1.1)
    with pytest.raises(ValueError, match='DROP or ISWIG'):
        moist.attach(scf.RHF(mol), radii=model, cavity='SWIG')
    with pytest.raises(NotImplementedError, match='geometry-dependent'):
        pressure.attach(moist.attach(scf.RHF(mol), radii=model), pv=1.)
    with pytest.raises(ValueError, match='ghost'):
        _eeq.charges([0, 1], np.eye(3)[:2])
