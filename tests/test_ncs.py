"""Natural chemical shielding against printed tables and exact relations."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.spatial.transform import Rotation

from electrolites import nbo, nmr
from electrolites.ncs import PARTS, ncs

DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/ncs_reference.json').read_text())
WATER = 'O .1 .2 -.3; H 1.05 .3 -.2; H -.2 1.1 -.1'


def run(atom, basis='6-31g', xc=None, mod=(scf, dft), grid=1, **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kw)
    if xc:
        mf = (mod[1].UKS if mol.spin else mod[1].RKS)(mol, xc=xc)
        mf.grids.level = grid
    else:
        mf = (mod[0].UHF if mol.spin else mod[0].RHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=100)
    assert mf.converged
    return mf


def iso(t):
    return np.trace(t, axis1=-2, axis2=-1)/3


@pytest.fixture(scope='module')
def amine():
    ref = DATA['methylamine']
    mf = run(ref['atom'], ref['basis'])
    return mf, ncs(mf), ref


@pytest.fixture(scope='module')
def aldehyde():
    ref = DATA['article']['H2CO']
    mf = run(ref['atom'], ref['basis'])
    return mf, ncs(mf), ref


# ------------------------------------------------------------- printed values
def test_printed_methylamine_table(amine):
    """The program behind the print treats cores differently, which shows at nitrogen."""
    _, x, ref = amine
    assert abs(iso(x.total)-ref['total']).max() < .0051
    assert abs(iso(x[0].mo['total']).T-ref['mo']).max() < .0051
    for value, name in ((x[0].lewis(), 'lewis'), (x[0].non_lewis(), 'non_lewis')):
        d = abs(iso(value).T-ref[name])
        assert d.max() < .1 and d[:, 2:].max() < .011
    assert abs(iso(x.lewis())[2:]-[31.71, 31., 31., 34.56, 34.56]).max() < .011


def test_printed_principal_components(amine):
    _, x, ref = amine
    total = x.principal(2, x.total[2])
    assert abs(total.diagonal-ref['H2_principal']).max() < .0051
    assert abs(abs(total.antisymmetric)-[0, 0, ref['H2_antisymmetric']]).max() < .0051
    assert abs(total.anisotropy-ref['H2_anisotropy']) < .011
    assert abs(x.principal(2, x.lewis()[2]).diagonal-ref['H2_lewis']).max() < .015
    assert abs(x.principal(2, x.non_lewis()[2]).diagonal-ref['H2_non_lewis']).max() < .02
    bond = x[0].orbitals.atoms.index((0, 2))
    assert abs(x.principal(2, x[0].lewis()[2, bond]).diagonal-ref['H2_CH_bond']).max() < .011
    tail = x.delocalizations(2)[0]
    assert x[0].orbitals.kind[tail['donor']] == 'LP'
    assert x[0].orbitals.atoms[tail['acceptor']] == (0, 2)
    assert abs(tail['diagonal']-ref['H2_lone_pair_tail']).max() < .011


def test_article_formaldehyde(aldehyde):
    """Two printed totals (113.7, -578.0) contradict the printed contributions and anisotropies,
    which fit here."""
    _, x, ref = aldehyde
    for c, atom in enumerate('CO'):
        t = np.diag(x.total[c])[[2, 0, 1]]
        good = [0, 2] if atom == 'C' else [0, 1]
        assert abs(t-ref[atom]['total'])[good].max() < .051
        assert abs(x.principal(c, x.total[c]).anisotropy-ref['anisotropy'][atom]) < .051
        assert abs(x[0].mo['total'][c, :, 2, 2]-ref['mo_zz'][atom]).max() < .051
    o = x[0].orbitals
    pi = o.kind.index('BD')
    assert abs(np.diag(x[0].lewis()[0, pi])-[6.5, -22., 39.]).max() < .06
    lone = [i for i in range(o.nlewis) if o.kind[i] == 'LP'][1]
    assert -78 < x[0].lewis()[0, lone, 2, 2] < -75                       # -75.8 printed
    big = [d for d in x.delocalizations(0, 20) if d['donor'] == lone]
    assert [o.kind[d['acceptor']] for d in big] == ['BD*', 'BD*']
    assert abs(sum(d['tensor'][2, 2] for d in big)-123) < 6


def test_article_methane_and_carbon_monoxide():
    ref = DATA['article']['CH4']
    x = ncs(run(ref['atom'], ref['basis']), atoms=[0, 1])
    lewis = iso(x[0].lewis())
    assert abs(lewis[0, 0]-203.85) < .06 and np.allclose(lewis[0, 1:], -2.63, atol=.006)
    assert np.allclose(lewis[1], [.08, 25.26]+[2.04]*3, atol=.006)
    assert np.allclose(iso(x.total), [193.76, 31.52], atol=.006)
    ref = DATA['article']['CO']
    x = ncs(run(ref['atom'], ref['basis']))
    o = x[0].orbitals
    bonds = [i for i in range(o.nlewis) if o.kind[i] == 'BD']
    for c, atom in enumerate('CO'):
        b = np.einsum('jxx->jx', x[0].lewis()[c, bonds])[:, [2, 0]]
        assert abs(b[0]-ref[atom]['sigma']).max() < .051
        assert abs(b[1:].sum(axis=0)-ref[atom]['pi_sum']).max() < .16
        assert abs(np.diag(x.total[c])[[2, 0]]-ref[atom]['total']).max() < .051


# ------------------------------------------------------------ exact relations
@pytest.mark.parametrize('method', ['polar', 'jacobi'])
def test_ditchfield_density_by_orbital_pair(method):
    """Independent AO trace, Bohmann et al. Eqs. 6, 10, 14, 15. Reconstruct C1
    from the perturbed Fock and overlap, without using the solved MO rotations.
    """
    mf = run(WATER)
    x = ncs(mf, atoms=[0], origin=[0, 0, 0], nlmo_method=method, project_1c=True)
    assert x.nlmo_method == method
    xp, kind, rsh, _ = nmr._prepare(mf, 1.e-11, 80, london=True)
    field = nmr._london_response(mf, xp, kind, rsh, 1.e-11, 80, 4096)
    f1, s1 = (field.f1 + field.induced)[0], field.s1
    h2, h1 = nmr._shielding_operators(mf.mol, x.coords[0])
    occupied = mf.mo_occ > 0
    co, cv = mf.mo_coeff[:, occupied], mf.mo_coeff[:, ~occupied]
    c1 = np.empty((3, *co.shape))
    for k, ek in enumerate(mf.mo_energy[occupied]):
        w = cv / (ek - mf.mo_energy[~occupied]) @ cv.T
        c1[:, :, k] = (w @ (f1 - ek*s1) - .25 * mf.make_rdm1() @ s1) @ co[:, k]
    o = x[0].orbitals
    d = o.nlmo(method)['coeff'][:, :o.nlewis]
    a = o.coeff.T @ mf.get_ovlp() @ d
    d1 = c1 @ (co.T @ mf.get_ovlp() @ d)
    for j in range(o.nlewis):
        for n, bn in enumerate(o.coeff.T):
            q = 2 * a[n, j]
            rho0 = q * np.outer(bn, d[:, j])
            m = q * bn[None, :, None] * d1[:, None, :, j]
            rho1 = m - m.transpose(0, 2, 1)
            u = np.einsum('pq,xyqp->xy', rho0, h2) * nmr.PPM
            i = np.einsum('xpq,ypq->xy', rho1, h1) * nmr.PPM
            assert abs(u - x[0].pairs['unperturbed'][0, :, :, n, j]).max() < 1.e-9
            assert abs(i - x[0].pairs['induced'][0, :, :, n, j]).max() < 1.e-8


def test_jacobi_aldehyde(aldehyde):
    mf, x, _ = aldehyde
    y = ncs(mf, result=x.nbo, nlmo_method='jacobi')
    # Different NLMOs redistribute the shielding, preserving the same total.
    assert abs(x[0].lewis() - y[0].lewis()).max() > .1
    for part in PARTS:
        assert abs(getattr(x, part)-getattr(y, part)).max() < 1.e-8
    # Explicitly retain the discrepancy as a regression, with no fitted correction.
    assert x.non_lewis()[1, 0, 0] == pytest.approx(4.827, abs=.002)


def test_core_first_hcn():
    """ORCA manual 5.2.3 NBO 7 table. Compare cores, lone pair and bonds separately."""
    ref = DATA['HCN']
    mf = run(ref['atom'], ref['basis'], xc=ref['xc'], grid=5)
    a = ncs(mf)
    b = ncs(mf, nao_method='core_first', project_1c=True, nlmo_method='jacobi')
    assert abs(a.total - b.total).max() < 1.e-8
    assert abs(iso(b.total) - ref['total']).max() < .035
    expected = np.array(ref['lewis'])
    for result in (a, b):
        o = result[0].orbitals
        pi = [i for i in range(o.nlewis)
              if o.atoms[i] == (1, 2) and max(x[0] for x in o.character(i)) < .05]
        assert len(pi) == 2
    diff = abs(iso(b[0].lewis()).T[:4] - expected[:4])
    assert diff[:2].max() < .009
    assert diff[2].max() < .025
    assert diff[3].max() < 1.1
    assert abs(iso(a[0].lewis()).T[:2] - expected[:2]).max() > 5.


@pytest.mark.parametrize('xc, spin', [(None, 0), ('b3lyp', 0), ('tpss', 0), ('camb3lyp', 0),
                                      (None, 1), ('pbe', 1), ('tpssh', 1)])
def test_sums(xc, spin):
    mf = run(WATER, xc=xc, charge=spin, spin=spin)
    ref = nmr.shielding(mf)
    x = ncs(mf, origin=(0, 0, 0))
    assert abs(x.total-ref['total']).max() < 1e-9
    assert abs(x.unperturbed-ref['dia']).max() < 1e-9
    assert abs(x.induced-ref['para']).max() < 1e-9
    y = ncs(mf, result=x.nbo)
    assert abs(y.total-ref['total']).max() < 1e-9
    for z in (x, y):
        for part in PARTS:
            total = getattr(z, part)
            assert abs(z.lewis(part)+z.non_lewis(part)-total).max() < 1e-9
            assert abs(sum(b.mo[part].sum(axis=1) for b in z.orbitals)-total).max() < 1e-9
        p = z.principal(0, z[0].nlmo()[0])
        assert abs(p.isotropic-iso(z[0].nlmo()[0])).max() < 1e-10


@pytest.mark.parametrize('spin', [0, 1])
def test_origin_is_a_translation(spin):
    """The analytic change of origin equals a calculation on the moved molecule."""
    mf = run(WATER, charge=spin, spin=spin)
    move = np.array([2., -3., 5.])
    mol = mf.mol
    moved = run([(mol.atom_symbol(i), r+move) for i, r in enumerate(mol.atom_coords())],
                unit='Bohr', charge=spin, spin=spin)
    a, b = ncs(mf, origin=-move), ncs(moved, origin=(0, 0, 0))
    c, d = ncs(mf), ncs(moved)
    for u, v in ((a, b), (c, d)):
        for s in range(1+spin):
            for part in PARTS:
                assert abs(u[s].nlmo(part)-v[s].nlmo(part)).max() < 1e-5
                assert abs(u[s].lewis(part)-v[s].lewis(part)).max() < 1e-5
    assert abs(a.total-c.total).max() < 1e-9
    assert abs(a[0].lewis()-c[0].lewis()).max() > 1.          # contributions do depend on it


def test_rotation():
    mf = run(WATER)
    rot = Rotation.from_euler('xyz', [.4, 1.1, -.7]).as_matrix()
    mol = mf.mol
    turned = run([(mol.atom_symbol(i), r @ rot.T) for i, r in enumerate(mol.atom_coords())],
                 unit='Bohr')
    a, b = ncs(mf), ncs(turned)
    for part in PARTS:
        for u, v in ((a[0].lewis(part), b[0].lewis(part)), (a[0].nlmo(part), b[0].nlmo(part)),
                     (a[0].mo[part], b[0].mo[part])):
            assert abs(rot @ u @ rot.T-v).max() < 1e-5
    p, q = (x.principal(0, x[0].lewis()[0]) for x in (a, b))
    assert abs(p.diagonal-q.diagonal).max() < 1e-5


def test_atom_and_closed_shell_as_two_spins():
    x = ncs(run('He 1 2 3', 'cc-pvdz'))
    assert abs(x.non_lewis()).max() < 1e-9 and abs(x.induced).max() < 1e-9
    assert np.allclose(x.total, x.total[0, 0, 0]*np.eye(3))
    mf = run(WATER)
    r, u = ncs(mf), ncs(scf.addons.convert_to_uhf(mf))
    for o in u.orbitals:
        assert abs(2*o.lewis()-r[0].lewis()).max() < 1e-6
        assert abs(2*o.non_lewis()-r[0].non_lewis()).max() < 1e-6


def test_points_reports_and_errors():
    mf = run(WATER)
    points = [[0., 0., 3.], [1., 1., 1.]]
    x = ncs(mf, points=points)
    assert abs(x.total-nmr.shielding(mf, points=points)['total']).max() < 1e-9
    assert x.atoms is None and 'point 1' in x.report('induced')
    x = ncs(mf, atoms=[1], structure={'lone': {0: 2}, 'bond': {(0, 1): 1, (0, 2): 1}})
    assert 'H1' in x.report() and x.total.shape == (1, 3, 3)
    assert all(d['donor'] != d['acceptor'] for d in x.delocalizations(0, 0))
    other = nbo.nbo(run('O 0 0 0; H 1.2 0 0; H 0 1 0'))
    with pytest.raises(ValueError, match='belong'):
        ncs(mf, result=other)
    with pytest.raises(ValueError, match='spin'):
        ncs(mf, result=nbo.nbo(scf.addons.convert_to_uhf(mf)))
    with pytest.raises(ValueError, match='either'):
        ncs(mf, result=other, threshold=1.8)
    with pytest.raises(ValueError, match='origin'):
        ncs(mf, origin=(0, 0))
    with pytest.raises(ValueError, match='NLMO'):
        ncs(mf, result=x.nbo, nlmo_method='unknown')
    with pytest.raises(ValueError, match='block_size'):
        ncs(mf, block_size=0)
    # Same AO basis and occupied span, but fractional weights and hence a
    # different density. An occupied-projector test alone would accept it.
    c = mf.mo_coeff[:, [0, -1]]
    stale = nbo.nbo(mf, mf.make_rdm1()+.001*(c*[-1, 1]) @ c.T)
    with pytest.raises(ValueError, match='belong'):
        ncs(mf, result=stale)


# ------------------------------------------------------------------------ GPU
def _gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason='no CUDA device')
@pytest.mark.parametrize('xc, spin', [(None, 0), ('b3lyp', 0), ('tpss', 0), (None, 1),
                                      ('b3lyp', 1)])
def test_gpu(xc, spin):
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf
    kw = dict(xc=xc, charge=spin, spin=spin, grid=3)
    ma, mb = run(WATER, **kw), run(WATER, mod=(gscf, gdft), **kw)
    a, b = ncs(ma), ncs(mb)
    assert b.backend == 'gpu'
    assert abs(a.total-b.total).max() < 1e-4
    for s in range(1+spin):
        assert abs(a[s].lewis()-b[s].lewis()).max() < 1e-4
        assert abs(a[s].nlmo()-b[s].nlmo()).max() < 1e-4
    if xc is None:
        options = dict(nao_method='core_first', project_1c=True, nlmo_method='jacobi')
        c, d = ncs(ma, **options), ncs(mb, **options)
        assert abs(d.total-b.total).max() < 1.e-8
        for s in range(1+spin):
            assert abs(c[s].lewis()-d[s].lewis()).max() < 1.e-4
            assert abs(c[s].non_lewis()-d[s].non_lewis()).max() < 1.e-4
