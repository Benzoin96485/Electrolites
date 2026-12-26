"""Independent Slater integrals, derivatives, spin and external ZNDDO checks."""
import json

import numpy as np
import pytest
from pyscf import gto

from benchmarks.znddo import ARCHIVE, determinant, model
from electrolites._ndo_integrals import gamma
from electrolites._ndo_parameters import parameters
from electrolites.znddo import ZNDDO
from electrolites.znddo_integrals import _bond, _local, interaction, onsite

DATA = json.loads(ARCHIVE.read_text())
ROWS = DATA['results']


def _tracked(key, backend='cpu'):
    mf = model(DATA, key, backend)
    dm, _ = determinant(mf, ROWS[key])
    mf.kernel(dm, mom=True)
    return mf


@pytest.mark.parametrize('method', ['ZNDDO/1', 'ZNDDO/2'])
@pytest.mark.parametrize('r', [.65, 1.4, 4., 10.])
def test_h2_closed_form(method, r):
    """Normalized 1s Slater Coulomb, overlap, bonding energy and derivative."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='bohr', basis='sto-3g', verbose=0)
    mf = ZNDDO(mol, method).run()
    h = parameters('H', 'ZINDO/'+method[-1])
    z, beta = h.shells[0][1], h.beta[0]
    t = z*r
    s = np.exp(-t)*(1+t+t*t/3)
    ds = -z*np.exp(-t)*t*(1+t)/3
    poly = 1+11*t/8+3*t*t/4+t**3/6
    dpoly = 11/8+1.5*t+t*t/2
    j = (1-np.exp(-2*t)*poly)/r
    dj = (z*np.exp(-2*t)*(2*poly-dpoly)-j)/r
    e = 2*(h.u[0]-beta*s)+5*z/16-1.5*j+1/r
    de = -2*beta*ds-1.5*dj-1/r**2
    assert abs(mf.e_tot-e) < 1e-12
    np.testing.assert_allclose(mf.gradient(), [[0, 0, -de], [0, 0, de]], atol=2e-12, rtol=0)


def _average(atom):
    weight = np.eye(len(atom.shells))[atom.angular].T
    return weight/weight.sum(axis=1, keepdims=True)


@pytest.mark.parametrize('left,right', [
    ('H', 'H'), ('C', 'N'), ('Br', 'C'), ('Fe', 'H'), ('Li', 'Fe'), ('Zn', 'Ti'),
    ('Fe', 'Cu'), ('Si', 'Ti')])
@pytest.mark.parametrize('direction,r', [([0., 0., 1.], .75), ([.4, .8, .3], 2.6),
                                         ([1., 1., 1.], 6.8), ([.2, .7, -.3], 40.)])
def test_multipoles(left, right, direction, r):
    a, b = [parameters(k, 'ZINDO/1') for k in (left, right)]
    u = direction/np.linalg.norm(direction)
    vec = u*r
    q = interaction(a, b, vec)
    dq = interaction(a, b, vec, derivative=True)
    inv = interaction(b, a, -vec)
    dinv = interaction(b, a, -vec, derivative=True)
    for ref in (inv.transpose(2, 3, 0, 1), q.swapaxes(0, 1), q.swapaxes(2, 3)):
        np.testing.assert_allclose(q, ref, atol=3e-12, rtol=0)
    np.testing.assert_allclose(dq, -dinv.transpose(0, 3, 4, 1, 2), atol=3e-12, rtol=0)
    # The independent spherical-charge integral is the double shell trace.
    g, dg = gamma(a, b, r)
    wa, wb = _average(a), _average(b)
    mono = wa @ np.einsum('iikk->ik', q) @ wb.T
    dmono = wa @ np.einsum('xiikk->xik', dq) @ wb.T
    np.testing.assert_allclose(mono, wa @ g @ wb.T, atol=3e-12, rtol=0)
    np.testing.assert_allclose(dmono, u[:, None, None]*(wa @ dg @ wb.T), atol=3e-12, rtol=0)
    for i, step in enumerate(2e-5*np.eye(3)):
        fd = (interaction(a, b, vec+step)-interaction(a, b, vec-step))/4e-5
        np.testing.assert_allclose(dq[i], fd, atol=3e-9, rtol=0)
    ref = _bond(a.shells, b.shells, r, 80)
    for value, limit in zip(_local(a.shells, b.shells, r), ref):
        np.testing.assert_allclose(value, limit, atol=3e-12, rtol=0)


def _dense_eri(mf):
    g = np.zeros((mf.nao,)*4)
    xyz = mf.mol.atom_coords()
    for i, (a, ia) in enumerate(zip(mf._atoms, mf._slices)):
        for j, (b, jb) in enumerate(zip(mf._atoms, mf._slices)):
            g[ia, ia, jb, jb] = onsite(a) if i == j else interaction(a, b, xyz[j]-xyz[i])
    return g


@pytest.mark.parametrize('key', ['1_water', '2_oh', '2_mnh', '1_cu2cl2', '1_fecl2'])
def test_dense_eri(key):
    mf = _tracked(key)
    g = _dense_eri(mf)
    dm = mf.make_rdm1()
    spin = dm if mf.unrestricted else np.stack([dm, dm])*.5
    v = np.einsum('ijkl,skl->ij', g, spin)-np.einsum('ikjl,skl->sij', g, spin)
    np.testing.assert_allclose(v if mf.unrestricted else v[0], mf.get_veff(dm),
                               atol=5e-13, rtol=0)
    expected = np.sum(spin*(mf.get_hcore()+.5*v))+mf.energy_nuc()
    assert abs(mf.e_tot-expected) < 3e-12
    rng = np.random.default_rng(1291)
    c = [rng.normal(size=(mf.nao, n)) for n in (1, 3, 2, 4)]
    transformed = np.einsum('pqrs,pi,qj,rk,sl->ijkl', g, *c, optimize=True)
    np.testing.assert_allclose(mf._mo_eri(*c), transformed, atol=2e-12, rtol=0)


@pytest.mark.parametrize('key', ['1_water', '2_cation', '1_oh', '1_mnh', '2_scf3',
                                 '1_cu2cl2', '2_ticl4', '1_fecl2', '2_fecl2_beta'])
def test_stationary_gradient(key):
    mf = _tracked(key)
    xyz = mf.mol.atom_coords()
    g = mf.gradient()
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=3e-13)
    np.testing.assert_allclose(np.cross(xyz, g).sum(axis=0), 0, atol=2e-8)
    dm = mf.make_rdm1()
    direction = np.random.default_rng(302).normal(size=xyz.shape)
    direction /= np.linalg.norm(direction)

    def energy(h):
        displaced = mf.mol.set_geom_(xyz+h*direction, unit='bohr', inplace=False)
        new = model(DATA, key).reset(displaced)
        return new.kernel(dm, mom=True)

    analytic = np.sum(direction*g)
    # Four-point derivative, same electronic state on both sides.
    h = 2e-4
    fd = (energy(-2*h)-8*energy(-h)+8*energy(h)-energy(2*h))/(12*h)
    assert abs(fd-analytic) < 1e-8


@pytest.mark.parametrize('key', [
    '1_h2', '2_h2', '1_water', '2_water', '2_oh', '1_cation', '2_nh4', '1_hbr',
    '2_br2', '1_co_beta', '2_co_ndopi', '1_zncl2', '2_vh', '1_mnh', '2_cu2cl2',
    '1_fecl2_beta', '2_cocl2', '1_scf3', '2_ticl4', '1_znh2_tight'])
def test_orca7_branch(key):
    row = ROWS[key]
    mf = model(DATA, key)
    seed, order = determinant(mf, row)
    h = mf.get_hcore()[np.ix_(order, order)][np.tril_indices(mf.nao)]
    np.testing.assert_allclose(h, np.array(row['hcore'])*1e-6, atol=5.5e-7, rtol=0)
    assert abs(mf.kernel(seed, mom=True)-row['energy']) < 8e-6
    np.testing.assert_allclose(mf.gradient().ravel(), row['gradient'], atol=2.1e-4, rtol=0)


@pytest.mark.parametrize('key', [k for k in ROWS if k.endswith('_control')])
def test_equal_printed_parameters(key):
    assert abs(_tracked(key).e_tot-ROWS[key]['energy']) < 2e-8


@pytest.mark.parametrize('key', ['1_water', '2_oh', '2_cu2cl2', '1_ticl4', '2_mnh', '1_scf3'])
def test_unseeded_reference(key):
    mf = model(DATA, key)
    assert abs(mf.kernel()-ROWS[key]['energy']) < 8e-6
    np.testing.assert_allclose(mf.gradient(), _tracked(key).gradient(), atol=1e-8, rtol=0)


def _excite(state, hole, particle):
    """Apply a†_particle a_hole to an integer spin-orbital occupancy mask."""
    if not state & (1 << hole) or state & (1 << particle):
        return None
    state ^= 1 << hole
    count = (state & ((1 << hole)-1)).bit_count()+(state & ((1 << particle)-1)).bit_count()
    return state | (1 << particle), (-1)**count


def _s2_determinants(mf, cis, frozen=0):
    """Explicit CIS determinant list acted on by the spin-raising operator."""
    n = mf.nao
    na, nb = mf.nelec
    sz = (na-nb)*.5
    state = (1 << na)-1 | (((1 << nb)-1) << n)
    ca, cb = mf.mo_coeff
    ov = ca.T @ cb
    raised = {}
    for spin, block in enumerate(cis.amplitudes):
        for i in range(block.shape[1]):
            for a in range(block.shape[2]):
                ex, sign = _excite(state, spin*n+frozen+i, spin*n+mf.nelec[spin]+a)
                for p in range(n):
                    for q in range(n):
                        target = _excite(ex, n+q, p)
                        if target:
                            det, phase = target
                            raised[det] = (raised.get(det, 0.)
                                           + sign*phase*ov[p, q]*block[:, i, a])
    return sz*(sz+1)+sum(x*x for x in raised.values())


@pytest.mark.parametrize('key', ['1_oh', '2_oh', '1_fecl2', '2_mnh'])
def test_cis_spin_determinants(key):
    mf = _tracked(key)
    for frozen, nvir in [(0, None), (1, min(2, mf.nao-max(mf.nelec)))]:
        cis = mf.cis(frozen=frozen, nvir=nvir)
        expected = _s2_determinants(mf, cis, frozen)
        np.testing.assert_allclose(cis.spin_square, expected, rtol=0, atol=1e-13)
    if key.endswith('_oh'):
        lines = ROWS[key+'_cis']['states']
        reported = [float(x.split('<S**2> =')[1].split()[0]) for x in lines]
        assert min(reported) < 0
        assert min(mf.cis().spin_square) >= .75


@pytest.mark.parametrize('key,roots', [('1_oh', 8), ('2_oh', 8), ('1_fecl2', 122),
                                       ('2_fecl2', 40), ('1_mnh', 16), ('2_mnh', 16),
                                       ('1_ticl4', 16), ('2_ticl4', 16)])
def test_cis_root_count(key, roots):
    mf = _tracked(key)
    e = mf.cis(4).energies
    expanded = np.array(ROWS[key+'_xn_'+str(roots)]['ev'])/27.2113834
    np.testing.assert_allclose(e, expanded, rtol=0, atol=5e-6)
    if key in ('1_fecl2', '2_fecl2', '1_mnh', '1_ticl4', '2_ticl4'):
        small = np.array(ROWS[key+'_cis']['ev'])/27.2113834
        assert np.max(abs(e-small)) > 1e-3


@pytest.mark.parametrize('key', ['1_water', '2_oh', '1_cucl', '2_mnh'])
def test_dense_cis_mp2(key):
    mf = _tracked(key)
    g = _dense_eri(mf)
    coeff = mf.mo_coeff if mf.unrestricted else [mf.mo_coeff]*2
    energies = mf.mo_energy if mf.unrestricted else [mf.mo_energy]*2
    occupied, virtual, eps_occ, eps_vir = [], [], [], []
    for n, c, eps in zip(mf.nelec, coeff, energies):
        occupied.append(c[:, :n])
        virtual.append(c[:, n:])
        eps_occ.extend(eps[:n])
        eps_vir.extend(eps[n:])
    o = np.hstack(occupied)
    v = np.hstack(virtual)
    si = np.repeat([0, 1], mf.nelec)
    sa = np.repeat([0, 1], mf.nao-np.array(mf.nelec))
    allowed = si[:, None] == sa
    d = np.array(eps_vir)-np.array(eps_occ)[:, None]
    # Direct spin-orbital product tensor, including both spins for RHF.
    pair = np.einsum('pi,qa,ia->pqia', o, v, allowed)
    iajb = np.einsum('pqrs,pqia,rsjb->iajb', g, pair, pair, optimize=True)
    ijab = np.einsum('pqrs,pi,qj,ra,sb->iajb', g, o, o, v, v, optimize=True)
    ijab *= (si[:, None, None, None] == si[None, None, :, None])
    ijab *= (sa[None, :, None, None] == sa)
    # Full spin-conserving CIS, separate the two spin-adapted RHF blocks.
    mat = (iajb-ijab)[allowed][:, allowed]+np.diag(d[allowed])
    if mf.unrestricted:
        reference = np.linalg.eigvalsh(mat)
        computed = mf.cis().energies
    else:
        reference = np.linalg.eigvalsh(mat)
        computed = np.sort(np.r_[mf.cis().energies, mf.cis(singlet=False).energies])
    np.testing.assert_allclose(computed, reference, atol=2e-12, rtol=0)
    # Sum once over each pair of occupied and each pair of virtual spin orbitals.
    corr = 0.
    for i, j in zip(*np.tril_indices(len(si), -1)):
        for a, b in zip(*np.tril_indices(len(sa), -1)):
            corr -= (iajb[i, a, j, b]-iajb[i, b, j, a])**2/(d[i, a]+d[j, b])
    assert abs(mf.mp2().e_corr-corr) < 3e-12


def test_znh2_inversion():
    above, below = _tracked('1_znh2'), _tracked('1_znh2_tight')
    assert above.scf_summary['gaps'][0] < -.009
    assert above.e_tot-below.e_tot > .35
    stability = above.stability()
    assert not stability.stable and stability.curvature < -1.33
    h = .002
    plus, minus = [above.energy_tot(stability.perturbed_density(above, s)) for s in (h, -h)]
    assert abs((plus+minus-2*above.e_tot)/h**2-stability.curvature) < 1e-5
    with pytest.raises(ValueError, match='positive'):
        above.mp2()


def test_guards():
    mol = model(DATA, '1_water').mol
    with pytest.raises(ValueError, match='ZNDDO'):
        ZNDDO(mol, 'ZINDO/1')
    with pytest.raises(ValueError, match='positive'):
        ZNDDO(mol, pp_sigma=-1.)
    with pytest.raises(ValueError, match='positive'):
        ZNDDO(mol, parameters={'O': {'betap': -20.}})
    with pytest.raises(ValueError, match='no validated ZNDDO parameters'):
        model(DATA, '1_sbh')
    for unsupported in ("Y", "I"):
        with pytest.raises(ValueError, match="no validated ZNDDO parameters"):
            ZNDDO(gto.M(atom=f"{unsupported} 0 0 0", basis="sto-3g", spin=1, verbose=0))
    mf = ZNDDO(mol, 'znddo_1')
    with pytest.raises(ValueError, match='converge'):
        mf.gradient()
    mf.max_memory = .00001
    with pytest.raises(MemoryError):
        mf.kernel()
    mol.set_geom_(mol.atom_coords()*1.1, unit='bohr')
    with pytest.raises(ValueError, match='reset'):
        mf.kernel()
    with pytest.raises(ValueError, match='coincident'):
        interaction(mf._atoms[0], mf._atoms[1], np.zeros(3))


@pytest.mark.parametrize('key', ['1_water', '2_oh', '2_cu2cl2', '1_fecl2'])
def test_gpu(key):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    cpu, gpu = _tracked(key), _tracked(key, 'gpu')
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    assert abs(cpu.e_tot-gpu.e_tot) < 3e-12
    np.testing.assert_allclose(cpu.gradient(), gpu.gradient(), atol=4e-9, rtol=0)
    np.testing.assert_allclose(cpu.make_rdm1(), gpu.make_rdm1().get(), atol=1e-8, rtol=0)
    np.testing.assert_allclose(cpu.cis(4).energies, gpu.cis(4).energies, atol=2e-9, rtol=0)
    np.testing.assert_allclose(cpu.cis(4).spin_square, gpu.cis(4).spin_square, atol=2e-9)
    assert abs(cpu.mp2().e_corr-gpu.mp2().e_corr) < 2e-10


def test_znh2_unseeded_mode_following():
    # Obtain both ORCA branches without reading their MO coefficients.
    mf = model(DATA, '1_znh2')
    mf.level_shift = .3
    assert abs(mf.kernel()-ROWS['1_znh2']['energy']) < 5e-6
    mf.level_shift = 0.
    for _ in range(2):
        prev = mf.e_tot
        mode = mf.stability()
        assert not mode.stable
        mf.kernel(mode.perturbed_density(mf, angle=.8))
        assert mf.e_tot < prev-.01
    assert mf.stability().stable
    assert abs(mf.e_tot-ROWS['1_znh2_tight']['energy']) < 5e-6


@pytest.mark.parametrize('key', ['1_ti', '2_ti', '1_zcatom', '2_zcatom', '1_znh2'])
def test_printed_inverted_gap(key):
    mf = _tracked(key)
    # Use the raw orbital table, independent of PrintMOs and SCF energies.
    table = np.array([s.split() for s in ROWS[key]['orbitals']], float)
    gaps = []
    for block in np.split(table, len(mf._occupied)):
        occupied = block[:, 1] > 0
        gaps.append(block[~occupied, 2].min()-block[occupied, 2].max())
    assert max(gaps) < -.009
    np.testing.assert_allclose(mf.scf_summary['gaps'], gaps, atol=2e-6, rtol=0)
