"""Empty and all-alpha high-spin pair spaces, including nonzero derivatives."""
import numpy as np
import pytest
from pyscf import cc, df, gto, scf
from scipy.linalg import eigh

from electrolites import dlpno_field
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.udlpno_f12 import UDLPNOCCSDF12


H2 = 'H 0 0 0; H .03 .11 1.123'
H3 = 'H 0 0 0; H .03 .11 .835; H .63 .81 .23'
HEH = 'He .22 .02 .005; H 0 0 .811'
AUX = 'cc-pvdz-ri'
TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9, MAXITER=150)
FULL = dict(T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0., T_CUT_DO=0.,
            T_CUT_DO_IJ=0., T_CUT_DO_UV=-1., T_CUT_MKN=0., T_CUT_PRE=0.,
            T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_TNO=0., T_CUT_TNO_PRE=0.,
            T_CUT_DO_TRIPLES=0., T_CUT_DO_TRIPLES_PRE=0., T_CUT_MKN_TRIPLES=0.,
            T_CUT_MKN_TRIPLES_PRE=0., T_CUT_TRIPLES_WEAK=0., T_CUT_ITER=0.,
            F_CUT=0., F_CUT_T=0., S_CUT=1.e-11)


def _scf(mol, kind):
    mf = (scf.ROHF(mol) if kind == 'rohf' else scf.UHF(mol))
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
    assert mf.converged
    return mf


def _solve(mol, kind, level, **options):
    s = CPUUDLPNO(_scf(mol, kind), reference=kind, auxbasis=AUX,
                  triples=level if level in ('t0', 't1') else None,
                  **dict(TIGHT, **options))
    if level == 'mp2':
        s.stop_after = 'mp2'
    s.kernel()
    return s


def _one_electron(mol, dz=0., field=0.):
    """Independent generalized eigenvalue including nuclear interactions."""
    assert mol.nelec == (1, 0)
    coords = mol.atom_coords()
    coords[-1, 2] += dz
    remade = mol.set_geom_(coords, unit='Bohr', inplace=False)
    h = remade.intor_symmetric('int1e_kin') + remade.intor_symmetric('int1e_nuc')
    h += field * remade.intor_symmetric('int1e_r', comp=3)[2]
    vals, c = eigh(h, remade.intor_symmetric('int1e_ovlp'))
    e = vals[0] + remade.energy_nuc() - field * (remade.atom_charges() @ coords[:, 2])
    return e, np.outer(c[:, 0], c[:, 0])


def _central(f, step):
    return (f(step)-f(-step))/(2*step)


def _check_one(s, level):
    assert not s.sop and s.pl.pairs == [(0, 0)]
    assert s.ncore == s.nda == 0 and s.ns == 1
    assert abs(s.e['lmp2']) < 1e-20 and abs(s.e['corr']) < 1e-20
    assert s.e['tot'] == pytest.approx(_one_electron(s.mol)[0], abs=2e-11, rel=0.)
    if level == 'mp2':
        assert s.e['lmp2_iter'] == 0. and 'ccsd' not in s.e
    else:
        assert s.T2 == {} and len(s.T1) == 1 and s.T1[0].shape == (s.nv(0),)
        if level.startswith('t'):
            assert s.e['t'] == s.e['t0'] == 0.
            if level == 't1':
                assert s.e['t_iter'] == s.e['t0_crude'] == 0.


@pytest.mark.parametrize('kind, level, ri', [('rohf', 'mp2', 'dense'), ('qro', 'ccsd', 'local'),
                                            ('rohf', 't0', 'local'), ('qro', 't1', 'dense')])
def test_one_electron_energy_and_gradient(kind, level, ri):
    mol = gto.M(atom=HEH, basis='6-31g', spin=1, charge=2, verbose=0)
    s = _solve(mol, kind, level, integral_backend=ri)
    _check_one(s, level)
    method = s.Gradients()
    g = method.kernel()
    assert method.profile['spin_pairs'] == 0 and 'lmp2' not in method.diagnostics
    assert abs(g[1, 2]) > .2
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=1e-10, rtol=0.)
    for step in (2.e-4, 1.e-4):
        fd = _central(lambda z: _one_electron(mol, dz=z)[0], step)
        assert abs(g[1, 2]-fd) < 2.e-8
    if ri == 'dense' and level != 'mp2':
        f = UDLPNOCCSDF12(s, '6-31g**').run()
        assert f.pairs == [] and f.domains == {} and f.e_f12 == 0.
        assert f.e_cabs < -1e-6
        assert f.e_tot == pytest.approx(s.e_ref+f.e_cabs, abs=1e-12, rel=0.)


@pytest.mark.parametrize('kind', ['rohf', 'qro'])
def test_fragment_field_is_the_one_electron_density(kind):
    mol = gto.M(atom=HEH, basis='6-31g', spin=1, charge=2, verbose=0)
    s = _solve(mol, kind, 't1', fragments=[[0], [1]])
    _check_one(s, 't1')
    total = dlpno_field.kernel(s)
    _, expected = _one_electron(mol)
    np.testing.assert_allclose(total.spin_dm, [expected, expected*0.], atol=2.e-10, rtol=0.)
    assert abs(total.dipole()[2]) > 1.
    for step in (2.e-4, 1.e-4):
        fd = _central(lambda e: _one_electron(mol, field=e)[0], step)
        assert abs(fd+total.dipole()[2]) < 2.e-8
    for term in ('correlation', 'pairs', 'triples'):
        corr = dlpno_field.kernel(s, term=term)
        np.testing.assert_allclose(corr.spin_dm, 0., atol=3.e-11, rtol=0.)
        np.testing.assert_allclose(corr.dipole(), 0., atol=3.e-11, rtol=0.)
    np.testing.assert_allclose(s.Gradients().fragment_kernel(), 0., atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('symbol, charge, basis', [('H', 0, 'sto-3g'), ('B', 4, '6-31g')])
def test_no_virtual_or_no_freezable_core(symbol, charge, basis):
    mol = gto.M(atom=f'{symbol} 0 0 0', basis=basis, spin=1, charge=charge, verbose=0)
    s = _solve(mol, 'qro', 't0')
    _check_one(s, 't0')
    np.testing.assert_allclose(s.Gradients().kernel(), 0., atol=1.e-10, rtol=0.)
    f = UDLPNOCCSDF12(s, '6-31g**').run()
    assert f.e_f12 == 0. and abs(f.e_obs) < 1.e-20 and np.isfinite(f.e_cabs)


def test_inconsistent_partly_filled_core():
    # Two chemical 1s cores but only one DOMO. Do not guess which one
    # to freeze, or silently freeze a SOMO.
    from electrolites.dlpno.ref_uhf import _frozen_core
    mol = gto.M(atom='B 0 0 0; B 0 0 1.42', basis='sto-3g', spin=1, charge=7, verbose=0)
    with pytest.raises(ValueError, match='more core|More core'):
        _frozen_core(mol, mol.nelec[1], True)
    assert _frozen_core(mol, mol.nelec[1], False) == 0


def _canonical(mf):
    """Independent, dense, spin-orbital CCSD(T) for a pure-alpha determinant.

    Local CC uses an exact SCF Fock matrix but fitted two-body terms.
    Install the difference of the mean fields in the one-electron
    Hamiltonian. The new alpha Fock at the same density is exactly the
    original. Compare correlation energies only.
    """
    mol = mf.mol
    aux = df.addons.make_auxmol(mol, AUX)
    t = df.incore.aux_e2(mol, aux).reshape(mol.nao**2, -1)
    g = (t @ np.linalg.solve(aux.intor('int2c2e'), t.T)).reshape((mol.nao,)*4)
    d = np.asarray(mf.make_rdm1())[0]
    j = np.einsum('pqrs,rs->pq', g, d)
    k = np.einsum('prsq,rs->pq', g, d)
    h = mf.get_fock()[0]-j+k
    ref = scf.UHF(mol)
    ref._eri = g
    ref.get_hcore = lambda *args, **kwargs: h
    ref.run(dm0=mf.make_rdm1(), conv_tol=1e-13, conv_tol_grad=1e-10)
    assert ref.converged
    np.testing.assert_allclose(ref.make_rdm1()[0], d, atol=1e-7, rtol=0.)
    gh = scf.addons.convert_to_ghf(ref)
    gh._eri = g
    gh.get_hcore = lambda *args, **kwargs: np.kron(np.eye(2), h)
    full = cc.GCCSD(gh).run(conv_tol=1e-13, conv_tol_normt=1e-11)
    assert full.converged
    return full.e_corr, full.ccsd_t()


@pytest.mark.parametrize('atom, n', [(H2, 2), (H3, 3)])
def test_all_alpha_ccsd_and_triples(atom, n):
    mol = gto.M(atom=atom, spin=n, basis='6-31g', verbose=0)
    # A 1e-4 bohr quotient magnifies the stopping error in the energies.
    # Require the same tight solve at the center and on both sides.
    settings = dict(FULL, E_CONVERGENCE=1.e-13, R_CONVERGENCE=1.e-11)
    with np.errstate(divide='raise', invalid='raise'):
        s = _solve(mol, 'qro', 't1', **settings)
        grad = s.Gradients().kernel([1])
    assert s.nda == 0 and len(s.sop) == n*(n-1)
    assert len(s.sot) == n-2 and abs(s.e['ccsd']) > 1e-4
    assert (s.e['t'] == 0. if n == 2 else abs(s.e['t']) > 1e-8)
    np.testing.assert_allclose([s.e['ccsd'], s.e['t']], _canonical(s.mf), atol=3e-10, rtol=0.)

    def energy(z):
        coords = mol.atom_coords()
        coords[1, 2] += z
        displaced = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return _solve(displaced, 'qro', 't1', **settings).e['tot']

    for step in (2.e-4, 1.e-4):
        assert abs(grad[0, 2]-_central(energy, step)) < 1e-8


def test_empty_spin_pairs_retain_other_energy_sources():
    # Two alpha electrons, only their diagonals retained. The removed
    # pair still contributes the semicanonical estimate.
    mol = gto.M(atom=H2, spin=2, basis='6-31g', verbose=0)
    s = _solve(mol, 'rohf', 'ccsd', T_CUT_PAIRS_MP2=.5)
    assert not s.sop and s.e_lmp2 == 0. and abs(s.e['sc_lmp2']) > 1.e-5
    assert abs(s.e['corr']-s.e['sc_lmp2']) < 1.e-10
    # Three electrons, including a frozen core. The active QRO
    # determinant still admits singles. The T1 equations must run.
    mol = gto.M(atom='B 0 0 0; H .02 .1 .89', spin=1, charge=3, basis='6-31g', verbose=0)
    q = _solve(mol, 'qro', 'ccsd')
    assert q.ncore == 1 and not q.sop and q.e['lmp2'] == 0.
    assert np.linalg.norm(q.T1[0]) > 1.e-6
    assert q.e['ccsd'] < -1.e-10
    with pytest.raises(ValueError, match='active doubly occupied orbital'):
        _solve(mol, 'qro', 'ccsd', cc_convention='nev_doublet')


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no CUDA device')
    pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('kind, level', [('rohf', 'mp2'), ('qro', 'ccsd'), ('rohf', 't1')])
def test_device_wrapper(kind, level):
    _device()
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.dlpno_mp2 import DLPNO_MP2
    mol = gto.M(atom='H 0 0 0; H .03 .11 .835', spin=1, charge=1, basis='6-31g', verbose=0)
    mf = _scf(mol, kind)
    # PySCF scf.UHF(mol) specializes to HF1e here. The corresponding
    # GPU4PySCF class is absent. Use the host UHF input to the GPU wrapper.
    if kind == 'rohf':
        mf = mf.to_gpu()
    if level == 'mp2':
        cc = DLPNO_MP2(mf, auxbasis=AUX, **TIGHT)
    else:
        cc = DLPNO_CCSD_T(mf, triples=None if level == 'ccsd' else level, auxbasis=AUX, **TIGHT)
    cc.kernel()
    _check_one(cc.solver, level)
    method = cc.nuc_grad_method(backend='cupy', integral_backend='local', ri_backend='gpu')
    g = method.kernel([1])
    fd = _central(lambda z: _one_electron(mol, dz=z)[0], 1.e-4)
    assert abs(g[0, 2]-fd) < 2.e-8 and abs(fd) > .05


@pytest.mark.parametrize('stability', ['check', 'follow'])
def test_device_empty_singles_field(stability):
    _device()
    from electrolites.dlpno_mp2 import DLPNO_MP2

    mol = gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    obj = DLPNO_MP2(_scf(mol, 'qro'), auxbasis=AUX, fragments=[[0]], uhf_stability=stability)
    obj.kernel()
    assert obj.e['singles'] == 0.
    field = dlpno_field.kernel(obj, term='singles', backend='cupy', ri_backend='gpu')
    np.testing.assert_array_equal(field.spin_dm, np.zeros((2, 1, 1)))


@pytest.mark.parametrize('atom, n', [(H2, 2), (H3, 3)])
def test_device_all_alpha(atom, n):
    _device()
    from electrolites.dlpno.uhf import UDLPNO

    mol = gto.M(atom=atom, spin=n, basis='6-31g', verbose=0)
    cpu = _solve(mol, 'qro', 't1', **FULL)
    gpu = UDLPNO(cpu.mf, reference='qro', triples='t1', auxbasis=AUX, c_lmo=cpu.orb.C_lmo,
                 **TIGHT, **FULL)
    gpu.kernel()
    for key in ('lmp2', 'ccsd', 't0', 't', 'tot'):
        assert abs(gpu.e[key]-cpu.e[key]) < 1e-9
    g = gpu.nuc_grad_method(backend='cupy', integral_backend='local', ri_backend='gpu')
    np.testing.assert_allclose(g.kernel([1]), cpu.Gradients().kernel([1]), atol=1.e-8, rtol=0.)
    x = UDLPNOCCSDF12(cpu, '6-31g**').run()
    y = UDLPNOCCSDF12(gpu, '6-31g**').run()
    assert len(y.pairs) == n*(n-1)//2 and {p['spin'] for p in y.pairs} == {'aa'}
    assert abs(y.e_f12-x.e_f12) < 1.e-9 and abs(y.e_tot-x.e_tot) < 1.e-9
