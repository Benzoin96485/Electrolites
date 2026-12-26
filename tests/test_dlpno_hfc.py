"""Spin densities and hyperfine couplings of high-spin DLPNO-CCSD (CPU)."""
import numpy as np
import pytest
from pyscf import cc, df, gto, lib, scf

pytest.importorskip('cupy')
from electrolites import dlpno_hfc, efg_hfc  # noqa: E402
from electrolites.dlpno.ref_uhf import qro  # noqa: E402

# No truncation. The unrelaxed density is then the one of canonical CCSD.
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0., MIN_PNOS=10000)
TIGHT = dict(E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11, MAXITER=200)
AUX = 'cc-pvdz-ri'


def _nh2(basis='6-31g', reference='uhf'):
    mol = gto.M(atom='N 0 0 0; H 0 .8 .6; H .1 -.85 .6', spin=1, basis=basis, verbose=0)
    return _scf(mol, reference)


def _scf(mol, reference='uhf', field=None):
    mf = (scf.UHF if reference == 'uhf' else scf.ROHF)(mol)
    if field is not None:
        h0, fock, energy = mf.get_hcore(), mf.get_fock, mf.energy_elec
        if reference == 'rohf':
            # PySCF's ROHF takes no spin-dependent h1e. Add the field to Fa, Fb and E.
            mf.get_fock = lambda h1e, s1e, vhf, dm, *args, **kw: fock(h0, s1e, vhf+field, dm, *args, **kw)
            mf.energy_elec = lambda dm, h1e, vhf: (energy(dm, h0, vhf)[0]+np.sum(field*np.asarray(dm)), 0.)
        mf.get_hcore = lambda *args: h0+field
    mf.run(conv_tol=1e-12, conv_tol_grad=5e-11, max_cycle=200)
    assert mf.converged
    return mf


def _canonical_ccsd(mf, auxbasis):
    """PySCF UCCSD with fitted integrals on the semicanonical reference orbitals."""
    mol = mf.mol
    c = qro(mf)[0] if np.ndim(mf.mo_occ) == 2 else mf.mo_coeff
    n = mol.nelec
    dm = np.array([c[:, :k] @ c[:, :k].T for k in n])
    vhf = scf.UHF(mol).get_veff(mol, dm)
    fock = mf.get_hcore()+vhf
    coeff = []
    for f, k in zip(fock, n):
        parts = [x @ np.linalg.eigh(x.T @ f @ x)[1] for x in (c[:, :k], c[:, k:])]
        coeff.append(np.hstack(parts))
    ref = scf.UHF(mol)
    ref.mo_coeff = np.array(coeff)
    ref.mo_occ = np.array([np.arange(c.shape[1]) < k for k in n], dtype=float)
    ref.mo_energy = np.array([np.diag(x.T @ f @ x) for x, f in zip(coeff, fock)])
    ref.e_tot = ref.energy_tot(dm=dm, vhf=vhf)
    ref.converged = True
    ref.get_veff = lambda *args, **kwargs: vhf
    b = df.incore.cholesky_eri(mol, auxbasis=auxbasis)
    ref._eri = lib.dot(b.T, b)
    mycc = cc.UCCSD(ref)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = 1e-12, 1e-10, 200
    mycc.kernel()
    mycc.solve_lambda()
    assert mycc.converged and mycc.converged_lambda
    return mycc.e_tot, np.array(mycc.make_rdm1(ao_repr=True))


@pytest.mark.parametrize('reference', ['uhf', 'rohf'])
def test_canonical_limit(reference):
    """Without truncation: energy and unrelaxed density of canonical UCCSD."""
    mf = _nh2(reference=reference)
    energy, exact = _canonical_ccsd(mf, AUX)
    kinds = ('unrelaxed', 'relaxed', 'derivative') if reference == 'uhf' else 'unrelaxed'
    r = dlpno_hfc.kernel(mf, 'dlpno-hfc2', density=kinds, auxbasis=AUX, **FULL, **TIGHT)
    print(reference, r.e_tot-energy, abs(r.dm['unrelaxed']-exact).max())
    assert abs(r.e_tot-energy) < 1e-9
    np.testing.assert_allclose(r.dm['unrelaxed'], exact, rtol=0, atol=2e-8)
    if reference == 'uhf':
        # The PNOs of a complete space do not matter.
        np.testing.assert_allclose(r.dm['relaxed'], r.dm['derivative'], rtol=0, atol=2e-8)
        assert abs(r.dm['relaxed']-r.dm['unrelaxed']).max() > 1e-4
    ref = efg_hfc.hfc(mf, dm=exact, verbose=0)
    for a, b in zip(r.hfc['unrelaxed'], ref):
        np.testing.assert_allclose(a['A'], b['A'], rtol=0, atol=2e-5)


@pytest.mark.parametrize('reference,preset,options', [
    ('uhf', 'dlpno-hfc1', dict(T_CUT_PNO=1e-5, T_CUT_PNO_MP2=1e-6, T_CUT_PAIRS=1e-2)),
    ('rohf', 'normal', dict(frozen_core=True)),
])
def test_density_is_energy_derivative(reference, preset, options):
    """Finite spin-dependent one-electron fields at two step sizes."""
    mf = _nh2(reference=reference)
    mol = mf.mol
    r = dlpno_hfc.kernel(mf, preset, auxbasis=AUX, density=('unrelaxed', 'derivative'),
                         **options, **TIGHT)
    s = mol.intor('int1e_ovlp')
    for d in r.dm.values():
        np.testing.assert_allclose([np.sum(x*s) for x in d], mol.nelec, atol=1e-8, rtol=0)
        np.testing.assert_allclose(d, d.transpose(0, 2, 1), atol=1e-14, rtol=0)
    # A dipole field for alpha and the contact operator of N for beta.
    ao = mol.eval_gto('GTOval', mol.atom_coords()[:1])[0]
    # The dipole lies in the molecular plane. A field that breaks the symmetry
    # changes the rank of the pair densities.
    dipole = np.einsum('x,xij->ij', mol.atom_coord(2), mol.intor('int1e_r'))
    field = np.array([.2*dipole, .02*np.outer(ao, ao)])
    analytic = np.sum(field*r.dm['derivative'])

    def energy(step):
        opts = dict(options)
        solver = dlpno_hfc._solver(_scf(mol, reference, step*field), preset,
                                   opts.pop('frozen_core', False), AUX, 'cpu', dict(opts, **TIGHT))
        solver.kernel()
        # The derivative holds for a fixed selection of pairs and ranks.
        assert [v.shape for v in solver.Xpno] == [v.shape for v in r.solver.Xpno]
        assert np.array_equal(solver.strong, r.solver.strong)
        return solver.e['tot']

    slopes = [(energy(h)-energy(-h))/(2*h) for h in (4e-4, 2e-4)]
    print(reference, preset, analytic, slopes-analytic)
    assert abs((4*slopes[1]-slopes[0])/3-analytic) < 1e-7
    # The orbital response is visible in this test.
    assert abs(np.sum(field*r.dm['unrelaxed'])-analytic) > 1e-5


def test_rotation_and_populations():
    """Tensors turn with the molecule. The spin populations add up to 2S."""
    q = np.linalg.qr(np.array([[1., .3, -.2], [.1, .8, .5], [.4, -.6, .9]]))[0]
    xyz = np.array([[0, 0, 0], [0, 0, 1.34]])
    out = []
    for x in (xyz, xyz @ q.T):
        mol = gto.M(atom=list(zip(('Be', 'H'), x)), spin=1, basis='6-31g', verbose=0)
        out.append(dlpno_hfc.kernel(_scf(mol), 'hfc2', density=('unrelaxed', 'relaxed'),
                                    auxbasis=AUX, **TIGHT))
    a, b = out
    assert abs(a.e_tot-b.e_tot) < 1e-10
    for kind in ('unrelaxed', 'relaxed'):
        for u, v in zip(a.hfc[kind], b.hfc[kind]):
            np.testing.assert_allclose(q @ u['A'] @ q.T, v['A'], rtol=0, atol=1e-5)
            assert abs(np.trace(u['A_dip'])) < 1e-9
        for u, v in zip(a.efg[kind], b.efg[kind]):
            np.testing.assert_allclose(q @ u['V'] @ q.T, v['V'], rtol=0, atol=1e-7)
        for pop in a.populations[kind].values():
            assert abs(pop.sum()-1) < 1e-9


def test_equivalent_atoms():
    """Planar CH3 has degenerate virtual orbitals and a saddle point of the Boys
    sum. Neither may make the three hydrogens different."""
    xyz = [(0, 0, 0)]+[(1.079*np.sin(a), 1.079*np.cos(a), 0) for a in 2*np.pi/3*np.arange(3)]
    mol = gto.M(atom=list(zip('CHHH', xyz)), spin=1, basis='6-31g', verbose=0)
    r = dlpno_hfc.kernel(_scf(mol), 'hfc1', auxbasis=AUX, T_CUT_PNO=1e-6,
                         density=('unrelaxed', 'derivative'), **TIGHT)
    assert r.solver.localization_info['domo']['verified_minimum']
    for kind in ('unrelaxed', 'derivative'):
        h = [x['A_iso'] for x in r.hfc[kind][1:]]
        print(kind, h)
        assert np.ptp(h) < 1e-5


def test_input_checks():
    opts = dlpno_hfc.preset_options('DLPNO_HFC2', T_CUT_DO=1e-2)
    assert (opts['T_CUT_PNO'], opts['T_CUT_DO'], opts['T_CUT_MKN']) == (1e-8, 1e-2, 1e-4)
    with pytest.raises(ValueError, match='preset'):
        dlpno_hfc.preset_options('hfc3')
    mol = gto.M(atom='Be 0 0 0; H 0 0 1.34', spin=1, basis='sto-3g', verbose=0)
    mf = _scf(mol)
    with pytest.raises(ValueError, match='density'):
        dlpno_hfc.kernel(mf, density='linearized')
    with pytest.raises(ValueError, match='driver'):
        dlpno_hfc.kernel(mf, driver='tpu')
    with pytest.raises(ValueError, match='SEPARATE_CORE'):
        dlpno_hfc.kernel(mf, 'normal', T_CUT_PNO_OPEN_CORE_SCALE=1e-3)
    with pytest.raises(NotImplementedError, match='triples'):
        dlpno_hfc.kernel(mf, triples='t1')
    with pytest.raises(ValueError, match='open-shell'):
        dlpno_hfc.kernel(scf.RHF(gto.M(atom='He', verbose=0)))
