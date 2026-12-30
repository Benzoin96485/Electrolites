"""Spin densities and hyperfine couplings of high-spin DLPNO-CCSD (CPU)."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_hfc_fields import AUX, TIGHT, canonical, controls
from electrolites import dlpno_hfc, efg_hfc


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


@pytest.mark.parametrize('reference', ['uhf', 'rohf'])
def test_canonical_limit(reference):
    """Without truncation: energy and unrelaxed density of canonical UCCSD."""
    mf = _nh2(reference=reference)
    energy, exact = canonical(mf, AUX)
    kinds = ('unrelaxed', 'derivative')
    r = dlpno_hfc.kernel(mf, 'full', density=kinds, auxbasis=AUX,
                         qro_fock='spin_blocks' if reference == 'uhf' else 'average', **TIGHT)
    print(reference, r.e_tot-energy, abs(r.dm['unrelaxed']-exact).max())
    assert abs(r.e_tot-energy) < 1e-9
    np.testing.assert_allclose(r.dm['unrelaxed'], exact, rtol=0, atol=2e-8)
    assert abs(r.dm['derivative']-r.dm['unrelaxed']).max() > 1e-4
    ref = efg_hfc.hfc(mf, dm=exact, verbose=0)
    for a, b in zip(r.hfc['unrelaxed'], ref):
        np.testing.assert_allclose(a['A'], b['A'], rtol=0, atol=2e-5)


@pytest.mark.parametrize('reference,preset,options', [
    ('uhf', 'normal', dict(T_CUT_PNO=1e-5, T_CUT_PNO_MP2=1e-6, T_CUT_PAIRS=1e-2,
                           qro_fock='spin_blocks', frozen_core=True)),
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
    print(reference, preset, analytic, np.asarray(slopes)-analytic)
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
        out.append(dlpno_hfc.kernel(_scf(mol), 'tight', density=('unrelaxed', 'derivative'),
                                    auxbasis=AUX, **TIGHT))
    a, b = out
    assert abs(a.e_tot-b.e_tot) < 1e-10
    for kind in ('unrelaxed', 'derivative'):
        for u, v in zip(a.hfc[kind], b.hfc[kind]):
            np.testing.assert_allclose(q @ u['A'] @ q.T, v['A'], rtol=0, atol=1e-5)
            assert abs(np.trace(u['A_dip'])) < 1e-9
        for u, v in zip(a.efg[kind], b.efg[kind]):
            np.testing.assert_allclose(q @ u['V'] @ q.T, v['V'], rtol=0, atol=1e-7)
        for pop in a.populations[kind].values():
            assert abs(pop.sum()-1) < 1e-9


def test_two_somos_and_degenerate_virtuals():
    mol = gto.M(atom='N 0 0 0; H .2 .1 1.05', spin=2, basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    energy, exact = canonical(mf, AUX)
    r = dlpno_hfc.kernel(mf, 'full', auxbasis=AUX, qro_fock='spin_blocks', **TIGHT)
    assert r.solver.ns == 2
    assert abs(r.e_tot-energy) < 1e-9
    np.testing.assert_allclose(r.dm['unrelaxed'], exact, rtol=0, atol=2e-8)
    for pop in r.populations['unrelaxed'].values():
        assert abs(pop.sum()-2) < 1e-9


def test_selected_frozen_core_is_the_canonical_one():
    mf = _nh2()
    energy, exact = canonical(mf, AUX, frozen=1)
    common = dict(pno='full', auxbasis=AUX, frozen_core=True, **TIGHT)
    r = dlpno_hfc.kernel(mf, qro_fock='spin_blocks', **common)
    old = dlpno_hfc.kernel(mf, **common)
    assert abs(r.e_tot-energy) < 1e-9
    np.testing.assert_allclose(r.dm['unrelaxed'], exact, rtol=0, atol=2e-8)
    assert abs(old.e_tot-energy) > 1e-7
    assert abs(old.dm['unrelaxed']-exact).max() > 1e-6


@pytest.mark.parametrize('mode', ['average', 'spin_blocks'])
def test_unrelaxed_uses_exact_parent_frame(mode, monkeypatch):
    from electrolites.dlpno import open_gradient, open_orbitals

    # Almost planar methyl with a small distortion and a frozen 1s orbital.
    mol = gto.M(atom='C 0 0 0; H 0 1.079 .01; H .934 -.54 -.005; H -.93 -.55 .02',
                spin=1, basis='6-31g', verbose=0)
    mf = _scf(mol)
    ref_e, ref_dm = canonical(mf, AUX, frozen=1, qro_fock=mode)
    solver = dlpno_hfc._solver(mf, 'full', True, AUX, 'cpu', dict(qro_fock=mode, **TIGHT))
    solver.kernel()
    assert abs(solver.e['tot']-ref_e) < 1e-9
    xyz = solver.orb.C_lmo.copy()

    def unexpected(*args, **kwargs):
        pytest.fail('unrelaxed density must not reoptimize the orbitals')

    monkeypatch.setattr(open_gradient, 'stationary_boys', unexpected)
    monkeypatch.setattr(open_orbitals, '_boys', unexpected)
    monkeypatch.setattr(open_orbitals, '_uhf', unexpected)
    method = solver.nuc_grad_method(level='ccsd')
    _, _, response, energy = method.replay(fixed_pnos=True)
    np.testing.assert_array_equal(response.orb.C_lmo.v, xyz)
    assert method.diagnostics['fixed_frame']
    assert abs(method.diagnostics['energy_error']) < 1e-9
    with pytest.raises(ValueError, match='unrelaxed'):
        response.density(energy, relaxed=True)
    with pytest.raises(ValueError, match='orbital response'):
        response.gradient(energy, [0])
    np.testing.assert_allclose(response.density(energy), ref_dm, rtol=0, atol=2e-8)
    np.testing.assert_array_equal(solver.orb.C_lmo, xyz)
    monkeypatch.setattr(solver.mf, 'converged', False)
    with pytest.raises(RuntimeError, match='converged'):
        method.replay(fixed_pnos=True)
    assert method.energy is None and not method.diagnostics


def test_analytic_tensors_as_scalar_energy_derivatives():
    # An independent contact operator and two mixed derivatives of 1/r.
    for kind, observable, expected, values in controls():
        tol = 3e-6 if observable != 'efg_xz' else 2e-8
        assert abs((4*values[1]-values[0])/3-expected) < tol, (kind, observable, values)


def test_local_ri_and_dense_density(monkeypatch):
    from electrolites.dlpno.local_integrals import LocalRIBlocks

    def reject(*args):
        pytest.fail('a one-electron field must not request nuclear derivative integrals')

    monkeypatch.setattr(LocalRIBlocks, '_contract_ip1', reject)
    mol = gto.M(atom='Be 0 0 0; H .2 .3 1.34', spin=1, basis='6-31g', verbose=0)
    mf = _scf(mol)
    opts = dict(auxbasis=AUX, density=('unrelaxed', 'derivative'), **TIGHT)
    local = dlpno_hfc.kernel(mf, integral_backend='local', atoms=iter([1]), **opts)
    dense = dlpno_hfc.kernel(mf, integral_backend='dense', **opts)
    for kind in opts['density']:
        np.testing.assert_allclose(dense.dm[kind], local.dm[kind], atol=3e-9, rtol=0)
        assert len(local.hfc[kind]) == 1
        assert local.hfc[kind][0]['atom'] == 1
        assert local.efg[kind][0]['atom'] == 1
    stats = local.diagnostics['derivative']['ri']['integral_blocks']
    assert stats['ri_backtransform_atoms'] > 0 and stats['metric_backtransform_atoms'] == 0


def test_reject_unsupported_requests():
    mol = gto.M(atom='Be 0 0 0; H 0 0 1.34', spin=1, basis='sto-3g', verbose=0)
    mf = _scf(mol)
    for kw in (dict(density='linearized'), dict(density=['derivative']*2),
               dict(pno='dlpno-hfc1'), dict(pno='hfc2'), dict(driver='tpu'),
               dict(backend='tpu'), dict(atoms=[-1]), dict(atoms=[0, 0]),
               dict(pno='full', T_CUT_PNO=1e-7)):
        with pytest.raises(ValueError):
            dlpno_hfc.kernel(mf, **kw)
    with pytest.raises(NotImplementedError, match='triples'):
        dlpno_hfc.kernel(mf, triples='t1')
    with pytest.raises(ValueError, match='open-shell'):
        dlpno_hfc.kernel(scf.RHF(gto.M(atom='He', verbose=0)))
    with pytest.raises(RuntimeError, match='converged'):
        dlpno_hfc.kernel(scf.UHF(mol))
    with pytest.raises(ValueError, match='densities'):
        dlpno_hfc.spin_populations(mol, mf.make_rdm1().sum(axis=0))
