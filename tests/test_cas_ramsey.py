"""Isolated-multiplet centroid response vs all-M spinors and finite fields."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from pyscf.data import nist
from pyscf.fci import direct_spin1

from benchmarks.cas_ramsey import CASES, H3, fields, reference, spectral, spinor
from electrolites import cas_ramsey as cr


def gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    return cp


@pytest.mark.parametrize('case', CASES)
def test_all_spinors(case):
    mf, n, ne, root = reference(case)
    q = cr.spin_spin(mf, n, ne, [(0, 1), (1, 0)], root=root)
    model = spinor(mf, n, ne, root)
    assert abs(q['e_tot']-model[3]) < 2.e-11
    assert len(q['ms']) == mf.mol.spin+1
    assert q['spin_isotropy_error'] < 1.e-9
    assert q['residual'] < 1.e-10
    for t, ref in spectral(model).items():
        ab, ba = q['K'][t]
        np.testing.assert_allclose(ab, ba.T, atol=2.e-9)
        np.testing.assert_allclose(ab, ref, atol=5.e-6 if t in ('dso', 'total') else 2.e-9,
                                   rtol=0.)
        if t in ('fc', 'sd', 'fc_sd'):
            np.testing.assert_allclose(q['K'][t], q['K_longitudinal'][t]+q['K_transverse'][t],
                                       atol=1.e-10)
    assert abs(q['K_iso']['fc_sd']).max() < 1.e-9
    assert abs(q['K_fc'][0]) > .01
    raw = q['K_spin_ms']
    assert raw.shape == (len(q['ms']), 3, 2, 7, 7)
    np.testing.assert_allclose(raw, raw[::-1, ::-1], atol=1.e-10)
    np.testing.assert_allclose(q['K_fc'], raw[:, 1, :, 0, 0].mean(0), atol=1.e-10)
    np.testing.assert_allclose(q['K_fc'], raw[:, ::2, :, 0, 0].sum(1).mean(0), atol=1.e-10)
    if case == 'quartet':
        # All three alpha orbitals are occupied. No same-M excited state
        # exists there, yet the complete multiplet has a nonzero response.
        assert abs(raw[0, 1]).max() < 1.e-12
        assert abs(raw[0, 0, 0, 0, 0]) > .01
    if case in ('carbene', 'triplet'):
        assert abs(q['K_fc'][0]-raw[0, 1, 0, 0, 0]) > 1.


@pytest.mark.parametrize('case,step', [('doublet', .0003), ('triplet', .0006)])
def test_split_cluster_fields(case, step):
    mf, n, ne, root = reference(case)
    q = cr.spin_spin(mf, n, ne, [(0, 1)], root=root)
    model = spinor(mf, n, ne, root)
    a, ov = fields(model, step)
    b, ov2 = fields(model, step/2)
    assert .999 < ov < ov2
    for term, t in q['K'].items():
        np.testing.assert_allclose((4*b[term]-a[term])/3, t[0], atol=2.e-6, rtol=0.)


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('case', ['singlet', 'doublet', 'triplet', 'quartet', 'carbene'])
def test_direct_ci(device, case, monkeypatch):
    mf, n, ne, root = reference(case)
    ref = cr.spin_spin(mf, n, ne, [(0, 1)], root=root)
    if device == 'gpu':
        cp = gpu()
        from electrolites import fci_gpu
        before = fci_gpu.STATS.copy()
        # Include a reference whose real common orbitals already live on GPU.
        mf.mo_coeff = cp.asarray(mf.mo_coeff)
        q = cr.spin_spin(mf, n, ne, [(0, 1)], root=root, backend=device, solver='dense')
        for t, x in ref['K'].items():
            np.testing.assert_allclose(q['K'][t], x, rtol=0., atol=1.e-8)

        def no_host(*args, **kwargs):
            pytest.fail('unexpected CPU sigma product')
        monkeypatch.setattr(direct_spin1, 'contract_2e', no_host)

    def no_matrix(*args, **kwargs):
        pytest.fail('iterative CAS response built the dense Hamiltonian')
    monkeypatch.setattr(direct_spin1, 'pspace', no_matrix)
    q = cr.spin_spin(mf, n, ne, [(0, 1)], root=root, backend=device, solver='iterative')
    assert q['solver'] == 'iterative' and q['backend'] == device
    assert q['residual'] < 1.e-9 and q['state_residual'] < 1.e-9
    assert abs(q['e_tot']-ref['e_tot']) < 1.e-10
    assert abs(q['gap']-ref['gap']) < 1.e-10
    assert sum(s['matvecs'] for s in q['sectors'].values()) > 10
    np.testing.assert_allclose(q['K_spin_ms'], ref['K_spin_ms'], rtol=0., atol=2.e-8)
    for t, x in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], x, rtol=0., atol=2.e-8)
    if device == 'gpu':
        assert fci_gpu.STATS['sigma'] > before['sigma']
        assert fci_gpu.STATS['sigma_cpu'] == before['sigma_cpu']
        assert fci_gpu.STATS['rdm'] > before['rdm']


def test_fixed_cas_and_active_rotation():
    mf, n, ne, _ = reference('doublet')
    mc = mcscf.CASCI(mf, n, ne).run()
    a = cr.spin_spin(mc, pairs=[(0, 1)])
    assert abs(a['e_tot']-mc.e_tot) < 1.e-9
    c = mc.mo_coeff.copy()
    x = slice(mc.ncore, mc.ncore+n)
    c[:, x] = c[:, x] @ np.linalg.qr(np.random.default_rng(2).normal(size=(n, n)))[0]
    b = cr.spin_spin(mf, n, (2, 1), [(0, 1)], mo_coeff=c, g_factors={0: -1., 1: 2.})
    assert b['ncore'] == 3 and b['spin'] == 1
    for t, k in a['K'].items():
        np.testing.assert_allclose(b['K'][t], k, atol=1.e-9)
        scale = -2.*1.e19*nist.NUC_MAGNETON**2/nist.PLANCK
        np.testing.assert_allclose(b['J'][t], k*scale, atol=1.e-8)
    for terms in (('sd',), ('fc',), ('pso', 'dso')):
        partial = cr.spin_spin(mc, pairs=[(0, 1)], terms=terms)
        assert set(partial['K']) == set(terms) | {'total'}
        for t in terms:
            np.testing.assert_allclose(partial['K'][t], a['K'][t], atol=1.e-10)


def test_rotation_translation_and_spin_selection():
    mf, _, _, _ = reference('triplet')
    rot = np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]])/30
    xyz = mf.mol.atom_coords() @ rot+[3., -2., 5.]
    mol = gto.M(atom=[('H', x) for x in xyz], basis='6-31g', spin=2, charge=1,
                unit='Bohr', verbose=0)
    mf2 = scf.ROHF(mol).run(conv_tol=1.e-12)
    a = cr.spin_spin(mf, root=1)
    b = cr.spin_spin(mf2, root=1)
    assert a['pairs'] == [(1, 0), (2, 0), (2, 1)]
    for t, k in a['K'].items():
        np.testing.assert_allclose(rot.T @ k @ rot, b['K'][t], atol=1.e-8)
    with pytest.raises(ValueError, match='spin mismatch'):
        cr.spin_spin(mf)  # The lowest FCI state is a singlet.
    s = cr.spin_spin(mf, spin=0)
    assert s['spin'] == 0 and abs(a['e_tot']-s['e_tot']) > .01


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('dy', [0., 1.e-7])
def test_extra_spatial_doublet(device, dy):
    if device == 'gpu':
        gpu()
    # Equilateral H3 and a distortion giving another doublet within 4e-8 Eh.
    mol = gto.M(atom=[('H', (0., 0., 0.)), ('H', (2., 0., 0.)), ('H', (1., 3**.5+dy, 0.))],
                spin=1, basis='sto-3g', unit='Bohr', verbose=0)
    mf = scf.ROHF(mol)
    c = mf.eig(mf.get_hcore(), mf.get_ovlp())[1]
    for solver in ('dense', 'iterative'):
        with pytest.raises(ValueError, match='not isolated'):
            cr.spin_spin(mf, mo_coeff=c, solver=solver, backend=device)


def test_space_and_parameter_guards():
    mol = gto.M(atom=H3, spin=1, unit='Bohr', basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    c = mf.mo_coeff
    for kw in (dict(mo_coeff=np.array([c, c])), dict(mo_coeff=1j*c), dict(mo_coeff=c*2),
               dict(ncas=2), dict(ncas=1, nelecas=2), dict(ncas=3, nelecas=(4, 1)),
               dict(spin=0), dict(spin=True), dict(root=9), dict(root=-1), dict(terms=[]),
               dict(terms='spin'), dict(tol=np.nan), dict(gap_tol=0), dict(nquad=0),
               dict(pairs=[(0, 1.1)]), dict(g_factors={1: np.inf}), dict(max_cycle=False),
               dict(backend='mixed'), dict(solver='inverse')):
        with pytest.raises(ValueError):
            cr.spin_spin(mf, **kw)
    with pytest.raises(MemoryError):
        cr.spin_spin(mf, max_memory=1.e-6)
    mf.with_solvent = object()
    with pytest.raises(NotImplementedError, match='vacuum'):
        cr.spin_spin(mf)


def test_empty_complement():
    m = gto.M(atom='H 0 0 0; H 1.6 0 0', basis='sto-3g', unit='Bohr', verbose=0)
    mf = scf.RHF(m).run()
    q = cr.spin_spin(mf, 1, 2)
    assert np.isinf(q['gap'])
    assert np.max(abs(q['K']['total']-q['K']['dso'])) < 1.e-12
    assert np.max(abs(q['K']['dso'])) > .01


def test_connection_to_uhf_fixed_ms():
    """Compare every longitudinal matrix element with a separate 15-state calculation."""
    from benchmarks.cc_longitudinal import reference as uhf_reference
    from benchmarks.cc_longitudinal import spectral as fixed_ms
    from benchmarks.cc_longitudinal import triplet_fci
    mf = uhf_reference('h3')
    with pytest.raises(ValueError, match='common'):
        cr.spin_spin(mf, root=1)
    e, raw = fixed_ms(*triplet_fci(mf))
    q = cr.spin_spin(mf, pairs=[(0, 1)], root=1, mo_coeff=mf.mo_coeff[0], terms=('fc', 'sd'))
    assert abs(q['e_tot']-e-mf.energy_nuc()) < 1.e-10
    np.testing.assert_allclose(q['K_spin_ms'][0, 1, 0], raw, rtol=0., atol=2.e-9)
    assert abs(q['K_fc'][0]-raw[0, 0]) > .1


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('ne', [3, 4])
def test_spinor_actions_including_phases(device, ne):
    """A common ladder sign could cancel in bilinears, so test vectors directly."""
    from itertools import combinations

    from benchmarks.cas_ramsey import _operators
    from electrolites._cas_ramsey_ci import one_body
    from electrolites._population import host
    xp = gpu() if device == 'gpu' else np
    rng = np.random.default_rng(17)
    n = 4
    t, ms = _operators(n, ne)
    det = [sum(1 << i for i in c) for c in combinations(range(2*n), ne)]

    def idx(m):
        return sorted(np.where(ms == m)[0], key=lambda i: (det[i] % (1 << n), det[i] >> n))

    def parity(m):
        # Bit determinants in the independent spectrum use ascending
        # creation order. PySCF reverses each spin string separately
        # (cistring.cre_sign counts orbitals above p), alpha first.
        na, nb = (ne+m)//2, (ne-m)//2
        return (-1)**(na*(na-1)//2+nb*(nb-1)//2)

    m = ne % 2
    pop = ((ne+m)//2, (ne-m)//2)
    src = idx(m)
    c = rng.normal(size=len(src))
    # Use nonsymmetric spatial matrices. The position of the creation
    # index matters even for real perturbations.
    ops = rng.normal(size=(5, n, n))
    for delta, spin, mat in ((0, False, t[:n, :n]+t[n:, n:]),
                             (0, True, t[:n, :n]-t[n:, n:]),
                             (1, True, t[:n, n:]), (-1, True, t[n:, :n])):
        dest = m+2*delta
        expected = np.einsum('apq,pqij,j->ai', ops, mat[:, :, idx(dest)][:, :, :, src], c)
        expected *= parity(m)*parity(dest)
        actual = one_body(xp, xp.asarray(c), n, pop, xp.asarray(ops), delta, spin)
        np.testing.assert_allclose(host(actual), expected, atol=2.e-13)


def test_optimized_orbitals_and_auto_direct():
    mf, n, ne, _ = reference('doublet')
    mc = mcscf.CASSCF(mf, n, ne).run(conv_tol=1.e-9)
    q = cr.spin_spin(mc, terms='fc', pairs=[(0, 1)])
    assert abs(q['e_tot']-mc.e_tot) < 2.e-8
    opts = dict(ncas=7, nelecas=7, terms='fc', pairs=[(0, 1)])
    direct = cr.spin_spin(mf, **opts, max_memory=64)
    assert direct['solver'] == 'iterative'
    assert direct['sectors'][.5]['size'] == 1225
    with pytest.raises(MemoryError):
        cr.spin_spin(mf, **opts, max_memory=64, solver='dense')
    dense = cr.spin_spin(mf, **opts, max_memory=1024, solver='dense')
    assert abs(dense['e_tot']-direct['e_tot']) < 2.e-9
    np.testing.assert_allclose(dense['K_spin_ms'], direct['K_spin_ms'], rtol=0., atol=2.e-8)
