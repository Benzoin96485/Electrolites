"""Analytic derivatives and independent correlated-field checks for cc_pcm."""
import json
import numpy as np
import pytest
from pyscf import ao2mo, cc, fci, gto, scf

from benchmarks import cc_pcm as native
from benchmarks.rpa_pcm_derivatives import CASES, DR, reference
from electrolites import cc_pcm, solvent_corr

LIH = 'Li 0 0 0; H .1 .2 1.5'
H3 = 'H 0 0 0; H .2 .15 .7; H 0 .16 1.9'
NH2 = 'N 0 0 0; H .1 .8 .594; H .2 -.77 .615'


def _mf(mol, method='C-PCM', eps=18., operator=None, uhf=False):
    mf = (scf.UHF if mol.spin or uhf else scf.RHF)(mol).PCM()
    mf.with_solvent.set(method=method, eps=eps, lebedev_order=7)
    if operator is not None:
        h = mf.get_hcore()+operator
        mf.get_hcore = lambda *args: h
    mf.set(conv_tol=1.e-13, conv_tol_grad=3.e-8, max_cycle=200).run()
    assert mf.converged
    return mf


@pytest.mark.parametrize('atom,spin,method,frozen,tol', [
    (LIH, 0, 'COSMO', 0, 4.e-8),
    (LIH, 0, 'IEF-PCM', 1, 4.e-8),
    (H3, 1, 'C-PCM', 0, 8.e-8),
    (NH2, 1, 'C-PCM', 1, 5.e-7),
])
def test_first_derivatives(atom, spin, method, frozen, tol):
    """Rebuild the SCF, PCM surface, and correlated field at every point."""
    m = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
    rng = np.random.default_rng(22)
    u = rng.standard_normal((m.natm, 3))*.35
    op = rng.standard_normal((m.nao, m.nao))
    op = (op.T+op)*.11
    mf = _mf(m, method)
    old = mf.with_solvent._intermediates['q'].copy()
    model = cc_pcm.CCSD(mf, frozen=frozen, tol=1.e-10)
    results = [model.kernel(z, gradient=True) for z in cc_pcm.SCHEMES]
    np.testing.assert_array_equal(old, mf.with_solvent._intermediates['q'])
    for r in results:
        assert r.residual < 5.e-9
        assert np.max(abs(r.gradient.sum(axis=0))) < 1.e-9
        for dm in (r.dm_unrelaxed, r.dm):
            np.testing.assert_allclose(np.einsum('spq,pq->s', dm, mf.get_ovlp()),
                                       m.nelec, atol=1.e-9, rtol=0)
    assert abs(results[0].e_corr-model.base.e_corr) < 1.e-9
    assert results[1].e_field < 0.
    assert abs(results[1].e_corr-results[1].e_field-results[0].e_corr) < 1.e-12
    assert abs(results[2].e_tot-results[3].e_tot) > 1.e-10

    def energy(dx, df):
        mol = m.set_geom_(m.atom_coords()+dx*u, unit='Bohr', inplace=False)
        parent = _mf(mol, method, operator=df*op if df else None)
        s = cc_pcm.CCSD(parent, frozen=frozen, tol=1.e-10)
        return np.array([s.kernel(k).e_tot for k in cc_pcm.SCHEMES])

    for x, y in [(1., 0.), (0., 1.)]:
        def finite(h):
            return (energy(x*h, y*h)-energy(-x*h, -y*h))/(2*h)
        exact = [np.sum(r.gradient*u) if x else np.sum(r.dm*op) for r in results]
        np.testing.assert_allclose((4*finite(.0005)-finite(.001))/3, exact, atol=tol, rtol=0)


def _fci(mf):
    """Variational ground-state FCI iterated with the total PCM potential."""
    m, c, pcm = mf.mol, mf.mo_coeff, mf.with_solvent
    eri = ao2mo.kernel(m, c)
    d = mf.make_rdm1()
    for step in range(60):
        g, v = pcm._get_vind(d)
        h = c.T @ (mf.get_hcore()+v) @ c
        e, ci = fci.direct_spin1.kernel(h, eri, len(h), m.nelec, tol=1.e-14)
        d1 = c @ fci.direct_spin1.make_rdm1(ci, len(h), m.nelec) @ c.T
        if np.max(abs(d1-d)) < 2.e-11:
            return e+m.energy_nuc()+g-np.sum(v*d), d1
        d = d1
    raise RuntimeError('FCI-PCM ground state did not converge')


@pytest.mark.parametrize('method', ['C-PCM', 'IEF-PCM'])
def test_two_electrons(method):
    """CCSD spans all determinants. Both relaxed and unrelaxed D must be exact."""
    m = gto.M(atom='He 0 0 0; H .25 .17 1.1', basis='6-31g', charge=1, verbose=0)
    mf = _mf(m, method)
    model = cc_pcm.CCSD(mf, tol=1.e-11)
    r = model.kernel('PTED', gradient=True)
    e, d = _fci(mf)
    assert abs(e-r.e_tot) < 2.e-10
    for dm in (r.dm_unrelaxed, r.dm):
        assert abs(dm.sum(axis=0)-d).max() < 2.e-8
    assert abs(e-model.kernel('PTES').e_tot) > 1.e-8

    def en(dx):
        x = m.atom_coords()
        x[1, 2] += dx
        return _fci(_mf(m.set_geom_(x, unit='Bohr', inplace=False), method))[0]
    assert abs((en(.0002)-en(-.0002))/.0004-r.gradient[1, 2]) < 2.e-8


def test_smd():
    """The density-independent part of SMD and its derivative occur exactly once."""
    def evaluate(x):
        mf = reference(CASES['smd-rhf'], step=x, basis='sto-3g')
        model = cc_pcm.CCSD(mf, frozen=1)
        return [model.kernel(z, gradient=x == 0) for z in ['pte', 'ptes-half', 'pted']]
    g = [np.sum(r.gradient*DR) for r in evaluate(0.)]
    estimate = [(a.e_tot-b.e_tot)/.0004 for a, b in zip(evaluate(.0002), evaluate(-.0002))]
    np.testing.assert_allclose(g, estimate, rtol=0, atol=4.e-7)


@pytest.mark.parametrize('atom,spin,nf', [(LIH, 0, 1), (H3, 1, 0), (NH2, 1, 1)])
def test_pte(atom, spin, nf):
    mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
    mf = _mf(mol)
    parent = solvent_corr.in_field(mf)
    expected = cc.CCSD(parent, frozen=nf).run(conv_tol=2.e-11, conv_tol_normt=1.e-8,
                                                 max_cycle=120)
    r = cc_pcm.kernel(mf, 'PTE', density=True, frozen=nf)
    assert expected.converged
    assert abs(r.e_tot-expected.e_tot) < 3.e-9
    dm = np.asarray(expected.make_rdm1(ao_repr=True))
    if not spin:
        dm = np.stack((dm, dm))*.5
    assert np.max(abs(r.dm_unrelaxed-dm)) < 1.e-7
    assert r.gradient is None and r.dipole.shape == (3,)


def test_vacuum():
    mol = gto.M(atom=LIH, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    vac = cc.CCSD(mf, frozen=1).run(conv_tol=1.e-12, conv_tol_normt=1.e-10)
    grad = vac.nuc_grad_method().kernel()
    model = cc_pcm.CCSD(_mf(mol, eps=1.), frozen=1)
    for key in cc_pcm.SCHEMES:
        r = model.kernel(key, gradient=True)
        assert abs(r.e_tot-vac.e_tot) < 1.e-9
        assert np.max(abs(r.gradient-grad)) < 3.e-8
        assert abs(r.e_field) < 1.e-14


@pytest.mark.parametrize('atom,basis,spin,charge', [
    ('He 0 0 0; H .3 .2 1.2', '6-31g', 1, 2),
    ('H 0 0 0; H .3 .2 1.4', 'sto-3g', 2, 0),
])
def test_no_doubles(atom, basis, spin, charge):
    """One electron or a complete spin shell has no correlation energy."""
    m = gto.M(atom=atom, basis=basis, verbose=0, spin=spin, charge=charge)
    mf = scf.uhf.UHF(m).PCM()
    mf.with_solvent.lebedev_order = 9
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-8)
    model = cc_pcm.CCSD(mf)
    grad = mf.nuc_grad_method().kernel()
    for scheme in cc_pcm.SCHEMES:
        r = model.kernel(scheme, gradient=True)
        assert abs(r.e_corr) < 1.e-12
        assert np.max(abs(r.dm-mf.make_rdm1())) < 1.e-8
        assert np.max(abs(r.gradient-grad)) < 1.e-8


def test_packed_response():
    """Both AO multiplicities, the symmetric kernel and the spin sum."""
    mol = gto.M(atom=NH2, basis='sto-3g', spin=1, verbose=0)
    model = cc_pcm.CCSD(_mf(mol, 'IEF-PCM'))
    w = model.base.work
    d = np.random.default_rng(329).normal(size=w.F.shape)
    d += d.T
    v = model.react(d)
    a, b = cc_pcm._density(w, d)
    ref = model.field.linear(a+b)
    for c, i in zip(w.c, w.index):
        assert np.max(abs(v[np.ix_(i, i)]-c.T @ ref @ c)) < 1.e-11
    assert np.max(abs(v[np.ix_(*w.index)])) == 0


def test_reject():
    m = gto.M(atom=LIH, basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='solvent'):
        cc_pcm.CCSD(scf.RHF(m))
    with pytest.raises(ValueError, match='converge'):
        cc_pcm.CCSD(scf.RHF(m).PCM())
    for x in (scf.RHF(m).density_fit(), scf.RHF(m).x2c(), scf.RHF(m).to_rks()):
        with pytest.raises(NotImplementedError):
            cc_pcm.CCSD(x.PCM())
    mf = _mf(m)
    with pytest.raises(MemoryError):
        cc_pcm.CCSD(mf, max_memory=.001)
    model = cc_pcm.CCSD(mf)
    with pytest.raises(ValueError, match='unknown scheme'):
        model.kernel('ptd')
    mf.with_solvent.frozen = True
    with pytest.raises(ValueError, match='frozen reaction field'):
        cc_pcm.CCSD(mf)


def test_archive(tmp_path):
    native.write(tmp_path)
    data = json.loads(native.PATH.read_text())
    assert len(data) == len(list(tmp_path.glob('*/case.inp'))) == 100
    assert len(list(tmp_path.glob('*/case.json.conf'))) == 32
    assert set(data) == {tag for tag, _, _ in native.cases()}
    for name, nf in native.systems():
        base = f'{name}-{nf}-'
        for key, label in zip(('0', '1', '2', 'default'), ('PTE', 'PTE(S)', 'PTES', 'PTES')):
            row, d = data[base+key], data[base+key+'-d']
            assert row['method'] == d['method'] == label
            assert abs(row['total']-d['total']) < 1.e-9
            assert abs(d['trace'][0]-(10 if name == 'h2o' else 9)) < 1.e-6
        assert data[base+'default'] == data[base+'2']
    with pytest.raises(ValueError, match='input mismatch'):
        (tmp_path/'h2o-0-vac'/'case.inp').write_text('')
        native.extract(tmp_path)


@pytest.mark.parametrize('label', ['rhf', 'uhf', 'smd-rhf'])
def test_device(label):
    cp = pytest.importorskip('cupy')
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip('needs GPU')
    pytest.importorskip('gpu4pyscf')
    out = []
    for use_gpu in [False, True]:
        mf = reference(CASES[label], gpu=use_gpu, basis='sto-3g')
        model = cc_pcm.CCSD(mf, frozen=1)
        assert model.base.work.xp is (cp if use_gpu else np)
        out.append([model.kernel(z, gradient=True) for z in cc_pcm.SCHEMES])
    for a, b in zip(*out):
        assert abs(a.e_tot-b.e_tot) < 1.e-8
        for key in ('dm', 'dm_unrelaxed', 'gradient', 'dipole'):
            assert np.max(abs(getattr(a, key)-getattr(b, key))) < 3.e-7
