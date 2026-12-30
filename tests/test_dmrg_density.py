"""Independent spin-string and full-vector checks of MPS densities."""
from importlib.util import find_spec
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf
import pytest

from electrolites import dmrg_density as D
from electrolites import dmrg_nevpt2 as P
from electrolites import mrpt2_ref as R
from electrolites import nevpt2_density as N

requires_block2 = pytest.mark.skipif(find_spec('pyblock2') is None,
                                     reason='optional block2 package not installed')


def _require(backend):
    if backend == 'gpu':
        cp = pytest.importorskip('cupy')
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip('no CUDA device')


def _reference(n, df=False):
    from benchmarks.dmrg_orca import geometry

    mol = gto.M(atom=geometry(n+2), basis='6-31g', spin=n%2, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    solutions = []
    for mps in (False, True):
        mc = mcscf.CASCI(mf, n, n)
        if df:
            mc = mc.density_fit(auxbasis='def2-universal-jkfit')
        mc.canonicalization = False
        if mps:
            mc.fcisolver = P.dmrg.DMRGCI(mol, bond_dim=32, davidson_tol=1.e-18)
        elif not mol.spin:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.fcisolver.nroots = 2
        mc.fcisolver.conv_tol = 1.e-13
        mc.kernel()
        assert mc.converged
        solutions.append(mc)
    return solutions


def test_archive():
    from benchmarks import dmrg_density as cases

    data = json.loads(cases.DATA.read_text())['cases']
    for k in cases.CHAINS:
        row = data[f'h{k}']
        assert row['input'] == cases.base.chain_deck(k)
        for mode in ('full', 'first', 'qd'):
            ref = row[mode]
            assert ref['input'] == cases.deck(k, mode)
            if mode == 'qd':
                assert_allclose(np.sum(ref['occupations'], axis=1), 4-k%2, atol=2.e-5)
            else:
                assert abs(sum(ref['occupations'])-k) < 1.e-7
        if 'probes' in row:
            assert cases.probe_deck(k, 'min').replace('Unrelaxed', 'FirstOrder') == cases.probe_deck(k, 'fo')
            assert set(row['probes']) == set(cases.PROBES)
            assert row['probes']['foNat']['normal']


@pytest.mark.parametrize('n,nf,backend', [(2, 1, 'cpu'), (3, 0, 'cpu'), (3, 1, 'gpu')])
@requires_block2
def test_single(n, nf, backend):
    _require(backend)
    full, mps = _reference(n, df=n == 3)
    a = P.FICNEVPT2(full, nfrozen=nf, root=1, backend='cpu')
    a.canonical_active = False
    a.kernel()
    p = P.DMRGNEVPT2(mps, nfrozen=nf, root=1, backend=backend, keep_rdm4=True)
    for kind, (order, norm) in product(('fic', 'sc'), [('full', 'exact'), ('full', 'expanded'),
                                                       ('first', 'exact')]):
        b, target = D.density(p, kind, order, norm), N.density(a, kind, order, norm)
        assert p._rdm4 is not None
        assert_allclose(b.dm1_ao, target.dm1_ao, atol=1.e-9, rtol=0.)
        assert_allclose(b.norm, target.norm, atol=1.e-10, rtol=0.)
        assert_allclose(b.reference_weight, target.reference_weight, atol=1.e-10)
        assert_allclose(b.dipole(), target.dipole(), atol=2.e-9)
        assert_allclose(b.e_tot, target.e_tot, atol=1.e-10, rtol=0.)
        assert_allclose((b.natural_orbitals*b.occupations) @ b.natural_orbitals.T,
                        b.dm1_ao, atol=1.e-11)
        if nf:
            assert b.dm1[0, 0] == 2.
        if order == 'full' and norm == 'exact':
            assert b.occupations.min() > -1.e-9 and b.occupations.max() < 2.+1.e-9


def _vectors(pt, mo, kind):
    """Apply every ordered E E to a full vector, then rotate the whole CI."""
    n = mo.shape[1]
    mc = pt.mc
    c0, ne = R.embed_ci(pt.ci, mc.ncore, mc.ncas, mc.nelecas, n)
    c1 = np.zeros_like(c0)
    space = R.FullSpace(n, ne)
    off = dict(zip('ijtuvab', [0]*2 + [mc.ncore]*3 + [mc.ncore + mc.ncas]*2))
    for key, x in N.amplitudes(pt, kind).items():
        pq, rs, axes = N.CLASSES[key]
        for ix in np.ndindex(x.shape):
            if x[ix] == 0.:
                continue
            idx = {name: i+off[name] for name, i in zip(axes, ix)}
            p, q, r, s = [idx[j] for j in pq+rs]
            c1 += x[ix] * space.apply(p, q, space.apply(r, s, c0))
    u = pt.mo_coeff.T @ mc._scf.get_ovlp() @ mo
    return [fci.addons.transform_ci_for_orbital_rotation(v, n, ne, u) for v in [c0, c1]]


def _rdms(a, b, n, ne):
    return np.array([[fci.direct_spin1.trans_rdm1(np.ascontiguousarray(x),
                                                   np.ascontiguousarray(y), n, ne)
                      for y in b] for x in a])


@pytest.mark.parametrize('kind,backend', [('sc', 'cpu'), ('fic', 'cpu'), ('fic', 'gpu')])
@requires_block2
def test_mixed_wavefunctions(kind, backend):
    _require(backend)
    full, mps = _reference(2)
    ref = P.QDNEVPT2(full, contraction=kind, canonical_active=False, backend='cpu')
    qd = P.DMRGQDNEVPT2(mps, contraction=kind, backend=backend, keep_rdm4=True)
    ref.kernel()
    qd.kernel()
    mo = ref.pts[0].mo_coeff
    n, ne = mo.shape[1], full.mol.nelec
    assert np.linalg.norm(mo-ref.pts[1].mo_coeff) > .1
    zero, one = (np.asarray(x) for x in zip(*[_vectors(p, mo, kind) for p in ref.pts]))
    gram = np.einsum('ipq,jpq->ij', one, one)
    assert abs(gram[1, 0]) > 1.e-5
    y = zero+one
    u, _, v = np.linalg.svd(y.reshape(2, -1), full_matrices=False)
    orth = (u @ v).reshape(y.shape)
    expected = dict(reference=_rdms(zero, zero, n, ne),
                    full=_rdms(orth, orth, n, ne),
                    first=_rdms(y, y, n, ne)-_rdms(one, one, n, ne))
    second = y-.5*np.einsum('ij,jpq->ipq', gram, zero)
    expected['expanded'] = (_rdms(second, zero, n, ne)+_rdms(zero, second, n, ne)
                            - expected['reference']+_rdms(one, one, n, ne))
    for order, d in expected.items():
        dm = D.state_densities(qd, order=order)
        target = mo @ np.einsum('ik,jl,ijpq->klpq', ref.si, ref.si, d) @ mo.T
        phase = [1., np.sign(np.vdot(target[0, 1], dm.dm1_ao[0, 1]))]
        assert_allclose(dm.dm1_ao, np.einsum('i,j,ijpq->ijpq', phase, phase, target),
                        atol=1.e-9, rtol=0.)
        assert_allclose(dm.dipole([1., -2., .4]), dm.dipole(), atol=1.e-10)
        w, c = dm.natural_orbitals(1)
        assert_allclose((c * w) @ c.T, dm.dm1_ao[1, 1], atol=1.e-10)
        if order != 'reference':
            assert_allclose(abs(dm.gram), abs(gram), atol=1.e-10)
        if order == 'full':
            assert np.all((w >= -1.e-10) & (w <= 2.+1.e-10))


@requires_block2
def test_input_and_streaming():
    with pytest.raises(TypeError, match='DMRGNEVPT2'):
        D.density(None)
    with pytest.raises(TypeError, match='DMRGQDNEVPT2'):
        D.state_densities(None)
    _, mps = _reference(2)
    qd = P.DMRGQDNEVPT2(mps, h_class='blocks', h_block_size=1)
    with pytest.raises(ValueError, match='solve'):
        D.state_densities(qd)
    qd.kernel()
    p = qd.pts[0]
    assert p._rdm4 is None
    ref = D.state_densities(qd)
    with pytest.raises(ValueError, match='stored'):
        D.density(p)
    with pytest.raises(ValueError, match='stored'):
        D.state_densities(qd, 'full')
    for key in ('kind', 'order', 'normalization'):
        with pytest.raises(ValueError, match=key):
            D.density(p, **{key: 'wrong'})
    with pytest.raises(ValueError, match='order'):
        D.state_densities(qd, 'wrong')
    with pytest.raises(ValueError, match='origin'):
        ref.dipole([np.nan, 0., 0.])
    with pytest.raises(ValueError, match='index'):
        ref.natural_orbitals(-1)
    p.h_class = 'store'
    p.kernel()
    dm = D.density(p)
    assert p._rdm4 is None and abs(dm.dm1.trace()-mps.mol.nelectron) < 1.e-10


@pytest.mark.parametrize('size', [5, 7])
@requires_block2
def test_native(size):
    from benchmarks import dmrg_density as cases

    row = json.loads(cases.DATA.read_text())['cases'][f'h{size}']
    diff = cases.compare(size, row)
    assert diff['hf'] < 1.e-9
    assert diff['qd_energy'] < 1.e-9
    assert diff['qd_dipole'] < 3.e-8
    assert max(diff['transition'], diff['qd_occupations']) < 5.1e-6
    assert max(diff['first'].values()) < 1.e-8
    assert diff['full']['norm'] < 2.e-9
    if size == 5:
        assert max(diff['full'].values()) < 1.e-8
        assert diff['block_first']['dipole'] < 2.e-6
    else:
        assert diff['full']['dipole'] > 1.e-4
        assert diff['direct']['mps_density'] < 1.e-9
        assert diff['swapped']['dipole'] < 1.e-8
        assert diff['swapped']['occupations'] < 1.e-8
        assert diff['swapped']['mps_density'] > 1.e-5
