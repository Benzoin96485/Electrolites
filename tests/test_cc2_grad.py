"""CC2 energy derivatives, including the HF and frozen-space constraints."""
from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, lib, scf

from benchmarks import cc2_grad as bench
from electrolites import cc2_grad as grad
from electrolites.cc2_response import CC2


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.mark.parametrize('case', bench.NAMES)
def test_autoci(case):
    records = json.loads(bench.DATA.read_text())['runs']
    for key, inp in bench.inputs(case, case in ('water', 'nh2')):
        assert records[key]['input'] == inp
    err = bench.compare(case, records)
    # Changing Z_Tol alone changes the relaxed gradient and dipole.
    assert err['-tight']['energy'] < 2.e-9
    assert err['-tight']['gradient'] < 2.e-9
    assert err['-tight']['dipole'] < 2.e-9
    assert err['-tight']['unrelaxed_bare'] < 2.e-9
    if 'field' in err:
        assert err['-tight']['unrelaxed_fixed'] > 5.e-5
        assert err['default']['gradient'] > 1.e-7
        assert max(err['geom'][-1], err['field'][-1]) < 8.e-9


@pytest.mark.parametrize('case', ['water', 'nh2'])
@pytest.mark.parametrize('fit,jfit', [(None, False), (bench.AUX, False),
                                       (None, True), (bench.AUX, True)])
def test_energy_derivatives(case, fit, jfit):
    mol = bench.molecule(case)
    mf = bench.reference(mol, jfit=jfit)
    r = grad.kernel(mf, frozen=bench.CASES[case][3], auxbasis=fit)
    assert abs(r.e_corr-r.e_density) < 1.e-10
    assert r.residual < 2.e-8
    assert_allclose(np.einsum('sij,ij->s', r.dm1, mf.get_ovlp()), mol.nelec,
                    atol=1.e-11, rtol=0)
    assert_allclose(r.dm1, r.dm1.transpose(0, 2, 1), atol=2.e-14, rtol=0)
    assert_allclose(r.de.sum(0), 0, atol=1.e-9)
    assert_allclose(np.cross(mol.atom_coords(), r.de).sum(0), 0, atol=1.e-9)
    geom, mu = bench.finite(case, auxbasis=fit, jfit=jfit)
    assert abs(geom[-1]-np.vdot(r.de, bench.displacement(mol))) < 2.e-9
    assert abs(mu[-1]-r.dipole @ bench.FIELD) < 2.e-9
    a = bench.probe(mol)
    dh = bench.finite(case, auxbasis=fit, jfit=jfit, one=a)
    assert abs(dh[-1]-np.sum(r.dm1*a)) < 2.e-9


def _cupy():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    return cp


@pytest.mark.parametrize('case,fit,jfit', [('water', None, False), ('water', bench.AUX, True),
                                            ('nh2', None, True), ('nh2', bench.AUX, False)])
def test_device(case, fit, jfit):
    cp = _cupy()
    mol = bench.molecule(case)
    mf = bench.reference(mol, jfit=jfit)
    opt = dict(frozen=bench.CASES[case][3], auxbasis=fit)
    cpu = grad.kernel(mf, **opt)
    shared = grad.kernel(mf, device='gpu', **opt)
    fresh = bench.reference(mol, gpu=True, jfit=jfit)
    new = grad.kernel(fresh, **opt)
    for result in (shared, new):
        assert result.backend == 'gpu'
        assert abs(cpu.e_tot-result.e_tot) < 1.e-8
        assert abs(result.e_corr-result.e_density) < 2.e-9
        assert_allclose(result.de, cpu.de, atol=1.e-8, rtol=0)
        assert_allclose(result.dipole, cpu.dipole, atol=1.e-8, rtol=0)
        assert_allclose(result.dm1, cpu.dm1, atol=1.e-8, rtol=0)
    if jfit:
        # A late Krylov vector can be much smaller than the 1e-8 absolute
        # eigenvalue cutoff used for untagged DF inputs in GPU4PySCF.
        kernel = grad._response(fresh, cp)
        dm = cp.asarray(bench.probe(mol))
        expected = mf.gen_response(hermi=1)(cp.asnumpy(dm))
        assert_allclose(cp.asnumpy(kernel(dm*1.e-11))/1.e-11, expected, atol=1.e-9, rtol=0)


@pytest.mark.parametrize('fit,jfit', [(None, True), (bench.AUX, False)])
def test_one_electron_device(fit, jfit):
    _cupy()
    mol = gto.M(atom='H 0 0 0; H 0 0 2', charge=1, spin=1, unit='Bohr',
                basis='6-31g', verbose=0)
    special = scf.UHF(mol)
    if jfit:
        special = special.density_fit(auxbasis=bench.JKFIT)
    special.run()
    old, energy = special.mo_coeff.copy(), special.mo_energy.copy()
    one = grad.kernel(special, device='gpu', auxbasis=fit)
    assert one.backend == 'gpu' and abs(one.e_corr) < 1.e-12
    assert np.array_equal(old, special.mo_coeff)
    assert np.array_equal(energy, special.mo_energy)
    assert_allclose(one.dm1, special.make_rdm1(), atol=1.e-11, rtol=0)
    assert_allclose(one.de, special.nuc_grad_method().kernel(), atol=2.e-10, rtol=0)


def _lagrangian(c, f, b):
    """Explicit four-index spin-orbital polynomial. Complex step only here."""
    ein = np.einsum
    n, t, u = c.no, c.t1, c.t2
    x = np.zeros_like(f)
    x[n:, :n] = t.T
    g = ein('pqP,rsP->pqrs', b, b)
    v = np.eye(len(f))+x
    w = np.eye(len(f))-x
    h = w @ (f+ein('pqia,ia->pq', g[:, :, :n, n:], t)
             - ein('paiq,ia->pq', g[:, n:, :n], t)) @ v
    d = ein('pi,jq,rk,ls,ijkl->pqrs', w, v, w, v, g, optimize=True)
    pair = g[:n, n:, :n, n:].transpose(0, 2, 1, 3)
    e = np.sum(f[:n, n:]*t)+np.sum((pair-pair.swapaxes(2, 3))*(
        .25*u+.5*ein('ia,jb->ijab', t, t)))
    r = h[n:, :n].T + ein('ijab,jb->ia', u, h[:n, n:])
    r += ein('acjb,ijcb->ia', d[n:, n:, :n, n:], u)
    r -= ein('kijb,kjab->ia', d[:n, :n, :n, n:], u)
    pair = d[n:, :n, n:, :n].transpose(1, 3, 0, 2)
    s = pair-pair.swapaxes(2, 3)
    s += ein('ijcb,ac->ijab', u, f[n:, n:])+ein('ijac,bc->ijab', u, f[n:, n:])
    s -= ein('kjab,ki->ijab', u, f[:n, :n])+ein('ikab,kj->ijab', u, f[:n, :n])
    return e+np.sum(c.l1*r)+.25*np.sum(c.l2*s)


def test_density_adjoint():
    mf = bench.reference(bench.molecule('nh2'))
    c = CC2(mf, frozen=1).cc
    n = mf.mol.nao-1
    lengths = [(o-1, n-o+1) for o in mf.mol.nelec]
    density = grad._Density(c, lengths)
    rng = np.random.default_rng(431)

    def inputs(*shape):
        data = rng.normal(size=(2, n, n, *shape))
        data += data.swapaxes(1, 2)
        both = np.zeros((2*n, 2*n, *shape))
        for i, part in zip(density.idx, data):
            both[np.ix_(i, i)] = part
        return data, both

    _, f = inputs()
    parts, b = inputs(5)
    df, fc = inputs()
    db, bc = inputs(5)
    step = 1.e-22
    a = _lagrangian(c, f+1j*step*fc, b).imag/step
    z = _lagrangian(c, f.astype(complex), b+1j*step*bc).imag/step
    assert abs(a-np.sum(df*density.gamma)) < 1.e-13
    assert abs(z-np.sum(db*density.factors(parts))) < 1.e-12


@pytest.mark.parametrize('case', ['h4', 'nh2'])
def test_dipole_only(case):
    mol = bench.molecule(case)
    mf = bench.reference(mol)
    opt = dict(frozen=bench.CASES[case][3], auxbasis='auto')
    ref = grad.kernel(mf, **opt)
    with mol.with_common_orig((1., 2., 3.)):
        z = grad.kernel(mf, **opt, gradient=False, solver='krylov')
    assert z.solver == 'krylov' and z.de is None
    assert_allclose(z.dm1, ref.dm1, atol=1.e-9, rtol=0)
    assert_allclose(z.dipole, ref.dipole, atol=1.e-9, rtol=0)
    assert_allclose(z.fixed_dipole, CC2(mf, **opt).dipole, atol=1.e-9, rtol=0)
    assert np.max(abs(z.bare_dipole-z.dipole)) > 1.e-6


CH4 = 'C 0 0 0; H 1 1 1; H -1 -1 1; H 1 -1 -1; H -1 1 -1'


@pytest.mark.parametrize('atom,spin,basis', [('F 0 0 0; H 0 0 1.67', 0, '6-31g'),
                                              ('N 0 0 0', 3, '6-31g'),
                                              (CH4, 0, 'sto-3g')])
def test_degenerate(atom, spin, basis):
    mol = gto.M(atom=atom, spin=spin, basis=basis, unit='Bohr', verbose=0)
    mf = bench.reference(mol)
    r = grad.kernel(mf, frozen=1)
    rng = np.random.default_rng(876)
    groups = 0
    for c, e in zip(mf.mo_coeff if spin else [mf.mo_coeff], np.atleast_2d(mf.mo_energy)):
        for k in np.unique(e.round(9)):
            mask = e.round(9) == k
            n = mask.sum()
            if n > 1:
                groups += 1
                c[:, mask] = c[:, mask] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    assert groups >= 2
    other = grad.kernel(mf, frozen=1)
    assert abs(r.e_tot-other.e_tot) < 1.e-11
    assert_allclose(r.de, other.de, atol=2.e-11, rtol=0)
    assert_allclose(r.dm1, other.dm1, atol=2.e-11, rtol=0)
    if atom == CH4:
        # Distort in C1 so both triply degenerate manifolds split.
        d = bench.displacement(mol)
        energies = []
        for k in (-2, -1, 1, 2):
            moved = mol.set_geom_(mol.atom_coords()+k*.001*d, unit='Bohr', inplace=False)
            perturbed = bench.reference(moved)
            assert np.min(np.diff(perturbed.mo_energy[2:5])) > 1.e-7
            energies.append(bench.independent(perturbed, frozen=1))
        fd = bench.slope(energies, .001)
        assert abs(fd[-1]-np.sum(r.de*d)) < 1.e-9


def test_boundaries():
    mol = gto.M(atom='Ne 0 0 0', basis='6-31g', verbose=0)
    mf = bench.reference(mol)
    with pytest.raises(ValueError, match='frozen-active'):
        grad.kernel(mf, frozen=3)
    with pytest.raises(ValueError, match='frozen core'):
        grad.kernel(mf, frozen=5)
    with pytest.raises(ValueError, match='canonical'):
        stale = copy(mf)
        stale.mo_energy = mf.mo_energy.copy()
        stale.mo_energy[0] -= .001
        grad.kernel(stale, frozen=1)
    with pytest.raises(ValueError, match='orthonormal'):
        stale = copy(mf)
        stale.mo_coeff = mf.mo_coeff.copy()
        stale.mo_coeff[:, 0] *= 1.002
        grad.kernel(stale)
    with pytest.raises(MemoryError):
        grad.kernel(mf, max_memory=.001)
    with pytest.raises(ValueError, match='z_tol'):
        grad.kernel(mf, z_tol=0.)
    with pytest.raises(ValueError, match='Hartree-Fock'):
        grad.kernel(mf.to_rks())
    with pytest.raises(ValueError, match='ROHF'):
        grad.kernel(scf.ROHF(bench.molecule('nh2')))
    with pytest.raises(NotImplementedError, match='DF-JK'):
        stale = copy(mf)
        stale.only_dfj = True
        grad.kernel(stale)


def test_closed_limit_and_rotation():
    mol = bench.molecule('water')
    mf = bench.reference(mol)
    q = grad.kernel(mf, frozen=1)
    u = grad.kernel(mf.to_uhf(), frozen=1)
    assert_allclose(q.dm1, u.dm1, atol=2.e-10, rtol=0)
    assert_allclose(q.de, u.de, atol=2.e-10, rtol=0)
    rot = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    moved = mol.set_geom_(mol.atom_coords() @ rot+1.02, unit='Bohr', inplace=False)
    r = grad.kernel(bench.reference(moved), frozen=1)
    assert_allclose(r.de, q.de @ rot, atol=2.e-10, rtol=0)
    assert_allclose(r.dipole, q.dipole @ rot, atol=2.e-10, rtol=0)


@pytest.mark.parametrize('atom,charge', [('H 0 0 0; H 0 0 2', 1), ('H 0 0 .75', 0)])
def test_one_electron(atom, charge):
    mol = gto.M(atom=atom, charge=charge, spin=1, basis='6-31g', unit='Bohr', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    old, energy = mf.mo_coeff.copy(), mf.mo_energy.copy()
    r = grad.kernel(mf)
    assert np.array_equal(mf.mo_coeff, old)
    assert np.array_equal(mf.mo_energy, energy)
    assert abs(r.e_corr) < 1.e-13
    assert_allclose(r.dm1, mf.make_rdm1(), atol=1.e-12, rtol=0)
    assert_allclose(r.de, mf.nuc_grad_method().kernel(), atol=1.e-11, rtol=0)
