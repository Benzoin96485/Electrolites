"""Independent spin-orbital and ORCA controls for fully contracted DDCI3."""
import json
from math import comb

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, mcscf, scf
from pyscf.fci import cistring, direct_spin1
from scipy.sparse import csr_matrix

from electrolites.fic_mrci import fic_ddci3, fic_mrci

CH2 = 'C 0 0 .1; H 0 1.9 -.9; H 0 -1.8 -1'
NH2 = 'N 0 0 .1; H 0 1.9 -.9; H 0 -1.8 -1'
LIH = 'Li 0 0 0; H 0 .1 3.1'


def casci(atoms, ne, na, spin=0, roots=1, basis='sto-3g'):
    mol = gto.M(atom=atoms, spin=spin, basis=basis, unit='Bohr', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, na, ne)
    if not spin:
        mc.fix_spin_(ss=0.)
    mc.fcisolver.conv_tol = 1.e-13
    mc.fcisolver.nroots = roots
    mc.kernel()
    assert np.all(mc.converged)
    for vector in ([mc.ci] if roots == 1 else mc.ci):
        s2 = fci.spin_op.spin_square0(vector, na, mc.nelecas)[0]
        assert abs(s2-.5*spin*(.5*spin+1)) < 1.e-8
    return mc


def _spin_generators(norb, n):
    """One spin sector of a†p aq from PySCF's string table."""
    links = cistring.gen_linkstr_index(range(norb), n)
    source = np.repeat(np.arange(len(links)), links.shape[1])
    p, q, target, signs = links.reshape(-1, 4).T
    result = {}
    for i, j in np.ndindex(norb, norb):
        keep = (p == i) & (q == j)
        result[i, j] = csr_matrix((signs[keep], (target[keep], source[keep])),
                                  shape=(len(links), len(links)))
    return result


def _projected(mc, root, nf):
    """Project the full determinant Hamiltonian without any MRPT2 helpers.

    Include frozen electrons in the determinants and in H. Enumerate *all*
    ordered products of spin-free generators. Count external lines directly,
    ignoring the FIC class table and the production metric.
    """
    mo = mc.mo_coeff
    n, core, act, nelec = mo.shape[1], mc.ncore, mc.ncas, mc.mol.nelec
    occupied = core+act
    external = range(core, n)
    internal = range(nf, occupied)
    ci = mc.ci[root] if isinstance(mc.ci, (tuple, list)) else mc.ci
    shape = tuple(comb(n, k) for k in nelec)
    addresses = []
    for total, active in zip(nelec, mc.nelecas):
        strings = (cistring.make_strings(range(act), active) << core) | ((1 << core)-1)
        addresses.append(cistring.strs2addr(n, total, strings))
    state = np.zeros(shape)
    state[np.ix_(*addresses)] = ci
    ga, gb = (_spin_generators(n, k) for k in nelec)

    def apply(p, q, x):
        return ga[p, q] @ x + (gb[p, q] @ x.T).T

    # A generator can contribute zero, one or two external lines. The
    # DDCI3 condition is 1 <= holes + particles <= 3. No 2h2p products.
    ops = [(p, q, int(q < core)+int(p >= occupied)) for p in external for q in internal]
    vectors = []
    for p, q, m in ops:
        x = apply(p, q, state)
        if m:
            vectors.append(x.ravel())
        for r, s, k in ops:
            if 1 <= m+k <= 3:
                vectors.append(apply(r, s, x).ravel())
    columns = np.asarray(vectors).T
    b, sv, _ = np.linalg.svd(columns, full_matrices=False)
    b = np.column_stack([state.ravel(), b[:, sv > 1.e-8]])
    np.testing.assert_allclose(b.T @ b, np.eye(b.shape[1]), atol=2.e-9, rtol=0.)
    h = mo.T @ mc.get_hcore() @ mo
    eri = ao2mo.full(mc.mol, mo, compact=False).reshape((n,)*4)

    def project(one, two):
        addr, mat = direct_spin1.pspace(one, two, n, nelec, np=state.size)
        return b[addr].T @ mat @ b[addr]

    ham = project(h, eri)
    w, u = np.linalg.eigh(ham)
    root = int(np.argmax(abs(u[0])))
    full = (b @ u[:, root]).reshape(shape)
    dm = direct_spin1.make_rdm1(full, n, nelec)
    probe = np.random.default_rng(24).normal(size=(n, n))
    probe = .5*(probe+probe.T)
    op = project(probe, np.zeros_like(eri))

    def energy(scale):
        values, vecs = np.linalg.eigh(ham+scale*op)
        return values[np.argmax(abs(u[:, root] @ vecs))]

    def derivative(step):
        return (energy(step)-energy(-step))/(2*step)

    slope = (4*derivative(5e-5)-derivative(1e-4))/3
    return (len(w)-1, float(w[root]+mc.energy_nuc()), float(u[0, root]**2),
            mo @ dm @ mo.T, probe, slope)


@pytest.mark.parametrize('atoms,ne,na,spin,nf,root', [
    (CH2, 2, 2, 0, 0, 0), (NH2, 3, 2, 1, 1, 0), (CH2, 4, 4, 2, 0, 0),
    (LIH, 2, 2, 0, 0, 1)])
def test_determinants(atoms, ne, na, spin, nf, root):
    mc = casci(atoms, ne, na, spin, roots=1+root)
    ext, energy, weight, density, probe, slope = _projected(mc, root, nf)
    # The exact determinant span contains weak directions below the
    # default squared-norm cutoff on ROHF triplet orbitals.
    r = fic_ddci3(mc, root=root, nfrozen=nf, conv_tol=1e-9, thresh=1e-10)
    assert r.converged and r.residual < 1e-9
    assert r.method == 'ddci3' and r.dimension == ext
    assert r.class_dimensions['H'] == 0 and sum(r.class_dimensions.values()) == ext
    assert 'H' not in r._space.shapes and 'H' not in r._space.patterns
    assert abs(r.e_tot-energy) < 1e-10
    assert abs(r.c0-weight) < 2e-8
    with pytest.raises(ValueError, match='Davidson'):
        _ = r.e_davidson
    d = r.make_rdm1(ao_repr=True)
    np.testing.assert_allclose(d, density, atol=5e-8, rtol=0.)
    occ, c = r.natural_orbitals()
    assert np.all(np.diff(occ) <= 1.e-12)
    assert min(occ) >= -1.e-10 and max(occ) <= 2+1.e-10
    np.testing.assert_allclose((c*occ) @ c.T, d, atol=1.e-10, rtol=0.)
    s = mc.mol.intor_symmetric('int1e_ovlp')
    v = s @ mc.mo_coeff @ probe @ mc.mo_coeff.T @ s
    assert abs(np.sum(v*d)-slope) < 1e-7
    assert abs(np.sum(d*s)-mc.mol.nelectron) < 1.e-9
    if nf:
        np.testing.assert_allclose(r.make_rdm1()[:nf], 2*np.eye(len(d))[:nf], atol=1e-12)
    if spin == 2:
        default = fic_ddci3(mc, conv_tol=1e-9)
        assert default.converged and default.dimension < ext
        assert default.e_tot > energy


def test_excluded_class_and_rotations():
    """The omitted products commute, so unordered pairs span IJAB."""
    mc = casci(CH2, 2, 2)
    full = fic_mrci(mc, conv_tol=1e-8)
    cut = fic_mrci(mc, 'ddci3', conv_tol=1e-8)
    count = mc.ncore*(mc.mo_coeff.shape[1]-mc.ncore-mc.ncas)
    expected = count*(count+1)//2
    assert full.dimension-cut.dimension == full.class_dimensions['H'] == expected
    assert full.class_dimensions == {**cut.class_dimensions, 'H': expected}
    assert all(cut.class_dimensions[k] for k in 'BDEFG')
    assert full.e_tot < cut.e_tot-1e-4 < mc.e_tot
    # Rotate all three subspaces independently and resolve the CAS root.
    rng = np.random.default_rng(43)
    mo = mc.mo_coeff.copy()
    for section in (slice(0, 3), slice(3, 5), slice(5, None)):
        n = mo[:, section].shape[1]
        mo[:, section] = mo[:, section] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    mc.kernel(mo)
    rotate = fic_ddci3(mc, conv_tol=1e-8)
    assert rotate.converged and abs(rotate.e_tot-cut.e_tot) < 1.e-10
    np.testing.assert_allclose(rotate.make_rdm1(True), cut.make_rdm1(True), atol=5e-8, rtol=0.)


@pytest.mark.parametrize('ne,na,nf', [(2, 2, 1), (2, 5, 0), (4, 6, 0)])
def test_no_ijab_limit(ne, na, nf):
    """All core frozen, no external orbital or a complete CAS, respectively."""
    mc = casci(LIH, ne, na)
    cut = fic_ddci3(mc, nfrozen=nf, conv_tol=1e-8)
    full = fic_mrci(mc, nfrozen=nf, conv_tol=1e-8)
    assert cut.converged and full.converged
    assert full.class_dimensions['H'] == 0 and cut.dimension == full.dimension
    assert abs(cut.e_tot-full.e_tot) < 1.e-10 and abs(cut.c0-full.c0) < 1.e-10
    np.testing.assert_allclose(cut.make_rdm1(), full.make_rdm1(), atol=1.e-10)
    if ne == 4:
        assert cut.cycles == cut.dimension == cut.e_corr == 0 and cut.c0 == 1.
        assert abs(cut.e_tot-mc.e_tot) < 1.e-10


@pytest.mark.parametrize('distance', [1.4, 5., 10.])
def test_h2_limit(distance):
    """Two electrons in a one-CSF CAS |g²> span the singlet FCI after SD."""
    mc = casci(f'H 0 0 0; H 0 0 {distance}', 2, 1, basis='6-31g')
    c = mc.mo_coeff
    n, ne = c.shape[1], mc.mol.nelec
    h = c.T @ mc.get_hcore() @ c
    eri = ao2mo.full(mc.mol, c, compact=False).reshape((n,)*4)
    addr, mat = direct_spin1.pspace(h, eri, n, ne, np=n*n)
    e, u = np.linalg.eigh(mat)
    u = u[np.argsort(addr)]
    e += mc.energy_nuc()
    largest = int(np.argmax(abs(u[0])))
    for target, k in [('lowest', 0), ('reference', largest)]:
        r = fic_ddci3(mc, conv_tol=1e-9, target=target)
        assert r.converged and r.residual < 1e-9 and r.target == target
        assert abs(r.e_tot-e[k]) < 1.e-9 and abs(r.c0-u[0, k]**2) < 1.e-8
        dm = direct_spin1.make_rdm1(u[:, k].reshape(n, n), n, ne)
        np.testing.assert_allclose(r.make_rdm1(True), c @ dm @ c.T, atol=5e-8, rtol=0.)
    if distance == 10.:
        assert largest != 0 and e[largest]-e[0] > .46
        default = fic_mrci(mc)
        assert default.target == 'reference' and abs(default.e_tot-e[largest]) < 1e-9
        assert abs(fic_mrci(mc, target='lowest').e_tot-e[0]) < 1e-9
        short = fic_ddci3(mc, max_cycle=1, target='lowest', conv_tol=1e-9)
        assert not short.converged and short.cycles == 1 and short.residual > 1e-9


def test_input():
    mc = casci(LIH, 2, 2, roots=2)
    for args in (dict(root=-1), dict(root=2), dict(nfrozen=2), dict(thresh=0),
                 dict(target='last')):
        with pytest.raises(ValueError):
            fic_ddci3(mc, **args)
    with pytest.raises(ValueError):
        fic_mrci(mc, 'ddci2')
    with pytest.raises(ValueError, match='lowest'):
        fic_mrci(mc, 'acpf', target='lowest')


@pytest.mark.parametrize('atoms,ne,na,spin,nf,target', [(CH2, 2, 2, 0, 0, 'reference'),
                                                       (NH2, 3, 2, 1, 1, 'reference'),
                                                       ('H 0 0 0; H 0 0 10', 2, 1, 0, 0, 'lowest')])
def test_gpu(atoms, ne, na, spin, nf, target):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mc = casci(atoms, ne, na, spin, basis='6-31g' if target == 'lowest' else 'sto-3g')
    a, b = (fic_ddci3(mc, nfrozen=nf, backend=k, conv_tol=1e-8, target=target)
            for k in ('cpu', 'gpu'))
    assert a.converged and b.converged
    assert isinstance(b._x, cp.ndarray) and len(b._x) > 0
    assert a.class_dimensions == b.class_dimensions
    delta = abs(a.e_tot-b.e_tot), abs(a.c0-b.c0), abs(a.make_rdm1(True)-b.make_rdm1(True)).max()
    print('CPU vs GPU |dE|, |dweight|, max |dD|:', *delta)
    assert max(delta[:2]) < 1e-10 and delta[2] < 1e-8


def test_inactive_spectator():
    """Separated He contributes HF only when IJAB is removed."""
    from benchmarks.fic_ddci3 import separation

    row, = separation(distances=(60.,))
    assert abs(row['ddci3']-row['h2_fci_plus_he_hf']) < 5.e-10
    assert row['ddci3']-row['mrci'] > .005
    assert row['mrci']-row['h2_fci_plus_he_fci'] > 1.e-6


def test_orca():
    from benchmarks.fic_ddci3 import CASES, DATA, deck, replay

    records = json.loads(DATA.read_text())
    assert records.keys() == CASES.keys()
    for name, record in records.items():
        assert record['input'] == deck(name)
        if name in ('ch2-density', 'ch2-natural'):
            assert record['returncode'] == 0 and not record['normal']
            assert record['termination'] == 'ORCA finished by error termination in AUTOCI'
            assert '1RDM for the chosen method is not implemented' in record['failure']
            assert record['iterations'] == records['ch2']['iterations']
            assert 'e_tot' not in record and 'mo' not in record
            continue
        assert 'ORCA TERMINATED NORMALLY' in record['termination']
        rows = replay(name, record)
        assert len(rows) == CASES[name][-1]
        for row in rows:
            assert row['residual'] < 1.e-9
            assert max(abs(row[k]) for k in ('dref', 'dcorr', 'dtot')) < 2.e-9
            assert abs(row['dwref']) < 2.e-8
            if 'mrci' in name:
                assert row['ddm'] < 1.e-8 and row['classes']['H'] == 21
            else:
                assert row['classes']['H'] == 0
        if name == 'lih-roots':
            gap = rows[1]['energy']-rows[0]['energy']
            assert abs(gap-np.diff(record['e_tot'])[0]) < 2.e-9
