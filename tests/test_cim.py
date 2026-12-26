"""Cluster-in-molecule energies against canonical PySCF calculations, exact
limits and invariances. docs/M5_CIM.md."""
import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.cc.dfccsd import RCCSD
from pyscf.mp.dfmp2 import DFMP2

from benchmarks.cim import compare, ice
from electrolites import cim
from electrolites.cim import CIM

AUX = 'cc-pvdz-ri'


def _mf(atoms, basis='6-31g'):
    return scf.RHF(gto.M(atom=atoms, basis=basis, verbose=0)).density_fit().run(conv_tol=1e-12)


def _tight(mf, method, **kw):
    x = CIM(mf, method, auxbasis=AUX, **kw)
    x.conv_tol, x.conv_tol_normt = 1e-11, 1e-9
    return x


def _canonical(mf, frozen):
    mp = DFMP2(mf, frozen=frozen)
    mp.with_df = df.DF(mf.mol, AUX)
    mp.kernel()
    cc = RCCSD(mf, frozen=frozen)
    cc.with_df = df.DF(mf.mol, AUX)
    cc.conv_tol, cc.conv_tol_normt = 1e-11, 1e-9
    cc.kernel()
    return {'mp2': mp.e_corr, 'ccsd': cc.e_corr, 't': cc.ccsd_t()}


@pytest.fixture(scope='module')
def dimer():
    return _mf(ice(2))


@pytest.fixture(scope='module')
def trimer():
    """A molecule of its own size: no symmetry, a chain of three waters."""
    return _mf(ice(3))


@pytest.mark.parametrize('frozen', (0, 2))
def test_one_cluster_is_canonical(dimer, frozen):
    ref = _canonical(dimer, frozen)
    x = _tight(dimer, 'ccsd(t)', threshold=0, frozen=frozen)
    r = x.kernel()
    assert len(x.clusters) == 1 and r.parts['dipole'] == 0
    for k, e in ref.items():
        assert abs(r.parts[k]-e) < 1e-8, k
    assert abs(r.e_tot-dimer.e_tot-ref['ccsd']-ref['t']) < 1e-8


def test_every_orbital_its_own_complete_cluster(dimer):
    """Without merging, each energy comes from another calculation. All of
    them are the canonical one, so the shares must add up."""
    ref = _canonical(dimer, 2)
    x = _tight(dimer, 'ccsd(t)', threshold=0, merge=False)
    r = x.kernel()
    assert len(x.clusters) == 8
    assert max(abs(r.parts[k]-e) for k, e in ref.items()) < 1e-8
    assert np.ptp([e['t'] for e in r.cluster_energies]) > 1e-5


def test_orbital_shares_are_invariant(dimer):
    """The share of an orbital does not depend on rotations of the others."""
    x = _tight(dimer, 'ccsd(t)', threshold=0).build()
    one = cim.solve(x._job(x.clusters[0]))
    c, rot = x.orb.C_lmo.copy(), np.linalg.qr(np.random.default_rng(3).normal(size=(7, 7)))[0]
    c[:, 1:] = c[:, 1:] @ rot
    y = _tight(dimer, 'ccsd(t)', threshold=0, c_lmo=c).build()
    two = cim.solve(y._job(y.clusters[0]))
    for k in one:
        assert abs(one[k][0]-two[k][0]) < 1e-9
        assert abs(one[k].sum()-two[k].sum()) < 1e-9


def test_separated_molecules():
    """Far apart, the clusters are the molecules. Each uses its own atoms."""
    water = [(s, np.array(x)) for s, x in ice(1)]
    pair = _mf(water+[(s, x+(0, 0, 40.)) for s, x in water])
    x, ref = _tight(pair, 'ccsd(t)'), _canonical(pair, 2)
    r = x.kernel()
    assert sorted(len(k.orbitals) for k in x.clusters) == [4, 4]
    assert [len(j.ao_atoms) for j in x.jobs()] == [3, 3]
    assert max(abs(r.parts[k]-e) for k, e in ref.items()) < 1e-8


def test_dipole_energy_of_distant_pairs():
    """Two He atoms: the dipole term is the canonical interaction energy."""
    def energies(atoms):
        mf = scf.RHF(gto.M(atom=atoms, basis='aug-cc-pvdz', verbose=0)).run(conv_tol=1e-13)
        mp = DFMP2(mf)
        mp.with_df = df.DF(mf.mol, 'aug-cc-pvqz-ri')
        mp.kernel()
        return CIM(mf, 'mp2', auxbasis='aug-cc-pvqz-ri').kernel(), mp.e_corr

    r, pair = energies('He 0 0 0; He .3 .2 8')
    inter = pair-2*energies('He 0 0 0; ghost-He .3 .2 8')[1]
    assert len(r.clusters) == 2 and inter < -9e-8
    assert abs(r.parts['dipole']/inter-1) < .02
    assert abs(r.e_corr-pair) < 1e-8


def test_threshold_convergence(trimer):
    exact = _canonical(trimer, 3)['mp2']
    error = [abs(_tight(trimer, 'mp2', threshold=t).kernel().e_corr-exact)
             for t in (1e-2, 3e-3, 1e-5)]
    assert error[0] > error[1] > error[2]
    assert error[1] < 2e-4 and error[2] < 1e-8


def test_atom_order(trimer):
    """The same energy for any order of the atoms, and for moved molecules."""
    one = _tight(trimer, 'ccsd', threshold=3e-3).kernel()
    assert len(one.clusters) > 1
    atoms = ice(3)
    order = np.random.default_rng(1).permutation(len(atoms))
    two = _tight(_mf([atoms[k] for k in order]), 'ccsd', threshold=3e-3).kernel()
    shift = _tight(_mf([(s, x+(3., -2., 1.)) for s, x in atoms]), 'ccsd', threshold=3e-3).kernel()
    for r in (two, shift):
        assert sorted(len(x.orbitals) for x in r.clusters) == sorted(
            len(x.orbitals) for x in one.clusters)
        assert abs(r.e_corr-one.e_corr) < 1e-8


def test_dlpno(trimer):
    """One cluster is the DLPNO calculation of the molecule. The shares of
    pairs and triples add up for clusters without truncation."""
    from electrolites.dlpno.reference_cpu import CPUDLPNO
    x = _tight(trimer, 'dlpno-ccsd(t)', threshold=0)
    r = x.kernel()
    ref = CPUDLPNO(trimer, auxbasis=AUX, c_lmo=x.orb.C_lmo, verbose=0)
    ref.kernel()
    assert abs(r.e_corr-ref.e['corr']) < 1e-9
    assert abs(r.parts['t']-ref.e['t']) < 1e-9
    r = _tight(trimer, 'dlpno-mp2', threshold=0, merge=False, c_lmo=x.orb.C_lmo).kernel()
    assert len(r.clusters) == 12
    assert abs(r.e_corr-ref.e['lmp2']) < 1e-9


def test_workers(trimer):
    x = _tight(trimer, 'mp2', threshold=3e-3)
    one, two = x.kernel(), x.kernel(workers=2)
    assert len(one.clusters) > 1 and abs(one.e_corr-two.e_corr) < 1e-12
    assert np.allclose([e['mp2'] for e in one.cluster_energies],
                       [e['mp2'] for e in two.cluster_energies], atol=1e-12)


def test_distribution():
    assert cim._distribute([1, 5, 3, 3], 2) == [[1, 0], [2, 3]]
    assert cim._distribute([1.], 4) == [[0]]


def test_errors(dimer):
    for kw in (dict(method='cisd'), dict(threshold=-1), dict(threshold=np.nan),
               dict(virtual_threshold=.2), dict(triples='x'), dict(dlpno_options={'S_CUT': 1e-6})):
        with pytest.raises(ValueError):
            CIM(dimer, **kw)
    for kw in (dict(frozen=-1), dict(frozen=10), dict(c_lmo=np.eye(26)[:, :8]),
               dict(method='dlpno-mp2', frozen=1)):
        with pytest.raises(ValueError):
            CIM(dimer, **kw).build()
    with pytest.raises(ValueError):
        CIM(dimer).kernel(workers=[0])
    with pytest.raises(NotImplementedError):
        CIM(scf.UHF(dimer.mol).run()).build()
    with pytest.raises(NotImplementedError):
        CIM(dimer.mol.RKS().run()).build()


def test_stored_comparison():
    for row in compare():
        # The canonical RI-MP2 energies agree. CCSD(T) is not fitted in ORCA.
        if row['threshold'] is None and row['method'] == 'mp2':
            assert abs(row['orca']-row['electrolites']) < 1e-6


def _has_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_gpu(), reason='needs a GPU')
@pytest.mark.parametrize('method', ('mp2', 'ccsd(t)', 'dlpno-ccsd(t)'))
def test_gpu(trimer, method):
    """The host and the GPU, in this process and in a worker."""
    from gpu4pyscf import scf as gscf
    mf = gscf.RHF(trimer.mol).density_fit().run(conv_tol=1e-12)
    one = _tight(trimer, method, threshold=3e-3)
    r = one.kernel()
    x = _tight(mf, method, threshold=3e-3, c_lmo=one.orb.C_lmo)
    two, three = x.kernel(), x.kernel(workers=[0])
    # The GPU and host DLPNO stop their iterations at different points.
    tol = 2e-6 if method.startswith('dlpno') else 1e-7
    assert len(two.clusters) == len(r.clusters) > 1
    assert abs(two.e_corr-r.e_corr) < tol
    assert abs(two.e_corr-three.e_corr) < 1e-9
