"""Distant-pair dipole energy: each unordered pair counts once."""
import numpy as np
import pytest
from pyscf import df, gto, scf

from electrolites.dlpno.gradient import Gradients
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.open_gradient import OpenShellGradients
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO

WATER = [('O', 0, 0, .117), ('H', 0, .757, -.469), ('H', 0, -.757, -.469)]
AMMONIA = [('N', .3, .2, .116), ('H', .3, 1.139, -.271), ('H', 1.113, -.27, -.271),
           ('H', -.513, -.27, -.271)]
TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150, verbose=0)
BOHR = .529177210903


def _reference(distance):
    """Water and ammonia: canonical orbitals stay on one molecule."""
    atom = WATER+[(s, x, y, z+distance) for s, x, y, z in AMMONIA]
    mf = scf.RHF(gto.M(atom=atom, basis='6-31g', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.kernel()
    assert mf.converged
    return mf


def _mp2(mf, cls=CPUDLPNO, **options):
    d = cls(mf, pno='normal', triples=None, **{**TIGHT, **options})
    d.stop_after = 'mp2'
    d.kernel()
    return d


def _distant(d):
    return ~((d.doi_ij > d.opt['T_CUT_DO_IJ']) | (abs(d.dip_b) > d.opt['T_CUT_PRE'])
             | np.eye(d.n, dtype=bool))


def _canonical_intermolecular(mf):
    """RI-MP2 energy of the valence pairs with one orbital on each molecule."""
    mol, c, e = mf.mol, mf.mo_coeff, mf.mo_energy
    n, first = mol.nelectron//2, mol.aoslice_by_atom()[len(WATER)-1, 3]
    aux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True))
    b = np.einsum('mnQ,mi,na->iaQ', df.incore.aux_e2(mol, aux), c[:, :n], c[:, n:], optimize=True)
    b = np.einsum('iaQ,PQ->iaP', b, np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e'))))
    left = np.einsum('mi,mn,ni->i', c[:first, :n], mf.get_ovlp()[:first], c[:, :n])
    assert np.all((left < 1e-4) | (left > 1-1e-4))
    total = 0.
    for i in np.flatnonzero((left > .5) & (e[:n] > -5)):
        for j in np.flatnonzero((left < .5) & (e[:n] > -5)):
            k = b[i] @ b[j].T
            t = k/(e[i]+e[j]-e[n:, None]-e[n:])
            total += 2*np.sum(k*(2*t-t.T))                           # ij and ji together
    return total


def test_canonical_pair_energies():
    """The dipole term is the leading long-range term of the exact pairs.

    The canonical orbitals are local here. They remove the neglected Fock
    coupling between occupied orbitals. What remains is the dipole-quadrupole
    term, so the ratio approaches one as 1/R.
    """
    errors = []
    for distance in (10., 20.):
        mf = _reference(distance)
        n = mf.mol.nelectron//2
        d = _mp2(mf, T_CUT_DO_PRE=0., c_lmo=mf.mo_coeff[:, 2:n])
        assert np.count_nonzero(np.triu(_distant(d))) == 16          # all intermolecular ones
        errors.append(abs(d.e['dipole']/_canonical_intermolecular(mf)-1))
    assert errors[0] < .1 and errors[1] < .55*errors[0]


def test_moving_pairs_into_the_lmp2_changes_little():
    mf = _reference(10.)
    far = _mp2(mf)
    near = _mp2(mf, c_lmo=far.orb.C_lmo, T_CUT_DO_IJ=-1., T_CUT_PAIRS_MP2=0.)
    assert near.e['dipole'] == 0. and far.e['dipole'] < -2e-7
    assert abs(far.e['corr']-near.e['corr']) < .25*abs(far.e['dipole'])


@pytest.mark.parametrize('cls', [CPUDLPNO, LocalDLPNO])
def test_every_ledger_counts_a_pair_once(cls):
    mf = _reference(10.)
    d = _mp2(mf, cls)
    unique = sum(d.dip_e[i, j] for i, j in np.argwhere(np.triu(_distant(d))))
    assert d.e['dipole'] == pytest.approx(unique, rel=1e-13)
    if cls is LocalDLPNO:                                            # no fragment ledger
        return
    for fragments in ([[0, 1, 2], [3, 4, 5, 6]], [[3, 4, 5, 6], [0, 1, 2]], [list(range(7))]):
        f = _mp2(mf, cls, c_lmo=d.orb.C_lmo, fragments=fragments)
        table = f.fragment_plan.pair_terms['dipole']
        assert f.e['dipole'] == pytest.approx(unique, rel=1e-12)
        assert table[0, -1] == pytest.approx(unique, rel=1e-12)
        assert np.count_nonzero(table) == 1


@pytest.mark.parametrize('options', [{}, dict(dipole_tail_options=dict(order=7, theta=.3))])
def test_gradient_with_distant_pairs(options):
    """Finite differences while one molecule moves as a rigid body."""
    d = _mp2(_reference(8.), LocalDLPNO, **options)
    assert d.e['dipole'] < -7e-7
    force = d.nuc_grad_method(level='mp2').kernel()[3:, 2].sum()
    values = []
    for h in (.04, .02):                                             # Angstrom
        e = [_mp2(_reference(8.+s*h), LocalDLPNO, **options) for s in (1, -1)]
        values.append(np.subtract(*[x.mf.e_tot+x.e['corr'] for x in e])/(2*h/BOHR))
    assert abs((4*values[1]-values[0])/3-force) < 1e-8               # dipole part: 3e-7


def test_direct_and_reverse_gradients_agree():
    mf = _reference(8.)
    d = _mp2(mf, LocalDLPNO)
    reverse = d.nuc_grad_method(level='mp2').kernel()
    direct = Gradients(_mp2(mf, c_lmo=d.orb.C_lmo), level='mp2').kernel(atmlst=[0, 3])
    np.testing.assert_allclose(direct, reverse[[0, 3]], atol=2e-8)


# -- high-spin references -------------------------------------------------
METHYL = [('C', .3, .2, 0), ('H', .3, 1.279, 0), ('H', 1.234, -.3395, 0), ('H', -.634, -.3395, 0)]
# The singly occupied p orbital along x, parallel to that of NH2.
PARALLEL = [('C', .3, .2, 0), ('H', .3, 1.279, 0), ('H', .3, -.3395, .934), ('H', .3, -.3395, -.934)]
AMINO = [('N', 0, 0, .14), ('H', 0, .8, -.48), ('H', 0, -.8, -.48)]


def _open_reference(left, spin, distance, tol=1e-13, right=METHYL):
    atom = left+[(s, x, y, z+distance) for s, x, y, z in right]
    mf = scf.ROHF(gto.M(atom=atom, spin=spin, basis='6-31g', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = tol, 1e4*tol
    mf.kernel()
    assert mf.converged
    return mf


def _open_mp2(mf, **options):
    d = CPUUDLPNO(mf, pno='normal', triples=None, **{**TIGHT, **options})
    d.stop_after = 'mp2'
    d.kernel()
    return d


def _spin_enumerated(mf, d):
    """Exact Coulomb pair energies of the distant pairs, spin case by spin case.

    Same orbitals, average Fock matrix and virtual space as the dipole model,
    but the integrals (ia|jb) are complete.
    """
    mol, lmo = mf.mol, d.orb.C_lmo
    virtual = mf.mo_coeff[:, mf.mo_occ == 0]
    fock = np.asarray(d.orb.F)
    e, u = np.linalg.eigh(virtual.T @ fock @ virtual)
    aux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True))
    b = np.einsum('mnQ,mi,na->iaQ', df.incore.aux_e2(mol, aux), lmo, virtual @ u, optimize=True)
    b = np.einsum('iaQ,PQ->iaP', b, np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e'))))
    f = np.diag(d.orb.F_lmo)
    spins = [(0, 1) if i < d.nda else (0,) for i in range(d.n)]
    table = np.zeros((2, 2))
    for i, j in np.argwhere(np.triu(_distant(d))):
        k = b[i] @ b[j].T
        value = np.sum(k*k/(f[i]+f[j]-e[:, None]-e))
        for _ in [(s, t) for s in spins[i] for t in spins[j]]:
            table[int(i >= d.nda), int(j >= d.nda)] += value
    return table


@pytest.mark.parametrize('left,right,spin,classes', [
    (WATER, METHYL, 1, {(0, 0), (0, 1)}), (AMINO, PARALLEL, 2, {(0, 0), (1, 1)})])
def test_open_shell_spin_cases(left, right, spin, classes):
    """Closed-closed, closed-single and single-single pairs separately.

    Symmetry can remove the dipole coupling of a class. Its exact energy then
    falls faster than R^-6 and says nothing about the prefactor.
    """
    tables = []
    for distance in (10., 20.):
        mf = _open_reference(left, spin, distance, 1e-10, right)
        d = _open_mp2(mf, T_CUT_DO_PRE=0., c_lmo=mf.mo_coeff[:, mf.mo_occ > 0][:, 2:])
        table = np.zeros((2, 2))
        for i, j in np.argwhere(np.triu(_distant(d))):
            table[int(i >= d.nda), int(j >= d.nda)] += d.dip_e[i, j]
        assert d.e['dipole'] == pytest.approx(table.sum(), rel=1e-13)
        tables.append((table, _spin_enumerated(mf, d)))
    (_, near), (dipole, far) = tables
    leading = {tuple(map(int, k)) for k in np.argwhere(far) if near[tuple(k)]/far[tuple(k)] < 90}
    assert leading == classes
    for k in classes:
        assert abs(dipole[k]/far[k]-1) < .1


def test_open_shell_canonical_limit():
    """Total against spin-unrestricted canonical pairs of the ROHF determinant."""
    mf = _open_reference(WATER, 1, 10.)
    d = _open_mp2(mf)
    mol, n = mf.mol, [int(x) for x in mf.mol.nelec]
    first = mol.aoslice_by_atom()[2, 3]
    aux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True))
    eri = df.incore.aux_e2(mol, aux)
    w = np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e')))
    s = mf.get_ovlp()
    channels = []
    for spin in (0, 1):
        f = mf.get_hcore()+mf.get_veff()[spin]
        c = [mf.mo_coeff[:, :n[spin]], mf.mo_coeff[:, n[spin]:]]
        e, c = zip(*[(lambda q: (q[0], x @ q[1]))(np.linalg.eigh(x.T @ f @ x)) for x in c])
        b = np.einsum('mnQ,mi,na,PQ->iaP', eri, *c, w, optimize=True)
        on_left = np.einsum('mi,mn,ni->i', c[0][:first], s[:first], c[0]) > .5
        channels.append((b, *e, on_left))
    total = 0.
    for b, eo, ev, left in channels:
        for bb, eoo, evv, lleft in channels:
            for i in np.flatnonzero(left & (eo > -5)):
                for j in np.flatnonzero(~lleft & (eoo > -5)):
                    k = b[i] @ bb[j].T
                    total += np.sum(k*k/(eo[i]+eoo[j]-ev[:, None]-evv))
    assert .8 < d.e['dipole']/total < 1.05


@pytest.mark.parametrize('options', [{}, dict(integral_backend='local',
                                              dipole_tail_options=dict(order=7, theta=.3))])
def test_open_shell_gradient_with_distant_pairs(options):
    from scipy.optimize import linear_sum_assignment

    d = _open_mp2(_open_reference(AMINO, 2, 8.), **options)
    dense = _open_mp2(d.mf, c_lmo=d.orb.C_lmo)
    assert d.e['dipole'] < -7e-7 and abs(d.e['dipole']-dense.e['dipole']) < 1e-11
    force = OpenShellGradients(d, level='mp2').kernel()[3:, 2].sum()
    values = []
    # At R=7.98 A the largest distant-pair bound crosses T_CUT_PRE.
    # Differentiate one branch and verify that both stencils stay on it.
    def tail_mask(obj):
        if hasattr(obj, '_initial_pair_mask'):
            mask = ~np.eye(obj.n, dtype=bool)
            for i, j in obj._dipole_tail_exclusions:
                mask[i, j] = mask[j, i] = False
            return mask
        return _distant(obj)

    mask = tail_mask(d)
    assert np.count_nonzero(np.triu(mask, 1)) == 13
    for h in (.008, .004):
        e = [_open_mp2(_open_reference(AMINO, 2, 8.+s*h), **options) for s in (1, -1)]
        for moved in e:
            cross = gto.intor_cross('int1e_ovlp', d.mol, moved.mol)
            overlap = abs(d.orb.C_lmo.T @ cross @ moved.orb.C_lmo)
            row, idx = linear_sum_assignment(-overlap)
            assert np.min(overlap[row, idx]) > .99
            np.testing.assert_array_equal(tail_mask(moved)[np.ix_(idx, idx)], mask)
        values.append(np.subtract(*[x.e['tot'] for x in e])/(2*h/BOHR))
    assert abs((4*values[1]-values[0])/3-force) < 1e-8
