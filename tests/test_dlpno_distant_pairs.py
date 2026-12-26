"""Distant-pair dipole energy: each unordered pair counts once."""
import numpy as np
import pytest
from pyscf import df, gto, scf

from electrolites.dlpno.gradient import Gradients
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.reference_cpu import CPUDLPNO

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
