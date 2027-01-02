"""Fitted UHF / KS magnetic response against independent complex energy slopes."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, dft, gto, scf

from benchmarks.ump2_ri_shielding import AXIS, AUX, NH2, POINT, SPIN, check, mag, operators
from electrolites import _london_df, mp2_shielding, nmr
from tests.test_mp2_magnetic import B2PLYP, LDA, RSX, TPSS, WATER, PerturbedMP2


def solve(only, xc=None, spin=1, *, basis='sto-3g', atom=None, cart=False, **kwargs):
    mol = gto.M(atom=atom if atom is not None else (NH2 if spin else WATER),
                unit='bohr', basis=basis, spin=spin, verbose=0, cart=cart, **kwargs)
    if xc is None:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if spin else dft.RKS)(mol)
        mf.xc = xc
        mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert mf.converged
    return mf


@pytest.mark.parametrize('method', ['ri-j', 'ri-jk', 'exact'])
@pytest.mark.parametrize('gauge', ['giao', 'common'])
@pytest.mark.parametrize('width,frozen,os,ss', [
    (0., 1, 1.2, .4), (2.5, 0, 1., 0.), (2.5, 1, 0., 1.)])
def test_uhf_complex_energies(method, gauge, width, frozen, os, ss):
    result = check(method, gauge, width=width, frozen=frozen, c_os=os, c_ss=ss)
    assert result['scf'] < 7.e-6 and result['corr'] < 1.e-6


def _quartets(m, aux, omega):
    """Construct explicit four-index Coulomb or erf integrals, and their phase."""
    with m.with_range_coulomb(omega), aux.with_range_coulomb(omega):
        metric = aux.intor('int2c2e')
        raw = df.incore.aux_e2(m, aux)
        phase = -df.incore.aux_e2(m, aux, intor='int3c2e_ig1', comp=3)
    try:
        b = np.linalg.inv(np.linalg.cholesky(metric)).T
    except np.linalg.LinAlgError:
        w, u = np.linalg.eigh(metric)
        keep = w > df.incore.LINEAR_DEP_THR
        b = u[:, keep]/np.sqrt(w[keep])
    v = raw @ b
    p = phase @ b
    eri = np.einsum('ijP,klP->ijkl', v, v)
    g = np.einsum('xijP,klP->xijkl', p, v)
    return eri, g+g.transpose(0, 3, 4, 1, 2)


class FittedEnergy(PerturbedMP2):
    """Reoptimize in a complex basis with fitted J and optional fitted K."""
    def __init__(self, mf, **kwargs):
        super().__init__(mf, **kwargs)
        aux = df.make_auxmol(mf.mol, mf.with_df.auxbasis)
        self.delta = None
        if mf.only_dfj:
            # Replace just the Coulomb interaction in the conventional Fock.
            fitted = _quartets(self.mol, aux, 0.)
            self.delta = tuple(x-y for x, y in zip(fitted, self.integrals[0.]))
        else:
            self.integrals = {w: _quartets(self.mol, aux, w) for w in self.integrals}

    def hamiltonian(self, field=(0, 0, 0), operator=None):
        s, fock = super().hamiltonian(field, operator)
        if self.delta is None:
            return s, fock
        d = self.delta[0]+1j*np.einsum('x,xijkl->ijkl', field, self.delta[1])
        return s, lambda dm: fock(dm)+np.einsum('ijkl,lk->ij', d, dm.sum(0))


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin', [(B2PLYP, 1), (TPSS, 1), ('camb3lyp', 1),
                                     (LDA, 1), (RSX, 0)])
def test_ks_mixed(only, xc, spin):
    """Real-space moment potential with a full phase and a current on the XC grid."""
    mf = solve(only, xc, spin)
    kw = dict(c_os=.41, c_ss=.27, frozen=1)
    point = mf.mol.atom_coord(1)
    probe = operators(mf.mol, 'giao', AXIS, point, np.zeros(3), 2.5, 4, False)
    x = mag.shielding(mf, atoms=[1], auxbasis=AUX, magnetization={1: 2.5}, tol=1.e-11, **kw)
    ref = FittedEnergy(mf, **kw)
    assert abs(ref.e_corr()-x['e_corr']) < 1.e-9

    def slopes(step):
        field = step*AXIS
        op = probe(None, step)
        # Opposite moments at fixed field. Time reversal provides the
        # other two corners of the mixed finite difference.
        scf = np.trace(ref.density(field).sum(0) @ op).real
        corr = .5*(ref.e_corr(field, op)-ref.e_corr(field, -op))
        return nmr.PPM*np.array([scf, corr])/step**2

    result = (4*slopes(.001)-slopes(.002))/3
    assert_allclose(result, [AXIS @ x[k][0] @ SPIN for k in ('scf', 'corr')],
                    atol=4.e-5, rtol=0.)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('origin', ['giao', 'nuclear'])
def test_closed_shell_independent(only, origin):
    mf = solve(only, spin=0, basis='6-31g', nucmod={1: 'gaussian'})
    options = dict(auxbasis=AUX, frozen=1, c_os=1.2, c_ss=1/3, origin=origin)
    for probes in [dict(atoms=[1, 2, 0], magnetization={0: 'charge', 1: 1.6}),
                   dict(points=[POINT, POINT+.3], magnetization={1: 2.3})]:
        x, y = (f(mf, **options, **probes) for f in (mag.shielding, mp2_shielding.kernel))
        for key in ('magnetization_exponents', 'scf_dia', 'scf_para', 'corr_dia', 'corr_para',
                    'total', 'isotropic', 'e_corr'):
            assert_allclose(x[key], y[key], atol=3.e-6, rtol=1.e-9)


@pytest.mark.parametrize('only', [False, True])
def test_translation_and_blocks(monkeypatch, only):
    mf = solve(only, basis='6-31g*', cart=True)
    m = mf.mol
    kw = dict(auxbasis=AUX, c_os=1.2, c_ss=.4, frozen=([0], [1]),
              atoms=[2, 0, 1], magnetization={0: 1.7})
    x = mag.shielding(mf, **kw)
    monkeypatch.setattr(_london_df, '_WORDS', 1)
    z = mag.shielding(mf, **kw)
    assert_allclose(x['total'], z['total'], atol=1.e-7, rtol=0.)
    atom = [(m.atom_symbol(i), r+[3., -4., 5.]) for i, r in enumerate(m.atom_coords())]
    y = mag.shielding(solve(only, basis='6-31g*', atom=atom, cart=True), **kw)
    for key in ('scf', 'corr', 'total'):
        assert_allclose(x[key], y[key], atol=4.e-5, rtol=0.)
    assert abs(x['dia']-y['dia']).max() > 1.e-3


def test_guards():
    mf = solve(True)
    with pytest.raises(ValueError, match='charge'):
        mag.shielding(mf, points=POINT, magnetization='charge')
    with pytest.raises(ValueError, match='atom'):
        mag.shielding(mf, atoms=[True])
    with pytest.raises(ValueError, match='indices'):
        mag.shielding(mf, points=[POINT], magnetization={1: 1.})
    with pytest.raises(NotImplementedError, match='spin-resolved'):
        mag.g_tensor(mf, soc='spin-resolved')


@pytest.mark.parametrize('omega', [0., .43])
@pytest.mark.parametrize('with_j,with_k', [(True, False), (False, True), (True, True)])
def test_fitted_contractions(omega, with_j, with_k, monkeypatch):
    m = gto.M(atom=NH2, unit='bohr', spin=1, basis='6-31g', verbose=0)
    aux = df.make_auxmol(m, 'weigend')
    _, phase = _quartets(m, aux, omega)
    r = np.random.default_rng(30).normal(size=(2, m.nao, m.nao))
    dm = r+r.transpose(0, 2, 1)
    monkeypatch.setattr(_london_df, '_WORDS', 1)
    with m.with_range_coulomb(omega), aux.with_range_coulomb(omega):
        j, k = _london_df._jk(m, aux, dm, np, with_j, with_k)
    if with_j:
        ref = np.einsum('xijkl,slk->sxij', phase, dm)
        assert_allclose(j, ref, atol=1.e-7, rtol=1.e-8)
    else:
        assert j is None
    if with_k:
        ref = np.einsum('xijkl,sjk->sxil', phase, dm)
        assert_allclose(k, ref, atol=1.e-7, rtol=1.e-8)
    else:
        assert k is None


def test_dependent_auxiliary():
    a = np.random.default_rng(20).normal(size=(13, 8))
    metric = a @ a.T
    rhs = np.random.default_rng(314).normal(size=(13, 20))
    assert_allclose(_london_df._solve(metric, rhs.copy()), np.linalg.pinv(metric) @ rhs,
                    atol=1.e-12)
