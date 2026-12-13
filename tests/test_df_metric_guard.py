"""GPU regression tests. Run in a fresh worker: python tests/test_df_metric_guard.py"""
import os
import numpy as np
import cupy as cp
from pyscf import gto
from pyscf.df.addons import make_auxmol
from gpu4pyscf import scf
from gpu4pyscf.df import df
from gpu4pyscf.df.grad import rhf
from gpu4pyscf.gto.mole import SortedGTO
from gpu4pyscf.lib.cusolver import LinAlgError

import electrolites

AUX = 'def2-universal-jkfit'


def water(dz=0.0):
    return gto.M(atom=[('O', (0, 0, 0)), ('H', (0, -1.4, 1.1 + dz)),
                       ('H', (0, 1.4, 1.1))],
                 unit='Bohr', basis='6-31g*', cart=True, verbose=0)


def check_cache():
    from electrolites import _dfj2c as j
    mol = water()
    aux = []
    for cart in (True, False):
        a = make_auxmol(mol, AUX)
        a.cart = cart
        aux.append(SortedGTO.from_mol(a))
    ca, sp = aux
    assert ca.cart == sp.cart and ca.mol.nao != sp.mol.nao
    assert j._fingerprint(ca) != j._fingerprint(sp)
    for first, second in ((ca, sp), (sp, ca)):
        j.free_cache()
        before = j.stats()['reused']
        for obj, omega in ((first, None), (second, None), (first, .2),
                           (second, .2), (first, None)):
            ref = j._orig_int2c2e(obj, omega=omega)
            actual = j.int2c2e(obj, omega=omega)
            assert actual.shape == (obj.mol.nao,)*2 == ref.shape
            cp.testing.assert_allclose(actual, ref, atol=1e-12, rtol=1e-12)
        if j._J2C == 'cache' and j._MAX >= 2:
            assert j.stats()['reused'] >= before + 3
    print('cache OK', ca.mol.nao, sp.mol.nao)


def check_spectrum():
    from electrolites import df_metric_guard as guard
    tau = df.LINEAR_DEP_THR
    # The third matrix has no small pivot but one eigenvalue below tau.
    c = 1 - .75 * tau
    cases = [('kept_cd', [[3., 1.], [1., 2.]]),
             ('small_pivot', [[1., 0.], [0., .5 * tau]]),
             ('shift_failed', [[1., c], [c, 1.]]),
             ('cd_failed', [[1., 1.], [1., 1.]])]
    for reason, values in cases:
        a = cp.array(values, order='F')
        before = guard.stats().get(reason, 0)
        if reason == 'kept_cd':
            low = df.cholesky(a)
            cp.testing.assert_allclose(low @ low.T, a, atol=1e-13, rtol=1e-13)
        else:
            with np.testing.assert_raises(LinAlgError):
                df.cholesky(a)
        assert guard.stats().get(reason, 0) == before + 1
        cp.testing.assert_array_equal(a, cp.array(values))
        # Exercise the separate gradient solver on a CD request.
        w, u = np.linalg.eigh(values)
        keep = w > tau
        ref = (u[:, keep] / w[keep]) @ u[:, keep].T
        result = rhf._gen_metric_solver(a, 'CD')(cp.eye(2))
        np.testing.assert_allclose(result.get(), ref, atol=1e-10)
    print('spectrum OK', guard.stats())


def check_j():
    mol = water()
    dm = cp.asarray(np.random.default_rng(11).random((mol.nao, mol.nao)))
    dm = dm + dm.T
    for cart in (True, False):
        aux = make_auxmol(mol, AUX)
        aux.cart = cart
        direct = df.DF(mol, auxbasis=AUX)
        direct.auxmol = aux
        saved = df.DF(mol, auxbasis=AUX)
        saved.auxmol = aux
        saved.build()
        for d in (dm, cp.stack([dm, dm*.5])):
            j = direct.get_jk(d, hermi=1, with_k=False)[0]
            ref = saved.get_jk(d, hermi=1, with_k=False)[0]
            cp.testing.assert_allclose(j, ref, rtol=1e-7, atol=1e-7)
        print('direct J OK', cart, direct._cd_j2c[1])
        assert direct._cd_j2c[1] == ('ed' if cart else 'cd')
        direct.reset()
        assert direct._cd_j2c is None


def check_gradient():
    def run(dz):
        mf = scf.RHF(water(dz)).density_fit(auxbasis=AUX)
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged
        return mf
    step = 2e-4
    g = float(run(0).nuc_grad_method().kernel()[1, 2])
    fd = (run(step).e_tot - run(-step).e_tot) / (2 * step)
    print('gradient', g, 'finite difference', fd, 'error', abs(fd - g))
    assert abs(fd - g) < 2e-5


if __name__ == '__main__':
    original = df.cholesky, rhf.cholesky, df.DF.get_jk
    assert 'df_metric_guard' not in electrolites.patch_all(only=['fastdfcderi'])
    assert original == (df.cholesky, rhf.cholesky, df.DF.get_jk)
    check_cache()
    if os.environ.get('ELECTROLITES_DF_METRIC_GUARD') == '1':
        assert 'df_metric_guard' in electrolites.patch_all()
    else:
        assert 'df_metric_guard' not in electrolites.patch_all()
        assert original == (df.cholesky, rhf.cholesky, df.DF.get_jk)
        electrolites.patch('df_metric_guard')
    check_spectrum()
    check_j()
    check_gradient()
    print('PASS')
