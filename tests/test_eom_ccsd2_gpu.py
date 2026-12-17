"""EOM-CCSD(2) amplitude, spectrum and refusal checks on a GPU."""
from unittest.mock import patch

import cupy as cp
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import ao2mo, cc, df, dft, gto, scf
from pyscf.cc import dfccsd

from benchmarks.eom_ccsd2 import PYSCF
from electrolites.eom_ccsd2 import EOMCCSD2


def run():
    mol = gto.M(atom='O 0 0 0; H .01 .757 .587; H .02 -.759 .58', basis='sto-3g',
                verbose=0)
    mf = scf.RHF(mol)
    assert_raises(RuntimeError, EOMCCSD2, mf)
    assert_raises(NotImplementedError, EOMCCSD2, scf.UHF(mol))
    assert_raises(NotImplementedError, EOMCCSD2, dft.RKS(mol))
    mf = mf.run(conv_tol=1e-13)
    assert mf.converged
    for frozen in (-1, 5, [0, 0], [7], [5, 6], True):
        assert_raises(ValueError, EOMCCSD2, mf, frozen=frozen)
    assert_raises(ValueError, EOMCCSD2, mf, auxbasis='cc-pvdz-ri')
    coeff = mf.mo_coeff.copy()
    mixed = mf.copy()
    mixed.mo_coeff = coeff.astype(complex)
    assert_raises(NotImplementedError, EOMCCSD2, mixed)
    mixed.mo_coeff = coeff.copy()
    mixed.mo_coeff[:, :2] = coeff[:, :2] @ np.array([[.8, .6], [-.6, .8]])
    assert_raises(ValueError, EOMCCSD2, mixed)
    mixed.mo_occ = mf.mo_occ.copy()
    mixed.mo_occ[4:6] = 1.
    assert_raises(ValueError, EOMCCSD2, mixed)
    for fitted, frozen in ((False, None), (True, 1), (False, [1, 6])):
        ref = (dfccsd.RCCSD if fitted else cc.CCSD)(mf, frozen=frozen)
        if fitted:
            ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
        eris = ref.ao2mo()
        ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
        ref.t1[:] = 0.
        # No iterative CCSD solve, even for multiple EOM sectors.
        with patch('gpu4pyscf.cc.ccsd_incore.CCSD.kernel', side_effect=AssertionError):
            obj = EOMCCSD2(mf.to_gpu(), frozen=frozen, density_fit=fitted)
            assert_allclose(obj.e_corr, ref.e_corr, atol=1e-8, rtol=0)
            assert_allclose(cp.asnumpy(obj._cc.t1), 0, atol=0)
            assert_allclose(cp.asnumpy(obj._cc.t2), ref.t2, atol=1e-8, rtol=0)
            for kind, cls in PYSCF.items():
                cpu = cls(ref)
                h = cpu.make_imds(eris)
                a = np.column_stack([cpu.matvec(x, h) for x in np.eye(cpu.vector_size())])
                roots = obj.solve(kind)
                assert roots.vectors.shape == (1, len(a))
                assert roots.converged.shape == (1,) and roots.converged[0]
                w = np.linalg.eigvals(a)
                assert_allclose(roots.energies[0], w.real[abs(w.imag) < 1e-8].min(),
                                atol=1e-7, rtol=0)
                residual = np.linalg.norm(a @ roots.vectors[0] - roots.energies[0]*roots.vectors[0])
                print(kind, 'fitted', fitted, 'frozen', frozen, 'residual', residual)
                assert residual < 2e-6
        assert_raises(ValueError, obj.solve, 'other')
        assert_raises(ValueError, obj.solve, 'IP', nroots=0)
        assert_raises(ValueError, obj.solve, 'IP', nroots=10000)
        assert_raises(ValueError, obj.solve, 'EA', conv_tol=np.nan)
    assert_allclose(mf.mo_coeff, coeff, rtol=0, atol=0)


def check_f_shell():
    """Exercise the exact pair-density transformation and all cached blocks."""
    basis = {'H': 'sto-3g', 'O': gto.basis.load('sto-3g', 'O') + [[3, [.7, 1.]]]}
    mol = gto.M(atom='O 0 0 0; H .01 .757 .587; H .02 -.759 .58', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ref = cc.CCSD(mf, frozen=1)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    model = EOMCCSD2(mf, frozen=1)
    cached = cp.asnumpy(model._cc._eom_mo_eri)
    target = ao2mo.kernel(mol, mf.mo_coeff[:, 1:], compact=False).reshape(cached.shape)
    assert_allclose(cached, target, rtol=0, atol=1e-10)
    for kind, cls in PYSCF.items():
        cpu = cls(ref)
        h = cpu.make_imds(eris)
        roots = model.solve(kind, nroots=2)
        assert roots.converged.all()
        for w, r in zip(roots.energies, roots.vectors):
            assert np.linalg.norm(cpu.matvec(r, h)-w*r) < 2e-6
    assert_allclose(cp.asnumpy(model._cc._eom_mo_eri), cached, atol=0, rtol=0)
    print('cached f-shell integrals, max error', abs(target-cached).max())


if __name__ == '__main__':
    run()
    check_f_shell()
    print('all passed')
