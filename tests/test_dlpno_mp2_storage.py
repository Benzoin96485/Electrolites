"""Storage backends for standalone MP2 and a non-default prescreening gradient."""
import numpy as np
import pytest

from pyscf import gto, scf

pytest.importorskip("cupy")
from electrolites.dlpno_mp2 import DLPNO_MP2  # noqa: E402

DIMER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3'


def test_closed_storage(monkeypatch):
    mol = gto.M(atom=DIMER, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ref = None
    for sparse, direct in [(False, False), (True, False), (True, True)]:
        for var, val in dict(QIA_SPARSE=sparse, QIA_DIRECT=direct, QIA_SPREAD=False,
                             QIJ_SPARSE=sparse, DF_SCREEN=sparse).items():
            monkeypatch.setenv('DLPNO_' + var, str(int(val)))
        d = DLPNO_MP2(mf, auxbasis='def2-svp-ri')
        d.kernel()
        fit = d.solver.dfi
        assert fit.qia_sparse == sparse and fit.qia_direct == direct
        assert d.solver.doi_uv is None and fit.qij is None
        assert fit.nbytes['ab'] == fit.nbytes['ij'] == 0
        assert (fit.nbytes['ia'] == 0) == direct
        if ref is None:
            ref = d.e
        for key in ref:
            assert abs(d.e[key]-ref[key]) < 1e-9, key


def test_open_storage(monkeypatch):
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', spin=1, basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    monkeypatch.setenv('DLPNO_QIJ_SPARSE', '1')
    monkeypatch.setenv('DLPNO_DF_SCREEN', '1')
    d = DLPNO_MP2(mf, auxbasis='def2-svp-ri')
    d.kernel()
    assert d.solver.doi_uv is None
    assert d.solver.dfi.nbytes['ij'] > 0 and d.solver.dfi.nbytes['ab'] == 0
    assert np.isfinite(d.e_tot)
    lm = d.solver.orb.C_lmo.copy()
    same = DLPNO_MP2(mf, auxbasis='def2-svp-ri', c_lmo=lm)
    assert abs(same.kernel()-d.e_tot) < 1e-9
    lm[:, [-2, -1]] = lm[:, [-1, -2]]
    with pytest.raises(ValueError, match='DOMO and SOMO'):
        DLPNO_MP2(mf, c_lmo=lm).kernel()


def test_custom_prescreen_gradient():
    mol = gto.M(atom='O 0 0 .12; H 0 .757 -.47; H 0 -.757 -.47', basis='cc-pvdz', verbose=0)

    def run(dz):
        coords = mol.atom_coords()
        coords[0, 2] += dz
        m = mol.set_geom_(coords, unit='Bohr', inplace=False)
        mf = scf.RHF(m).run(conv_tol=1e-12)
        d = DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', T_CUT_PAIRS_MP2=.1, T_CUT_MKN_PRE=0.,
                      E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9)
        d.kernel()
        assert abs(d.e['sc_lmp2']) > 1e-4
        return d

    gradient = run(0).nuc_grad_method().kernel()
    for h in (1e-3, 5e-4):
        fd = (run(h).e_tot - run(-h).e_tot) / (2*h)
        assert abs(gradient[0, 2] - fd) < 2e-6
