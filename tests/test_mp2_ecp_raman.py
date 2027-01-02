"""Scalar ECP electric and nuclear derivatives against independent MP2 energies."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, mp, scf
from pyscf.mp.dfmp2_native import SCSDFRMP2

from benchmarks import mp2_ecp_raman as native
from benchmarks.mp2_density_motion import _weights
from benchmarks.mp2_ri_vcd import ri
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_ir, mp2_raman, mp2_vcd
from test_mp2_ecp_magnetizability import cluster

MODELS = [('exact', None, 0, 1., 1.), ('exact', ri.PAIR, 1, 1., 1.),
          ('j', ri.PAIR, 0, 1.2, 1./3.), ('jk', ri.PAIR, 1, 1.3, 0.)]


def _energies(mf, method, aux, frozen, os, ss, v, u, dx, df):
    """Recompute independent PySCF energies at each field and geometry."""
    rows = []
    m = mf.mol
    for t in range(-2, 3):
        mol = m.set_geom_(m.atom_coords()+t*dx*v, unit='bohr', inplace=False)
        core = scf.hf.get_hcore(mol)
        op = np.einsum('x,xpq->pq', u, mol.intor('int1e_r', comp=3))
        ionic = mol.atom_charges() @ mol.atom_coords() @ u
        values = []
        for k in range(-4, 5):
            obj = ri.solve(mol, method=method, hcore=core+k*df*op, seed=mf.make_rdm1())
            if aux is None:
                pt = mp.MP2(obj, frozen=frozen).run()
                corr = os*pt.e_corr_os+ss*pt.e_corr_ss
            else:
                with SCSDFRMP2(obj, frozen=frozen, auxbasis=aux, ps=os, pt=ss) as pt:
                    corr = pt.kernel()
            values.append(obj.e_tot-k*df*ionic+corr)
        rows.append(values)
    return np.asarray(rows)


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
def test_independent_energies(method, aux, frozen, os, ss):
    m = cluster()
    mf = ri.solve(m, method=method)
    opts = dict(auxbasis=aux, frozen=frozen, c_os=os, c_ss=ss)
    before = m._env.copy()
    nuc = mp2_hessian.kernel(mf, **opts)
    ir = mp2_ir.kernel(mf, **opts)
    a = mp2_raman.kernel(mf, **opts)
    b = mp2_hyper_raman.kernel(mf, **opts)
    np.testing.assert_array_equal(m._env, before)
    for r in (nuc, ir, a, b):
        assert max(r['response_residual'], r['hessian_asymmetry']) < 1.e-9
        assert_allclose(r['hessian'], nuc['hessian'], atol=1.e-10, rtol=0.)
        assert_allclose(r['hessian'].sum(0), 0., atol=1.e-9)
    assert_allclose(nuc['gradient'], ir['gradient'], atol=1.e-10, rtol=0.)
    assert_allclose(nuc['gradient'], mp2_hessian.gradient(mf, **opts), atol=1.e-10, rtol=0.)
    for d in (a, b):
        assert_allclose(d['derivative'].sum(0), 0., atol=1.e-8, rtol=0.)
        assert_allclose(d['frequency'], ir['all_frequencies'], atol=1.e-7, rtol=0.)
    for key in ('alpha', 'beta', 'dipole'):
        assert_allclose(a[key], b[key], atol=1.e-10, rtol=0.)
    assert max(ir['translation_error'], ir['rotation_error']) < 1.e-9

    v, u = ri.direction(m), native.FIELD
    dx, df = .005, .006
    e = _energies(mf, method, aux, frozen, os, ss, v, u, dx, df)

    def response(n):
        return -(e-e[:, 4:5]) @ _weights(4, n)/df**n

    g = _weights(2, 1)/dx
    finite = [g @ (e[:, 4]-e[2, 4]),
              _weights(2, 2) @ (e[:, 4]-e[2, 4])/dx**2,
              response(1)[2], g @ response(1), response(2)[2], g @ response(2),
              response(3)[2], g @ response(3), response(4)[2]]
    actual = [np.sum(v*nuc['gradient']), np.einsum('ai,abij,bj', v, nuc['hessian'], v),
              ir['dipole'] @ u, np.sum(v*(ir['apt'] @ u)),
              u @ a['alpha'] @ u, np.sum(v*(a['derivative'] @ u @ u)),
              u @ a['beta'] @ u @ u, np.sum(v*(b['derivative'] @ u @ u @ u)),
              u @ b['gamma'] @ u @ u @ u]
    err = abs(np.asarray(actual)-finite)
    print(method, aux, frozen, 'energy', err)
    assert abs(e[2, 4]-mf.e_tot-nuc['e_corr']) < 1.e-10
    assert err[:5].max() < 1.e-7
    assert err[5:7].max() < 2.e-6
    assert err[7:].max() < 2.e-4


@pytest.mark.parametrize('method,aux', [('exact', None), ('jk', ri.PAIR)])
def test_isotope_and_charged_sum_rules(method, aux):
    m = cluster()
    m.charge = 2
    m.build()
    mf = ri.solve(m, method=method)
    opts = dict(auxbasis=aux)
    s = mp2_ir.kernel(mf, **opts)
    v = mp2_vcd.tensors(mf, gauge='london', ecp_path='straight', **opts)
    assert_allclose(s['apt'], v['apt'], atol=1.e-10, rtol=0)
    assert_allclose(s['apt'].sum(0), 2*np.eye(3), atol=1.e-9)
    assert abs(s['apt_charge'].sum()-2) < 1.e-9
    assert s['rotation_error'] < 1.e-9
    masses = [7., 2., 1., 1.]
    d = mp2_ir.kernel(mf, s['hessian'], mass=masses, **opts)
    assert_allclose(s['apt'], d['apt'], atol=1.e-10, rtol=0)
    assert abs(s['frequency']-d['frequency']).max() > 10.
    for mod in (mp2_raman, mp2_hyper_raman):
        r = mod.kernel(mf, s['hessian'], mass=masses, laser_nm=532., **opts)
        a = mod.electric(mf, **opts)
        assert_allclose(r['frequency'], d['all_frequencies'], atol=1.e-8)
        assert_allclose(r['dipole'], d['dipole'], atol=1.e-10)
        assert_allclose(r['beta'], a['beta'], atol=1.e-10)
        assert (r['stokes'] >= 0).all()


def test_guards():
    mf = ri.solve(cluster(), method='exact')
    with pytest.raises(NotImplementedError, match='ecp_path'):
        mp2_vcd.tensors(mf)
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    for driver in (mp2_ir, mp2_raman, mp2_hyper_raman, mp2_hessian):
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            driver.kernel(mf)


def test_native_scan():
    records = json.loads(native.DATA.read_text())
    decks = dict(native.inputs())
    assert records.keys() == decks.keys() and len(decks) == 39
    for key, deck in decks.items():
        row = records[key]
        assert row['input'] == deck and 0. <= row['residual'] < 1.e-8
    result = native.compare('canonical', records)
    assert max(result[k] for k in ('energy', 'dipole', 'gradient')) < 1.e-8
    fine = result['9x0.003']
    assert fine['apt'] < 1.e-7 and fine['raman'] < 1.e-5
    assert fine['hyper_raman'] < .002 and fine['gamma'] < .003
