"""Check the high-spin adjoint against fresh, displaced energy solves."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_open_gradient_check import CUTS, GEOMETRY
from electrolites.dlpno.open_adjoint import OpenAdjoint
from electrolites.dlpno.reference_cpu import CPUUDLPNO


TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150,
             T_CUT_ITER=0., LOCAL_CONVERGENCE=1e-12)
STEP = 1e-4


def _mf(reference, dz=0., spin=1, basis='sto-3g', fitted=False):
    mol = gto.M(atom=GEOMETRY, spin=spin, charge=2-spin, basis=basis, verbose=0)
    if dz:
        coords = mol.atom_coords()
        coords[1, 2] += dz
        mol.set_geom_(coords, unit='Bohr')
    mf = (scf.ROHF if reference == 'rohf' else scf.UHF)(mol)
    if fitted:
        mf = mf.density_fit()
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
    assert mf.converged
    return mf


def _signature(d):
    return (d.pl.pairs, d.strong.tolist(), [x.shape[1] for x in d.Xpno],
            [x.tolist() for x in d.pao], [x.tolist() for x in d.ribfs],
            getattr(d, 'trip', []), getattr(d, 'tno_scale', np.array([])).tolist())


@pytest.mark.parametrize('reference,spin,level,options', [
    ('rohf', 2, 't1', {}),                    # independent SOMO Boys rotation
    ('qro', 1, 't1', CUTS),                   # UHF, DF, two PNO cuts and TNO cuts
    ('rohf', 1, 't0', dict(T_CUT_PAIRS=2e-3, T_CUT_TRIPLES_WEAK=1e-5)),
    ('qro', 1, 'ccsd', dict(T_CUT_PAIRS_MP2=1e-3, T_CUT_PAIRS=1e-3)),
    # Artificially expose one nonzero dipole derivative. For the norm
    # bound the three absolute pair estimates are 1.27, 7.96 and 4.3e4.
    ('rohf', 1, 'mp2', dict(T_CUT_DO_IJ=1., T_CUT_PRE=2.)),
])
def test_open_gradient(reference, spin, level, options):
    def solve(dz):
        truncated = 'T_CUT_PNO' in options
        mf = _mf(reference, dz, spin, '6-31g' if truncated else 'sto-3g', truncated)
        d = CPUUDLPNO(mf, reference=reference, verbose=0, **TIGHT, **options,
                      triples=level if level.startswith('t') else None)
        if level == 'mp2':
            d.stop_after = 'mp2'
        d.kernel()
        return d

    d = solve(0.)
    e0 = dict(d.e)
    method = d.nuc_grad_method()
    g = method.kernel()
    assert np.max(abs(g.sum(axis=0))) < 1e-9
    assert d.e == e0
    assert abs(method.energy-e0['tot']) < 1e-10
    diag = method.diagnostics
    assert diag['level'] == level
    for info in diag.values():
        if isinstance(info, dict):
            assert info['lambda_solves'] == 1
            assert info['adjoint_residual'] < 1e-8
    if level == 't1':
        assert abs(e0['t']-e0['t0']) > 1e-9
        assert diag['triples']['variables'] > 0
        # Independent energy equations archived from the pre-gradient main.
        filename = 'benchmarks/data/dlpno_open_gradient_validation_20261214.json'
        baseline = json.loads((Path(__file__).parents[1] / filename).read_text())
        record, = [r for r in baseline['cases'] if r['reference'] == reference
                   and r['spin'] == spin and r['truncated'] == ('T_CUT_PNO' in options)]
        delta = np.array(record['t1_plus_hartree'])-record['t1_minus_hartree']
        np.testing.assert_allclose(g, delta/(2*baseline['step_bohr']), rtol=0., atol=2e-8)
    if spin == 2:
        assert 'boys_somo' in diag
    if 'T_CUT_PNO' in options:
        assert abs(e0['pno_trunc']) > 1e-5
        assert min(d.Xpno[q].shape[1] for q in d.tp) < 9
        assert diag['lmp2']['iterations'] > 0
    if level == 't0':
        assert abs(e0['weak']) > 1e-6
    if level == 'ccsd':
        assert abs(e0['sc_lmp2']) > 1e-6
    if level == 'mp2':
        assert abs(e0['dipole']) > 1e-6
        tail = np.triu(abs(d.dip_b) <= d.opt['T_CUT_PRE'], 1)
        assert np.count_nonzero(tail) == 1
        assert e0['dipole'] == pytest.approx(d.dip_e[tail].item(), abs=1.e-12, rel=0.)
    plus, minus = solve(STEP), solve(-STEP)
    assert _signature(plus) == _signature(d) == _signature(minus)
    fd = (plus.e['tot']-minus.e['tot'])/(2*STEP)
    assert abs(g[1, 2]-fd) < 2e-8


def test_mp2_singles_and_subset_order():
    def solve(dz):
        d = CPUUDLPNO(_mf('qro', dz), reference='qro', triples=None, verbose=0, **TIGHT)
        d.stop_after = 'mp2'
        d.kernel()
        return d

    def singles(d):
        result = 0.
        for f, no in zip((d.Fa_ao, d.Fb_ao), d.mol.nelec):
            co, cv = d.C_ref[:, d.ncore:no], d.C_ref[:, no:]
            eo, uo = np.linalg.eigh(co.T @ f @ co)
            ev, uv = np.linalg.eigh(cv.T @ f @ cv)
            fov = uo.T @ co.T @ f @ cv @ uv
            result += np.sum(fov**2 / (eo[:, None]-ev))
        return result

    d = solve(0.)
    doubles = d.Gradients().kernel()
    np.testing.assert_allclose(d.Gradients().kernel([2, 1]), doubles[[2, 1]], atol=1e-11, rtol=0.)
    replay = OpenAdjoint(d, 'mp2', {})
    e = replay.total_energy(singles=True)
    assert abs(e.v-d.e['tot']-singles(d)) < 1e-11
    g = replay.gradient(e, [1])
    fd = (singles(solve(STEP))-singles(solve(-STEP)))/(2*STEP)
    assert abs(fd) > 1e-6
    assert abs(g[0, 2]-doubles[1, 2]-fd) < 2e-8


def test_mismatched_fragment_triples_gradients_rejected_before_replay():
    d = CPUUDLPNO(_mf('rohf'), reference='rohf', triples='t0', verbose=0,
                  fragments=[[0], [1, 2]], **TIGHT)
    assert d.nuc_grad_method().level == 'auto'
    with pytest.raises(NotImplementedError, match='fragment'):
        d.nuc_grad_method(level='ccsd')
    with pytest.raises(NotImplementedError, match='fragment'):
        OpenAdjoint(d, 'ccsd', {})


def test_open_guards_and_parent_energy():
    d = CPUUDLPNO(_mf('rohf'), reference='rohf', triples=None, verbose=0, **TIGHT)
    d.stop_after = 'mp2'
    with pytest.raises(ValueError, match='backend'):
        d.nuc_grad_method(backend='invalid')
    with pytest.raises(ValueError, match='adjoint'):
        d.nuc_grad_method(method='direct')
    with pytest.raises(ValueError, match='atmlst'):
        d.Gradients().kernel([1, 1])
    d.mf.converged = False
    with pytest.raises(RuntimeError, match='converged'):
        d.Gradients().kernel()
    d.mf.converged = True
    d.localizer = 'pm'
    with pytest.raises(NotImplementedError, match='Boys'):
        d.Gradients().kernel()
    d.localizer = 'boys'
    d.kernel()
    with pytest.raises(ValueError, match='did not compute'):
        d.Gradients(level='ccsd').kernel()
    d.e['tot'] += 1e-4
    with pytest.raises(RuntimeError, match='energy differs'):
        d.Gradients().kernel()


@pytest.mark.parametrize('reference,level,options', [
    ('rohf', 'mp2', {}), ('rohf', 'mp2', dict(T_CUT_MKN_PRE=0.)), ('qro', 't1', {}),
])
def test_open_gpu_parent(reference, level, options):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.dlpno_mp2 import DLPNO_MP2

    def parent(dz):
        mf = _mf(reference, dz, spin=2 if level == 'mp2' else 1)
        kw = dict(uhf_stability=None, verbose=0, **TIGHT, **options)
        if level == 'mp2':
            return DLPNO_MP2(mf, **kw)
        return DLPNO_CCSD_T(mf.to_gpu(), triples='t1', **kw)

    d = parent(0.)
    method = d.nuc_grad_method()
    g = method.kernel([1])
    if level == 'mp2':
        assert d.solver.doi_uv is None
        assert d.solver.dfi.nbytes['ab'] == 0 and d.solver.dfi.nbytes['ij'] > 0
    assert method.diagnostics['singles'] == (level == 'mp2')
    assert abs(method.energy-d.e_tot) < 2e-8
    fd = (parent(STEP).kernel()-parent(-STEP).kernel())/(2*STEP)
    assert abs(g[0, 2]-fd) < 2e-7
    local = d.nuc_grad_method(integral_backend='local', ri_backend='gpu')
    np.testing.assert_allclose(local.kernel([1]), g, atol=2e-9, rtol=0.)
    assert local.profile['ri']['integral_blocks']['gpu_integral_calls'] > 0
