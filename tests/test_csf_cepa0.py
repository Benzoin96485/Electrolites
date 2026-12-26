"""Check the unshifted internal CEPA(0) equations and ORCA small-block evidence."""
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import ao2mo, fci, gto, mcscf, scf
import pytest
from scipy.linalg import null_space

from benchmarks.csf_cepa0 import DATA, _small_block, algebra
from benchmarks.csf_ropt2 import reference
from electrolites import csf_rohf, csf_ropt2 as pt

ARCHIVE = json.loads(DATA.read_text())
CASES = ARCHIVE['cases']


@pytest.mark.parametrize('name', ['lih', 'h4', 'ch', 'ch2p', 'h5', 'h5a', 'h6', 'h6a',
                                  'co', 'hnos', 'hnot', 'hcn'])
def test_full_cas_linear_equation(name):
    # A full fixed-M_s complement includes the higher-spin sectors.
    # Spin invariance prevents them from coupling to the reference.
    mf, ref, _ = reference(ARCHIVE, name)
    pattern, c = ref['csf'], ref['mo_coeff']
    n = len(pattern)
    ne = pattern.count('+'), pattern.count('-')
    cas = mcscf.CASCI(mf, n, ne)
    h = cas.get_h1eff(c)[0]
    a = fci.direct_spin1.absorb_h1e(h, cas.get_h2eff(c), n, ne, .5)
    u = csf_rohf.ci_vector(pattern).ravel()
    full = np.column_stack([fci.direct_spin1.contract_2e(a, v, n, ne)
                            for v in np.eye(u.size)])
    q = null_space(u[None])
    mat = q.T @ full @ q-(u @ full @ u)*np.eye(q.shape[1])
    source = q.T @ full @ u
    solution = np.linalg.solve(mat, -source)
    out = pt.kernel(mf, ref, internal='cepa0')
    assert out['internal'] == 'cepa0'
    assert 'cisd_root' not in out
    assert abs(out['e_cepa0']-source @ solution) < 1e-10
    assert_allclose(out['cepa0_first_order'].ravel(), q @ solution, atol=1e-9, rtol=0)
    assert abs(u @ out['cepa0_first_order'].ravel()) < 1e-12
    assert abs(out['cepa0_norm2']-solution @ solution) < 1e-9
    assert out['cepa0_residual'] < 1e-12
    assert out['cepa0_min_abs_gap'] == min(abs(out['cepa0_denominators']))
    assert out['e_internal'] == out['e_cepa0']
    assert abs(out['e_ref']+out['e_internal']+out['e_ext']-out['e_tot']) < 1e-12


@pytest.mark.parametrize('name', ['h7', 'h7a', 'cn', 'n2p', 'h8', 'h8a', 'n2', 'hnosri'])
def test_unshifted_schur_complement(name):
    mf, ref, opts = reference(ARCHIVE, name)
    out = pt.kernel(mf, ref, internal='cepa0', **opts)
    ci = pt.kernel(mf, ref, cisd_thresh=0., auxbasis=opts['auxbasis'])
    w = ci['cisd_weights']
    d = ci['cisd_energies']+ci['cisd_offset']
    g = np.sum(w/d)
    assert abs(out['e_internal']-(1/g-ci['cisd_offset'])) < 1e-9
    assert_allclose(out['cepa0_norm2'], np.sum(w/d**2)/g**2-1, rtol=1e-9, atol=1e-10)
    assert out['cepa0_dimension']+1 == ci['cisd_dimension']
    for k, v in out['e_class'].items():
        assert abs(v-ci['e_class'][k]) < 1e-12
        assert abs(v-CASES[name]['e_class'][k]) < 1e-9


@pytest.mark.parametrize('name', [k for k, v in CASES.items() if 'block' in v])
def test_orca_small_blocks(name):
    mf, ref, opts = reference(ARCHIVE, name)
    block = _small_block(mf, ref, opts['auxbasis'])
    for k in ('a', 'v'):
        assert_allclose(block[k], CASES[name]['block'][k], rtol=0, atol=1e-10)
    actual = pt.kernel(mf, ref, internal='cepa0', **opts)
    linear, product, packed = algebra(block)
    assert abs(linear-actual['e_cepa0']) < 1e-10
    assert abs(packed-CASES[name]['e_internal']) < 1e-10
    assert abs(linear-packed) > 1e-5
    assert abs(algebra(block, scale=1000.)[0]/1000.-linear) < 1e-12
    assert abs(algebra(block, scale=1000.)[2]/1000.-packed) > 1e-3
    if len(block['v']) == 2:
        assert abs(product-packed) > 1e-10
    else:
        assert product == packed


@pytest.mark.parametrize('name', ['lih', 'h4'])
def test_interchange_of_two_singly_occupied_orbitals(name):
    hold, swap = name+'holdtight', name+'swaptight'
    mf, ref, opts = reference(ARCHIVE, hold)
    _, other, _ = reference(ARCHIVE, swap)
    c = ref['mo_coeff'].copy()
    ix = slice(1, 3)
    overlap = c[:, ix].T @ mf.get_ovlp() @ other['mo_coeff'][:, ix]
    assert_allclose(abs(overlap), [[0., 1.], [1., 0.]], atol=2e-8, rtol=0)
    assert abs(ref['e_tot']-other['e_tot']) < 1e-11
    assert max(abs(v-CASES[swap]['e_class'][k])
               for k, v in CASES[hold]['e_class'].items()) < 1e-8
    assert abs(CASES[hold]['e_internal']-CASES[swap]['e_internal']) > 3e-5
    b = CASES[hold]['block']
    assert abs(algebra(b)[0]-algebra(b, reverse=True)[0]) < 1e-12
    assert abs(algebra(b, reverse=True)[2]-CASES[swap]['e_internal']) < 1e-8

    # Repeat at identical orbitals with an exact permutation, without SCF.
    one = pt.kernel(mf, ref, internal='cepa0', **opts)
    c[:, ix] = c[:, [2, 1]]
    two = pt.kernel(mf, dict(ref, mo_coeff=c), internal='cepa0', **opts)
    assert abs(one['e_tot']-two['e_tot']) < 1e-12
    assert abs(one['e_cepa0']-two['e_cepa0']) < 1e-12


def test_units_and_open_shell_invariance():
    rng = np.random.default_rng(7)
    h = rng.normal(size=(4, 4))
    h += h.T.copy()
    g = ao2mo.restore(1, rng.normal(size=55), 4)
    a = pt._Active(h, g, '++--').cepa0(1e-10, 1e-10)
    factor = 1000.
    b = pt._Active(h*factor, g*factor, '++--').cepa0(1e-10, 1e-10)
    assert abs(a['e_cepa0']-b['e_cepa0']/factor) < 1e-10
    assert_allclose(a['cepa0_first_order'], b['cepa0_first_order'], atol=1e-10, rtol=0)
    mf, r, _ = reference(ARCHIVE, 'hnos')
    orig = pt.kernel(mf, r, internal='cepa0')
    c = r['mo_coeff'].copy()
    for col in (6, 8):
        c[:, col:col+2] = c[:, col:col+2] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]
    rotated = pt.kernel(mf, dict(r, mo_coeff=c), internal='cepa0')
    assert abs(orig['e_cepa0']-rotated['e_cepa0']) < 1e-11
    assert abs(orig['e_tot']-rotated['e_tot']) < 1e-11


def test_empty_complement_and_guards():
    mf = scf.ROHF(gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)).run()
    r = csf_rohf.scf(mf, '+')
    out = pt.kernel(mf, r, internal='cepa0')
    assert out['cepa0_dimension'] == out['e_cepa0'] == out['cepa0_norm2'] == 0
    assert np.isinf(out['cepa0_min_abs_gap'])
    with pytest.raises(ValueError, match='incompatible'):
        pt.kernel(mf, r, internal='cepa0', cisd_density=True)
    with pytest.raises(ValueError, match='internal'):
        pt.kernel(mf, r, internal='unknown')
    zero = pt._Active(np.zeros((3, 3)), np.zeros((3,)*4), '++-')
    with pytest.raises(ValueError, match='singular'):
        zero.cepa0(1e-10, 1e-10)


@pytest.mark.parametrize('name', ['h4ri', 'hnos', 'n2p'])
def test_gpu(name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    outputs = []
    for gpu in [False, True]:
        mf, ref, opts = reference(ARCHIVE, name, gpu)
        outputs.append(pt.kernel(mf, ref, internal='cepa0', **opts))
    for key in ('e_tot', 'e_cepa0', 'cepa0_first_order'):
        assert_allclose(outputs[0][key], outputs[1][key], rtol=0, atol=1e-9)
