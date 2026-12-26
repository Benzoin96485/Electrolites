"""A real change of reference weights with gapped, continuous CISD states."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_roots import DATA, fourth_order, overlap, point
from electrolites import csf_ropt2 as pt

HCN = json.loads(DATA.read_text())


@pytest.mark.parametrize('args', [
    {'cisd_root': -1}, {'cisd_root': True}, {'cisd_root': 1.2}, {'cisd_root': 15},
    {'cisd_root': 0, 'internal': 'cepa0'}, {'cisd_root': 4, 'cisd_fallback': 'lowest'}])
def test_invalid_root_index(args):
    mf, ref, kw = reference(HCN, 't400')
    with pytest.raises(ValueError, match='cisd_root'):
        pt.kernel(mf, ref, **kw, **args)


def test_explicit_root_must_be_isolated():
    active = pt._Active(np.zeros((3, 3)), np.zeros((3,)*4), '++-')
    for root in (0, 1):
        with pytest.raises(ValueError, match='degenerate'):
            active.internal(1.e-10, .0, 'error', root=root)


def test_weight_switch_and_threshold():
    center, minus, plus = (point(HCN, key) for key in ('t464', 't464m', 't464p'))
    assert [p['maximum'] for p in (center, minus, plus)] == [0, 4, 0]
    assert [p['selected'] for p in (center, minus, plus)] == [4, 4, 0]
    for side in (minus, plus):
        ov = overlap(center, side)
        assert min(ov.diagonal()) > .9996
        assert max(ov[0, 1], ov[1, 0]) < .00013
    # A 0.092 Eh eigenvalue separation coexists with a 0.0003 weight gap.
    assert np.diff(center['shifts'])[0] > .09
    assert 0. < -np.diff(center['weights'])[0] < .0004
    assert (plus['orca']-minus['orca'])/.01 < -9.
    mf, ref, kw = reference(HCN, 't464')
    with pytest.raises(RuntimeError, match='axis z, displacement -0.005.*root'):
        pt.numerical_gradient(mf, ref, order=2, atmlst=[1], cache_jk=True, **kw)
    with pytest.raises(RuntimeError, match='axis z, displacement .*0.005.*weight'):
        pt.numerical_gradient(mf, ref, order=2, atmlst=[1], cache_jk=True, cisd_root=4, **kw)


@pytest.fixture(scope='module')
def derivatives():
    return fourth_order(HCN)


@pytest.mark.parametrize('root,index', [(0, 0), (4, 1)])
def test_fixed_root_gradient(root, index, derivatives):
    mf, ref, kw = reference(HCN, 't400')
    default = pt.kernel(mf, ref, **kw)
    assert default['cisd_root'] == 0 and not default['cisd_fixed']
    fixed = pt.numerical_gradient(mf, ref, order=4, step=.0025, atmlst=[1], return_info=True,
                                  cache_jk=True, cisd_root=root, projector='sparse', **kw)
    assert fixed['center']['cisd_fixed']
    assert all(s['root'] == root and abs(s['state_overlap']) > .9996 for s in fixed['samples'])
    assert {s['max_weight_root'] for s in fixed['samples']} == {0, 4}
    # Independent direct-spin1 Hamiltonians, including the quintet.
    second, fourth = derivatives
    assert abs(second[2, index]-fixed['second_order_gradient'][0, 2]) < 3.e-8
    assert abs(fourth[2, index]-fixed['gradient'][0, 2]) < 3.e-8
    assert abs(fourth[1, index]-fixed['gradient'][0, 2]) < 1.e-6
    if root == 4:
        assert fixed['center']['cisd_weight'] < default['cisd_weight']
        assert abs(fixed['center']['e_tot']-HCN['cases']['t400']['e_tot']) < 1.e-9


@pytest.mark.parametrize('key,root', [('exactd', 0), ('rid', 4), ('rifcd', 4)])
def test_cisd_density_uses_requested_root(key, root):
    mf, ref, kw = reference(HCN, key)
    data = point(HCN, key)
    assert data['selected'] == root == data['maximum']
    assert kw['cisd_density']
    result = pt.kernel(mf, ref, cisd_root=np.int64(root), projector='sparse', **kw)
    assert abs(result['e_tot']-data['orca']) < 1.e-9
    assert_allclose(abs(np.vdot(data['states'][root//4], result['cisd_ci'])),
                    1., atol=1.e-10, rtol=0.)
    # Reject substitution of a different qualifying root.
    with pytest.raises(ValueError, match='weight'):
        pt.kernel(mf, ref, cisd_root=4-root, **kw)
    kw['cisd_thresh'] = .4
    other = pt.kernel(mf, ref, cisd_root=4-root, **kw)
    assert abs(other['e_ext']-result['e_ext']) > .009
    assert abs(np.vdot(result['cisd_ci'], other['cisd_ci'])) < 1.e-10


def _strings(n):
    return [x for x in range(16) if x.bit_count() == n]


def _lower_triplet(states, na):
    """Apply sum_p b^+_p a_p explicitly to four-orbital bit strings."""
    nb = 4-na
    up, down = _strings(na-1), _strings(nb+1)
    out = np.zeros((len(states), len(up), len(down)))
    for i, a in enumerate(_strings(na)):
        for j, b in enumerate(_strings(nb)):
            for p in range(4):
                mask = 1 << p
                if a & mask and not b & mask:
                    # Alpha electrons precede beta electrons in a determinant.
                    parity = ((a & (mask-1)).bit_count()+na-1+(b & (mask-1)).bit_count())
                    out[:, up.index(a ^ mask), down.index(b | mask)] += (-1)**parity*states[:, i, j]
    # S=1, both M=1 -> 0 and M=0 -> -1 have ladder coefficient sqrt(2).
    return out/np.sqrt(2.)


def _occupations(na):
    """All occupied spin orbitals, including the five closed shells."""
    def occ(bits):
        return [*range(5), *(5+i for i in range(4) if bits & (1 << i))]
    return np.array([occ(a)+[9+k for k in occ(b)] for a in _strings(na)
                     for b in _strings(4-na)])


def test_triplet_projections_and_full_ci_minors():
    from pyscf import fci, gto, mcscf
    from electrolites._csf_numgrad import _overlap

    systems = []
    for key in ('t400', 't400p'):
        mf, ref, kw = reference(HCN, key)
        c = ref['mo_coeff']
        states = np.stack([pt.kernel(mf, ref, cisd_root=i, **kw)['cisd_ci'] for i in (0, 4)])
        mc = mcscf.CASCI(mf, 4, (3, 1))
        h, core = mc.get_h1eff(c)
        eri = mc.get_h2eff(c)
        energies = point(HCN, key)['shifts']+ref['e_tot']-core
        by_spin = {}
        for na in (3, 2, 1):
            if na != 3:
                states = _lower_triplet(states, na+1)
            nelec = na, 4-na
            flat = states.reshape(2, -1)
            assert_allclose(flat @ flat.T, np.eye(2), atol=3.e-13, rtol=0.)
            heff = fci.direct_spin1.absorb_h1e(h, eri, 4, nelec, .5)
            for v, energy in zip(states, energies):
                hv = fci.direct_spin1.contract_2e(heff, v, 4, nelec)
                assert_allclose(hv, v*energy, atol=1.e-10, rtol=0.)
            by_spin[na] = states
        systems.append((mf.mol, c[:, :9], by_spin))

    (mol, c, left), (other, d, right) = systems
    m = c.T @ gto.intor_cross('int1e_ovlp', mol, other) @ d
    spin = np.kron(np.eye(2), m)
    expected = None
    for na in (3, 2, 1):
        x = left[na]
        rows = _occupations(na)
        for nb in (3, 2, 1):
            y = right[nb]
            cols = _occupations(nb)
            # Independent 14-electron overlaps of all determinant pairs.
            blocks = spin[rows[:, None, :, None], cols[None, :, None, :]]
            direct = x.reshape(2, -1) @ np.linalg.det(blocks) @ y.reshape(2, -1).T
            if na != nb:
                assert_allclose(direct, 0., atol=1.e-13, rtol=0)
                continue
            if expected is None:
                expected = direct
            reduced = [[_overlap(m, 5, (na, 4-na), u, v) for v in y] for u in x]
            assert_allclose(direct, expected, atol=1.e-13, rtol=0)
            assert_allclose(reduced, direct, atol=1.e-13, rtol=0)
