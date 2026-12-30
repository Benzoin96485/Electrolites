"""Neutral UHF tests of covariant spin tensors and the printed ORCA components."""
import json

import numpy as np
import pytest
from pyscf import gto

from benchmarks import magnetic_pc_orientations as hfc


@pytest.mark.parametrize('system', hfc.MOLECULES)
def test_orca_only_rotations(system):
    groups = hfc.load(system)
    assert len(groups) == 8
    stats = {k: hfc.independent(k, rows) for k, rows in groups.items()}
    for s in stats.values():
        assert s['energy'] < 2.1e-9 and s['spin'] == 0.
        assert s['rho'] < 2.1e-9 and s['efg'] < 8.e-10
        assert s['trace'] < 1.4e-8
    if system == 'iron':
        focus = 'dkh22'
        assert stats[focus]['offdiag'] > 1.2e-8
        assert stats[focus]['traceless_eigenvalues'] > 4.e-9
        assert stats[focus]['tilt_inferred'] < 8.e-10
        assert stats[focus]['within_group'] < 3.e-10
        assert stats['dkh22_gauss']['offdiag'] > 1.2e-8
    else:
        focus = 'x2c2'
        assert stats[focus]['offdiag'] > 2.5e-7
        assert stats[focus]['traceless_eigenvalues'] > 1.8e-7
        assert stats[focus]['tilt_inferred'] < 7.e-9
        assert stats[focus]['within_group'] < 5.e-9
    # Check the original prints themselves. xy and yx refer to the same
    # entry after a swap followed by a common sign change on all axes.
    a = groups[focus]['xyz'][10]
    b = groups[focus]['yxz'][10]
    assert abs(a-b) > .99*stats[focus]['offdiag']
    for control in ('nr0', 'dkh20'):
        assert stats[control]['offdiag'] < .02*stats[focus]['offdiag']
    assert stats[focus]['tilt_symmetric'] > 6*stats[focus]['tilt_inferred']


@pytest.mark.parametrize('method', ['dkh1', 'dkh2', 'x2c'])
def test_six_permutations_identify_both_ordered_entries(method):
    # A general real tensor exercises both orders on each of the three pairs.
    b = np.random.default_rng(37).normal(size=(3, 3))
    printed = {}
    for key, r in hfc.axes():
        a = r @ b @ r.T
        printed[key] = hfc.audit.mirrored(a, a, method)
    matrices = hfc.back_transform(printed)
    # Hold out the non-permutation even if it is very different.
    matrices[-1] += 10.
    inferred, residual = hfc.reconstruct(matrices, method)
    np.testing.assert_allclose(inferred, b, atol=1.e-15, rtol=0)
    np.testing.assert_allclose(matrices[:6].mean(axis=0), .5*(b+b.T), atol=1.e-15, rtol=0)
    assert residual < 1.e-15


@pytest.mark.parametrize('system', hfc.MOLECULES)
def test_real_spherical_rotation_on_values_and_overlap(system):
    def molecule(key):
        symbols, xyz, spin, basis = hfc.model(system, key)
        return gto.M(atom=list(zip(symbols, xyz)), basis=basis, unit='Bohr', spin=spin, verbose=0)

    points = np.random.default_rng(21).normal(size=(32, 3))
    ref = molecule('xyz')
    values = ref.eval_gto('GTOval_sph', points)
    for key, r in hfc.axes():
        mol = molecule(key)
        u = hfc.orbital_rotation(mol, r)
        np.testing.assert_allclose(u.T @ u, np.eye(mol.nao), atol=1.e-14, rtol=0)
        np.testing.assert_allclose(mol.eval_gto('GTOval_sph', points @ r.T), values @ u.T,
                                   atol=5.e-14, rtol=1.e-12)
        np.testing.assert_allclose(u.T @ mol.intor('int1e_ovlp') @ u,
                                   ref.intor('int1e_ovlp'), atol=2.e-14, rtol=0)
    for invalid in (-np.eye(3), np.eye(2), np.full((3, 3), np.nan), 2*np.eye(3)):
        with pytest.raises(ValueError, match='proper rotation'):
            hfc.orbital_rotation(ref, invalid)
    ref.cart = True
    with pytest.raises(ValueError, match='spherical'):
        hfc.orbital_rotation(ref, np.eye(3))


@pytest.mark.parametrize('system,case', [('iron', 'dkh22'), ('phf', 'dkh22'), ('phf', 'x2c2')])
def test_independent_uhf_and_axis_average(system, case):
    rows = hfc.load(system)[case]
    data = hfc.scf_tensors(system, case)
    d = hfc.compare(case, rows, data)
    assert d['min_overlap'] > .99999999
    assert d['energy'] < 1.e-8 and d['spin'] < 1.e-6
    assert d['efg_rotation'] < 2.e-8 and d['full_rotation'] < 3.e-9
    assert d['rho'] < 1.e-8 and d['efg'] < 2.e-8
    assert d['mirror'] < 2.e-8
    assert d['mean_vs_prediction'] < 1.e-8 and d['inferred_vs_prediction'] < 1.e-8
    if case == 'dkh22':
        target = .00012282 if system == 'iron' else .00315606
        assert d['mean_vs_symmetric'] == pytest.approx(target, abs=2.e-8)
    else:
        assert d['mean_vs_symmetric'] < 1.e-8
        assert d['predicted_span'] > 2.4e-7
    data['tilt']['overlap'] = .9
    with pytest.raises(ValueError, match='SCF states'):
        hfc.compare(case, rows, data)


def test_archive_rejects_wrong_inputs_geometry_spin_and_nonfinite_values(tmp_path):
    path = tmp_path/'fake.json'
    raw = hfc.ARCHIVES['phf'].read_text()
    for change in ('digest', 'system', 'field', 'frame', 'spin', 'nonfinite'):
        data = json.loads(raw)
        if change == 'digest':
            data['inputs'] = 'stale'
        elif change == 'system':
            data['system'] = 'iron'
        elif change == 'field':
            data['fields'].reverse()
        elif change == 'frame':
            data['records']['nr0'].pop('tilt')
        elif change == 'spin':
            data['records']['dkh22']['yzx'][1] = 8.75
        else:
            data['records']['dkh11']['xyz'][10] = float('nan')
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            hfc.load('phf', path)
