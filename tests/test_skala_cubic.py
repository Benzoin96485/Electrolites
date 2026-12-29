"""Independent Skala field differences and live third-derivative checks."""
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto
import pytest

from electrolites import skala, vibrations


def _archive(source, family='cubic'):
    path = Path(__file__).parents[1]/'benchmarks/data'/f'skala_{family}_{source}.json'
    return json.loads(path.read_text())['cases']


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_independent_cubic_fields(device):
    """Differentiate dipoles and gradients from a different implementation."""
    ref = _archive('microsoft')
    calc = _archive(device)
    second = _archive(device, 'hessian')
    assert ref.keys() == {'water-0', 'amidogen-0', 'water-1', 'amidogen-1'}
    # The NH2 level 1 field series crosses a narrow XC curvature
    # feature. Its large errors have separate controls below.
    for key in ('water-0', 'amidogen-0', 'water-1'):
        data = ref[key]
        row, ir = calc[key], second[key]
        assert all(data[name] == row[name] for name in ('atom', 'spin', 'ngrid', 'level'))
        assert abs(data['energy']-row['energy']) < 1.e-7
        dirs = np.array(data['directions'])
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1., rtol=0, atol=1.e-14)
        # For level 0 use a basis spanning the six symmetric field pairs.
        if data['level'] == 0:
            assert np.linalg.matrix_rank(np.einsum('xi,xj->xij', dirs, dirs).reshape(-1, 9)) == 6
        assert [r['step'] for r in data['fields']] == [.004, .002, .001]
        first = np.vstack([row['polarizability'], -np.asarray(ir['dipole_derivative']).reshape(-1, 3)])
        linear = dirs @ first.T
        cubic = np.vstack([row['hyperpolarizability'], -np.asarray(row['derivative']).reshape(-1, 3, 3)])
        quadratic = np.einsum('ti,tj,aij->ta', dirs, dirs, cubic)
        slopes = []
        for record in data['fields']:
            assert record['min_overlap'] > .9998
            h = record['step']
            samples = np.array(record['samples'])
            assert samples.shape == (2*len(dirs), 12)
            lo, hi = samples[::2], samples[1::2]
            np.testing.assert_allclose((hi-lo)/(2*h), linear, rtol=0, atol=.004)
            slopes.append((hi+lo-2*np.asarray(data['zero']))/h**2)
        # The smallest field is sensitive to 1/h² amplification of noise.
        # Keep all three raw differences, including that loss of accuracy.
        for slope, threshold in zip(slopes, (.31, .09, .10)):
            np.testing.assert_allclose(slope, quadratic, rtol=0, atol=threshold)
        extrapolated = (4*slopes[1]-slopes[0])/3
        np.testing.assert_allclose(extrapolated[:, :3], quadratic[:, :3], rtol=0, atol=.04)
        np.testing.assert_allclose(extrapolated[:, 3:], quadratic[:, 3:], rtol=0, atol=.015)


def test_cubic_spectra():
    """Compare to a separate normal-mode projection from the Hessian archive."""
    for device in ('cpu', 'cuda'):
        matrices = _archive(device, 'hessian')
        for key, row in _archive(device).items():
            assert row['field_residual'] < 3.e-7 and row['nuclear_residual'] < 3.e-7
            assert row['alpha_skew'] < 1.e-6 and row['translation_residual'] < 1.e-5
            assert max(row['beta_skew'], row['derivative_skew']) < 1.e-4
            mol = gto.M(atom=row['atom'], spin=row['spin'], verbose=0)
            h = matrices[key]['hessian']
            data = vibrations.raman_modes(mol, h, row['derivative'], laser_nm=532.)
            for attr in ('frequency', 'activity', 'depolarization', 'stokes'):
                np.testing.assert_allclose(row[attr], data[attr], atol=2.e-3, rtol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name', ['water', 'amidogen'])
def test_checkpoint_cubic(name, device):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip(f'set ELECTROLITES_SKALA_{device.upper()} to the 1.1 checkpoint')
    ref = _archive(device)[f'{name}-0']
    mol = gto.M(atom=ref['atom'], spin=ref['spin'], basis='def2-svp', verbose=0)
    mf = skala.ks(mol, checkpoint, device=device, level=0)
    mf.conv_tol_grad = 1.e-7
    mf.kernel()
    assert mf.converged
    actual = mf.raman(laser_nm=532.)
    for attr, tol in (('hyperpolarizability', 5.e-5), ('derivative', 1.e-5), ('activity', .001)):
        np.testing.assert_allclose(actual[attr], ref[attr], rtol=0, atol=tol)


def test_orca_cubic_requests():
    from benchmarks.skala_orca_cubic import ABORT, KERNEL, POLAR, REQUESTS, SYSTEMS, deck

    cases = _archive('orca7')
    assert cases.keys() == {f'{request}-{name}' for request in REQUESTS for name in SYSTEMS}
    for name in SYSTEMS:
        for request in REQUESTS:
            row = cases[f'{request}-{name}']
            assert row['input'] == deck(name, request)
            assert not row['normal_termination'] and not row['hessian']
            if request.startswith('beta'):
                assert row['status'] == 25 and row['marker'] == POLAR and 'cycles' not in row
            else:
                assert row['status'] == 0 and row['cycles'] > 0
                assert row['marker'] == KERNEL and row['termination'] == ABORT
                assert row['numerical_fallback'] == (request == 'raman')


def test_angular_grid_dependence():
    cpu, gpu = [_archive(device) for device in ('cpu', 'cuda')]
    for key, ref in cpu.items():
        row = gpu[key]
        if key == 'amidogen-1':
            # Report sensitivity of the localized derivatives to the
            # fitted density and finite precision in the two artifacts.
            for attr in ('hyperpolarizability', 'derivative', 'activity'):
                error = abs(np.subtract(row[attr], ref[attr])).max()
                assert 1.e-5 < error/np.max(np.abs(ref[attr])) < 1.e-4
        else:
            for attr, bound in (('hyperpolarizability', 2.e-5), ('derivative', 5.e-6),
                                ('activity', 4.e-5)):
                np.testing.assert_allclose(row[attr], ref[attr], atol=bound, rtol=0)
    for name in ('water', 'amidogen'):
        flags = []
        for level in range(7):
            row = gpu[f'{name}-{level}']
            span = np.ptp(np.linalg.eigvalsh(row['polarizability']))
            flags.append(bool(row['rotation_residual'] > span))
        assert flags == [name == 'amidogen' and level in (1, 2) for level in range(7)]
    assert max(gpu['amidogen-1']['activity']) > 500.
    assert max(gpu['amidogen-2']['activity']) > 900.
    assert max(gpu['amidogen-3']['activity']) < 110.


def test_nh2_local_gradient_control():
    """Isolate the sharp curvature by varying only a single gradient direction."""
    path = Path(__file__).parents[1]/'benchmarks/data/skala_cubic_local.json'
    data = json.loads(path.read_text())
    assert data['level'] == 1 and data['ngrid'] == 10064
    assert .33 < sum(data['base']['density']) < .34 and data['weight'] > .003
    assert np.linalg.norm(np.sum(data['base']['grad'], axis=0)) < .004
    assert np.linalg.norm(np.sum(data['tangent']['grad'], axis=0)) > 1.

    def errors(row):
        assert row['index'] == 5585 and row['samples'][0]['step'] == .001
        out = []
        for sample in row['samples']:
            def difference(name):
                a, b = sample[name]
                return (b-a)/(2*sample['step'])
            out.append([difference('total')-row['third'], difference('point')-row['third_point']])
        return np.asarray(out)

    full, gradient, scalars, all_inputs = data['cases']
    change = errors(full)
    assert change[0, 0] < -134. and change[0, 1] < -135.
    assert abs(change[0, 0]-change[0, 1]) < .5
    assert abs(change[3, 0]) < .1
    assert gradient['frozen'] == ['grad'] and scalars['frozen'] == ['density', 'kin']
    assert abs(errors(gradient)[0, 0]) < .002
    assert abs(errors(scalars)[0, 0]) > 130.
    assert abs(errors(all_inputs)[0, 0]) < .002


def test_field_refinement_sensitivity():
    """The direct dipole curvatures are unreliable even for well-matched SCFs."""
    path = Path(__file__).parents[1]/'benchmarks/data/skala_cubic_sweep_microsoft.json'
    sweep = {r['F']: r for r in json.loads(path.read_text())}
    ref = _archive('cpu')['amidogen-1']
    axis = np.array([2., -2., 1.])/3
    alpha = ref['polarizability'] @ axis
    beta = ref['hyperpolarizability'] @ axis @ axis
    assert min(v['ov'] for v in sweep.values()) > .999998
    assert max(v['res'] for v in sweep.values()) < 3.e-8
    assert np.ptp([v['spin'] for v in sweep.values()]) < 1.e-5
    zero = np.asarray(sweep[0.]['p'][:3])
    err = []
    for n in range(8):
        step = .001/2**n
        low, high = [np.asarray(sweep[sign*step]['p'][:3]) for sign in (-1., 1.)]
        err.append([max(abs((high-low)/(2*step)-alpha)),
                    max(abs((high+low-2*zero)/step**2-beta))])
    err = np.asarray(err)
    assert err[0, 0] > .13 and err[4, 0] < .0006
    assert 9. < err[:, 1].min() < 10.
    assert err[0, 1] > 130. and err[-1, 1] > 3000.


@pytest.mark.parametrize('key', ['water-0', 'water-1', 'amidogen-0', 'amidogen-1'])
def test_polarizability_derivatives_and_grid_rotation(key):
    """Both orientation conventions have distinct, testable derivative limits."""
    probe = _archive('differences')[key]
    calc = _archive('cuda')[key]
    assert all(calc[k] == probe[k] for k in ('atom', 'ngrid', 'spin', 'level'))
    mol = gto.M(atom=calc['atom'], spin=calc['spin'], verbose=0)
    xyz = mol.atom_coords()
    gen = np.asarray(probe['generator'])
    np.testing.assert_allclose(gen, -gen.T)
    da, beta = np.array(calc['derivative']), np.array(calc['hyperpolarizability'])
    alpha = np.array(calc['polarizability'])
    np.testing.assert_allclose(probe['reference']['alpha'], alpha, rtol=0, atol=5.e-7)
    tangent = (xyz-xyz.mean(0)) @ gen.T
    expected = dict(electric=beta @ probe['axis'],
                    displacement=np.einsum('ax,axij->ij', probe['direction'], da),
                    rotation_fixed=np.einsum('ax,axij->ij', tangent, da),
                    rotation_moving=gen @ alpha-alpha @ gen)
    steps = [r['step'] for r in probe['differences']]
    assert steps[:2] == [.001, .0005]
    records = [probe['reference']]
    error = {}
    for name, target in expected.items():
        series = []
        for row in probe['differences']:
            lo, hi = row[name]
            records.extend((lo, hi))
            series.append(np.subtract(hi['alpha'], lo['alpha'])/(2*row['step'])-target)
        error[name] = np.asarray(series)
    assert min(row['min_overlap'] for row in records) > .99999
    assert max(row['residual'] for row in records) < 3.e-8
    gap = abs(expected['rotation_fixed']-expected['rotation_moving']).max()
    assert .2 < gap <= calc['rotation_residual']+1.e-12

    if key != 'amidogen-1':
        assert len(records) == 17
        for name, e in error.items():
            assert abs(e).max() < (.02 if name == 'electric' else .003)
            extrapolate = (4*e[1]-e[0])/3
            assert abs(extrapolate).max() < (.0005 if name == 'electric' else .004)
        return

    # NH2 level 1 needs smaller steps for the sharp XC feature. Check that
    # the effect persists with an independent, full orbital Hessian solve.
    assert steps[2:] == [.000125, .00003125, .0000078125]
    assert len(records) == 41
    assert min(row['lowest'] for row in records) > .072
    assert max(row['skew'] for row in records) < 2.e-7
    assert max(row['residual'] for row in records) < 1.e-12
    assert gap > 30.
    electric = error['electric']
    assert abs(electric[0]).max() > 170.
    assert abs(electric[-1]).max() < .2
    assert abs((16*electric[3]-electric[2])/15).max() < .03
    displacement = error['displacement']
    assert abs((4*displacement[1]-displacement[0])/3).max() < .002
    assert abs(error['rotation_fixed'][3]).max() < .01
    assert abs(error['rotation_moving'][0]).max() < .002
    # At the smallest step, roundoff obscures coordinate derivatives.
    for name in ('displacement', 'rotation_fixed', 'rotation_moving'):
        assert abs(error[name][-1]).max() > abs(error[name][-2]).max()


def test_nh2_mode_identity_and_activity_change():
    """Compare both crossed projections to rule out a vibrational root switch."""
    gpu = _archive('cuda')
    hessian = _archive('cuda', 'hessian')
    ref = gpu['amidogen-4']
    mol = gto.M(atom=ref['atom'], spin=ref['spin'], verbose=0)
    mass = mol.atom_mass_list(isotope_avg=True)

    def project(h, d):
        return vibrations.raman_modes(mol, hessian[f'amidogen-{h}']['hessian'],
                                      gpu[f'amidogen-{d}']['derivative'], mass=mass)

    def modes(data):
        return (data['modes']*np.sqrt(mass[:, None])).reshape(3, -1)

    for grid, min_overlap, change in ((2, .999, 800.), (4, .99998, 25.), (5, .99999, 200.)):
        low = project(grid, grid)
        high = project(grid+1, grid+1)
        overlap = modes(low) @ modes(high).T
        assert min(abs(overlap.diagonal())) > min_overlap
        delta = abs(low['activity'][-1]-high['activity'][-1])
        assert delta > change
        keep_low = project(grid+1, grid)
        keep_high = project(grid, grid+1)
        assert abs(keep_low['activity'][-1]-low['activity'][-1]) < .04*delta
        assert abs(keep_high['activity'][-1]-high['activity'][-1]) < .04*delta


def test_cpu_polarizability_refinement():
    """A second checkpoint, an iterative orbital solve and the same field axis."""
    path = Path(__file__).parents[1]/'benchmarks/data/skala_cubic_sweep_cpu.json'
    sweep = {row['F']: row for row in json.loads(path.read_text())}
    ref = _archive('cpu')['amidogen-1']
    axis = np.array([2., -2., 1.])/3
    beta = ref['hyperpolarizability'] @ axis
    np.testing.assert_allclose(sweep[0.]['alpha'], ref['polarizability'], rtol=0, atol=1.e-7)
    assert min(row['ov'] for row in sweep.values()) > .999998
    assert np.ptp([row['spin'] for row in sweep.values()]) < 1.e-5
    assert max(row['res'] for row in sweep.values()) < 3.e-8

    def error(step):
        low, high = sweep[-step]['alpha'], sweep[step]['alpha']
        return np.subtract(high, low)/(2*step)-beta

    assert 175. < abs(error(.001)).max() < 177.
    coarse = error(.000125)
    fine = error(.00003125)
    assert 5. < abs(coarse).max() < 6.
    assert .3 < abs(fine).max() < .4
    assert abs((16*fine-coarse)/15).max() < .02
