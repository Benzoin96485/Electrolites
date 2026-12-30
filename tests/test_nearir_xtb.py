"""Two-mode NEARIR from an independent oscillator and displaced electronic models."""
from importlib.util import find_spec
from itertools import permutations, product
import json
import os

import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist

from benchmarks import nearir_xtb_orca as audit
from benchmarks.vpt2 import DATA, reference
from electrolites import anharmonic as an
from electrolites import nearir_xtb as nx
from electrolites._harmonic_modes import _internal

CASES = json.loads(DATA.read_text())['cases']


def _oscillator(w, f, dip, second):
    """First-order Rayleigh-Schrödinger correction to <0|mu|ij>.

    Independent 5^3 product basis, perturbing both the initial and final
    state, with no normal ordering or energy-denominator simplification.
    """
    a = np.diag(np.sqrt(np.arange(1, 5)), 1)
    x = (a+a.T)/np.sqrt(2.)
    q = []
    for i in range(3):
        op = np.eye(1)
        for j in range(3):
            op = np.kron(op, x if j == i else np.eye(5))
        q.append(op)
    h = np.zeros((125, 125))
    one = np.einsum('ix,iab->xab', dip, q)
    two = np.zeros_like(one)
    for i, j in product(range(3), repeat=2):
        pair = q[i] @ q[j]
        two += .5*second[i, j, :, None, None]*pair
        for k in range(3):
            if len({i, j, k}) <= 2:
                h += f[i, j, k]*(pair @ q[k])/6
    states = list(product(range(5), repeat=3))
    energies = np.array(states) @ w

    def first(idx):
        others = np.arange(len(h)) != idx
        corr = np.zeros(len(h))
        corr[others] = h[others, idx]/(energies[idx]-energies[others])
        return corr

    out = []
    for i in range(3):
        for j in range(i, 3):
            b = states.index(tuple(int(i == k)+int(j == k) for k in range(3)))
            out.append(two[:, 0, b]+one[:, :, b] @ first(0)+one[:, 0] @ first(b))
    return np.array(out)


def _model(extra=False):
    """Independent Cartesian oscillator with a nonstationary lower surface."""
    mol = gto.M(atom='O 0 0 0; H 0 .75 .5; H 0 -.7 .56', basis='sto-3g', verbose=0)
    x = mol.atom_coords()
    mass = np.array(audit.MASS['h2o'])
    w = np.array([.00617, .00939, .01355])
    dual = _internal(x, mass)*np.sqrt(w[:, None]*np.repeat(mass, 3)*nist.AMU2AU)
    rng = np.random.default_rng(101)
    f = rng.normal(size=(3,)*3)*.0009
    f = sum(f.transpose(p) for p in permutations(range(3)))/6
    dip = rng.normal(size=(3, 3))*.08
    second = rng.normal(size=(3, 3, 3))*.006
    second = .5*(second+second.swapaxes(0, 1))
    harmonic = dual.T @ np.diag(w) @ dual, dual.T @ dip
    offset = np.array([.003, -.005, .007])
    visited = []

    def evaluate(y, gradient):
        q = dual @ (y-x).ravel()
        visited.append((tuple(q.round(7)), gradient))
        e = .73+q @ offset+.6*w @ (q*q)+np.einsum('i,j,k,ijk', q, q, q, f)/6
        g = offset+1.2*w*q+.5*np.einsum('ijk,j,k->i', f, q, q)
        mu = .8-q @ dip+.5*np.einsum('i,j,ijx->x', q, q, second)
        if extra:
            e += .01*(q[0]+q[1])**5
            g[:2] += .05*(q[0]+q[1])**4
            mu += .04*(q[1]+q[2])**4
        return e, mu, (g @ dual).reshape(y.shape) if gradient else None

    inputs = dict(ref=mol, mass=mass, harmonic=harmonic, evaluate=evaluate)
    return inputs, (w, f, dip, second), visited


@pytest.mark.parametrize('stencil,extrapolate,count', [
    ('gradient', False, 19), ('energy', False, 25),
    ('gradient', True, 37), ('energy', True, 43)])
def test_two_mode_force_field_and_independent_moments(stencil, extrapolate, count):
    inputs, control, visits = _model()
    w, f, dip, second = control
    field = nx.force_field(**inputs, step=.12, stencil=stencil, extrapolate=extrapolate)
    assert len(visits) == field['evaluations'] == count
    assert len({q for q, _ in visits}) == count
    assert sum(g for _, g in visits) == field['gradients']
    assert field['gradients'] == (7+6*extrapolate if stencil == 'gradient' else 0)
    assert 'cubic' not in field
    sign = np.sign(np.einsum('ix,ix->i', field['dipole1'], dip))
    np.testing.assert_allclose(field['omega'], w, rtol=1.e-11, atol=0.)
    np.testing.assert_allclose(field['dipole1'], dip*sign[:, None], atol=1.e-13)
    np.testing.assert_allclose(field['displaced_dipole1'], -field['dipole1'], atol=1.e-13)
    np.testing.assert_allclose(field['displaced_curvature'], 1.2*w, atol=2.e-13)
    np.testing.assert_allclose(field['cubic_ijj']*sign[:, None], np.einsum('ijj->ij', f),
                               atol=1.e-11, rtol=0.)
    result = an.nearir(field)
    phase = np.array([sign[i]*sign[j] for i, j in result['modes']])
    np.testing.assert_allclose(phase[:, None]*result['moment'], _oscillator(*control),
                               atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(result['energy'], [an.CM*(w[i]+w[j]) for i, j in result['modes']])
    np.testing.assert_allclose(result['moment'], an.nearir(dict(
        omega=w, cubic=f, dipole1=dip, dipole2=second))['moment']*phase[:, None],
        atol=2.e-11, rtol=0.)
    with pytest.raises(ValueError, match='full cubic'):
        an.nearir(field, all_modes=True)


@pytest.mark.parametrize('stencil', ['gradient', 'energy'])
def test_step_scaling_extrapolation_and_mode_reversals(stencil):
    inputs, control, _ = _model(extra=True)
    x = inputs['ref'].atom_coords()
    ref = nx.force_field(**_model()[0], stencil=stencil)
    errors = []
    for h in (.2, .1):
        field = nx.force_field(**inputs, step=h, stencil=stencil)
        errors.append([abs(field[k]-ref[k]).max() for k in ('cubic_ijj', 'dipole2')])
    np.testing.assert_allclose(np.divide(*errors), 4., atol=2.e-7, rtol=0.)
    ext = nx.force_field(**inputs, step=.1, stencil=stencil, extrapolate=True)
    for k in ('cubic_ijj', 'dipole2'):
        np.testing.assert_allclose(ext[k], ref[k], atol=1.e-11, rtol=0.)
    idx, sign = [2, 0, 1], np.array([-1., 1., -1.])
    d = field['displacement'][idx]*sign[:, None, None]
    changed = nx._derivatives(x, d, inputs['evaluate'], .1, False, stencil)
    cubic = field['cubic_ijj'][np.ix_(idx, idx)]*sign[:, None]
    dipole = field['dipole2'][np.ix_(idx, idx)]*np.outer(sign, sign)[..., None]
    np.testing.assert_allclose(changed['cubic_ijj'], cubic, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(changed['dipole2'], dipole, atol=1.e-12, rtol=0.)


def test_guards_and_failure_propagation():
    args, _, _ = _model()
    h, p = args['harmonic']
    for changes, reason in [
            (dict(step=0.), 'step'), (dict(stencil='guess'), 'stencil'),
            (dict(harmonic=None), 'converged'), (dict(mass=[1., 1., 0.]), 'mass'),
            (dict(harmonic=(-h, p)), 'minimum'), (dict(harmonic=(h, None)), 'polar tensor'),
            (dict(xtb_options={}), 'either'),
            (dict(evaluate=None, xtb_options={'gfn': 1}), 'option'),
            (dict(evaluate=lambda x, g: (np.nan, np.ones(3), None)), 'energy'),
            (dict(evaluate=lambda x, g: (0., np.ones(3), None)), 'gradient')]:
        with pytest.raises(ValueError, match=reason):
            nx.force_field(**dict(args, **changes))

    def abort(x, grad):
        raise RuntimeError('simulated SCC failure')

    with pytest.raises(RuntimeError, match='simulated'):
        nx.force_field(**dict(args, evaluate=abort))
    f = nx.force_field(**args)
    with pytest.raises(ValueError, match='cubic_ijj'):
        an.nearir(dict(f, cubic_ijj=[1.]))
    with pytest.raises(ValueError, match='resonant'):
        an.nearir(dict(f, omega=np.array([.005, .01, .013])))


def test_replay_printed_dipoles_and_hessian_probes():
    data = json.loads(audit.ARCHIVE.read_text())
    audit.verify(data)
    x = data['inputs']['h2co-0.1']
    line = audit.replay(x, .1)[-2]
    centered = audit.replay(x, .1, more=True, corners=True)[-2]
    # z is forbidden by the mirror plane. Truncating the text dipole
    # amplifies a finite-step residual in the one-diagonal derivative.
    assert line[2] == pytest.approx(.025, abs=1.e-9)
    assert abs(audit.replay(x, .1, more=True)[-2, 2]) < 1.e-6
    assert abs(centered[2]) < 1.e-9
    assert centered[1] < 0. < line[1]

    # At the smallest step the most intense overtone of each molecule
    # is set almost entirely by one three-decimal dipole rounding error.
    for case, i, line, units in [('h2o', 1, 3, 15), ('h2co', 4, 18, 16)]:
        record = data['inputs'][case+'-0.025']
        z = {q[i]: values[2] for q, _, *values in record['points']
             if sum(map(abs, q)) == abs(q[i])}
        numerator = 16*(z[1]+z[-1])-z[2]-z[-2]-30*z[0]
        assert numerator == pytest.approx(.001*units, abs=1.e-13)
        text = audit.replay(record, .025)[line, 2]
        full = audit.replay(record, .025, more=True)[line, 2]
        assert abs(text-numerator/(24*np.sqrt(2)*.025**2)) < .003
        assert abs(full) < .0031


def _tblite():
    library = pytest.importorskip('tblite.library')
    if library.get_version() < (0, 8, 0):
        pytest.skip('NEARIR requires the tblite dipole available in 0.8')


def _native():
    for dep in ('dxtb', 'torch', 'tad_mctc', 'tad_dftd4', 'dftd3'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn import GFN
    return GFN


@pytest.mark.parametrize('name', ['h2o', 'h2co'])
def test_mixed_scf_and_xtb_with_energy_control(name):
    from benchmarks.nearir_xtb import compare

    _tblite()
    mf = reference(CASES[name])
    mass = audit.MASS[name]
    high = nx.force_field(mf, mass=mass, extrapolate=True)
    h, p, _ = an.scf_evaluator(mf)(mf.mol.atom_coords())
    kw = dict(ref=mf.mol, mass=mass, harmonic=(h, p), stencil='energy', extrapolate=True)
    low = nx.force_field(**kw)
    half = nx.force_field(**kw, step=.05)
    for other in (low, half):
        delta = compare(high, other)
        assert delta['cubic'] < .004
        assert delta['first'] < 1.e-7
        assert delta['second'] < 3.e-7
        assert delta['transition'] < 1.e-7
    assert high['displaced_model']['method'] == 'GFN2-xTB'
    assert abs(high['displaced_dipole1']-high['dipole1']).max() > 1.e-3
    assert abs(high['displaced_curvature']-high['omega']).max() > 1.e-4
    obs = an.nearir(high)
    native = np.array(json.loads(audit.ARCHIVE.read_text())['runs'][name+'-default'])
    np.testing.assert_allclose(obs['energy'], native[:, 0], atol=.02, rtol=0.)
    ix = obs['modes'].index((0, 2) if name == 'h2o' else (4, 5))
    assert abs(obs['moment'][ix, 2]) < 2.e-8
    assert abs(native[ix, -1]) > .001
    expected = .11961 if name == 'h2o' else 1.02172
    assert obs['intensity'][ix] == pytest.approx(expected, abs=.0001)


def test_unrestricted_harmonic_reference():
    from benchmarks.nearir_xtb import compare

    _tblite()
    mf = reference(CASES['nh2'])
    assert mf.mol.spin == 1
    grad = nx.force_field(mf, extrapolate=True)
    energy = nx.force_field(mf, extrapolate=True, stencil='energy')
    assert compare(grad, energy)['transition'] < 1.e-6


@pytest.mark.parametrize('backend', ['native', 'xtb'])
def test_alternative_displaced_models(backend):
    from benchmarks.nearir_xtb import compare

    _tblite()
    options = dict(backend=backend)
    if backend == 'native':
        _native()
    elif not os.environ.get('ELECTROLITES_XTB'):
        pytest.skip('set ELECTROLITES_XTB to an xtb executable')
    else:
        options['executable'] = os.environ['ELECTROLITES_XTB']
    mf = reference(CASES['h2o'])
    first = nx.force_field(mf, mass=audit.MASS['h2o'])
    other = nx.force_field(mf, mass=audit.MASS['h2o'], xtb_options=options)
    assert other['displaced_model']['backend'] == backend
    diff = compare(first, other)
    assert diff['cubic'] < .01
    assert diff['transition'] < (2.e-7 if backend == 'native' else 2.e-6)


def test_missing_dipole_and_unoptimized_geometry(monkeypatch):
    from types import SimpleNamespace
    from electrolites import xtb

    mol = gto.M(atom='H 0 0 0; F 0 0 1.2', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='optimize'):
        nx.force_field(mol.RHF().run())
    monkeypatch.setattr(xtb, 'run', lambda *a, **kw: SimpleNamespace(dipole=None))
    with pytest.raises(RuntimeError, match='dipoles'):
        nx.force_field(**dict(_model()[0], evaluate=None))


def test_gpu_reference_and_native_gfn2_displacements(monkeypatch):
    from benchmarks.nearir_xtb import compare

    cls = _native()
    import torch
    cp = pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    mf = reference(CASES['h2o'])
    args = dict(mass=audit.MASS['h2o'])
    host = nx.force_field(mf, **args, xtb_options=dict(backend='native'))
    gpu = reference(CASES['h2o'], gpu=True)
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    calls = []
    run = cls.run

    def track(self, *a, **kw):
        result = run(self, *a, **kw)
        calls.append(self._model.h.is_cuda)
        return result

    monkeypatch.setattr(cls, 'run', track)
    device = nx.force_field(gpu, **args, xtb_options=dict(backend='native', device='cuda'))
    assert calls == [True]*19
    error = compare(host, device)
    assert error['frequency'] < .005
    assert error['first'] < 1.e-6
    assert error['cubic'] < .02
    assert error['second'] < 1.e-6
    assert error['transition'] < 1.e-6
