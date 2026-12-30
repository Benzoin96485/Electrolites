"""Interrupted sampling, strict restart identities and electronic controls."""
import os
import subprocess
import sys

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import anharmonic as an
from electrolites._harmonic_modes import _internal


def _model(*, energy=True, polar=True, degenerate=False):
    """Analytic six-coordinate Hessian with a nonzero four-mode coupling."""
    mol = gto.M(atom='C 0 0 0; O 0 0 1.2; H 0 1 -.6; H 0 -1 -.6',
                basis='sto-3g', verbose=0)
    x = mol.atom_coords()
    mass = np.array([12., 16., 1., 1.])
    w = np.linspace(.004, .017, 6)
    if degenerate:
        w[1] = w[0]
    m = _internal(x, mass)*np.sqrt(w[:, None]*np.repeat(nist.AMU2AU*mass, 3))
    v = np.array([.7, -.3, .2, .5, -.3, .6])
    d = m.T @ v
    h0 = m.T @ (w[:, None]*m)
    calls = []

    def evaluate(y):
        calls.append(y.copy())
        q = m @ (y-x).ravel()
        s = v @ q
        h = h0+(.002*s+.0002*s*s/2)*np.outer(d, d)
        p = np.outer(d, [1., -.2, .3])*(1.+.2*s+.01*s*s)
        e = .5*q @ (w*q)+.002*s**3/6+.0002*s**4/24
        return h, p if polar else None, e if energy else None

    return mol, evaluate, calls, dict(mass=mass, evaluator_id='rank-one polynomial 1')


def _same(a, b):
    for key in a.keys() | b.keys():
        if key != 'checkpoint':
            np.testing.assert_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize('energy,polar', [(True, True), (False, False)])
def test_interrupt_expand_and_fill_missing(tmp_path, energy, polar):
    mol, evaluate, calls, kw = _model(energy=energy, polar=polar)
    kw['checkpoint'] = tmp_path

    def interrupt(x):
        if len(calls) == 4:
            raise InterruptedError('stopped')
        return evaluate(x)

    with pytest.raises(InterruptedError, match='stopped'):
        an.force_field(mol, interrupt, **kw)
    # Centre, two displacements of mode 0, one of mode 1.
    assert len(calls) == 4 and not (tmp_path/'mode_1_-1.npz').exists()
    with pytest.raises(an.ForceFieldIncomplete) as stop:
        an.force_field(mol, evaluate, max_new_points=3, **kw)
    assert stop.value.point == 'mode_3_+1'
    assert stop.value.path == tmp_path
    assert stop.value.new_points == 3
    assert stop.value.reused_points == 4
    first = an.force_field(mol, evaluate, **kw)
    assert first['checkpoint'] == dict(path=str(tmp_path), new_points=6, reused_points=7)
    # A positive and negative 2h displacement, plus all mixed pairs.
    cfg = dict(extrapolate=True, pairs='all')
    extended = an.force_field(mol, evaluate, **cfg, **kw)
    assert extended['checkpoint']['new_points'] == 72
    assert len(calls) == len({v.tobytes() for v in calls}) == 85
    assert abs(extended['quartic'][0, 1, 2, 3]) > 1.e-7
    target = tmp_path/'pair_1_4_-2.npz'
    target.unlink()
    with pytest.raises(an.ForceFieldIncomplete) as stop:
        an.force_field(mol, evaluate, max_new_points=0, **cfg, **kw)
    assert stop.value.point == 'pair_1_4_-2' and len(calls) == 85
    patched = an.force_field(mol, evaluate, max_new_points=1, **cfg, **kw)
    assert patched['checkpoint']['new_points'] == 1 and len(calls) == 86
    _same(extended, patched)
    _same(first, an.force_field(mol, evaluate, max_new_points=0, **kw))
    _same(extended, an.force_field(mol, evaluate, mass=kw['mass'], **cfg))


def test_same_harmonic_orientation_and_hybrid_reference(tmp_path, monkeypatch):
    mol, evaluate, calls, kw = _model(degenerate=True)
    h, p, _ = evaluate(mol.atom_coords())
    kw.update(checkpoint=tmp_path, harmonic=(h*1.3, p*1.5))
    saved = an.force_field(mol, evaluate, **kw)
    assert saved['pairs'] == [(0, 1)]
    assert len(calls) == 16
    # A new diagonalization could rotate a degenerate pair or reverse signs.
    def forbidden(*args):
        raise AssertionError('cached modes should have been restored')
    monkeypatch.setattr(an, '_normal_modes', forbidden)
    replay = an.force_field(mol, forbidden, max_new_points=0, **kw)
    _same(saved, replay)
    extended = an.force_field(mol, evaluate, pairs=[(1, 0), (1, 4), (4, 1)], **kw)
    assert extended['checkpoint']['new_points'] == 2 and len(calls) == 18
    for harmonic in (None, (h, p*1.5), (h*1.3, p)):
        with pytest.raises(ValueError, match='does not match'):
            an.force_field(mol, forbidden, **dict(kw, harmonic=harmonic))


def test_model_identity_and_failed_evaluation(tmp_path):
    mol, evaluate, calls, kw = _model()
    with pytest.raises(ValueError, match='checkpoint directory'):
        an.force_field(mol, evaluate, **kw)
    kw['checkpoint'] = tmp_path
    for changes in (dict(evaluator_id=None), dict(evaluator_id=' '), dict(max_new_points=True),
                    dict(max_new_points=-1), dict(max_new_points=2.5)):
        with pytest.raises(ValueError):
            an.force_field(mol, evaluate, **dict(kw, **changes))
    assert len(calls) == 0

    def inconsistent(x):
        h, p, e = evaluate(x)
        return h, p if len(calls) == 1 else None, e

    with pytest.raises(ValueError, match='availability'):
        an.force_field(mol, inconsistent, **kw)
    assert not (tmp_path/'mode_0_+1.npz').exists()
    m = mol.copy()
    m.set_geom_(mol.atom_coords()+np.array([.001, 0., 0.]), unit='Bohr')
    other = mol.copy()
    other.basis = '6-31g'
    other.build()
    for obj, changes in ((m, {}), (other, {}), (mol, dict(step=.025)),
                         (mol, dict(evaluator_id='different model')),
                         (mol, dict(mass=[12., 16., 2., 1.]))):
        with pytest.raises(ValueError, match='does not match'):
            an.force_field(obj, evaluate, **dict(kw, **changes))
    assert len(calls) == 2
    r = an.force_field(mol, evaluate, **kw)
    assert len(calls) == 14 and r['checkpoint']['reused_points'] == 1


def test_basis_identity_ignores_buffer_offsets_but_checks_values(tmp_path):
    from pyscf.gto import mole

    mol, evaluate, calls, kw = _model()
    kw['checkpoint'] = tmp_path
    saved = an.force_field(mol, evaluate, **kw)
    moved = mol.copy()
    moved._env = np.concatenate([mol._env, mol._env])
    moved._bas = mol._bas.copy()
    moved._bas[:, [mole.PTR_EXP, mole.PTR_COEFF]] += len(mol._env)
    _same(saved, an.force_field(moved, evaluate, max_new_points=0, **kw))
    for offset in (mole.PTR_EXP, mole.PTR_COEFF):
        other = moved.copy()
        other._env = moved._env.copy()
        other._env[moved._bas[0, offset]] += 1.e-8
        with pytest.raises(ValueError, match='integrals'):
            an.force_field(other, evaluate, max_new_points=0, **kw)
    assert len(calls) == 13


@pytest.mark.parametrize('filename', ['reference', 'centre', 'modes', 'mode_0_+1'])
def test_corruption_stops_replay(tmp_path, filename):
    mol, evaluate, calls, kw = _model()
    kw['checkpoint'] = tmp_path
    an.force_field(mol, evaluate, **kw)
    path = tmp_path/(filename+'.npz')
    path.write_bytes(path.read_bytes()[:123])
    with pytest.raises(ValueError, match='corrupt VPT2'):
        an.force_field(mol, evaluate, **kw)
    assert len(calls) == 13


def test_cross_directory_and_label_mixups(tmp_path):
    mol, evaluate, calls, kw = _model()
    a, b = tmp_path/'a', tmp_path/'b'
    an.force_field(mol, evaluate, checkpoint=a, **kw)
    an.force_field(mol, evaluate, checkpoint=b, step=.025, **kw)
    point = a/'mode_0_+1.npz'
    point.write_bytes((b/point.name).read_bytes())
    with pytest.raises(ValueError, match='different reference'):
        an.force_field(mol, evaluate, checkpoint=a, **kw)
    point.write_bytes((a/'mode_0_-1.npz').read_bytes())
    with pytest.raises(ValueError, match='corrupt'):
        an.force_field(mol, evaluate, checkpoint=a, **kw)
    (a/'reference.npz').unlink()
    with pytest.raises(ValueError, match='empty VPT2'):
        an.force_field(mol, evaluate, checkpoint=a, **kw)
    assert len(calls) == 26


def test_recursive_writer_guard_and_cleanup(tmp_path):
    mol, evaluate, calls, kw = _model()
    kw['checkpoint'] = tmp_path

    def try_again(x):
        an.force_field(mol, evaluate, **kw)

    with pytest.raises(RuntimeError, match='already in use'):
        an.force_field(mol, try_again, **kw)
    assert len(calls) == 0
    assert an.force_field(mol, evaluate, **kw)['checkpoint']['new_points'] == 13


def test_process_death_before_publish_and_recovery(tmp_path):
    program = """
import os
from pathlib import Path
import sys
import numpy as np
from pyscf import gto
from electrolites import anharmonic as an
mol = gto.M(atom='H 0 0 0; F 0 0 1', basis='sto-3g', verbose=0)
def evaluate(x):
    print('evaluated', flush=True)
    return np.eye(6), None, None
move = os.replace
def publish(src, dst):
    if sys.argv[2]=='kill' and Path(dst).name == 'mode_0_-1.npz':
        os._exit(29)
    return move(src, dst)
os.replace = publish
an.force_field(mol, evaluate, checkpoint=sys.argv[1], evaluator_id='test')
"""

    def run(action, seed):
        return subprocess.run([sys.executable, '-c', program, str(tmp_path), action],
                              text=True, capture_output=True, timeout=90,
                              env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    result = run('kill', 1)
    assert result.returncode == 29, result.stderr
    assert result.stdout.count('evaluated') == 3
    assert not (tmp_path/'mode_0_-1.npz').exists()
    assert len(list(tmp_path.glob('.vpt2-*.tmp'))) == 1
    for seed, count in enumerate((1, 0), 2):
        result = run('resume', seed)
        assert result.returncode == 0, result.stderr
        assert result.stdout.count('evaluated') == count


def _hf_molecule():
    return gto.M(atom='H 0 0 0; F 0 0 .93', basis='sto-3g', verbose=0)


def test_reference_state_field_and_phases(tmp_path):
    from electrolites import multipole

    ref = an.relax(scf.RHF(_hf_molecule()).run(conv_tol=1.e-12))
    ff = an.force_field(ref, checkpoint=tmp_path)
    phase = ref.copy()
    phase.mo_coeff = ref.mo_coeff.copy()
    phase.mo_coeff[:, ::2] *= -1
    _same(ff, an.force_field(phase, checkpoint=tmp_path, max_new_points=0))
    for key in ('density', 'energy', 'orbital_energies'):
        wrong = ref.copy()
        if key == 'density':
            wrong.mo_coeff = ref.mo_coeff.copy()
            wrong.mo_coeff[:, [0, -1]] = wrong.mo_coeff[:, [-1, 0]]
        elif key == 'energy':
            wrong.e_tot += .002
        else:
            wrong.mo_energy = ref.mo_energy+.001
        with pytest.raises(ValueError, match='reference '+key):
            an.force_field(wrong, checkpoint=tmp_path, max_new_points=0, gradient_tol=1.e5)
    dressed = multipole.with_field(ref, efield=[0., 0., .001]).run()
    with pytest.raises(NotImplementedError, match='field'):
        an.force_field(dressed, checkpoint=tmp_path, max_new_points=0)
    altered = ref.copy()
    altered.get_hcore = lambda *args: ref.get_hcore()+np.eye(ref.mol.nao)*.01
    with pytest.raises(ValueError, match='custom SCF'):
        an.force_field(altered, checkpoint=tmp_path, max_new_points=0, gradient_tol=1.e5)


def test_functional_and_grid_are_part_of_identity(tmp_path):
    def obj(xc, level):
        mf = dft.RKS(_hf_molecule(), xc=xc)
        mf.grids.level = level
        return mf.run(conv_tol=1.e-12)

    kwargs = dict(checkpoint=tmp_path, max_new_points=0, gradient_tol=1.)
    with pytest.raises(an.ForceFieldIncomplete):
        an.force_field(obj('pbe0', 1), **kwargs)
    for method, level in [('pbe0', 0), ('b3lyp', 1)]:
        with pytest.raises(ValueError, match='does not match'):
            an.force_field(obj(method, level), **kwargs)


@pytest.mark.parametrize('kind', ['RHF', 'UHF', 'RKS', 'UKS'])
@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_resumed_scf_spectrum(tmp_path, kind, backend):
    from benchmarks.vpt2_restart import differences

    if backend == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('GPU required')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('GPU required')

    def reference(mol, device):
        ref = getattr(dft if kind.endswith('KS') else scf, kind)(mol)
        if hasattr(ref, 'xc'):
            ref.xc = 'pbe0'
            ref.grids.level = 1
        if device:
            ref = ref.to_gpu()
        return ref.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)

    # Preserve precisely the same coordinates across independent SCF instances.
    mol = an.relax(reference(_hf_molecule(), False)).mol
    gpu = backend == 'gpu'
    initial = reference(mol.copy(), gpu)
    if gpu:
        assert isinstance(initial.mo_coeff, cp.ndarray)
    with pytest.raises(an.ForceFieldIncomplete) as stop:
        an.force_field(initial, checkpoint=tmp_path, max_new_points=2, gradient_tol=1.e-4)
    assert stop.value.point == 'mode_0_-1'
    if gpu:
        # Keep numerical stencils on a single backend.
        with pytest.raises(ValueError, match='does not match'):
            an.force_field(reference(mol.copy(), False), checkpoint=tmp_path,
                           max_new_points=0, gradient_tol=1.e-4)
    fresh = reference(mol.copy(), gpu)
    r = an.force_field(fresh, checkpoint=tmp_path, max_new_points=1, gradient_tol=1.e-4)
    assert r['checkpoint']['reused_points'] == 2
    _same(r, an.force_field(fresh, checkpoint=tmp_path, max_new_points=0, gradient_tol=1.e-4))
    err = differences(r, an.force_field(fresh, gradient_tol=1.e-4))
    assert err['energy'] < .01 and err['intensity'] < .002
