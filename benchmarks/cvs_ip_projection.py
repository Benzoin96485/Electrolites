"""Diagnose the RHF CVS-IP discrepancy without changing the CVS solver.

The standard mask and all counterfactuals operate on a full PySCF matrix.
See docs/M3_CVS_IP_PROJECTION.md for the comparison and its limitations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, lib, scf
from scipy.linalg import block_diag

from benchmarks import cvs_grad_orca as cv
from benchmarks import cvs_ip_projection_orca as control

WATER = cv.WATER.with_name('water_ip_projection.npz')


@dataclass
class Problem:
    energy: float
    nocc: int
    nvir: int
    jacobian: np.ndarray
    metric: np.ndarray
    preconditioner: np.ndarray
    orbital_energies: np.ndarray
    parity: np.ndarray | None


def reference(name, axis=0, step=0):
    atom, charge, basis = control.SYSTEMS[name]
    if atom is None:
        xyz = cv.ref.XYZ.copy()
        xyz.flat[axis] += step * cv.ref.STEP * lib.param.BOHR
        atom = list(zip('OHH', xyz))
    return build(atom, charge, basis, bend=name.startswith('bend'))


def build(atom, charge, basis, *, bend=False):
    mol = gto.M(atom=atom, charge=charge, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-11, max_cycle=200)
    mc = cc.CCSD(mf).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=220)
    if not (mf.converged and mc.converged):
        raise RuntimeError(f'unconverged reference for {atom}')
    obj = mc.EOMIP()
    im = obj.make_imds()
    n, v = mc.t1.shape
    eye = np.eye(obj.vector_size())
    # Check the packed order before interpreting columns as ordered hole pairs.
    k = np.arange(len(eye))
    r, t = obj.vector_to_amplitudes(k)
    np.testing.assert_array_equal(r, k[:n])
    np.testing.assert_array_equal(t, k[n:].reshape(n, n, v))
    matrix = np.column_stack([obj.matvec(x, imds=im) for x in eye])
    # Relative to a unit one-hole norm the two-hole metric is I - P_12/2.
    swap = t.swapaxes(0, 1).ravel()
    eye[k[n:], swap] -= .5
    oo, vv = np.diag(im.Loo), np.diag(im.Lvv)
    d = obj.amplitudes_to_vector(-oo, vv[None, None, :] - oo[:, None, None] - oo[None, :, None])
    # In H-O-H/STO-3G the first and last AOs are the two hydrogen 1s.
    parity = np.sign(mf.mo_coeff[0, 2:4] * mf.mo_coeff[-1, 2:4]) if bend else None
    return Problem(mc.e_tot, n, v, matrix, eye, d, mf.mo_energy, parity)


def space(p, core, rule, *, rotation=None):
    """Make a trial operator with the initial core single at position zero.

    'strict' gives P J P. 'ordered' keeps one extra block in the valence
    singles rows. The remaining rules are independent negative controls.
    """
    n, v = p.nocc, p.nvir
    j = p.jacobian.copy()
    d = p.preconditioner
    if rotation is not None:
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(n), atol=1e-13)
        np.testing.assert_array_equal(rotation[core], np.eye(n)[core])
        u = block_diag(rotation, np.kron(np.kron(rotation, rotation), np.eye(v)))
        j = u @ j @ u.T
        d = None  # No diagonal preconditioner is used in rotated frames.
    row = np.arange(len(j))
    singles = row < n
    a = (row - n) // v // n
    b = (row - n) // v % n
    retained = (~singles) & ((a == core) | (b == core))
    if rule == 'full':
        keep = row
    elif rule == 'strict':
        keep = np.flatnonzero(retained | (row == core))
    else:
        keep = np.flatnonzero(retained | singles)
        if rule != 'all_singles':
            i = row[singles & (row != core)]
            last = np.maximum(a, b)
            if rule == 'spectator':
                last = np.where(a == core, b, a)
            mask = (~singles) & (last > i[:, None])
            if rule == 'first':
                mask &= a == core
            elif rule == 'second':
                mask &= b == core
            elif rule not in ('ordered', 'spectator'):
                raise ValueError('unknown projection control')
            j[i] *= mask
    keep = np.r_[core, keep[keep != core]]
    k = np.ix_(keep, keep)
    return j[k], p.metric[k], None if d is None else d[keep]


def pole(block):
    """Select the direct pole with largest overlap on the core single."""
    w, vec = np.linalg.eig(block[0])
    i = np.argmax(abs(vec[0]))
    if abs(w[i].imag) > 1e-9 or abs(vec[0, i]) < .8:
        raise RuntimeError('ambiguous core pole')
    return w[i].real


def history(block, *, precondition=False, tol=1e-8):
    """Ritz energies and squared residuals from the unit core hole.

    Without preconditioning this is metric Arnoldi, equivalent in exact
    arithmetic to expanding by successive unpreconditioned residuals.
    """
    matrix, g, d = block
    size = min(80, len(matrix))
    space = np.empty((len(matrix), size))
    images = np.empty_like(space)
    metric_space = np.empty_like(space)
    q = np.zeros(len(matrix))
    q[0] = 1.
    rows = []
    for step in range(size):
        space[:, step] = q
        images[:, step] = matrix @ q
        metric_space[:, step] = g @ q
        s = slice(None, step+1)
        sub = metric_space[:, s].T @ images[:, s]
        w, v = np.linalg.eig(sub)
        i = np.argmax(abs(v[0]))
        if abs(w[i].imag) > 1e-9:
            raise RuntimeError('nonreal core Ritz value')
        energy, x = w[i].real, v[:, i].real
        z = images[:, s] @ x - energy*(space[:, s] @ x)
        norm2 = z @ g @ z
        rows.append((energy, norm2))
        if norm2 < tol:
            return np.array(rows)
        if precondition:
            z /= energy + d
        for _ in range(2):
            z -= space[:, s] @ (metric_space[:, s].T @ z)
        scale = z @ g @ z
        if not (np.isfinite(scale) and scale > 1e-28):
            raise RuntimeError('dependent trial vector')
        q = z / np.sqrt(scale)
    raise RuntimeError('unexpected restart or unconverged core pole')


def _point(task):
    p = reference('water_dz', *task)
    j = space(p, 0, 'ordered')
    trial = history(j, precondition=True)
    return p.energy, pole(space(p, 0, 'strict')), pole(j), trial[-1, 0], len(trial)


def generate(path, workers):
    tasks = [(0, 0)] + [(i, k) for i in range(9) for k in cv.ref.SHIFTS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = np.array(list(pool.map(_point, tasks)))
    np.savez_compressed(path, center=rows[0], points=rows[1:].reshape(9, 4, 5))


def water_errors(path=WATER):
    """Compare all 37 points to the original Davidson controls."""
    with np.load(path) as a:
        trial = np.vstack((a['center'], a['points'].reshape(-1, 5)))
    with np.load(cv.WATER) as a:
        old = np.vstack((a['center'], a['points'].reshape(-1, 5)))
    np.testing.assert_allclose(trial[:, 0], old[:, 0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(trial[:, 1], old[:, 1]-old[:, 0], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(trial[:, 4], 18)
    ref = json.loads(cv.DATA.read_text())
    assert ref['displacements'] == list(cv.ref.SHIFTS) == [-2, -1, 1, 2]
    assert ref['step_bohr'] == cv.ref.STEP
    obs = ref['cases']['water']
    y = np.vstack((obs['center'], np.reshape(obs['energies'], (-1, 2))))

    def gradient(delta):
        points = delta[1:].reshape(9, 4, 3)
        return np.einsum('ijk,j->ik', points, [1., -8., 8., -1.]) / (12 * ref['step_bohr'])

    relative = trial[:, 1:4] - (y[:, 1:] - y[:, :1])
    total = (trial[:, 1:4] + trial[:, :1]) - y[:, 1:]
    errors = np.array([np.max(abs(x), axis=0)
                       for x in (relative, total, gradient(relative), gradient(total))])
    print('center CCSD, strict, ordered, Davidson, steps', trial[0])
    print('max errors by column (omega, energy, relative gradient, total gradient)\n', errors)
    assert np.all(errors[:, 2] < [3e-9, 2e-9, 1e-7, 3e-8])
    return errors


def compare(p, core, mode, data):
    """Compare the entire unpreconditioned trajectory without prescribing its length."""
    block = space(p, core, 'full' if mode == 'full' else 'ordered')
    rows = history(block)
    obs = np.column_stack((data['omega'], data['residual']))
    assert data['threshold'] == 1e-8
    assert abs(p.energy - data['ccsd']) < 4e-9
    assert rows.shape == obs.shape
    error = abs(rows - obs).max(axis=0)
    exact = pole(block)
    strict = pole(space(p, core, 'strict')) if mode == 'cvs' else exact
    print('steps', len(rows), 'max trajectory errors', *error,
          'direct strict and ordered errors', strict-obs[-1, 0], exact-obs[-1, 0])
    np.testing.assert_allclose(rows[:, 0], obs[:, 0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(rows[:, 1], obs[:, 1], atol=2e-7, rtol=2e-6)
    return rows, strict, exact


def change_basis(p, pair):
    """Exchange valence labels or take symmetric and antisymmetric combinations."""
    results = []
    for op in (np.eye(2), [[0., 1.], [1., 0.]], np.array([[1., 1.], [1., -1.]])/np.sqrt(2)):
        u = np.eye(p.nocc)
        u[np.ix_(pair, pair)] = op
        results.append([pole(space(p, 0, rule, rotation=u)) for rule in ('strict', 'ordered')])
    results = np.array(results)
    np.testing.assert_allclose(results[:, 0], results[0, 0], atol=1e-11, rtol=0)
    return results


def frame_sensitivity(p):
    """Rotate axes inside an occupied degeneracy and reapply each mask."""
    assert abs(p.orbital_energies[2]-p.orbital_energies[3]) < 1e-9
    u = np.eye(p.nocc)
    u[2:4, 2:4] = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
    for rule in ('strict', 'ordered'):
        original = history(space(p, 0, rule))
        rotated = history(space(p, 0, rule, rotation=u))
        if rule == 'strict':
            np.testing.assert_allclose(original, rotated, atol=1e-10, rtol=0)
        m = min(len(original), len(rotated))
        print(rule, 'change of degenerate axes, max Ritz difference',
              abs(rotated[:m, 0] - original[:m, 0]).max())


def historical():
    """Repeat the RHF controls in M3_CVS.md with the specified DTol 1e-6."""
    from benchmarks import cvs_eom

    for name, old in json.loads(cvs_eom.DATA.read_text()).items():
        if old['spin']:
            continue
        p = build(old['atom'], old['charge'], 'cc-pvdz')
        for row in old['roots']:
            i = row['core']
            j = space(p, i, 'ordered')
            trial = history(j, precondition=True, tol=1e-6)
            obs = row['eh']
            print(name, i, 'target', obs, 'strict, ordered, Davidson errors',
                  pole(space(p, i, 'strict')) - obs, pole(j) - obs, trial[-1, 0] - obs)
            assert abs(trial[-1, 0] - obs) <= 5e-7


def check():
    cases = json.loads(control.DATA.read_text())['cases']
    bends = []
    last = None
    for name, mode, core in control.jobs():
        if mode in ('default', 'tight'):
            continue
        if name != last:
            p, last = reference(name), name
        key = control.key(name, mode, core)
        data = cases[key]
        print(key, end=' ')
        if name in control.FRAME_PROBES and mode == 'cvs':
            # These two controls have arbitrary occupied axes. Preserve
            # intermediate differences even if the final energies agree.
            trial = history(space(p, core, 'ordered'))
            obs = np.column_stack((data['omega'], data['residual']))
            m = min(len(trial), len(obs))
            print('unmatched occupied frames, steps', len(trial), len(obs),
                  'peak differences', abs(trial[:m]-obs[:m]).max(axis=0),
                  'last energy difference', trial[-1, 0]-obs[-1, 0])
            frame_sensitivity(p)
            continue
        rows, strict, exact = compare(p, core, mode, data)
        if mode == 'cvs' and name.startswith('bend'):
            print('occupied energies', p.orbital_energies[:p.nocc], 'H parity', p.parity)
            vals = change_basis(p, [2, 3])
            bends.append([data['omega'][-1]-strict, exact-strict, rows[-1, 0]-strict,
                          vals[1, 1]-strict])
        if mode == 'cvs' and name == 'water_dz':
            print('identity, swap, mix (1 and 4), strict and ordered\n', change_basis(p, [1, 4]))
            for rule in ('strict', 'all_singles', 'first', 'second', 'ordered'):
                j = space(p, core, rule)
                trial = history(j)
                print(rule, 'direct', pole(j), 'second squared residual', trial[1, 1],
                      'third energy', trial[2, 0])
            normal = cases[control.key(name, 'default', 0)]
            tight = cases[control.key(name, 'tight', 0)]
            assert normal['threshold'] == tight['threshold'] == 1e-8
            actual = np.column_stack((normal['omega'], normal['residual']))
            model = history(space(p, core, 'ordered'), precondition=True)
            print('Davidson differences, peak and last', abs(model-actual).max(axis=0),
                  model[-1]-actual[-1])
            print('default vs tighter requests', abs(np.subtract(
                normal['omega'], tight['omega'])).max())
        if core == 1:
            alt = history(space(p, core, 'spectator'))
            obs = np.column_stack((data['omega'], data['residual']))
            print('spectator only, max difference from ORCA', abs(alt-obs).max(axis=0))
    print('bend shifts from strict, ORCA, ordered, finite solver, swapped\n', np.array(bends))
    print('bend change', np.subtract(*bends[::-1]))
    water_errors()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--generate', type=Path, help='write the 37-point PySCF control')
    modes.add_argument('--historical', action='store_true', help='check older G09 cc-pVDZ cases')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    np.set_printoptions(precision=13)
    if args.generate:
        generate(args.generate, args.jobs)
    elif args.historical:
        historical()
    else:
        check()
