"""Independent vacuum triplet checks with four-index RHF integrals.

Run python -m benchmarks.triplet_vacuum_reference [--full]. Only the
reference energies and gradients come from the ORCA 7 archive. No TD
or gradient driver is used, including for the stationary derivative.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import linalg
from pyscf import ao2mo, gto, scf

ARCHIVE = Path(__file__).with_name('data') / 'triplet_cpcm_orca7.json'
GEOMETRIES = {'hf': 'O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
              'h2s': 'S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8'}
# Archive label, zero-based root index, Tamm-Dancoff switch.
CASES = {'hf-t1-vac': (0, False), 'hf-t2-vac': (1, False),
         'hf-t3-vac': (2, False), 'hf-t4-vac': (3, False),
         'hf-t2-vactda': (1, True), 'h2s-t2-vac': (1, False),
         'h2s-t4-vac': (3, False), 'h2s-t4-vactda': (3, True),
         'hf-t4-vacroots6': (3, False), 'h2s-t4-vacroots6': (3, False)}


@dataclass
class Reference:
    mol: gto.Mole
    occ: np.ndarray
    vir: np.ndarray
    energy: float
    a: np.ndarray
    b: np.ndarray


def reference(axis, step, system='hf'):
    """Solve the ground state from scratch at one geometry (step in bohr)."""
    mol = gto.M(atom=GEOMETRIES[system], basis='def2-svp', unit='Angstrom', verbose=0)
    xyz = mol.atom_coords()
    xyz.flat[axis] += step
    mol.set_geom_(xyz, unit='Bohr')
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=120)
    if not mf.converged:
        raise RuntimeError('vacuum RHF did not converge')
    no = mol.nelectron // 2
    o, v = mf.mo_coeff[:, :no], mf.mo_coeff[:, no:]
    nv = v.shape[1]
    e = mf.mo_energy
    gap = np.diag((e[no:] - e[:no, None]).ravel())
    # Real triplet matrices in chemists' notation, using all occupied orbitals.
    # A(ia,jb) = gap(ia) delta(ia,jb) - (ij|ab), B(ia,jb) = -(ib|ja).
    ijab = ao2mo.general(mol, (o, o, v, v), compact=False).reshape(no, no, nv, nv)
    iajb = ao2mo.general(mol, (o, v, o, v), compact=False).reshape(no, nv, no, nv)
    a = gap - ijab.transpose(0, 2, 1, 3).reshape(gap.shape)
    b = -iajb.transpose(0, 3, 2, 1).reshape(gap.shape)
    return Reference(mol, o, v, mf.e_tot, a, b)


def solve(ref, tda=False, count=4):
    """Return the lowest real positive roots with X.T X - Y.T Y = 1."""
    a, b = ref.a, ref.b
    if tda:
        w, x = linalg.eigh(a, subset_by_index=[0, count-1])
        return w, x, np.zeros_like(x)
    h = np.block([[a, b], [-b, -a]])
    w, vec = linalg.eig(h)
    if np.max(abs(w.imag)) > 1.e-9 or np.count_nonzero(w.real > 0) != len(a):
        raise ValueError('expected stable closed-shell triplets')
    selected = np.argsort(w.real)[len(a):len(a)+count]
    w, vec = w.real[selected], vec[:, selected].real
    x, y = np.split(vec, 2)
    norm2 = np.sum(x*x - y*y, axis=0)
    if np.min(norm2) <= 0 or np.linalg.norm(h @ vec - w * vec) > 1.e-9:
        raise ValueError('invalid positive-frequency eigenspace')
    return w, x / np.sqrt(norm2), y / np.sqrt(norm2)


def overlaps(old, new):
    """Occupied and virtual orbital overlaps across two different AO bases."""
    s = gto.intor_cross('int1e_ovlp', old.mol, new.mol)
    return old.occ.T @ s @ new.occ, old.vir.T @ s @ new.vir


def stationary(ref, x, y, rotation, tda=False):
    """Evaluate the displaced quadratic form at transported central X,Y."""
    p, q = rotation @ x, rotation @ y
    return ref.energy + p @ ref.a @ p + q @ ref.a @ q + (0. if tda else 2 * p @ ref.b @ q)


def slope(values, h):
    """Richardson derivative for samples at -h, -h/2, h/2, h."""
    em, el, er, ep = values
    return (4 * (er - el) / h - (ep - em) / (2 * h)) / 3


def metric_norm(center, moved, x, y):
    """Signed norm of the central AO amplitudes in a displaced AO metric."""
    s = moved.mol.intor_symmetric('int1e_ovlp')
    so = center.occ.T @ s @ center.occ
    sv = center.vir.T @ s @ center.vir
    u, v = (t.reshape(len(so), len(sv)) for t in (x, y))
    return np.sum(u * (so @ u @ sv) - v * (so @ v @ sv))


def replay(data, full=False):
    """One RHF at each geometry, sharing eigensystems across roots."""
    axis, h = data['axis'], data['steps'][-1]
    if data['units'] != 'Hartree and bohr' or axis != 1:
        raise ValueError('expected the first atom y displacement in atomic units')
    if list(data['steps']) != [0., -h, -h/2, h/2, h] or h <= 0:
        raise ValueError('expected two centered step sizes')
    for system in GEOMETRIES:
        yield from _replay(data, system, h, axis, full)


def _replay(data, system, h, axis, full):
    center = reference(axis, 0., system)
    # Include two more states than the highest target to check root ordering.
    roots = {tda: solve(center, tda, count=6) for tda in (True, False)}
    for j in range(9) if full else [axis]:
        subset = {k: data['cases'][k] for k in CASES if k.startswith(system + '-')
                  and (j == axis or 'displaced' in data['cases'][k])}
        moves = [reference(j, step, system) for step in data['steps'][1:]]
        methods = {CASES[name][1] for name in subset}
        spectra = [{tda: solve(m, tda, count=6) for tda in methods} for m in moves]
        transforms = []
        for m in moves:
            occ, vir = overlaps(center, m)
            # The raw overlaps track roots. Their orthogonal polar factors
            # transport the fixed vectors without changing the signed norm.
            transforms.append((np.kron(occ, vir),
                               np.kron(linalg.polar(occ)[0], linalg.polar(vir)[0]).T))
        for name, row in subset.items():
            if row['points'] != 0:
                raise ValueError('the dense reference requires vacuum data')
            index, tda = CASES[name]
            w, x, y = roots[tda]
            x, y = x[:, index], y[:, index]
            exact, frozen, scores = [], [], []
            for m, trial, (overlap, rotation) in zip(moves, spectra, transforms):
                de, xx, yy = trial[tda]
                match = abs(x @ overlap @ xx - y @ overlap @ yy)
                if match.argmax() != index or match[index] < .99:
                    raise ValueError(f'{name} root identity changed at axis {j}')
                scores.append(match[index])
                exact.append(m.energy + de[index])
                frozen.append(stationary(m, x, y, rotation, tda))
            archived = row['energies'][1:] if j == axis else row['displaced'][j]
            errors = np.subtract([center.energy + w[index], *exact],
                                 [row['energies'][0], *archived])
            # Test the repeated energy hypothesis without reading ORCA vectors.
            # There is one record per root in TDA and two in full TDHF.
            coeff = -slope([metric_norm(center, m, x, y) for m in moves], h)
            source = index if tda else index // 2
            yield dict(coefficient=coeff, predicted=(w[source] - w[index]) * coeff,
                       previous=(w[max(0, index-1)] - w[index]) * coeff,
                       case=name, axis=j, overlap=min(scores),
                       max_energy_error=np.max(abs(errors)), recomputed=slope(exact, h),
                       stationary=slope(frozen, h), archived=slope(archived, h),
                       analytic=row['gradient'][j])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='include every archived Cartesian axis')
    args = parser.parse_args()
    print('case              axis min overlap   max |dE|    fresh roots    fixed X,Y   archived FD     analytic'
          '    predicted    residual   previous-root residual')
    for r in replay(json.loads(ARCHIVE.read_text()), full=args.full):
        error = r['analytic'] - r['recomputed']
        r['residual'] = error - r['predicted']
        r['alternative'] = error - r['previous']
        print('{case:<17} {axis:d}  {overlap:.7f}   {max_energy_error:.2e}  {recomputed:12.8f} '
              '{stationary:12.8f}  {archived:12.8f}  {analytic:12.8f} '
              '{predicted:12.8f}  {residual:10.2e}  {alternative:10.2e}'.format(**r))
