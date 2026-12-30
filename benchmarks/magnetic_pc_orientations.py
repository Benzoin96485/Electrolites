"""Rotation tests of neutral FeF3 and PHF in ORCA 7 and independent tensor controls."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import electric_pc_grad as iron
from benchmarks import magnetic_pc_sandhoefer as audit

ARCHIVES = {k: Path(__file__).parent/f'data/magnetic_pc_orientations_{k}_orca7.json'
            for k in ('iron', 'phf')}
MOLECULES = {
    'iron': (iron.FE_SYMBOLS, iron.FE_COORDS, 5, 'sto-3g'),
    'phf': (('P', 'H', 'F'), np.array([[0., 0., 0.], [-.9, 1.1, .15],
                                      [-1.07, -1.05, .42]])/iron.lib.param.BOHR, 1, 'cc-pvdz-dk'),
}
CASES = iron.spin.CASES
TRI = np.triu_indices(3)
FIELDS = ['energy', 'S^2', 'rho(0)', 'V[xx xy xz yy yz zz]', 'A[xx xy xz yy yz zz]']


def axes():
    """All six axis permutations, with a common sign to keep determinant +1."""
    for perm in permutations(range(3)):
        r = np.eye(3)[list(perm)]
        yield ''.join('xyz'[i] for i in perm), np.linalg.det(r)*r
    yield 'tilt', audit.ROTATIONS['tilt']


def model(system, frame):
    symbols, xyz, spin, basis = MOLECULES[system]
    return symbols, xyz @ dict(axes())[frame].T, spin, basis


def deck(system, case, frame):
    return iron.molecular_deck(case, *model(system, frame))


def _digest(system):
    text = ''.join(deck(system, c, k) for c in CASES for k, _ in axes())
    return hashlib.sha256(text.encode()).hexdigest()


def collect(system, work, orca, archive):
    records = {}
    for case in CASES:
        records[case] = {}
        for key, _ in axes():
            path = work/f'{case}_{key}'/'calc.inp'
            expected = deck(system, case, key)
            if orca:
                path.parent.mkdir(parents=True)
                path.write_text(expected)
                with path.with_suffix('.out').open('w') as out:
                    subprocess.run([str(orca.resolve()), path.name], cwd=path.parent,
                                   stdout=out, stderr=subprocess.STDOUT, check=True)
            if path.read_text() != expected:
                raise ValueError(f'input mismatch in {path}')
            records[case][key] = iron.parse(path, expected, system)
        print('collected', case, flush=True)
    data = dict(version='ORCA 7.0.0 UHF', system=system, inputs=_digest(system), records=records,
                fields=FIELDS)
    _validate(system, data)
    archive.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def load(system, archive=None):
    data = json.loads((archive or ARCHIVES[system]).read_text())
    return _validate(system, data)


def _validate(system, data):
    s = MOLECULES[system][2]/2
    rows = data['records']
    if (data['version'] != 'ORCA 7.0.0 UHF' or data['inputs'] != _digest(system)
            or data['system'] != system or data['fields'] != FIELDS or set(rows) != set(CASES)):
        raise ValueError('wrong molecular rotation archive')
    for case, group in rows.items():
        values = np.array(list(group.values()), dtype=float)
        if (set(group) != set(dict(axes())) or values.shape != (7, 15)
                or not np.isfinite(values).all() or np.max(abs(values[:, 1]-s*(s+1))) > .1):
            raise ValueError(f'invalid geometry or spin at {case}')
    return rows


def unpack(values):
    upper = np.zeros((3, 3))
    upper[TRI] = values
    return upper+np.triu(upper, 1).T


def maximum(a):
    return float(np.max(np.abs(a)))


def spread(x):
    return maximum(x[1:]-x[0])


def back_transform(matrices):
    return np.stack([r.T @ matrices[k] @ r for k, r in axes()])


def reconstruct(a, method):
    """Infer both ordered components from six printed symmetric tensors.

    a is already in the original frame. Rotate only the mask specifying
    which ordered elements are assumed to have been retained on output.
    The seventh orientation does not enter this estimate.
    """
    mask = np.tri(3)
    if method.startswith('dkh'):
        mask[1, 0], mask[0, 1] = 0., 1.
    keep = np.array([r.T @ mask @ r for k, r in axes() if k != 'tilt'], dtype=bool)
    counts = keep.sum(axis=0)
    np.testing.assert_array_equal(counts, 3*(1+np.eye(3)))
    b = np.sum(a[:6]*keep, axis=0)/counts
    np.testing.assert_allclose((b+b.T)*.5, a[:6].mean(axis=0), atol=2.e-14, rtol=2.e-15)
    return b, maximum((a[:6]-b)*keep)


def independent(case, records):
    """Use only the external code's property matrices, energies and coordinates."""
    raw = np.array([records[k] for k, _ in axes()])
    v = back_transform({k: unpack(r[3:9]) for k, r in records.items()})
    a = back_transform({k: unpack(r[9:]) for k, r in records.items()})
    # The first six frames are the proper rotations corresponding to all
    # permutations, the seventh is deliberately outside that group.
    axis_span = np.ptp(a[:6], axis=0)
    traceless = a-np.trace(a, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
    method, *_ = iron.ref._options(case)
    b, residual = reconstruct(a, method)
    r = dict(axes())['tilt']
    rotated = r @ b @ r.T
    observed = unpack(records['tilt'][9:])
    copied = audit.mirrored(rotated, rotated, method)
    summary = dict(energy=spread(raw[:, 0]), spin=spread(raw[:, 1]), rho=spread(raw[:, 2]),
                   efg=spread(v), trace=spread(np.trace(a, axis1=1, axis2=2))/3,
                   permutation=maximum(axis_span), tilt=maximum(a[-1]-a[0]),
                   eigenvalues=maximum(np.ptp(np.linalg.eigvalsh(a), axis=0)),
                   offdiag=maximum(np.triu(axis_span, 1)),
                   traceless_eigenvalues=maximum(np.ptp(np.linalg.eigvalsh(traceless), axis=0)),
                   within_group=residual, tilt_inferred=maximum(observed-copied),
                   tilt_symmetric=maximum(observed-(rotated+rotated.T)*.5))
    return summary


def orbital_rotation(mol, rotation):
    """Active rotation for real spherical s, p and d shells in PySCF order.

    Use the traceless Cartesian tensors of xy, yz, z^2, xz, x^2-y^2.
    This avoids an Euler-angle or active/passive convention for the AO map.
    """
    from scipy.linalg import block_diag
    rotation = np.asarray(rotation, dtype=float)
    if (rotation.shape != (3, 3) or not np.allclose(
            rotation.T @ rotation, np.eye(3), atol=1.e-12, rtol=0)
            or np.linalg.det(rotation) < 0.):
        raise ValueError('expected a proper rotation')
    x, y, z = np.eye(3)

    def off(a, b):
        return (np.outer(a, b)+np.outer(b, a))/np.sqrt(2.)

    tensors = np.stack([off(x, y), off(y, z), np.diag([-1., -1., 2.])/np.sqrt(6.),
                        off(x, z), np.diag([1., -1., 0.])/np.sqrt(2.)])
    d = np.einsum('iab,jab->ij', rotation.T @ tensors @ rotation, tensors)
    blocks = (np.eye(1), rotation, d)
    if mol.cart or any(mol.bas_angular(i) > 2 for i in range(mol.nbas)):
        raise ValueError('expected real spherical s, p, d orbitals')
    return block_diag(*(blocks[mol.bas_angular(i)] for i in range(mol.nbas)
                        for _ in range(mol.bas_nctr(i))))


def scf_tensors(system, case):
    """Converge each orientation independently. Retain the full nonsymmetric A."""
    method, order, _ = iron.ref._options(case)
    data = {}
    for key, r in axes():
        mf = iron.molecular_scf(case, *model(system, key))
        if key == 'xyz':
            ref = mf
        u = orbital_rotation(ref.mol, r)
        overlap = mf.get_ovlp()
        np.testing.assert_allclose(u.T @ overlap @ u, ref.get_ovlp(), atol=1.e-11, rtol=0)
        score = min(np.linalg.svd((u @ c[:, occ > 0]).T @ overlap @ cr[:, occ_r > 0],
                                  compute_uv=False)[-1]
                    for c, occ, cr, occ_r in zip(ref.mo_coeff, ref.mo_occ, mf.mo_coeff, mf.mo_occ))
        da, db = mf.make_rdm1()
        direct, alt, _ = audit.tensors(mf.with_x2c, order, da-db)
        direct, alt = direct/mf.mol.spin, alt/mf.mol.spin
        mirrored = audit.mirrored(direct, alt, method)
        # Predict the permutation mean in the original frame without
        # fitting the molecular results. Every orientation selects either
        # ab or ba, and every unordered pair occurs equally often.
        predicted = direct
        if method.startswith('dkh'):
            predicted = alt+np.eye(3)*np.trace(direct-alt)/3
        v, = iron.efg_hfc.efg(mf, [0])
        data[key] = dict(energy=mf.e_tot, spin=mf.spin_square()[0], overlap=score,
                         rho=v['rho0'], v=v['V'], direct=direct, mirror=mirrored,
                         predicted=predicted)
    return data


def compare(case, records, data):
    """Compare the direct tensor, the axis-selection prediction and the axis mean."""
    rows = [data[k] for k, _ in axes()]
    target = np.array([records[k] for k, _ in axes()])
    differences = {k: maximum(np.array([r[k] for r in rows])-target[:, i])
                   for i, k in enumerate(('energy', 'spin'))}
    score = float(min(r['overlap'] for r in rows))
    if (not all(np.isfinite(x).all() for row in rows for x in row.values())
            or score < .999999 or differences['energy'] > 1.e-7 or differences['spin'] > 1.e-5):
        raise ValueError(f'check SCF states at {case}')
    direct = back_transform({k: v['direct'] for k, v in data.items()})
    mirror = back_transform({k: v['mirror'] for k, v in data.items()})
    field = back_transform({k: v['v'] for k, v in data.items()})
    a = back_transform({k: unpack(r[9:]) for k, r in records.items()})
    method, *_ = iron.ref._options(case)
    inferred, _ = reconstruct(a, method)
    mean = a[:6].mean(axis=0)
    pred = rows[0]['predicted']
    sym = .5*(direct[0]+direct[0].T)
    result = dict(**differences, min_overlap=score, efg_rotation=spread(field),
                  full_rotation=spread(direct), mirror=maximum(a-mirror),
                  mean_vs_symmetric=maximum(mean-sym),
                  mean_vs_prediction=maximum(mean-(pred+pred.T)*.5),
                  inferred_vs_prediction=maximum(inferred-pred),
                  predicted_span=maximum(np.ptp(mirror[:6], axis=0)))
    # The production electric operator uses the method's default order.
    # In the reduced-order HFC controls compare only internal EFG covariance.
    if case in iron.CASES['iron']:
        result.update(rho=maximum(np.array([r['rho'] for r in rows])-target[:, 2]),
                      efg=maximum(np.stack([r['v'][TRI] for r in rows])-target[:, 3:9]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=tuple(MOLECULES))
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--scf', action='store_true')
    args = parser.parse_args()
    if args.collect:
        collect(args.system, args.collect, args.orca, args.archive or ARCHIVES[args.system])
        return
    if args.orca:
        parser.error('--orca requires a new --collect directory')
    rows = load(args.system, args.archive)
    for case in ([args.case] if args.case else CASES):
        result = dict(orca=independent(case, rows[case]))
        if args.scf:
            result['check'] = compare(case, rows[case], scf_tensors(args.system, case))
        print(case, json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
