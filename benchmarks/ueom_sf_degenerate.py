"""Independent degenerate SF controls using PySCF right actions and two-electron CI.

No response or left amplitudes enter the reference stencil. Generate a
single archive using --cpu FILE. Compare on an A100 with --gpu FILE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from pyscf import df, gto, lib
from pyscf.cc import dfuccsd

from benchmarks import eom_degenerate as geometry
from benchmarks import ueom_sf_grad as base


# HF method, fitted SCF, frozen core, spin sectors and zero-based groups
METHYL = ((-1, (1, 2)), (1, (0, 1)))
CASES = {
    'h3': ('UHF', True, 0, ((-1, (0, 1)), (1, (0, 1)))),
    'ch3': ('UHF', False, 0, METHYL),
    'ch3_ro': ('ROHF', True, 1, METHYL),
    'ch4_df': ('UHF', True, 1, ((-1, (1, 2, 3)),)),
}
# The larger independent check applies a few right vectors per displaced
# Jacobian instead of constructing every column of a 7300-dimensional sector.
PROJECTED = {**CASES, 'ch3_dz': ('UHF', True, 1, ((-1, (2, 3)), (1, (0, 1))))}
SHIFTS = (-2, -1, 1, 2)
STEPS = (.0005, .0002)
ARCHIVE = Path(__file__).parent/'data/ueom_sf_degenerate_pyscf.json'


def molecule(case):
    if case == 'h3':
        phi = np.arange(3)*2*np.pi/3
        xyz = .702*np.array([np.cos(phi), np.sin(phi), np.zeros(3)]).T
        return gto.M(atom=[('H', x) for x in xyz], basis='sto-3g', charge=1, verbose=0)
    return geometry.geometry(case)


def _hf(case, mol, potential=None, initial=None):
    method, fit = PROJECTED[case][:2]
    return base.hf_reference(mol, method, fit, potential, initial)


def _auxiliary(case, mol):
    # For H3+ match *all* fitted integrals to enable a triplet CI control.
    return 'weigend' if case == 'h3' else df.make_auxbasis(mol, mp2fit=True)


def reference(case, mol, initial=None, potential=None):
    mf = _hf(case, mol, potential, initial)
    u = mf.to_uhf()
    u.get_hcore = mf.get_hcore
    mc = dfuccsd.UCCSD(u, frozen=PROJECTED[case][2])
    mc.with_df = df.DF(mol, auxbasis=_auxiliary(case, mol))
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1.e-13, 2.e-11, 200
    # At D3h the two equivalent H3+ amplitudes have just one independent
    # error component. Mixing several such vectors gives singular DIIS.
    mc.diis = False if case == 'h3' else base._AmplitudeDIIS(mc, incore=True)
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    if not mc.converged:
        raise RuntimeError('independent UCCSD did not converge')
    return mc, eris


def triplet_ci(mol, delta, potential=None):
    """All two-electron determinants of one spin in a symmetric AO basis."""
    from pyscf import scf

    if mol.nelectron != 2 or delta not in (-1, 1):
        raise ValueError('need two electrons of one spin')
    e, v = np.linalg.eigh(mol.intor_symmetric('int1e_ovlp'))
    c = (v*e**-.5) @ v.T
    h = scf.hf.get_hcore(mol)
    if potential is not None:
        h += potential if potential.ndim == 2 else potential[int(delta == -1)]
    h = c.T @ h @ c
    packed = np.vstack(list(df.DF(mol, auxbasis='weigend').loop()))
    b = c.T @ lib.unpack_tril(packed) @ c
    i, j = np.triu_indices(mol.nao, 1)
    eye = np.eye(mol.nao)

    def element(u, w):
        return (h[i[:, None], u]*eye[j[:, None], w] + eye[i[:, None], u]*h[j[:, None], w]
                + np.einsum('Pab,Pab->ab', b[:, i[:, None], u], b[:, j[:, None], w]))

    return element(i, j)-element(j, i)+np.eye(len(i))*mol.energy_nuc()


def directions(mol):
    # Two non-collinear perturbations, each general enough to split a triplet.
    rng = np.random.default_rng(375)
    a = rng.normal(size=(2, mol.natm, 3))
    a -= a.mean(axis=1, keepdims=True)
    return a/np.linalg.norm(a, axis=(1, 2), keepdims=True)


def triangle_splitting(samples=12):
    """Test the H3+ plane using traceless stretches from geometry alone.

    Use antipodal points at both radii to cancel the even-order terms of
    each signed energy branch. Both spin sectors have the same CI gap.
    """
    mol = molecule('h3')
    xyz = mol.atom_coords()
    x, y, z = xyz.T
    axes = np.array([[x, -y, z], [y, x, z]]).transpose(0, 2, 1)/np.linalg.norm(xyz)
    angles = np.arange(samples)*np.pi/samples
    points = np.einsum('pa,aij->pij', np.array([np.cos(angles), np.sin(angles)]).T, axes)
    slopes = []
    for h in (.001, .0005):
        values = []
        for vec in points:
            gaps = []
            for k in (-h, h):
                mol.set_geom_(xyz+k*vec, unit='Bohr')
                e = np.linalg.eigvalsh(triplet_ci(mol, 1))
                gaps.append(e[1]-e[0])
            values.append(sum(gaps)/(2*h))
        slopes.append(np.array(values))
    return axes, (4*slopes[1]-slopes[0])/3


def probes(mol):
    # One spin-free and two spin-selective fields in the original AO basis.
    x, y, z, alpha, beta = base.fields(mol)
    return (x-.35*y+.21*z, alpha, beta)


def _sample(args):
    case, initial, kind, i, offset = args
    mol = molecule(case)
    potential = None
    if kind == 'gradient':
        xyz = mol.atom_coords()+offset*directions(mol)[i]
        mol.set_geom_(xyz, unit='Bohr')
    elif kind == 'density':
        potential = offset*probes(mol)[i]
    mc, eris = reference(case, mol, initial, potential)
    states, errors = [], []
    wanted = dict(CASES[case][3])
    for delta, _, matrix in base.sector_matrices(mc, eris):
        if delta not in wanted:
            continue
        w = np.linalg.eigvals(matrix)
        w = w[np.argsort(w.real)]
        ids = list(wanted[delta])
        group = w[ids]
        if np.max(abs(group.imag)) > 1.e-9:
            raise RuntimeError('complex energies in the reference cluster')
        if np.min(abs(np.delete(w, ids)[:, None]-group)) < 1.e-3:
            raise RuntimeError('displaced reference lost isolation')
        if not offset and np.ptp(group.real) > 1.e-9:
            raise RuntimeError('reference degeneracy lost')
        total = mc.e_tot+group.real
        if case == 'h3':
            ci = np.linalg.eigvalsh(triplet_ci(mol, delta, potential))
            errors.append(np.max(abs(ci-(mc.e_tot+w.real))))
        # Energy order reverses at negative displacement for ordered slopes.
        states.append(total[::-1] if offset < 0. else total)
    if list(wanted) != sorted(wanted):
        raise ValueError('order SF sectors by spin change')
    return [float(mc.e_tot), np.asarray(states), max(errors, default=0.)]


def cpu(case, pool=None):
    mol = molecule(case)
    dm = _hf(case, mol).make_rdm1()
    tasks = [(case, dm, 'center', 0, 0.)]
    for kind, ops, step in zip(('gradient', 'density'), (directions(mol), probes(mol)), STEPS):
        for i in range(len(ops)):
            tasks.extend((case, dm, kind, i, step*j) for j in SHIFTS)
    results = list(map(_sample, tasks) if pool is None else pool.map(_sample, tasks, chunksize=1))
    ref, center, _ = results[0]
    error = max(x[2] for x in results)
    if error > 5.e-10:
        raise RuntimeError(f'SF and CI energies differ by {error:g} Eh')
    g = len(directions(mol))
    rows = np.array([x[1] for x in results[1:]]).reshape(-1, 4, *center.shape)
    parent = np.array([x[0] for x in results[1:]]).reshape(-1, 4)
    return dict(case=case, steps=STEPS, energy=center.tolist(), reference=ref,
                shifts=SHIFTS, reference_stencils=parent.tolist(),
                gradient=rows[:g].tolist(), density=rows[g:].tolist(), ci_error=error)


def generate(path, pool=None):
    records = {}
    for case in CASES:
        records[case] = cpu(case, pool)
        print(case, records[case]['energy'], records[case]['ci_error'], flush=True)
    path.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')


def device(case):
    from electrolites.dfuccsd import DFUCCSD

    mol = molecule(case)
    mc = DFUCCSD(_hf(case, mol), frozen=PROJECTED[case][2], auxbasis=_auxiliary(case, mol))
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1.e-13, 1.e-11, 200
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('DFUCCSD did not converge')
    return mc


def _estimates(rows, step):
    """Two central differences plus their fourth-order extrapolation."""
    a, b, c, d = np.asarray(rows).swapaxes(0, 1)
    wide, fine = (d-a)/(4*step), (c-b)/(2*step)
    return np.stack((wide, fine, (4*fine-wide)/3))


def _observables(mol, coeff, dm, gradient):
    """Contract all ordered response blocks with geometry and field probes."""
    c = np.asarray(coeff)
    ao = c @ dm @ c.swapaxes(-1, -2)
    d = [np.sum(ao*op, axis=(-3, -2, -1)) for op in probes(mol)]
    g = np.einsum('kax,...ax->k...', directions(mol), gradient)
    return g, np.array(d)


def compare(mol, coeff, r, record):
    case = record['case']
    j = CASES[case][3].index((r.delta_ms, r.indices))
    assert tuple(record['shifts']) == SHIFTS and tuple(record['steps']) == STEPS
    center = np.array(record['energy'][j])
    assert_allclose(r.energy, center, atol=2.e-9, rtol=0)
    assert_allclose(r.reference_energy, record['reference'], atol=2.e-9, rtol=0)
    g, d = _observables(mol, coeff, r.dm1_matrix, r.gradient_matrix)
    parent = _observables(mol, coeff, r.reference_dm1, r.reference_gradient)
    ref = np.split(np.array(record['reference_stencils']), [len(g)])
    stats = dict(case=case, delta=r.delta_ms, dim=r.dimension, energy=r.energy,
                 center=float(np.max(abs(r.energy-center))),
                 translation=float(np.max(abs(r.gradient_matrix.sum(axis=2)))),
                 torque=float(np.max(abs(np.cross(mol.atom_coords(), r.gradient_matrix).sum(axis=2)))),
                 reconstruction=float(np.max(abs(r.density_error))))
    for i, (name, blocks) in enumerate((('gradient', g), ('density', d))):
        w = np.linalg.eigvals(blocks)
        assert np.max(abs(w.imag)) < 1.e-9
        slopes = np.sort(w.real, axis=1)
        if i == 0:
            for direction, expected in zip(directions(mol), slopes):
                assert_allclose(r.slopes(direction), expected, atol=1.e-10, rtol=0)
                deriv = r.branch_gradients(direction)
                assert_allclose(np.einsum('iat,at->i', deriv, direction), expected, atol=1.e-9)
        estimates = _estimates(np.asarray(record[name])[:, :, j], STEPS[i])
        stats[name] = np.max(abs(estimates-slopes), axis=(1, 2)).tolist()
        stats['parent_'+name] = float(np.max(abs(_estimates(ref[i], STEPS[i])[-1]-parent[i])))
    return stats


def gpu(case, record, *, reuse=False):
    from electrolites import ueom_sf_degenerate as sf

    mc = device(case)
    for delta, indices in CASES[case][3]:
        if reuse:
            p = mc.eomsf_pairs(indices[-1]+2, delta_ms=delta, conv_tol=1.e-12)
            r = sf.from_pairs(mc, p, indices, delta_ms=delta)
        else:
            r = sf.kernel(mc, indices, delta_ms=delta)
        stats = compare(mc.mol, mc.mo_coeff, r, record)
        print(json.dumps(stats, allow_nan=False), flush=True)
        assert stats['translation'] < 2.e-8 and stats['torque'] < 2.e-8
        assert stats['reconstruction'] < 2.e-8
        for kind in ('gradient', 'density'):
            assert stats[kind][-1] < 2.e-7
            assert stats['parent_'+kind] < 2.e-7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu', type=Path)
    mode.add_argument('--gpu', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    if args.cpu:
        if args.case or args.reuse:
            parser.error('--case and --reuse require --gpu')
        if args.jobs > 1:
            from multiprocessing import get_context
            with get_context('spawn').Pool(args.jobs) as pool:
                generate(args.cpu, pool)
        else:
            generate(args.cpu)
    else:
        records = json.loads(args.gpu.read_text())
        for case in ([args.case] if args.case else CASES):
            gpu(case, records[case], reuse=args.reuse)


if __name__ == '__main__':
    main()
