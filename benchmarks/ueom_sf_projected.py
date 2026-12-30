"""Validate all ordered SF derivative elements via displaced PySCF right actions.

Unlike the archived energy comparisons, this control uses the center left
and right subspaces from the analytic calculation. At every displaced
geometry it recomputes the orbitals, CC reference and Jacobian action.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.cc import eom_uccsd

from benchmarks import ueom_sf_degenerate as bench


def transport(vector, nmo, nocc, occupied, virtual):
    """Induce MO rotations on all singles and antisymmetric doubles sectors."""
    singles, doubles = eom_uccsd.vector_to_amplitudes_eomsf(vector, nmo, nocc)
    one = tuple(occupied[i] @ a @ virtual[1-i].T for i, a in enumerate(singles))
    labels = ((1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 1, 1), (1, 1, 0, 1))
    two = tuple(np.einsum('ki,lj,ca,db,ijab->klcd', occupied[i], occupied[j],
                          virtual[a], virtual[b], t, optimize=True)
                for (i, j, a, b), t in zip(labels, doubles))
    return eom_uccsd.amplitudes_to_vector_eomsf(one, two)


def _align(mc, center, coeff):
    """Closest orthogonal map into the displaced active orbitals within each block."""
    s = gto.intor_cross('int1e_ovlp', mc.mol, center)
    occupied, virtual = [], []
    for k, mask in enumerate(mc.get_frozen_mask()):
        cross = mc.mo_coeff[k][:, mask].T @ s @ coeff[k][:, mask]
        n = mc.nocc[k]
        for block, rotations in ((cross[:n, :n], occupied), (cross[n:, n:], virtual)):
            u, singular, vh = np.linalg.svd(block)
            if singular[-1] < .999:
                raise RuntimeError('check occupied and virtual spaces at the displacement')
            rotations.append(u @ vh)
    return occupied, virtual


def _bilinear(task):
    case, initial, coeff, right, left, kind, i, step = task
    center = bench.molecule(case)
    mol = center.copy()
    potential = None
    if kind == 'gradient':
        xyz = center.atom_coords()+step*bench.directions(center)[i]
        mol.set_geom_(xyz, unit='Bohr')
    else:
        potential = step*bench.probes(center)[i]
    mc, eris = bench.reference(case, mol, initial, potential)
    maps = _align(mc, center, coeff)
    eom = eom_uccsd.EOMEESpinFlip(mc)
    h = eom.make_imds(eris)
    rows = np.stack([transport(v, mc.nmo, mc.nocc, *maps) for v in np.vstack((right, left))])
    r, ell = np.split(rows, 2)
    assert_allclose(ell @ r.T, np.eye(len(r)), atol=2.e-10, rtol=0)
    jr = np.column_stack([eom.matvec(v, h) for v in r])
    return np.eye(len(r))*mc.e_tot + ell @ jr


def compare(case, coeff, result, pool=None):
    mol = bench.molecule(case)
    dm = bench._hf(case, mol).make_rdm1()
    operators = bench._observables(mol, coeff, result.dm1_matrix, result.gradient_matrix)
    errors = {}
    for kind, blocks, step in zip(('gradient', 'density'), operators, bench.STEPS):
        tasks = [(case, dm, coeff, result.right, result.left, kind, i, step*k)
                 for i in range(len(blocks)) for k in bench.SHIFTS]
        rows = list(map(_bilinear, tasks) if pool is None else pool.map(_bilinear, tasks))
        estimates = bench._estimates(np.asarray(rows).reshape(len(blocks), 4, *blocks.shape[1:]),
                                     step)
        errors[kind] = np.max(abs(estimates-blocks), axis=(1, 2, 3)).tolist()
    return errors


def main():
    import cupy as cp
    from electrolites import ueom_sf_degenerate as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=bench.PROJECTED)
    parser.add_argument('--delta-ms', type=int, choices=(-1, 1), default=-1)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--nroots', type=int, help='use the specified Davidson window')
    parser.add_argument('--profile', action='store_true', help='time analytic steps only')
    args = parser.parse_args()
    sectors = dict(bench.PROJECTED[args.case][3])
    if args.delta_ms not in sectors:
        parser.error('sector not covered by this control')
    ids = sectors[args.delta_ms]
    # Recompute in an intentionally nonorthogonal basis to expose transposed
    # bra and ket labels even when the usual symmetry basis hides them.
    basis = np.eye(len(ids))
    basis[0, :2] = [1.6, -.45]
    count = args.nroots
    if count is None and args.case == 'ch3_dz':
        count = 5
    if count is not None and count < ids[-1]+2:
        parser.error('include at least one root above the target cluster')
    cp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    cc = bench.device(args.case)
    cp.cuda.get_current_stream().synchronize()
    reference = perf_counter()
    if count is None:
        result = sf.kernel(cc, ids, delta_ms=args.delta_ms, basis=basis)
        pairs = None
    else:
        p = cc.eomsf_pairs(count, delta_ms=args.delta_ms)
        cp.cuda.get_current_stream().synchronize()
        pairs = perf_counter()
        result = sf.from_pairs(cc, p, ids, delta_ms=args.delta_ms, basis=basis)
    cp.cuda.get_current_stream().synchronize()
    end = perf_counter()
    print(json.dumps(dict(dimension=result.dimension, roots=result.nsearched,
                          energy=result.energy, gap=result.gap,
                          max_error=float(np.max(abs(result.density_error))),
                          reference_s=reference-start, total_s=end-start,
                          pairs_s=None if pairs is None else pairs-reference,
                          response_s=end-(pairs or reference)), allow_nan=False), flush=True)
    if args.profile:
        return
    if args.jobs > 1:
        from multiprocessing import get_context

        with get_context('spawn').Pool(args.jobs) as pool:
            errors = compare(args.case, np.asarray(cc.mo_coeff), result, pool)
    else:
        errors = compare(args.case, np.asarray(cc.mo_coeff), result)
    print(json.dumps(errors, allow_nan=False))
    assert max(x[-1] for x in errors.values()) < 2.e-7


if __name__ == '__main__':
    main()
