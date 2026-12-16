"""Run small ROHF metal aqua and fluoride complexes on fixed, asymmetric geometries.

These are numerical derivative tests with specified spin and basis. They
do not assign a ground state or assess the quality of a basis set.
"""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf
from pyscf.soscf.newton_ah import gen_g_hop_rohf
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, gmres

from benchmarks.dlpno_open_alkyl import check_derivative, run
from benchmarks.dlpno_open_local import signature
from benchmarks.dlpno_open_spatial import displacement
from benchmarks.dlpno_open_triples import _local, _solve, native

WATER = 'O 2.03 .12 .07; H 2.652 .816 -.186; H 2.556 -.667 .234'
SECOND = 'O -1.917 .651 -.255; H -2.485 1.094 .39; H -2.402 .396 -1.055'
CASES = {
    'mn1': ('Mn 0 0 0; '+WATER, 5, '3-21g'),
    'cu2': ('Cu 0 0 0; '+WATER+'; '+SECOND, 1, 'sto-3g'),
}


def four_coordinate(metal, fluorides):
    """Distorted tetrahedral Mn or nearly square-planar Cu with four ligands."""
    if metal == 'Mn':
        axes = [[1, 1.03, 1.09], [1, -.92, -1.04], [-1, 1., -1.05], [-.97, -1.095, 1.]]
        radii = [2.137, 2.179, 2.21, 2.154]
    else:
        axes = [[1, .05, .035], [-.08, 1, -.05], [-1, .023, .11], [.025, -1, -.062]]
        radii = [1.971, 2.012, 1.952, 2.035]
    coords = [(metal, [0., 0., 0.])]
    for k, (r, axis, phi) in enumerate(zip(radii, axes, [23., -41., 57., 15.])):
        unit = np.asarray(axis)/np.linalg.norm(axis)
        if fluorides == 4 or (fluorides == 2 and k in (0, 2)):
            coords.append(('F', (r-.17)*unit))
            continue
        oxygen = r*unit
        a = np.cross(unit, [0., 0., 1.])
        a /= np.linalg.norm(a)
        angle = np.deg2rad(phi)
        t = np.cos(angle)*a + np.sin(angle)*np.cross(unit, a)
        coords.extend([('O', oxygen), ('H', oxygen+.586*unit+.757*t),
                       ('H', oxygen+.586*unit-.757*t)])
    return '; '.join(e+' '+' '.join(f'{x:.12f}' for x in p) for e, p in coords)


CHARGE = {}
for metal, spin in [('Mn', 5), ('Cu', 1)]:
    for suffix, count in [('4', 0), ('2f2', 2), ('4f', 4)]:
        key = metal.lower()+suffix
        CHARGE[key] = 2-count
        CASES[key] = (four_coordinate(metal, count), spin, 'sto-3g')


def reference(mol, *, guess='minao', second_order=False):
    """Refine a nearly converged ROHF determinant, then rerun PySCF SCF."""
    mf = scf.ROHF(mol).set(max_cycle=130, conv_tol=1.e-13, conv_tol_grad=1.e-10, init_guess=guess)
    if second_order:
        # Diagonalization can reorder open and virtual orbitals on the
        # hydrated Mn models. Optimize the three subspaces directly.
        opt = mf.newton().set(max_cycle=80, conv_tol_grad=1.e-9)
        opt.kernel()
        c, occ = opt.mo_coeff, opt.mo_occ
    else:
        mf.kernel()
        c, occ = mf.mo_coeff, mf.mo_occ
    if np.any(np.diff(occ) > 0):
        raise RuntimeError('Expected doubly occupied, singly occupied and virtual blocks')
    if second_order or not mf.converged:
        # ROHF has one independent rotation per unequal-occupation pair.
        # Keep the wavefunction and all normal SCF convergence tests.
        for _ in range(30):
            g, hop, diagonal = gen_g_hop_rohf(mf, c, occ)
            if np.linalg.norm(g) < 2.e-12:
                break
            scale = 1/np.sqrt(np.maximum(abs(diagonal), 1.e-4))
            h = LinearOperator((len(g),)*2, matvec=lambda x: scale*hop(scale*x), dtype=float)
            x, status = gmres(h, -scale*g, rtol=1.e-9, atol=1.e-14, restart=100, maxiter=5)
            step = scale*x
            if status or not np.isfinite(step).all() or np.max(abs(step)) > .15:
                raise RuntimeError('ROHF Newton step failed or left the local basin')
            rotation = np.zeros((len(occ),)*2)
            rotation[occ[:, None] < occ[None, :]] = step
            c = c @ expm(rotation-rotation.T)
        else:
            raise RuntimeError('ROHF polishing did not reach stationarity')
        if second_order:
            opt = mf.newton().set(max_cycle=30, conv_tol=1.e-13, conv_tol_grad=1.e-10)
            opt.kernel(c, occ)
            mf = opt.undo_soscf()
        else:
            mf.kernel(dm0=mf.make_rdm1(c, occ))
    norm = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))
    if (not mf.converged or not np.isfinite(norm) or norm > 1.e-10
            or np.any(np.diff(mf.mo_occ) > 0)):
        raise RuntimeError(f'ROHF failed the occupation or gradient check, norm {norm}')
    if not mf.stability(return_status=True)[2]:
        raise RuntimeError('ROHF solution is internally unstable')
    return mf


def molecule(case, offset=0.):
    geometry, spin, basis = CASES[case]
    mol = gto.M(atom=geometry, basis=basis, charge=CHARGE.get(case, 2), spin=spin, verbose=0)
    if offset:
        xyz = mol.atom_coords()+offset*displacement(mol.natm, seed=472)
        mol.set_geom_(xyz, unit='Bohr')
    return mol


def mp2_selection(d):
    """The later CCSD PNO construction overwrites this first set of ranks."""
    return tuple((int(i), int(j), x.shape[1]) for (i, j), x in zip(d.pl.pairs, d.Xpno))


def parent(case, offset=0., *, screen=False, match=None):
    start = time.perf_counter()
    guess = {'mn4f': 'huckel', 'cu4': '1e'}.get(case, 'minao')
    second_order = case in ('mn4', 'mn2f2')
    mf = reference(molecule(case, offset), guess=guess, second_order=second_order)
    guarded = case in ('cu4', 'cu4f')
    history = 6 if case == 'mn1' else (48 if guarded else 24)
    d = _local(mf, ensure_minimum=True, MIN_TNOS=1, coupled_singles=case != 'mn1',
               DIIS_MAX_VECS=history, singles_floor=.05 if guarded else 0.)
    if screen:
        d.stop_after = 'mp2'
    build_pnos = d.lmp2_pnos

    def record_mp2():
        build_pnos()
        d._benchmark_mp2 = mp2_selection(d)
        if match is not None and d._benchmark_mp2 != match._benchmark_mp2:
            raise RuntimeError('MP2 pair selections or PNO ranks changed across a displacement')

    with patch.object(d, 'lmp2_pnos', record_mp2):
        _solve(d)
    return d, dict(wall=time.perf_counter()-start, energy=d.e, timings=d.timings,
                   iterations=getattr(d, 'ccsd_iterations', None), basis=mf.mol.basis, ncore=d.ncore,
                   charge=mf.mol.charge, spin=mf.mol.spin, init_guess=guess,
                   second_order=second_order, singles_floor=d.singles_floor,
                   diis_max_vecs=history, dipole_prescreen=d.dipole_prescreen_diagnostics,
                   scf_norm=np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)),
                   stable=True, localization=d.localization_info, job=os.getenv('SLURM_JOB_ID'))


def empty_tail(d):
    """A changed spatial subdivision is immaterial for a provably empty sum."""
    tree, info = d._dipole_tail_tree, d.dipole_tail_diagnostics
    return (tree.exclusions == frozenset(combinations(range(d.n), 2))
            and info['sources'] == d.n and info['exclusions'] == len(tree.exclusions)
            and info['topology_sha256'] == tree.signature
            and info['direct_pairs'] == info['far_cell_pairs'] == info['represented_pairs'] == 0
            and d.e['dipole'] == 0.)


def compare_branches(center, shifted):
    left, right = signature(center), signature(shifted)
    if (left[:-1] != right[:-1] or shifted._benchmark_mp2 != center._benchmark_mp2
            or shifted._benchmark_passes != center._benchmark_passes
            or (left[-1] != right[-1] and not (empty_tail(center) and empty_tail(shifted)))):
        raise RuntimeError('Discrete selections changed across a displacement')
    s = gto.intor_cross('int1e_ovlp', center.mol, shifted.mol)
    overlaps = np.diag(center.orb.C_lmo.T @ s @ shifted.orb.C_lmo)
    smallest = float(np.min(abs(overlaps)))
    if not np.isfinite(smallest) or smallest < .999:
        raise RuntimeError(f'Occupied orbitals changed branch, minimum overlap {smallest}')
    return smallest


def extended_reference(mf):
    """Small all-electron ROHF control using extended-precision reductions."""
    mol, fp = mf.mol, np.longdouble
    if mol.nao > 48 or mol.has_ecp() or getattr(mf, 'with_df', None):
        raise ValueError('The dense reference check requires a small all-electron HF calculation')
    if np.finfo(fp).nmant <= np.finfo(float).nmant:
        raise RuntimeError('This platform has no extended-precision long double')
    s = mf.get_ovlp().astype(fp)
    h = mf.get_hcore().astype(fp)
    z, xyz = mol.atom_charges().astype(fp), mol.atom_coords().astype(fp)
    nuc = sum(z[i]*z[j]/np.sqrt(np.sum((xyz[i]-xyz[j])**2))
              for i in range(len(z)) for j in range(i))

    def density(n):
        c = mf.mo_coeff[:, :n].astype(fp)
        eye = np.eye(n, dtype=fp)
        delta = eye-c.T@s@c
        if np.max(abs(delta)) >= 1.e-10:
            raise RuntimeError('Occupied orbitals are not orthonormal to roundoff')
        # Invert C.T S C within the same occupied span to O(delta**2).
        return c @ (eye+delta) @ c.T

    da, db = map(density, mol.nelec)
    total = da+db
    eri = mol.intor('int2e', aosym='s1').astype(fp)
    j = np.einsum('pqrs,pq,rs->', eri, total, total)
    k = sum(np.einsum('pqrs,pr,qs->', eri, t, t) for t in (da, db))
    return nuc+np.sum(h*total)+(j-k)*fp(.5)


def _displaced(case, d, h, audit):
    energies, overlaps, topology = [], [], [d._dipole_tail_tree.signature]
    extended = []
    for offset in (h, -h):
        shifted, _ = parent(case, offset, match=d)
        overlaps.append(compare_branches(d, shifted))
        topology.append(shifted._dipole_tail_tree.signature)
        energies.append(shifted.e)
        if audit:
            ref = extended_reference(shifted.mf)
            if abs(ref-shifted.e['ref']) > 1.e-10:
                raise RuntimeError('Independent ROHF reference energy failed')
            extended.append(ref)
        del shifted
    info = dict(min_lmo_overlap=min(overlaps), unchanged_mp2_pairs=len(d._benchmark_mp2),
                unchanged_passes=len(d._benchmark_passes),
                dipole_topologies=topology, empty_tail=empty_tail(d))
    return energies, extended, info


def finite_difference(case, d, gradient, audit=False):
    # On the 1e Cu aqua solution the (5,14) MP2 rank changes at -1e-4.
    h = {'mn1': 1.e-4, 'cu4': 7*1.e-5}.get(case, 2.e-4)
    direction = displacement(d.mol.natm, seed=472)
    energies, extended, info = _displaced(case, d, h, audit)
    result = check_derivative(gradient, direction, energies[0]['tot'], energies[1]['tot'], h)
    result.update(info)
    if audit:
        # Retain the ordinary total-energy check above. The half step
        # measures sensitivity to reference arithmetic independently.
        result['reference_audit'] = []
        for step in (h, h/2):
            if step != h:
                energies, extended, info = _displaced(case, d, step, True)
            plus, minus = energies
            direct = (plus['tot']-minus['tot'])/(2*step)
            ref_fd = (extended[0]-extended[1])/(2*step)
            corr_fd = (plus['corr']-minus['corr'])/(2*step)
            raw_error = result['analytical']-direct
            result['reference_audit'].append(dict(
                step=step, plus=plus, minus=minus, extended_ref=list(map(str, extended)),
                direct_error=raw_error, direct_passed=bool(abs(raw_error) <= 2.e-8),
                extended_error=float(result['analytical']-(ref_fd+corr_fd)), **info))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--screen', action='store_true', help='CPU ROHF, Boys and MP2 only')
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--audit-reference', action='store_true',
                        help='Also compare extended precision and half the displacement (two extra solves)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.screen and (args.fd or args.audit_reference):
        parser.error('--screen runs only the undisplaced CPU calculation')
    d, energy = parent(args.case, screen=args.screen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.screen:
        data = dict(case=args.case, level='mp2', pairs=len(d.pl),
                    strong=int(d.strong.sum()), energy=energy)
        args.output.write_text(json.dumps(data, default=native, indent=2, allow_nan=False)+'\n')
        return
    with patch.dict(os.environ, DLPNO_ADJOINT_CUDA_GRAPH='1',
                    DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB='1024'):
        data = run(args.case, d, energy, 1, args.output)
    if args.fd or args.audit_reference:
        data['fd'] = finite_difference(args.case, d, data['runs'][0]['gradient'], args.audit_reference)
        args.output.write_text(json.dumps(data, default=native, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
