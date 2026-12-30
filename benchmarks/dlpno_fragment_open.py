"""Check high-spin fragment MP2 against fully rebuilt displaced energies."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.optimize import linear_sum_assignment

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, STRESS, TAIL, TRIMER, topology
from electrolites.dlpno.reference_cpu import CPUUDLPNO, minimum_boys
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.setup import asnumpy, count_frozen_core


def problem(case):
    atoms = TRIMER.split(';')[:5]
    groups = [[0, 1], [2, 3], [4]]
    spin = 1
    opts = dict(STRESS, **CONVERGENCE, auxbasis='def2-svp-ri',
                T_CUT_ITER=0., LOCAL_CONVERGENCE=1e-12, F_CUT=1e-6)
    levels = {(0, 0): dict(T_CUT_PNO_MP2=1e-7), (1, 1): dict(T_CUT_PNO_MP2=1e-5),
              (0, 1): dict(T_CUT_PAIRS_MP2=.2), (0, 2): TAIL,
              (1, 2): dict(T_CUT_PNO_MP2=3e-6, T_CUT_DO=0., T_CUT_MKN=0.)}
    if case == 'triplet':
        atoms[4] = atoms[4].replace('H', 'Li')
        del atoms[3]
        groups, spin = [[0, 1], [2], [3]], 2
        levels.update({(0, 1): dict(T_CUT_PNO_MP2=1e-6), (1, 2): TAIL})
    elif case == 'nh2':
        atoms[4] = atoms[4].replace('H', 'N')
        atoms.extend(['H .2 .32 4.23', 'H -1.074 -.501 4.205'])
        groups[2] = [4, 5, 6]
    elif case != 'doublet':
        raise ValueError(case)
    mol = gto.M(atom=';'.join(atoms), spin=spin, basis='def2-svp', verbose=0)
    return mol, dict(opts, fragments=groups, pair_levels=levels)


def orbitals(mf, kind, opts, previous):
    if kind == 'rohf':
        c, nd, ns = asnumpy(mf.mo_coeff), mf.mol.nelec[1], mf.mol.spin
    else:
        c, nd, ns = qro(mf, qro_fock=opts['qro_fock'])
    nc = count_frozen_core(mf.mol) if opts.get('frozen_core', True) else 0
    if previous is not None:
        cross = gto.intor_cross('int1e_ovlp', mf.mol, previous.mol) @ previous.orb.C_lmo
    blocks = []
    for a, b in ((nc, nd), (nd, nd+ns)):
        if a == b:
            continue
        block = c[:, a:b]
        if previous is not None:
            seed = cross[:, a-nc:b-nc]
            u, _, vh = np.linalg.svd(block.T @ seed)
            block = block @ u @ vh
        if b-a > 1:
            block, _ = minimum_boys(mf.mol, block, adaptive_step=True)
        if previous is not None:
            overlaps = seed.T @ block
            i, j = linear_sum_assignment(-abs(overlaps))
            if np.min(abs(overlaps[i, j])) < .95:
                raise RuntimeError('Different open-shell localization minimum')
            block = block[:, j] * np.sign(overlaps[i, j])
        blocks.append(block)
    return np.hstack(blocks)


def solve(mol, opts, *, kind='rohf', driver='cpu', previous=None, singles=False, ccsd=False,
          triples=None):
    mf = (scf.ROHF if kind == 'rohf' else scf.UHF)(mol)
    if driver == 'gpu-scf':
        mf = mf.to_gpu()
    mf.run(conv_tol=5e-13, conv_tol_grad=2e-9, max_cycle=150)
    return from_scf(mf, opts, kind=kind, driver=driver, previous=previous,
                    singles=singles, ccsd=ccsd, triples=triples)


def from_scf(mf, opts, *, kind='rohf', driver='cpu', previous=None, singles=False, ccsd=False,
             triples=None):
    """Relocalize an independently converged ROHF/UHF parent, including in a field."""
    if singles and ccsd:
        raise ValueError('The separate singles correction belongs to standalone MP2')
    if triples and not ccsd:
        raise ValueError('Triples require the high-spin CCSD parent')
    if not mf.converged:
        raise RuntimeError(f'{kind} reference failed to converge')
    cl = orbitals(mf, kind, opts, previous)
    if driver in ('cpu', 'gpu-scf'):
        if singles:
            raise ValueError('Use the public GPU parent for global singles')
        engine = CPUUDLPNO
        if driver == 'gpu-scf':
            from electrolites.dlpno.uhf import UDLPNO
            engine = UDLPNO
        obj = engine(mf, reference=kind, triples=triples, c_lmo=cl, **opts)
        if not ccsd:
            obj.stop_after = 'mp2'
    elif driver == 'gpu':
        if ccsd:
            from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
            obj = DLPNO_CCSD_T(mf, triples=triples, uhf_stability=None, c_lmo=cl, **opts)
        else:
            from electrolites.dlpno_mp2 import DLPNO_MP2
            obj = DLPNO_MP2(mf, singles=singles, uhf_stability=None, c_lmo=cl, **opts)
    else:
        raise ValueError(driver)
    obj.kernel()
    return obj


def differences(obj, opts, direction, steps, *, collect=None, **settings):
    """Rebuild both energies and optionally collect other scalar observables."""
    solver = getattr(obj, 'solver', obj)
    signature = topology(solver)
    for h in steps:
        delta = []
        for sign in (1, -1):
            coords = solver.mol.atom_coords() + sign*h*direction
            mol = solver.mol.copy().set_geom_(coords, unit='Bohr')
            trial = solve(mol, opts, previous=solver, **settings)
            displaced = getattr(trial, 'solver', trial)
            branch = topology(displaced)
            changed = [k for k in branch if branch[k] != signature[k]]
            if changed:
                raise RuntimeError(f'At displacement {sign*h} selections changed {changed}')
            delta.append(trial.e if collect is None else collect(displaced))
        plus, minus = delta
        yield h, {k: float((plus[k]-v)/(2*h)) for k, v in minus.items()}


def check(case, kind, driver, qro_fock='average', singles=False, steps=(8e-4, 4e-4, 2e-4)):
    mol, opts = problem(case)
    opts.update(qro_fock=qro_fock)
    settings = dict(kind=kind, driver=driver, singles=singles)
    obj = solve(mol, opts, **settings)
    s = getattr(obj, 'solver', obj)
    signature = topology(s)
    dense = obj.nuc_grad_method(integral_backend='dense')
    g = dense.kernel()
    gpu = driver != 'cpu'
    local = obj.nuc_grad_method(integral_backend='local', ri_backend='gpu' if gpu else 'cpu',
                                 backend='cupy' if gpu else 'numpy')
    gl = local.kernel()
    direction = np.random.default_rng(344).normal(size=g.shape)
    direction /= np.linalg.norm(direction)
    exact = float(np.sum(g*direction))
    errors = [dict(step=h, derivatives=d, total_error=d['tot']-exact)
              for h, d in differences(obj, opts, direction, steps, **settings)]
    return dict(case=case, kind=kind, driver=driver, qro_fock=qro_fock,
                singles=singles, ncore=s.ncore, nsomo=s.ns, energy=obj.e,
                labels=[int(x) for x in signature['labels']], ranks=signature['ranks'],
                spin_links=len(signature['links']), gradient=g.tolist(),
                fragments=dense.diagnostics['fragments'],
                max_local_difference=float(np.max(abs(g-gl))),
                translation=float(np.max(abs(g.sum(axis=0)))),
                torque=float(np.max(abs(np.cross(mol.atom_coords(), g).sum(axis=0)))),
                projected_derivative=exact, errors=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=('doublet', 'triplet', 'nh2'))
    p.add_argument('--kind', choices=('rohf', 'qro'), default='rohf')
    p.add_argument('--qro-fock', choices=('average', 'spin_blocks'), default='average')
    p.add_argument('--driver', choices=('cpu', 'gpu', 'gpu-scf'), default='cpu')
    p.add_argument('--singles', action='store_true')
    p.add_argument('--steps', nargs='+', type=float, default=(8e-4, 4e-4, 2e-4))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.kind == 'rohf' and args.qro_fock != 'average':
        p.error('--qro-fock spin_blocks requires --kind qro')
    if args.singles and args.driver != 'gpu':
        p.error('--singles requires --driver gpu')
    if not all(np.isfinite(h) and h > 0 for h in args.steps):
        p.error('--steps must be finite and strictly positive')
    result = check(args.case, args.kind, args.driver, args.qro_fock, args.singles, args.steps)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text+'\n')


if __name__ == '__main__':
    main()
