"""Reoptimize RHF, CIS, RI-CIS(D) and an independent PySCF DF-MP2 at each point."""
import argparse
from functools import partial
import json

import numpy as np
from pyscf import gto, scf
from pyscf.mp import dfmp2

from .cis_d import DATA
from .td_window_grad import ATOMS, TRIMER, _for_matching, solve
from .triplet_fd import _match
from electrolites import cis_d, cis_d_grad
from electrolites._population import host

CASES = ('full-s1-full', 'full-t1-full', 'frozen-s2-scs', 'core-t1-full',
         'virtual-s1-scs', 'both-t2-scs', 'mask-s1-full', 'mask-t2-scs')
LARGE = ('frozen-s1-full', 'frozen-t1-scs')
AUXBASIS = 'def2-svp-ri'
SCALES = DATA['scaling']
ORDER = ('total', 'ground', 'excitation')


def _mp2(td, auxbasis):
    """Independent PySCF MP2 kernel, also on copies of GPU-optimized orbitals."""
    mf = td._scf
    if not isinstance(mf.mo_coeff, np.ndarray):
        ref = scf.RHF(td.mol)
        ref.mo_coeff, ref.mo_energy = host(mf.mo_coeff), host(mf.mo_energy)
        ref.mo_occ, ref.e_tot, ref.converged = host(mf.mo_occ), float(mf.e_tot), True
        mf = ref
    active = set(td.occupied+td.virtual)
    omit = [i for i in range(mf.mol.nao) if i not in active]
    mp = dfmp2.DFMP2(mf, frozen=omit or None)
    mp.with_df.auxbasis = auxbasis
    e, _ = dfmp2.kernel(mp, with_t2=False)
    return np.array([e.e_corr_ss, e.e_corr_os])


def energies(td, index, scale, auxbasis=AUXBASIS, parts=False):
    result = cis_d.analyze(td, auxbasis=auxbasis, scaling=scale)
    rhf, mp2 = float(td._scf.e_tot), _mp2(td, auxbasis) @ scale[:2]
    ground = rhf+mp2
    excitation = result['excitation'][index]
    values = [ground+excitation, ground, excitation]
    if parts:
        values.extend([rhf, mp2, result['cis'][index], result['correction'][index]])
    return np.array(values)


def _properties(result, key):
    third = 'difference' if key == 'density' else 'excitation_'+key
    values = [result[k] for k in (key, 'ground_'+key, third)]
    if 'parts' in result:
        values.extend(result['parts'][name][key] for name in result['parts'])
    return np.array([host(x) for x in values])


def _directions(mol, result, all_axes, step):
    rng = np.random.default_rng(6563)
    count = mol.natm*3
    if all_axes:
        directions = np.eye(count)
    else:
        d = rng.normal(size=count)
        directions = [d/np.linalg.norm(d)]
    g = _properties(result, 'gradient')
    for i, direction in enumerate(directions):
        name = f'{i//3}{"xyz"[i%3]}' if all_axes else 'direction'
        yield name, step, direction.reshape(-1, 3), None, 0., g.reshape(len(g), -1) @ direction
    pos = mol.intor_symmetric('int1e_r', comp=3)
    for i in (range(3) if all_axes else [2]):
        nuclear = mol.atom_charges() @ mol.atom_coords()[:, i]
        dip = _properties(result, 'dipole')[:, i]
        yield 'field_'+'xyz'[i], step/10, None, -pos[i], nuclear, dip
    op = rng.normal(size=(mol.nao, mol.nao))
    op = (op+op.T)*.5
    op /= np.linalg.norm(op)
    dm = _properties(result, 'density')
    total = dm.sum(axis=1) if dm.ndim == 4 else dm
    target = np.einsum('rij,ij->r', total, op)
    yield 'symmetric', step/10, None, op, 0., target
    if dm.ndim == 4:
        spin = np.stack([op, -op])
        target = np.einsum('rsij,sij->r', dm, spin)
        yield 'spin', step/10, None, spin, 0., target


def check(case, *, basis='6-31g', auxbasis=AUXBASIS, step=.0005, gpu=False, all_axes=False,
          atom=ATOMS['water'], solver='dense', block_size=2, parts=False):
    window, target, tag = case.split('-')
    state = int(target[1:])
    scale = SCALES[tag]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    window = (0, -1, -1, -1) if window == 'full' else window
    build = partial(solve, method='hf', singlet=target[0] == 's', tda=True, window=window,
                    gpu=gpu, solver=solver)
    td = build(mol)
    result = cis_d_grad.analyze(td, state, auxbasis=auxbasis, scaling=scale, block_size=block_size,
                                decompose=parts)
    evaluator = partial(energies, scale=scale, auxbasis=auxbasis, parts=parts)
    return validate(td, result, build, evaluator, case=case, step=step, all_axes=all_axes)


def validate(td, result, build, evaluator, *, case, step, all_axes,
             expand=_for_matching, match=_match, directions=None):
    """Rebuild all orbitals and response vectors for each displaced energy."""
    state, mol = result['state'], td.mol
    parts = tuple(result.get('parts', {}))
    center = evaluator(td, state-1)
    ref = expand(td)
    rows = []
    for name, h, d, op, nuclear, predicted in _directions(mol, result, all_axes, step):
        if directions is not None and name not in directions:
            continue
        values, indices, scores = [], [], []
        for shift in (-h, -.5*h, .5*h, h):
            if op is None:
                xyz = mol.atom_coords()+shift*d
                shifted = build(mol.set_geom_(xyz, unit='Bohr', inplace=False))
            else:
                shifted = build(mol, perturbation=shift*op)
            idx, overlap = match(ref, state, expand(shifted))
            e = evaluator(shifted, idx)
            e[:2] += shift*nuclear
            if parts:
                e[3] += shift*nuclear
            values.append(e)
            scores.append(overlap)
            indices.append(idx+1)
        slopes = [(values[-1]-values[0])/(2*h), (values[2]-values[1])/h]
        numerical = (4*slopes[1]-slopes[0])/3
        rows.append(dict(direction=name, step=h, roots=indices, min_overlap=min(scores),
                         values=np.array(values).tolist(), slopes=np.array(slopes).tolist(),
                         analytic=predicted.tolist(), numerical=numerical.tolist(),
                         errors=(predicted-numerical).tolist()))
    if directions is not None and (not rows or len(rows) != len(set(directions))):
        raise ValueError('check requested probe names')
    expected = [result[k] for k in ('energy', 'ground_energy', 'excitation')]
    if parts:
        expected.extend(result['parts'][k]['energy'] for k in parts)
    out = {k: v for k, v in result.items() if isinstance(v, (float, int, str, bool))}
    return dict(**out, case=case, basis=mol.basis, order=ORDER+parts, checks=rows,
                energy_errors=(expected-center).tolist(),
                translation=float(abs(result['gradient'].sum(axis=0)).max()),
                gradient=result['gradient'].tolist(), dipole=result['dipole'].tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--all', action='store_true', help='All nuclear axes and fields')
    parser.add_argument('--parts', action='store_true', help='Check all four additive contributions')
    system = parser.add_mutually_exclusive_group()
    system.add_argument('--h2co', action='store_true', help='Use formaldehyde from the ORCA deck')
    system.add_argument('--trimer', action='store_true', help='Use the asymmetric water trimer')
    parser.add_argument('--step', type=float, default=.0005)
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--auxbasis', default=AUXBASIS)
    parser.add_argument('--block-size', type=int, default=2)
    parser.add_argument('--solver', choices=['auto', 'dense', 'iterative'], default='dense')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    atom = TRIMER if args.trimer else ATOMS['water']
    if args.h2co:
        atom = DATA['cases']['h2co']['input'].split('* xyz 0 1\n')[1].split('\n*')[0]
    for name in args.cases or (LARGE if args.trimer else CASES):
        row = check(name, basis=args.basis, auxbasis=args.auxbasis, step=args.step, gpu=args.gpu,
                    all_axes=args.all, solver=args.solver, block_size=args.block_size, atom=atom,
                    parts=args.parts)
        print(json.dumps(row, allow_nan=False), flush=True)
