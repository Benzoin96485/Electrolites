"""Reoptimize UHF, spin-conserving CIS and RI pair energies for derivative checks."""
import argparse
from functools import partial
import json

import numpy as np
from pyscf import gto, scf
from pyscf.mp import dfump2

from .cis_d_grad import AUXBASIS, validate
from .triplet_grad import _polish
from .ucis_d import CASES as MOLECULES, SCALING
from electrolites import cis_d, ucis_d_grad
from electrolites._population import host

CASES = ('nh2-full-1-full', 'nh2-full-3-scs', 'ch2-full-2-full', 'ch2-full-3-scs',
         'nh2-frozen-2-scs', 'ch2-core-1-full', 'nh2-virtual-3-full',
         'nh2-both-1-scs', 'ch2-mask-2-scs', 'nh2-alpha-1-full', 'nh2-beta-2-scs')


def molecule(name, basis):
    if name == 'dimer':
        mult, atoms = MOLECULES['nh2']
        atoms += '\nO -.36 1.88 2.24\nH .25 2.51 2.64\nH -.31 1.03 2.69'
    else:
        mult, atoms = MOLECULES[name]
    return gto.M(atom=atoms, spin=mult-1, basis=basis, verbose=0)


def selection(mol, window):
    """Include unequal and permuted spin windows, and one-spin masks."""
    oa, ob = mol.nelec
    na, nb = mol.nao-oa, mol.nao-ob
    if window == 'full':
        return {}
    if window == 'frozen':
        return dict(occupied=(range(1, oa), range(1, ob)))
    if window == 'core':
        return dict(occupied=([0], [0]))
    if window == 'virtual':
        return dict(virtual=([oa+1, oa], [ob+2, ob, ob+1]))
    if window == 'both':
        return dict(occupied=([oa-1, oa-3, oa-2], [ob-1, ob-2]),
                    virtual=([oa+1, oa], [ob+2, ob, ob+1]))
    if window == 'mask':
        a, b = np.indices((oa, na)).sum(axis=0), np.indices((ob, nb)).sum(axis=0)
        return dict(pair_mask=(a % 3 != 0, b % 4 != 1))
    if window == 'alpha':
        return dict(pair_mask=(None, np.zeros((ob, nb), dtype=bool)))
    if window == 'beta':
        return dict(pair_mask=(np.zeros((oa, na), dtype=bool), None))
    raise ValueError('unknown UHF window')


def solve(mol, window='full', gpu=False, solver='dense', perturbation=None):
    mf, xp = scf.UHF(mol), np
    if gpu:
        import cupy as xp
        mf = mf.to_gpu()
    if perturbation is not None:
        h = xp.asarray(mf.get_hcore())+xp.asarray(perturbation)
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('UHF failed')
    _polish(mf)
    td = mf.TDA().set(nstates=3, conv_tol=1.e-10, lindep=1.e-18, max_cycle=150)
    return cis_d.solve_window(td, solver=solver, **selection(mol, window))


def _mp2(td, auxbasis):
    """Independent PySCF DF-UMP2 energy in the retained orbital lists."""
    ref = scf.UHF(td.mol)
    mf = td._scf
    ref.mo_coeff, ref.mo_energy = host(mf.mo_coeff), host(mf.mo_energy)
    ref.mo_occ, ref.e_tot, ref.converged = host(mf.mo_occ), float(mf.e_tot), True
    omit = [sorted(set(range(td.mol.nao))-set(i+a)) for i, a in zip(td.occupied, td.virtual)]
    mp = dfump2.DFUMP2(ref, frozen=omit if any(omit) else None)
    mp.with_df.auxbasis = auxbasis
    e, _ = dfump2.kernel(mp, with_t2=False)
    return np.array([e.e_corr_ss, e.e_corr_os])


def energies(td, index, scale, auxbasis=AUXBASIS, determinant=False):
    uhf, mp2 = float(td._scf.e_tot), _mp2(td, auxbasis) @ scale[:2]
    if determinant:
        from .td_window_fci import determinants
        cis = float(td.e[index])
        delta = np.asarray(determinants(td, index, auxbasis)) @ scale
    else:
        result = cis_d.analyze(td, auxbasis=auxbasis, scaling=scale)
        cis, delta = result['cis'][index], result['correction'][index]
    ground, excitation = uhf+mp2, cis+delta
    return np.array([ground+excitation, ground, excitation, uhf, mp2, cis, delta])


def _transitions(td):
    """Unnormalized AO matrices, retaining the phase between alpha and beta."""
    orbitals = [(host(c)[:, i], host(c)[:, a])
                for c, i, a in zip(td._scf.mo_coeff, td.occupied, td.virtual)]

    def channels(pair):
        return np.stack([o @ host(x) @ v.T for (o, v), x in zip(orbitals, pair)])

    x = np.stack([channels(a) for a, _ in td.xy])
    y = None if np.isscalar(td.xy[0][1][0]) else np.stack([channels(b) for _, b in td.xy])
    return td, x, y


def _match(center, state, moved):
    td, x, y = center
    other, xx, yy = moved
    s = gto.intor_cross('int1e_ovlp', td.mol, other.mol)

    def overlap(a, b):
        return np.einsum('sij,rsij->r', s.T @ a[state-1] @ s, b)

    scores = abs(overlap(x, xx) - (0. if y is None else overlap(y, yy)))
    k = int(scores.argmax())
    if scores[k] < .99 or np.any(np.delete(scores, k) > .5) or not host(other.converged)[k]:
        raise ValueError(f'unresolved spin-conserving root, overlaps {scores}')
    return k, float(scores[k])


def check(case, *, basis='6-31g', auxbasis=AUXBASIS, step=.0005, gpu=False, all_axes=False,
          solver='dense', block_size=2, determinant=False):
    name, window, state, tag = case.split('-')
    scale = SCALING[tag]
    if determinant and (gpu or basis.lower() != 'sto-3g' or name not in ('nh2', 'ch2', 'water')):
        raise ValueError('use the determinant control for small CPU STO-3G cases')
    mol = molecule(name, basis)
    build = partial(solve, window=window, gpu=gpu, solver=solver)
    td = build(mol)
    out = ucis_d_grad.analyze(td, int(state), auxbasis=auxbasis, scaling=scale,
                              block_size=block_size, decompose=True)
    evaluator = partial(energies, scale=scale, auxbasis=auxbasis, determinant=determinant)
    return validate(td, out, build, evaluator, case=case, step=step, all_axes=all_axes,
                    expand=_transitions, match=_match)


def parent_probe(native, expected):
    """Change only the CPHF solve in a small native PySCF UHF CIS gradient."""
    from unittest.mock import patch
    from pyscf import lib
    krylov = lib.krylov
    rows = {}
    for method in ('default', 'tight', 'dense'):
        def solve_cphf(op, rhs, **opts):
            if method == 'dense':
                # PySCF's TDUHF response accepts one vector per call.
                eye = np.eye(rhs.shape[-1])
                matrix = eye+np.vstack([op(a[None]) for a in eye])
                x = np.linalg.solve(matrix.T, rhs.T).T
            else:
                if method == 'tight':
                    opts['lindep'] = 1.e-24
                x = krylov(op, rhs, **opts)
            rows[method] = dict(residual=float(abs(rhs-x-op(x)).max()))
            return x

        with patch.object(lib, 'krylov', solve_cphf):
            worker = native.nuc_grad_method().set(cphf_conv_tol=1.e-11, cphf_max_cycle=80)
            g = worker.kernel(state=1)
        rows[method]['error'] = float(abs(g-expected).max())
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-probe', action='store_true', help='Check the native UHF CIS CPHF solve')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--all', action='store_true', help='All Cartesian axes and fields')
    parser.add_argument('--determinant', action='store_true', help='Project onto explicit determinants')
    parser.add_argument('--solver', choices=('dense', 'iterative', 'auto'), default='dense')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--step', type=float, default=.0005)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    if args.parent_probe:
        from .ucis_d import dense
        for name in args.cases or ('nh2', 'ch2'):
            td = solve(molecule(name, args.basis))
            result = ucis_d_grad.analyze(td, 1, auxbasis=AUXBASIS, decompose=True)
            bare = result['parts']['uhf']['gradient']+result['parts']['cis']['gradient']
            print(json.dumps(dict(name=name, **parent_probe(dense(td._scf, 3), bare))))
        raise SystemExit
    for name in args.cases or CASES:
        row = check(name, basis=args.basis, step=args.step, gpu=args.gpu, all_axes=args.all,
                    solver=args.solver, determinant=args.determinant)
        print(json.dumps(row, allow_nan=False), flush=True)
