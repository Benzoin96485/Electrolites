"""Rebuild RHF multi-level DLPNO energies at displaced geometries.

No derivative information is passed to the displaced calculations. A
stationary localized solution is used only as the initial guess. Reject a
change of branch instead of reporting it as a gradient error.
"""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.optimize import linear_sum_assignment

from electrolites.dlpno.reference_cpu import CPUDLPNO, minimum_boys
from electrolites.dlpno.ref_rhf import RefDLPNO
from electrolites.dlpno.setup import contract_to_atoms, count_frozen_core, pivoted_cholesky


TRIMER = ('H 0 0 0; H .075 .103 .758; H .446 1.91 1.53; H 1.14 2.04 1.29; '
          'H -.192 -.54 3.74; H .195 -.36 4.35')
WATER_H2 = 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57; H .68 .41 2.34; H 1.34 .19 2.66'
HELIUM = 'He 0 0 0; H 1.08 .31 1.85; H 1.61 .09 2.3; H -.5 1.11 3.8; H -.75 .93 4.45'
DIMER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O .13 .05 2.9; H .8 .4 3.3; H -.8 .4 3.3'
CONVERGENCE = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150)
STRESS = dict(T_CUT_PRE=0., T_CUT_DO_IJ=0., T_CUT_PAIRS_MP2=0.,
              T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0., MIN_PNOS=1,
              T_CUT_PNO_MP2=3e-5, T_CUT_MKN=.008, T_CUT_DO=.013,
              T_CUT_MKN_PRE=.02, F_CUT=0.)
TAIL = dict(T_CUT_PRE=.1, T_CUT_DO_IJ=.5)
GROSS_MIX = {(0, 0): 'tight', (0, 1): 'tight', (0, 2): TAIL, (2, 2): 'hf'}
MIX = {(0, 0): dict(T_CUT_PNO_MP2=1e-7), (1, 1): dict(T_CUT_PNO_MP2=1e-5),
       (0, 1): dict(T_CUT_PNO_MP2=1e-9, T_CUT_MKN=0., T_CUT_DO=0.),
       (1, 2): dict(T_CUT_PAIRS_MP2=.2), (0, 2): TAIL, (2, 2): 'hf'}
CC_MIX = {(0, 0): dict(T_CUT_PNO=1e-5), (1, 1): dict(T_CUT_PNO=2e-4),
          (1, 2): dict(T_CUT_PAIRS=1., T_CUT_PNO=1e-5),
          (0, 1): dict(T_CUT_PNO=2e-6, T_CUT_PNO_MP2=1e-8,
                       T_CUT_DO=0., T_CUT_MKN=0.), (0, 2): TAIL}


def problem(case):
    if case in ('trimer', 'ccsd'):
        geom, groups = TRIMER, [[0, 1], [2, 3], [4, 5]]
        levels = CC_MIX if case == 'ccsd' else MIX
    elif case == 'gross':
        geom, groups, levels = TRIMER, [[0, 1], [2, 3], [4, 5]], GROSS_MIX
    elif case == 'helium':
        geom, groups, levels = HELIUM, [[0], [1, 2], [3, 4]], GROSS_MIX
    elif case == 'water_h2':
        geom, groups = WATER_H2, [[0, 1, 2], [3, 4]]
        levels = {(0, 0): dict(T_CUT_PNO_MP2=1e-6), (1, 1): 'hf',
                  (0, 1): dict(T_CUT_PNO_MP2=1e-8, T_CUT_DO=.04)}
    elif case == 'ccsd_water':
        geom, groups = WATER_H2, [[0, 1, 2], [3, 4]]
        levels = {(0, 0): 'loose', (0, 1): 'normal', (1, 1): 'tight'}
    elif case == 'dimer':
        geom, groups = DIMER, [[0, 1, 2], [3, 4, 5]]
        levels = {(0, 0): 'loose', (0, 1): 'tight', (1, 1): 'very_tight'}
    else:
        raise ValueError(case)
    mol = gto.M(atom=geom, basis='def2-svp', verbose=0)
    opts = {} if case in ('dimer', 'ccsd_water') else STRESS
    if case in ('gross', 'helium'):
        opts = dict(mp2_convention='gross_unordered', frozen_core=False)
    elif case == 'ccsd':
        opts = dict(STRESS, T_CUT_PAIRS=0., T_CUT_PNO=1e-3, T_CUT_TRACE=0.,
                    T_CUT_ENERGY=0., T_CUT_DO_UV=1e-7, T_CUT_PNO_MP2=1e-7,
                    T_CUT_PNO_DIAG_SCALE=1.)
    return mol, dict(auxbasis='def2-svp-ri', fragments=groups, pair_levels=levels,
                     **CONVERGENCE, **opts)


def solve(mol, opts, *, driver='cpu', reference=None, ccsd=False):
    mf = scf.RHF(mol).run(conv_tol=5e-13, conv_tol_grad=2e-9, max_cycle=100)
    return from_scf(mf, opts, driver=driver, reference=reference, ccsd=ccsd)


def from_scf(mf, opts, *, driver='cpu', reference=None, ccsd=False, triples=None):
    """Relocalize an independently converged RHF parent, including in a field."""
    mol = mf.mol
    if triples and not ccsd:
        raise ValueError('Triples require the CCSD parent')
    if not mf.converged:
        raise RuntimeError('RHF failed to converge')
    nc = count_frozen_core(mol) if opts.get('frozen_core', True) else 0
    c = mf.mo_coeff[:, nc:mol.nelectron//2]
    if reference is not None:
        cross = gto.intor_cross('int1e_ovlp', mol, reference.mol) @ reference.orb.C_lmo
        u, _, vh = np.linalg.svd(c.T @ cross)
        c = c @ u @ vh
    cl, _ = minimum_boys(mol, c, adaptive_step=True)
    if reference is not None:
        overlap = cross.T @ cl
        i, j = linear_sum_assignment(-abs(overlap))
        if np.min(abs(overlap[i, j])) < .95:
            raise RuntimeError('Different localization minimum')
        cl = cl[:, j]*np.sign(overlap[i, j])
    if driver in ('cpu', 'local_cpu'):
        cls = CPUDLPNO
        if driver == 'local_cpu':
            from electrolites.dlpno.local import LocalDLPNO
            cls = LocalDLPNO
        obj = cls(mf, triples=triples, c_lmo=cl, **opts)
        if not ccsd:
            obj.stop_after = 'mp2'
    elif driver in ('gpu', 'local_gpu'):
        if driver == 'local_gpu':
            opts = dict(opts, integral_backend='local')
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        from electrolites.dlpno_mp2 import DLPNO_MP2
        cls = DLPNO_CCSD_T if ccsd else DLPNO_MP2
        obj = cls(mf, triples=triples, c_lmo=cl, **opts)
    else:
        raise ValueError(driver)
    obj.kernel()
    return obj


def topology(s):
    """Include the selected PAO columns within each domain and all MP2 links."""
    p = s.fragment_plan
    f = p.lmo_fragments
    plan = copy(p)
    open_shell = hasattr(s, 'Xpno')
    if open_shell:
        from electrolites.dlpno.ref_uhf import RefUDLPNO
        crude = object.__new__(RefUDLPNO)
    else:
        crude = object.__new__(RefDLPNO)
    crude.__dict__ = dict(vars(s))
    vars(crude).pop('riatoms', None)
    if plan.needs_crude_energies():
        plan.set_pairs(crude, p.mask, crude=True)

    def pivots(dom):
        if not len(dom):
            return ()
        metric = s.orb.S_pao[np.ix_(dom, dom)]
        scale = 1/np.sqrt(metric.diagonal())
        ids = pivoted_cholesky(metric*scale[:, None]*scale[None, :], s.opt['S_CUT'])
        return tuple(sorted(dom[ids]))

    def domains(state):
        # Host open-shell TNO spaces can follow the actual PNO pairs.
        n = len(state.pl)
        return tuple((tuple(a), pivots(a), tuple(b))
                     for a, b in zip(state.pao[:n], state.ribfs[:n]))

    tail = np.triu(~p.mask & (p.levels[np.ix_(f, f)] != 'hf'), 1)
    centers = np.flatnonzero((tail | tail.T).any(axis=0))
    dipole = []
    for i in centers:
        dom = contract_to_atoms(np.flatnonzero(abs(s.doi_iu[i]) > s.opt['T_CUT_DO_PRE']),
                                s.bf_atom, s.atom_bfs)
        dipole.append((tuple(dom), pivots(dom)))
    links = []
    if open_shell:
        x = s.Xpno
        for i, j in s.sop:
            if i < j:
                links.extend((i, j, a, b) for (a, b), q, fock in s._mp2_links(i, j))
    else:
        x = s.X if len(s.pl) else ()
        for i, j in s.pl.pairs:
            if i > j:
                continue
            for k in np.union1d(s.pl.neighbors(i), s.pl.neighbors(j)):
                if s.pl.ij[k, j] >= 0 and i != k and abs(s.orb.F_lmo[i, k]) > s.opt['F_CUT']:
                    links.append((i, j, k, j))
                if s.pl.ij[i, k] >= 0 and j != k and abs(s.orb.F_lmo[k, j]) > s.opt['F_CUT']:
                    links.append((i, j, i, k))
    sig = dict(labels=tuple(f), initial=tuple(zip(*np.where(p.mask))), retained=tuple(s.pl.pairs),
               distant=tuple(zip(*np.where(tail))), dipole_domains=tuple(dipole),
               crude=domains(crude) if plan.needs_crude_energies() else (),
               refined=domains(s), links=tuple(links),
               ranks=tuple(x[p].shape[1] for p in range(len(s.pl))))
    if open_shell:
        sig.update(spin_pairs=tuple(s.sop),
                   somo=tuple(tuple(s._somos(p)) for p in range(len(s.pl))))
    if 'ccsd' in s.e:
        sig.update(mp2_ranks=tuple(p.mp2_ranks), strong=tuple(s.strong),
                   lmos=tuple(tuple(x) for x in s.lmos),
                   envelope=tuple(tuple(x) for x in s.dom.lmo_paos),
                   vv_mask=np.packbits(s.doi_uv > s.opt['T_CUT_DO_UV']).tobytes())
    if 't' in s.e:
        def triple_domains(triplets, suffix):
            domain = s.domains(s.opt['T_CUT_MKN_TRIPLES'+suffix],
                               s.opt['T_CUT_DO_TRIPLES'+suffix])
            result = []
            for t in triplets:
                pao = np.unique(np.concatenate([domain.lmo_paos[i] for i in t]))
                aux = np.unique(np.concatenate([domain.lmo_ribfs[i] for i in t]))
                result.append((tuple(pao), pivots(pao), tuple(aux)))
            return tuple(result)

        sig.update(screen_triplets=p.screen_triplets, triplets=tuple(s.trip),
                   tno_ranks={k: tuple(map(tuple, v)) if open_shell else tuple(v)
                              for k, v in p.tno_ranks.items()},
                   screen_domains=triple_domains(p.screen_triplets, '_PRE'),
                   triple_domains=triple_domains(s.trip, ''))
        if open_shell:
            sig.update(spin_triples=tuple(s.sot))
        if 't_iter' in s.e and open_shell:
            keys = {key for _, key in s.sot}
            sig.update(tno_scale=tuple(s.tno_scale),
                       triple_links=tuple(tuple(s._triples_links(key, keys, indexed=True))
                                          for _, key in s.sot))
        elif 't_iter' in s.e:
            f = s.orb.F_lmo
            sig.update(strong_triplets=tuple(s.strong_trip),
                       tno_scale=tuple(s.tno_scale),
                       triple_links=tuple(tuple((key, u) for key, u, occ, old in rows
                                                if abs(f[occ, old]) >= s.opt['F_CUT_T'])
                                          for rows in s._triples_couplings()))
    return sig


def differences(s, opts, direction, steps, *, driver='cpu'):
    signature = topology(s)
    for h in steps:
        solutions = []
        for sign in (1, -1):
            x = s.mol.atom_coords()+sign*h*direction
            mol = s.mol.copy().set_geom_(x, unit='Bohr')
            result = solve(mol, opts, reference=s, driver=driver, ccsd='ccsd' in s.e)
            a = getattr(result, 'solver', result)
            branch = topology(a)
            changed = [k for k in branch if branch[k] != signature[k]]
            if changed:
                raise RuntimeError(f'At displacement {sign*h} the following selections changed {changed}')
            solutions.append(a)
        plus, minus = solutions
        terms = {k: (v-minus.fragment_plan.pair_terms[k])/(2*h)
                 for k, v in plus.fragment_plan.pair_terms.items()}
        yield h, (plus.e['tot']-minus.e['tot'])/(2*h), terms


def check(case, driver, steps=None):
    mol, opts = problem(case)
    calc = solve(mol, opts, driver=driver, ccsd=case in ('ccsd', 'ccsd_water'))
    s = getattr(calc, 'solver', calc)
    signature = topology(s)
    gpu = driver == 'gpu'
    direct = calc.nuc_grad_method(method='direct', backend='cupy' if gpu else 'numpy')
    g = direct.kernel()
    pieces = direct.fragment_gradients
    adjoint = calc.nuc_grad_method(method='adjoint', backend='cupy' if gpu else 'numpy',
                                   ri_backend='gpu' if gpu else 'cpu')
    ga = adjoint.kernel()
    direction = np.random.default_rng(344).normal(size=g.shape)
    direction /= np.linalg.norm(direction)
    exact = float(np.sum(g*direction))
    parts = {k: np.einsum('ijax,ax->ij', v, direction) for k, v in pieces.pair_terms.items()}
    errors = []
    if steps is None:
        steps = (1e-4, 5e-5, 2.5e-5) if case == 'dimer' else (8e-4, 4e-4, 2e-4)
    for h, fd, terms in differences(s, opts, direction, steps, driver=driver):
        errors.append(dict(step=h, energy_derivative=fd, total_error=fd-exact,
                           max_pair_errors={k: float(np.max(abs(terms[k]-x)))
                                            for k, x in parts.items()}))
    return dict(case=case, driver=driver, energy=float(s.e['tot']),
                labels=[int(i) for i in signature['labels']], ranks=signature['ranks'],
                mp2_ranks=signature.get('mp2_ranks', signature['ranks']),
                strong=list(map(bool, signature.get('strong', ()))),
                links=len(signature['links']), gradient=g.tolist(),
                max_adjoint_error=float(np.max(abs(ga-g))),
                translation=float(np.max(abs(g.sum(axis=0)))),
                torque=float(np.max(abs(np.cross(mol.atom_coords(), g).sum(axis=0)))),
                projected_derivative=exact, pair_derivatives={k: v.tolist() for k, v in parts.items()},
                finite_differences=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=('trimer', 'water_h2', 'dimer', 'ccsd', 'ccsd_water',
                                    'gross', 'helium'))
    p.add_argument('--driver', choices=('cpu', 'gpu'), default='cpu')
    p.add_argument('--output', type=Path)
    p.add_argument('--steps', nargs='+', type=float, help='positive displacements in bohr')
    args = p.parse_args()
    if args.steps and not all(np.isfinite(h) and h > 0 for h in args.steps):
        p.error('--steps must be finite and strictly positive')
    text = json.dumps(check(args.case, args.driver, args.steps), indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text+'\n')


if __name__ == '__main__':
    main()
