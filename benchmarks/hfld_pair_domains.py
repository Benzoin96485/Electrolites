"""Compare closed-shell HFLD pair selection, strong CC and LD with ORCA 7."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno import led, setup
from electrolites.dlpno.reference_cpu import CPUDLPNO


DATA = json.loads((Path(__file__).parent / 'data/hfld_orca7.json').read_text())
CASES = {k: v for k, v in DATA['cases'].items() if 'cc' in v}
TOL = 1e-8


def inputs(name):
    """Read the explicit RHF fragment labels and cutoffs of these fixture decks."""
    deck = CASES[name]['input']
    rows = deck.split('* xyz 0 1\n')[1].split('*')[0].strip().splitlines()
    labels = [int(re.search(r'\((\d+)\)', line)[1]) for line in rows]
    groups = [np.flatnonzero(np.array(labels) == k).tolist() for k in range(1, max(labels)+1)]
    subsystems = [[0, 1], [2]] if 'HFFragInter {1 2}' in deck else None
    mol = gto.M(atom=re.sub(r'\(\d+\)', '', ';'.join(rows)), basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'{name} HF failed')
    options = dict(auxbasis='def2-svp-ri', localizer='boys_checked', T_CUT_PAIRS=1e-5,
                   ORCA_COMPAT=True, MIN_PNOS=1, E_CONVERGENCE=1e-11,
                   R_CONVERGENCE=1e-9, MAXITER=100)
    if 'TCutPNO 1e-14' in deck:
        options.update(T_CUT_PAIRS=float(re.search(r'TCutPairs (\S+)', deck)[1]),
                       T_CUT_PNO=1e-14, T_CUT_PNO_MP2=1e-15, T_CUT_PAIRS_MP2=0.,
                       T_CUT_DO=0., T_CUT_DO_IJ=0., T_CUT_PRE=0., T_CUT_MKN=0.,
                       T_CUT_MKN_PRE=0., S_CUT=1e-10, F_CUT=1e-9, T_CUT_DO_UV=0.,
                       T_CUT_CLMO=0., T_CUT_CPAO=0., T_CUT_DO_PRE=0.)
        if 'UseFullLMP2Guess true' in deck:
            options['LMP2_MODE'] = 'iterative'
    return mf, groups, subsystems, options


class Probe(CPUDLPNO):
    """Replay one shifted Jacobi step before the actual host solve."""

    def setup(self):
        # Keep the same checked Boys/Jacobi localization as the GPU control.
        # CPUDLPNO handles the DOI grid and distant dipoles on the host.
        if self.c_lmo is None:
            ncore = setup.count_frozen_core(self.mol) if self.frozen_core else 0
            occupied = self.mf.mo_coeff[:, ncore:self.mol.nelec[0]]
            self.c_lmo = setup.localize(self.mol, occupied, self.localizer,
                                        self.opt['LOCAL_CONVERGENCE'], self.mf)
        super().setup()

    def lccsd_iterations(self):
        # Inspect a semicanonical start in the retained space, even when
        # full LMP2 supplied the PNOs. Restore the actual seed before DIIS.
        pl, saved = self.pl, self.T
        f = self.orb.F_lmo.diagonal()
        pairs = np.flatnonzero(self.doubles_mask & self.strong)
        self.T = [np.zeros_like(t) for t in saved]
        self.T1 = [np.zeros_like(self.e_pno[pl.ij[i, i]]) for i in range(self.n)]
        den = {}
        for p in pairs:
            i, j = pl.pairs[p]
            e = self.e_pno[p]
            den[p] = e[:, None] + e[None, :] - f[i] - f[j]
            self.T[p] = -self.K[p] / den[p]
        self.iter0 = sum(np.sum(self.T[p]*self.L_iajb[p]) for p in pairs)
        self._T_n()
        self._t1_ints()
        self._t1_fock()
        r1, r2 = self._R1(), self._R2()
        # ORCA prints a 0.2 Eh amplitude shift on these decks.
        t1 = [-r / (self.e_pno[pl.ij[i, i]] - f[i] + .2) for i, r in enumerate(r1)]
        self.iter1 = 0.
        for p in pairs:
            i, j = pl.pairs[p]
            a = self.S(p, pl.ij[i, i]) @ t1[i]
            b = self.S(p, pl.ij[j, j]) @ t1[j]
            tau = self.T[p] - r2[p] / (den[p] + .2) + np.outer(a, b)
            self.iter1 += np.sum(tau*self.L_iajb[p])
        self.T = saved
        super().lccsd_iterations()


def axial_lmos(mf):
    """Ne–He sensitivity control. Start Boys along the internuclear axis."""
    from electrolites.dlpno.setup import count_frozen_core

    mol = mf.mol
    axis = mol.atom_coords()[1] - mol.atom_coords()[0]
    axis /= np.linalg.norm(axis)
    c = mf.mo_coeff[:, count_frozen_core(mol):mol.nelec[0]]
    dip = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
    _, u = np.linalg.eigh(np.einsum('sij,s->ij', dip, axis))
    return c @ u @ led._boys(u.T @ dip @ u, tol=1e-13, max_sweeps=240)


def run(name, gpu=False, model='pair_domain', axial=False, led_localizer='boys'):
    mf, groups, subsystems, opts = inputs(name)
    if axial:
        if name not in ('nehe', 'nehe_limit'):
            raise ValueError('the axial occupied guess is a Ne–He control')
        opts['c_lmo'] = axial_lmos(mf)
    case = CASES[name]
    ref = case['cc']
    start = perf_counter()
    if gpu:
        from electrolites.hfld import HFLD
        d = HFLD(mf, groups, subsystems=subsystems, strong_model=model,
                 led_localizer=led_localizer, **opts)
        d.kernel()
        s, ld = d.solver, d.e_corr
        excitation = d.excitations
    else:
        s = Probe(mf, fragments=groups, triples=None, **opts)
        s.fragment_plan.restrict_doubles(subsystems, strong_model=model)
        s.kernel()
        plan = s.fragment_plan
        ld = plan.weak_dispersion.sum()
        if not plan.weak_only:
            excitation = led._strong(s, s.mol.intor_symmetric('int1e_r', comp=3),
                                     led_localizer=led_localizer)
            ld += excitation.dispersion.sum()
    pairs = int(np.count_nonzero(s.doubles_mask & s.strong)) // 2
    strong = float(s.e.get('lccsd', 0.))
    loc = DATA['localization_control']['cases'][name]
    error = dict(strong=strong-ref['strong'], ld=float(ld)-case['dispersion'])
    tight = dict(strong=strong-loc['strong'], ld=float(ld)-loc['dispersion'])
    result = dict(system=name, model=model, axial=axial, led_localizer=led_localizer,
                  wall=perf_counter()-start, pairs=pairs,
                  orca_pairs=ref['pairs'], orca_ext1_mean=ref['ext1_mean'],
                  strong=strong, ld=float(ld), errors=error, tight_led_errors=tight,
                  passed=pairs == ref['pairs'] and max(map(abs, error.values())) <= TOL)
    if pairs:
        result.update(local_dipole=float(excitation.local_dipole.sum()),
                      cross=float(excitation.cross.sum()),
                      charge_transfer=excitation.charge_transfer.tolist())
        result['singles_ranks'] = sorted(map(len, s.T1))
        result['singles_norm'] = float(np.linalg.norm(np.concatenate(s.T1)))
        result['pno_counts'] = sorted(len(s.e_pno[p]) for p in np.flatnonzero(
            s.doubles_mask & s.strong & (s.fragment_plan.i < s.fragment_plan.j)))
        if s.pair_domains is not None:
            result['external_pairs'] = int(s.pair_domains.external.sum()) // 2
        if not gpu:
            result.update(iter0=float(s.iter0), iter1=float(s.iter1),
                          orca_iter0=ref['iter0'], orca_iter1=ref['iter1'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('systems', nargs='*', help='fixture names, all closed-shell cases by default')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--axial', action='store_true', help='use an axial Boys start for Ne–He')
    parser.add_argument('--model', choices=['pair_domain', 'projected'], default='pair_domain')
    parser.add_argument('--led-localizer', choices=['boys', 'boys_scdm'], default='boys',
                        help='Boys starting orbitals for the Foster-Boys ORCA fixtures')
    parser.add_argument('--check', action='store_true', help='fail on any unmatched comparison')
    args = parser.parse_args()
    failed = []
    for name in args.systems or (['nehe', 'nehe_limit'] if args.axial else CASES):
        if name not in CASES:
            parser.error(f'unknown RHF fixture {name!r}')
        row = run(name, args.gpu, args.model, args.axial, args.led_localizer)
        print('RESULT', json.dumps(row), flush=True)
        if not row['passed']:
            failed.append(name)
    if args.check and failed:
        raise SystemExit(f'Unmatched at {TOL} Eh: {failed}')
