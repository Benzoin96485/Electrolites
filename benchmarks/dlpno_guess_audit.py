"""Rebuild the RHF MP2 guess ledger from the two sets of occupied-pair cuts.

Read ORCA files created by dlpno_pair_ranks --group screen. No CC energy
is needed for the independent reconstruction. Every reported value is in Eh.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.dlpno_pair_ranks import controls, native, project, reference
from electrolites.dlpno import setup
from electrolites.dlpno.ref_rhf import _screen_pairs
from electrolites.dlpno.reference_cpu import CPUDLPNO


def printed(text):
    """The first pass and the final list have distinct printed summaries."""
    def last(label):
        field = re.findall('^'+re.escape(label)+r'\s+(?:\.\.\.\s+)?(-?\d+\.\d+)', text, re.M)
        if not field:
            raise ValueError(f'Missing native field {label}')
        return float(field[-1])

    label = ('Initial total L-MP2 energy (non-screened pairs)' if 'Initial total L-MP2' in text
             else 'SL-MP2 correlation energy (all non-screened pairs)')
    return dict(non_screened=last(label),
                screened=last('sum of pair energies estimated for screened out pairs'),
                initial=last('Initial PNO correlation energy'),
                weak=last('sum of MP2 pair energies for pairs that were not kept'),
                correction=last('sum of PNO error estimates for the kept pairs'),
                total=last('Initial total correlation energy'))


class _Probe(CPUDLPNO):
    def sc_mp2_pair_energies(self):
        e = super().sc_mp2_pair_energies()
        self.coarse = {ij: float(v) for ij, v in zip(self.pl.pairs, e, strict=True)}
        return e


def reconstruct(mf, groups, folder, options):
    nc = setup.count_frozen_core(mf.mol)
    cols = slice(nc, mf.mol.nelec[0])
    cl, _ = project(mf, folder, mf.mo_coeff[:, cols], cols)
    a = _Probe(mf, cc_convention='gross_unordered', pno='tight', c_lmo=cl, fragments=groups,
               triples=None, auxbasis='def2-svp-ri', E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-9,
               MAXITER=120, **options)
    a.setup()
    _screen_pairs(a, a.fragment_plan)
    if a.opt['LMP2_MODE'] == 'iterative':
        a.lmp2_pnos()
        a.lmp2_iterations()
        # Transform every refined pair. This diagnostic decides the
        # strong mask independently from the driver's classify method.
        a.strong = np.ones(len(a.pl), dtype=bool)
        a.recompute_pnos()
    else:
        a.sc_pnos()

    projected = [np.sum(k*(2*t-t.T)) for k, t in zip(a.K, a.T, strict=True)]
    retained = {}
    for p, (i, j) in enumerate(a.pl.pairs):
        if i > j:
            continue
        order = (p,) if i == j else (p, a.pl.ji[p])
        coarse = sum(a.coarse[a.pl.pairs[q]] for q in order)
        pno = float(sum(projected[q] for q in order))
        full = float(pno+sum(a.de_pno[q] for q in order))
        cut = a.opt['T_CUT_PAIRS']
        retained[f'{i+nc},{j+nc}'] = dict(
            coarse=coarse, full=full, pno=pno,
            pass1=i == j or abs(coarse) >= cut, pass2=i == j or abs(full) >= cut)
    return retained


def audit(folder, tag, options):
    native_result = native(folder, 'water', tag)
    data = printed((folder/'test.out').read_text())
    if abs(data['screened']) > 1.e-12:
        raise ValueError('This audit requires an empty prescreening correction')
    mf, groups = reference('water', tag)
    pairs = reconstruct(mf, groups, folder, options)
    strong = {k for k, v in pairs.items() if v['pass1'] and v['pass2']}
    if set(native_result['ranks']) != strong:
        raise AssertionError(f'Unexpected final strong list at {tag}')
    if native_result['initial_pairs'] != sum(p['pass1'] for p in pairs.values()):
        raise AssertionError(f'Unexpected coarse strong count at {tag}')
    extra = {k: v for k, v in pairs.items() if not v['pass1'] and v['pass2']}
    full = sum(v['full'] for v in pairs.values())
    initial = sum(pairs[k]['pno'] for k in strong)
    correction = sum(pairs[k]['full']-pairs[k]['pno'] for k in strong)
    weak = sum(v['full'] for k, v in pairs.items() if k not in strong)
    excess = sum(v['pno'] for v in extra.values())
    if abs(initial+correction+weak-full) > 1.e-12:
        raise AssertionError('Local MP2 partition is incomplete')
    discrepancy = data['total']-data['non_screened']
    return dict(tag=tag, projected_extra=extra, difference=discrepancy,
                reconstructed=excess, remaining=discrepancy-excess,
                measured=data, local=dict(non_screened=full, initial=initial, correction=correction,
                                          weak=weak),
                ccsd=native_result['ccsd'], strong=native_result['strong'],
                ld=native_result['ld'], wd=native_result['wd'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scratch', type=Path)
    args = ap.parse_args()
    for tag, opts in controls('water', 'screen'):
        result = audit(args.scratch/('water-'+tag), tag, opts)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
