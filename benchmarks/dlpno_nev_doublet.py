"""Compare doublet CC, retained traces and spin-resolved UMP2 to ORCA 7.

Run as python -m benchmarks.dlpno_nev_doublet SCRATCH --orca /path/to/orca
in a checkout. Omit --orca to reuse those files and --gpu for host CC.
Energies are in Hartree and traces are dimensionless fractions.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.dlpno_pair_ranks import LED, native_record, project
from benchmarks.hfld_led import two_fragment_input
from electrolites.dlpno import led, setup
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.reference_cpu import CPUUDLPNO


CASES = {'h2h': ('tight', 'tied', 'all'),
         'heoh': ('tight', 'tied', 'all', 'weak', 'small'),
         'henh2': ('tight', 'tied', 'ps'), 'lihe': ('tight', 'tied'),
         'oh': ('tight', 'tied', 'ps', 'weak', 'original')}
CONTROLS = {
    'original': ('', {}),
    'tight': ('', {}),
    'tied': ('TCutPNOSingles 1e-7', dict(cc_singles_scale=1.)),
    'all': ('TCutPairs 0.', dict(T_CUT_PAIRS=0.)),
    'weak': ('TCutPairs 1.e-4', dict(T_CUT_PAIRS=1.e-4)),
    'small': ('TCutPNO 1e-8\n  TCutPNOSingles 3e-10', dict(T_CUT_PNO=1.e-8)),
    'ps': ('TCutPNO 3.33e-7\n  TCutPNOSingles 1.e-8',
           dict(T_CUT_PNO=3.33e-7, cc_singles_scale=1.e-8/3.33e-7)),
}
SPINS = ('AA', 'AB', 'BB')


def deck(name, tag):
    text = LED['oh']['input']
    if name == 'heoh':
        text = text.replace('O(1)  0 0 0\nH(1)  0 0 .96\nH(1)  .93 0 -.24', 'He(1)  0 0 .4')
    elif name == 'h2h':
        text = (text.split('* xyz')[0]+'* xyz 0 2\nH(1) -.37 0 0\nH(1) .37 0 0\n'
                'H(2) .31 .45 2.1\n*\n')
    elif name == 'henh2':
        text = (text.split('* xyz')[0]+'* xyz 0 2\nHe(1) 0.5 1.6 2.3\nN(2) 0 0 0\n'
                'H(2) .82 0 .61\nH(2) -.82 0 .61\n*\n')
    elif name == 'lihe':
        text = text.split('* xyz')[0]+'* xyz 0 2\nHe(1) 0 0 2.95\nLi(2) 0 0 0\n*\n'
    if tag == 'original':
        return text
    return text.replace('DLPNO-CCSD(T)', 'DLPNO-CCSD').replace(
        'PrintLevel 3', 'PrintLevel 3\n  LocTolLed 1e-12\n  '+CONTROLS[tag][0])


def _key(i, j):
    return f'{min(i, j)},{max(i, j)}'


def parse(text):
    def value(key):
        found = re.findall('^'+re.escape(key)+r'\s+(?:\.\.\.\s+)?([-+\d.]+)', text, re.M)
        if not found:
            raise ValueError(f'Missing native field {key}')
        return float(found[-1])

    def spin(kind):
        block = text.rsplit('UMP2 correlation energy ('+kind+')', 1)[1].splitlines()[:4]
        return [float(line.split('...')[1].split()[0]) for line in block[1:]]

    out = dict(ccsd=value('E(CORR)(corrected)'), strong=value('E(CORR)(strong-pairs)'),
               ld=value('Dispersion (strong pairs)'), wd=value('Dispersion (weak pairs)'),
               pao=spin('PAO'), pno=spin('PNO'), pnos=int(value('Total Number of PNOs')),
               localization_warnings=text.count('LOCALIZATION NOT CONVERGED'))
    out['rank_totals'] = [int(value(f'Total Number of {key}-PNOs')) for key in ('IJ', 'IP', 'PQ')]
    if sum(out['rank_totals']) != out['pnos']:
        raise ValueError('Inconsistent native spin-space totals')
    if 'Triples Correction (T)' in text and value('Triples Correction (T)') != 0.:
        out['t0'] = value('Triples Correction (T)')
    block = text.rsplit('Occupation number analysis for DOUBLES-pairs:', 1)[1]
    doubles, singles = block.split('Occupation number analysis for SINGLES-pairs:', 1)
    rows = re.findall(r'\(\s*(\d+),\s*(\d+)\):\s+([\d.]+) % \([IJPQ]+\)', doubles)
    out['doubles'] = {_key(int(i), int(j)): float(t)/100 for i, j, t in rows}
    rows = re.findall(r'\(\s*(\d+)\):\s+([\d.]+) % \(IJ\)', singles)
    out['singles'] = {i: float(t)/100 for i, t in rows}
    # Sum the two distinct AB orientations by spatial pair. For the
    # diagonal just one survives. These printed UMP terms are PAO values.
    pairs = out['strong_ump'] = {}
    rows = re.findall(r'\(([AB]{2});\s*(\d+),\s*(\d+)\) UMP=\s*([-.\d]+)', text)
    for channel, i, j, energy in rows:
        key = _key(int(i), int(j))
        pairs.setdefault(key, [0., 0., 0.])[SPINS.index(channel)] += float(energy)
    out['spin_pairs'] = len(rows)
    if not rows or not out['singles'] or not out['doubles']:
        raise ValueError('Incomplete native pair table')
    return out


def calculate(name, tag, folder, gpu, somo='paper'):
    mf, groups, _ = two_fragment_input(name, deck(name, tag))
    nc = setup.count_frozen_core(mf.mol)
    c, nd, ns = qro(mf, qro_fock='spin_blocks')
    blocks, overlaps = [], []
    for sl in (slice(nc, nd), slice(nd, nd+ns)):
        x, sigma = project(mf, folder, c[:, sl], sl)
        blocks.append(x)
        overlaps.append(sigma)
    solver = CPUUDLPNO
    if gpu:
        from electrolites.dlpno.uhf import UDLPNO
        solver = UDLPNO
    s = solver(mf, fragments=groups, triples='t0' if tag == 'original' else None,
               c_lmo=np.hstack(blocks), reference='qro', qro_fock='spin_blocks', pno='tight',
               auxbasis='def2-svp-ri', E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-9,
               MAXITER=120, cc_convention='nev_doublet', nev_somo=somo, **CONTROLS[tag][1])
    s.fragment_plan.led_requested = True
    s.kernel()
    r = led.decompose(s, led_localizer='boys_scdm')
    s.fragment_plan.result(s.e_ref, s.e)
    pairs = s.nev_pairs
    strong = {k: v for k, v in pairs.items() if v.strong}
    singles = {str(i+nc): v[1] for i, v in s.nev_singles.items()}
    doubles = {_key(i+nc, j+nc): v.retained_trace for (i, j), v in strong.items()}
    doubles[_key(nd, nd)] = s.nev_pp[1]
    out = dict(ccsd=float(s.e['ccsd']), strong=float(s.e['lccsd']),
               ld=float(r.strong.dispersion.sum()), wd=float(np.triu(r.weak, 1).sum()),
               pao=np.sum([v.pao for v in pairs.values()], axis=0).tolist(),
               pno=np.sum([v.pno for v in strong.values()], axis=0).tolist(),
               singles=singles, doubles=doubles, min_overlap=min(overlaps),
               strong_ump={_key(i+nc, j+nc): v.pao for (i, j), v in strong.items()},
               weak=float(s.e['sc_lmp2']), truncation=float(s.e['pno_trunc']),
               singles_ranks={str(i+nc): v[0] for i, v in s.nev_singles.items()},
               doubles_ranks={_key(i+nc, j+nc): v.rank for (i, j), v in strong.items()},
               auxiliary_pp_rank=s.nev_pp[0], pp_min_gap=s.nev_somo_gap,
               pp_positive_denominators=s.nev_somo_positive)
    if 't0' in s.e:
        out['t0'] = float(s.e['t0'])
    return out


def compare(calc, ref):
    out = {k: calc[k]-ref[k] for k in ('ccsd', 'strong', 'ld', 'wd')}
    if 't0' in calc or 't0' in ref:
        out['t0'] = calc.get('t0', 0.)-ref.get('t0', 0.)
    for key in ('pao', 'pno'):
        out[key] = (np.array(calc[key])-ref[key]).tolist()
    for key in ('singles', 'doubles', 'strong_ump'):
        a, b = calc[key], ref[key]
        out[key+'_unmatched'] = sorted(a.keys() ^ b.keys())
        out[key+'_max'] = max((float(np.max(abs(np.array(a[k])-b[k])))
                               for k in a.keys() & b.keys()), default=None)
    out['rank_totals'] = [i-j for i, j in zip(rank_totals(calc), ref['rank_totals'], strict=True)]
    return out


def rank_totals(calc):
    """Count the beta extension, both IJ orientations, and the auxiliary PP."""
    o = max(map(int, calc['singles']))
    counts = [0, 0, calc['auxiliary_pp_rank']+1]
    for label, n in calc['doubles_ranks'].items():
        i, j = map(int, label.split(','))
        if j == o:
            counts[1] += n+1
        else:
            counts[0] += (1 if i == j else 2)*(n+1)
    return counts


def compact(calc, ref):
    """Short trace and spin evidence sufficient to inspect the sign control."""
    o = str(max(map(int, calc['singles'])))
    pp = o+','+o
    delta = compare(calc, ref)
    omitted = {key: v for key, v in delta.items() if key.endswith('_unmatched') and v}
    if omitted:
        raise ValueError(f'Unmatched native pairs: {omitted}')
    return dict(ranks=rank_totals(calc), singles_rank=calc['singles_ranks'][o],
                trace_pp=calc['doubles'][pp], trace_p=calc['singles'][o],
                max_trace_pair_error=max(abs(x-ref['doubles'][key])
                                         for key, x in calc['doubles'].items() if key != pp),
                max_trace_single_error=delta['singles_max'],
                max_spin_pair_error=delta['strong_ump_max'],
                **{k: calc[k] for k in ('pao', 'pno', 'ccsd', 'ld', 'wd', 't0') if k in calc})


def summary(ref):
    o = str(max(map(int, ref['singles'])))
    return dict(trace_pp=ref['doubles'][o+','+o], trace_p=ref['singles'][o],
                ranks=ref['rank_totals'], doubles=len(ref['doubles'])-1,
                singles=len(ref['singles']), spin_pairs=ref['spin_pairs'],
                **{k: ref[k] for k in ('pao', 'pno', 'ccsd', 'ld', 'wd', 't0',
                                       'localization_warnings') if k in ref})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scratch', type=Path)
    ap.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    ap.add_argument('--tags', choices=CONTROLS, nargs='+', default=CONTROLS)
    ap.add_argument('--orca', type=Path, help='ORCA executable for fresh runs')
    ap.add_argument('--exporter', type=Path, help='export existing .loc files using orca_2json')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--somo', choices=('paper', 'removal'), nargs='+', default=['paper'])
    ap.add_argument('--output', type=Path, help='save a compact machine-readable record')
    args = ap.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name in args.cases:
        for tag in CASES[name]:
            if tag not in args.tags:
                continue
            path = args.scratch/('oh-tight' if tag == 'original' else f'open-{name}-{tag}')
            ref = parse(native_record(path, deck(name, tag),
                                      orca=args.orca.resolve() if args.orca else None,
                                      exporter=args.exporter.resolve() if args.exporter else None))
            record = saved[f'{name}-{tag}'] = dict(native=summary(ref))
            for mode in args.somo:
                calc = calculate(name, tag, path, args.gpu, mode)
                print(json.dumps(dict(name=name, tag=tag, gpu=args.gpu, model=mode,
                                      calc=calc, native=ref, delta=compare(calc, ref))), flush=True)
                if args.output:
                    record[mode] = compact(calc, ref)
    if args.output:
        args.output.write_text(json.dumps(saved, indent=2)+'\n')


if __name__ == '__main__':
    main()
