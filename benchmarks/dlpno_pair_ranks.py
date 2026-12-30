"""Closed-shell LED and HFLD paired ORCA 7 controls, in Hartree.

Run as python -m benchmarks.dlpno_pair_ranks ... from the checkout root.
A new native calculation writes only to a fresh scratch directory. Pass
the same directory without --orca to reuse and validate its input files.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.adld_did_orbitals import _mos, _order
from benchmarks.dlpno_fragment_orca import _run
from electrolites.dlpno import led, setup
from electrolites.dlpno.reference_cpu import CPUDLPNO


DATA = Path(__file__).parent/'data'
LED = json.loads((DATA/'led_orca7.json').read_text())['cases']
HF = json.loads((DATA/'hfld_orca7.json').read_text())['cases']
SYSTEMS = ('he2', 'hydrogen', 'trimer', 'nehe', 'water')
LEVELS = (22, 24.35, 26, 29.02, 30.6, 32, 37, 40, 55, 167.12, 168.95, 200)
HFLD_LEVELS = (4, 6, 7, 8, 9, 10, 11, 12, 14, 20)
_FLOAT = r'([-+]?\d+\.\d+(?:[Ee][+-]?\d+)?)'


def controls(case, group):
    """Both sides use the tight CC presets except for native HFLD."""
    if group == 'tight':
        yield 'tight', {}
    elif group == 'singles':
        for mode, prefix in [('iterative', 'led'), ('semicanonical', 'semi')]:
            yield prefix, dict(LMP2_MODE=mode)
            name = 'doubles' if prefix == 'led' else 'semido'
            yield name, dict(LMP2_MODE=mode, cc_singles_scale=1.)
        yield 'singles', dict(cc_singles_scale=1.e-5)
    elif group == 'screen' and case == 'water':
        for cut in LEVELS:
            for mode in ('iterative', 'semicanonical'):
                yield f'{mode[0]}{cut}', dict(LMP2_MODE=mode, T_CUT_PAIRS=cut*1.e-6)
    elif group == 'hfld':
        yield 'hfbase', {}
        yield 'hftight', dict(T_CUT_PNO=1.e-7)
        if case in ('nehe', 'water'):
            yield 'hftied', dict(T_CUT_PNO_DIAG_SCALE=1.)
            yield 'hfzero', dict(T_CUT_PAIRS=0.)
        if case == 'nehe':
            for cut in HFLD_LEVELS:
                yield f'hf{cut}', dict(T_CUT_PAIRS=cut*1.e-6)


def deck(name, tag):
    if tag.startswith('hf'):
        rule = {'hfbase': '', 'hftight': 'TCutPNO 1e-7\n  TCutPNOSingles 3e-9',
                'hftied': 'TCutPNOSingles 3.33e-7', 'hfzero': 'TCutPairs 0.'}
        option = rule.get(tag, f'TCutPairs {tag[2:]}e-6')
        return HF[name]['input'].replace('DoLEDHF True',
                                         f'DoLEDHF True\n  LocTolLed 1e-12\n  {option}')
    s = LED[name]['input']
    if tag == 'tight':
        return s
    options = {'led': '', 'semi': 'UseFullLMP2Guess false', 'doubles': 'TCutPNOSingles 1e-7',
               'semido': 'UseFullLMP2Guess false\n  TCutPNOSingles 1e-7',
               'singles': 'TCutPNOSingles 1e-12'}
    if tag in options:
        line = options[tag]
    else:
        iterate = 'true' if tag[0] == 'i' else 'false'
        line = f'TCutPairs {tag[1:]}e-6\n  UseFullLMP2Guess {iterate}'
    return s.replace('DLPNO-CCSD(T)', 'DLPNO-CCSD').replace(
        'PrintLevel 3', 'PrintLevel 3\n  '+(line+'\n  ' if line else '')+'LocTolLed 1e-12')


def native(folder, name, tag, *, orca=None, exporter=None):
    """Pair ranks and CC energies are read independently of the LED block."""
    return parse(native_record(folder, deck(name, tag), orca=orca, exporter=exporter))


def native_record(folder, inp, *, orca=None, exporter=None):
    """Run a fresh native control or validate a saved control and its input."""
    _run(folder, orca, inp)
    if (folder/'test.inp').read_text() != inp:
        raise ValueError(f'Native input mismatch in {folder}')
    text = (folder/'test.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.' not in text:
        raise RuntimeError(f'No completed ORCA 7 reference in {folder}')
    if exporter is None and orca:
        exporter = orca.parent/'orca_2json'
    if exporter is not None:
        shutil.copyfile(folder/'test.loc', folder/'loc.gbw')
        config = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S']}
        (folder/'loc.json.conf').write_text(json.dumps(config)+'\n')
        with (folder/'loc.out').open('w') as f:
            subprocess.run([exporter, 'loc.gbw'], cwd=folder, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
    return text


def parse(text):
    def values(token):
        ans = re.findall('^'+re.escape(token)+r'\s+(?:\.\.\.\s+)?'+_FLOAT, text, re.M)
        if not ans:
            raise ValueError(f'Missing native field {token}')
        return list(map(float, ans))

    counted = re.findall(r'^\s*(\d+)\s+OF\s+\d+ PAIRS ARE KEPT(?: CCSD PAIRS)?\s*$', text, re.M)
    if not counted:
        raise ValueError('Missing native pair counts')
    reported = values('Initial total correlation energy')[-1]
    # The last printed initial total can include projected amplitudes
    # of pairs already counted in the weak correction. Keep both values.
    label = ('Initial total L-MP2 energy (non-screened pairs)' if 'Initial total L-MP2' in text
             else 'SL-MP2 correlation energy (all non-screened pairs)')
    lmp2 = reported
    if label in text and 'sum of pair energies estimated for screened out pairs' in text:
        lmp2 = values(label)[-1]+values('sum of pair energies estimated for screened out pairs')[-1]
    out = dict(initial_pairs=int(counted[0]), pairs=int(counted[-1]),
               lmp2=lmp2, reported_total=reported,
               localization_warnings=text.count('LOCALIZATION NOT CONVERGED'))
    if not out['pairs']:
        if 'Inter-fragment dispersion' not in text:
            raise ValueError('Expected all-weak HFLD')
        out.update(strong=0., ld=0., wd=values('Inter-fragment dispersion')[-1],
                   ranks={}, pnos=0, amplitudes=0)
        return out
    rows = re.findall(r'^\s*(\d+)\s+(\d+)\s+:\s+'+_FLOAT+r'\s+'+_FLOAT+
                      r'\s+\S+\s+\S+\s+\S+\s+(\d+)\s*$', text, re.M)
    ranks = {f'{min(int(i), int(j))},{max(int(i), int(j))}': int(k)
             for i, j, _, _, k in rows}
    out.update(ranks=ranks, strong=values('E(CORR)(strong-pairs)')[-1],
               ccsd=values('E(CORR)(corrected)')[-1],
               pno=values('sum of PNO error estimates for the kept pairs')[-1],
               ld=sum(values('Dispersion (strong pairs)')),
               wd=sum(values('Dispersion (weak pairs)')))
    if 'Triples Correction (T)' in text:
        out['t0'] = values('Triples Correction (T)')[-1]
    for key, label in [('pnos', 'Total Number of PNOs'),
                       ('amplitudes', 'Number of PNO amplitudes to be optimized')]:
        out[key] = int(re.findall('^'+label+r'\s+\.\.\.\s+(\d+)', text, re.M)[-1])
    if (len(ranks) != out['pairs'] or sum(ranks.values()) != out['pnos']
            or sum(k*k for k in ranks.values()) != out['amplitudes']):
        raise ValueError('Inconsistent native pair list or PNO rank')
    block = text.rsplit('Occupation number analysis for SINGLES-pairs:', 1)[-1]
    traces = re.findall(r'\(\s*(\d+)\):\s+'+_FLOAT+r' % \(IJ\)', block)
    out['traces'] = {i: float(w)/100 for i, w in traces}
    block = text.partition('Decomposition of the inter-fragments strong pairs energies')[2]
    rows = re.findall(r'^\s*(\d+)\s+(\d+)\s+:\s+'+_FLOAT+r'\s+\([^)]*\)\s+'+_FLOAT+
                      r'\s+'+_FLOAT, block, re.M)
    out['interfragment'] = {
        f'{min(int(i), int(j))},{max(int(i), int(j))}':
        dict(energy=float(ep), ld=float(dd)+float(cross)) for i, j, ep, dd, cross in rows}
    return out


def project(mf, folder, c, cols):
    """Use the closest orthonormal frame in our occupied space."""
    src = json.loads((folder/'loc.json').read_text())['Molecule']
    localized, _ = _mos(src)
    p = _order(mf.mol, src['MolecularOrbitals']['OrbitalLabels'])
    s = mf.get_ovlp()
    np.testing.assert_allclose(np.asarray(src['S-Matrix'])[np.ix_(p, p)], s,
                               rtol=0., atol=1.e-8)
    u, sigma, v = np.linalg.svd(c.T @ s @ localized[p, cols])
    if not np.allclose(sigma, 1., rtol=0., atol=1.e-7):
        raise ValueError(f'Occupied space differs in {folder} ({sigma.min():.10f})')
    return c @ u @ v, float(sigma.min())


def reference(name, tag):
    xyz = deck(name, tag).split('* xyz 0 1\n')[1].split('*')[0].strip().splitlines()
    labels = np.array([int(re.search(r'\((\d+)\)', line)[1]) for line in xyz])
    groups = [np.flatnonzero(labels == k).tolist() for k in range(1, max(labels)+1)]
    mol = gto.M(atom=re.sub(r'\(\d+\)', '', ';'.join(xyz)), basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'{name} RHF did not converge')
    return mf, groups


def solve(mf, groups, folder, tag, options, method, gpu, localizer='boys_scdm'):
    hfld = tag.startswith('hf')
    nc = setup.count_frozen_core(mf.mol)
    cols = slice(nc, mf.mol.nelec[0])
    c, sigma = project(mf, folder, mf.mo_coeff[:, cols], cols)
    cfg = dict(auxbasis='def2-svp-ri', c_lmo=c, fragments=groups, E_CONVERGENCE=1.e-11,
               R_CONVERGENCE=1.e-9, MAXITER=120, triples='t0' if tag == 'tight' else None)
    if hfld:
        cfg.update(pno='normal', ORCA_COMPAT=True, MIN_PNOS=1, T_CUT_PAIRS=1.e-5)
    else:
        cfg['pno'] = 'tight'
        if method != 'legacy':
            cfg['cc_convention'] = 'gross_unordered'
            if method == 'independent':
                cfg['cc_singles_scale'] = .03
    cfg.update(options)
    solver = CPUDLPNO
    if gpu:
        from electrolites.dlpno.rhf import DLPNO
        solver = DLPNO
    s = solver(mf, **cfg)
    plan = s.fragment_plan
    plan.led_requested = True
    if hfld:
        plan.restrict_doubles(strong_model='pair_domain')
    s.kernel()
    traces = {}
    if s.cc_spaces is None:
        sizes = tuple(x.shape[1] for x in s.X)
    else:
        sizes = s.cc_spaces.doubles_ranks
        traces = {str(i+nc): x for i, x in enumerate(s.cc_spaces.singles_traces)}
    ranks = {f'{i+nc},{j+nc}': sizes[p] for p, (i, j) in enumerate(s.pl.pairs)
             if i <= j and s.strong[p] and (not hfld or s.doubles_mask[p])}
    parts = None
    if hfld:
        weak = float(plan.weak_dispersion.sum())
        strong = 0.
        if not plan.weak_only:
            with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
                dipoles = mf.mol.intor_symmetric('int1e_r', comp=3)
            parts = led._strong(s, dipoles, led_localizer=localizer)
            strong = float(parts.dispersion.sum())
    else:
        r = led.decompose(s, led_localizer=localizer)
        parts = r.strong
        strong = float(r.strong.dispersion.sum())
        weak = float(np.triu(r.weak, 1).sum())
        plan.result(mf.e_tot, s.e)
    out = dict(lmp2=float(s.e['lmp2']), strong=float(s.e.get('lccsd', 0.)), ld=strong, wd=weak,
               ranks=ranks, pairs=len(ranks), pnos=sum(ranks.values()), traces=traces,
               amplitudes=sum(n*n for n in ranks.values()), min_overlap=sigma)
    if not plan.weak_only:
        out.update(ccsd=float(s.e['ccsd']), pno=float(s.de_pno[s.strong].sum()))
    if parts is not None:
        out['interfragment'] = {
            f'{i+nc},{j+nc}': dict(energy=float(pair.energy), ld=float(pair.dispersion))
            for (i, j), pair in parts.interfragment.items()}
    if 't0' in s.e:
        out['t0'] = float(s.e['t0'])
    return out


def compare(calc, ref):
    delta = {k: v-ref[k] for k, v in calc.items()
             if k in ref and k not in ('ranks', 'traces', 'interfragment')}
    if 'interfragment' in calc and 'interfragment' in ref:
        a, b = calc['interfragment'], ref['interfragment']
        delta['interfragment'] = {
            k: {key: val-b[k][key] for key, val in a[k].items()} for k in a if k in b}
    delta['rank_mismatches'] = sum(calc['ranks'].get(k) != ref['ranks'].get(k)
                                   for k in calc['ranks'].keys() | ref['ranks'].keys())
    if calc['traces'] and ref.get('traces'):
        if calc['traces'].keys() != ref['traces'].keys():
            raise ValueError('Missing single-pair trace')
        delta['max_trace_error'] = max(abs(v-ref['traces'][i]) for i, v in calc['traces'].items())
    return delta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scratch', type=Path)
    ap.add_argument('--orca', type=Path, help='ORCA executable for fresh runs')
    ap.add_argument('--exporter', type=Path, help='export existing .loc files using orca_2json')
    ap.add_argument('--group', choices=('tight', 'hfld', 'singles', 'screen'), default='tight')
    ap.add_argument('--cases', choices=SYSTEMS, nargs='+', default=SYSTEMS)
    ap.add_argument('--localizer', choices=('boys_scdm', 'boys'), default='boys_scdm')
    ap.add_argument('--gpu', action='store_true')
    args = ap.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        for tag, opts in controls(name, args.group):
            folder = args.scratch/(name+'-'+tag)
            ref = native(folder, name, tag, orca=args.orca.resolve() if args.orca else None,
                         exporter=args.exporter.resolve() if args.exporter else None)
            mf, groups = reference(name, tag)
            methods = ('legacy', 'shared', 'independent') if args.group == 'tight' else (
                'pair_domain' if args.group == 'hfld' else 'independent',)
            for method in methods:
                calc = solve(mf, groups, folder, tag, opts, method, args.gpu, args.localizer)
                print(json.dumps(dict(name=name, tag=tag, method=method, gpu=args.gpu,
                                      localizer=args.localizer, calc=calc,
                                      native=ref, delta=compare(calc, ref))), flush=True)


if __name__ == '__main__':
    main()
