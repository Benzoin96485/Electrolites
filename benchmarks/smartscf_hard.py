"""Same-density SCF stress tests with independent stationary-point checks.

    python -m benchmarks.smartscf_hard
    python -m benchmarks.smartscf_hard --run DIR [--cases h2 n2]
    python -m benchmarks.smartscf_hard --collect DIR --data OUTPUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import lib
from pyscf.soscf.newton_ah import gen_g_hop_uhf

from benchmarks.smartscf_start import curvature, mode_check
from benchmarks.trah_scf import SMALL, build, guess
from electrolites import smartscf, trah
from electrolites._smartscf_multi import ROUTES

DATA = Path(__file__).with_name('data')/'smartscf_hard.json'
CASES = {
    'h2': ('H 0 0 0; H 0 0 2.5', 0, 0, 'UHF', None, False, False),
    'n2': SMALL['N2 2.2 A UHF'],
    'feo': SMALL['FeO quintet UHF'],
    'cr2': SMALL['Cr2 1.7 A UHF'],
    'cof2': ('Co 0 0 0; F 0 0 1.75; F 0 0 -1.75', 0, 3, 'UHF', None, False, False),
    'oh': SMALL['OH UKS/B3LYP'],
    'oh_pcm': SMALL['OH UKS/B3LYP C-PCM'],
    'cof2_uks': SMALL['CoF2 quartet UKS/B3LYP'],
}
METHODS = dict(ROUTES)
SOLVERS = ('ordinary', 'trah', *METHODS, 'lean2ah_stop')
LIMIT = 100
GRADIENT = 1.e-6
TIE = 1.e-7


def ks_mode(mf):
    """PySCF Newton response with a separate Davidson solve in spin pairs."""
    if getattr(mf, 'with_solvent', None) is None:
        return _ks_mode(mf)
    # Match the relaxed energy surface. This is also the setting in
    # PySCF's solvent stability wrapper, but not its bare gen_response.
    with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
        return _ks_mode(mf)


def _ks_mode(mf):
    c, occ = mf.mo_coeff, mf.mo_occ
    g, product, diag = gen_g_hop_uhf(mf, c, occ, with_symmetry=False)
    rng = np.random.default_rng(707)
    start = rng.normal(0., .01, (3, len(g)))
    start[np.arange(3), np.argsort(diag)[:3]] += 1.

    def apply(vectors):
        return [2*product(v) for v in vectors]

    def precond(residual, energy, x):
        return residual/np.maximum(abs(2*diag-energy), .01)

    done, w, x = lib.davidson1(apply, start, precond, tol=1.e-10, tol_residual=2.e-6,
                               max_space=30, nroots=1, max_cycle=100, verbose=0)
    residual = np.linalg.norm(2*product(x[0])-w[0]*x[0])
    return dict(curvature=[float(w[0])], residual=residual, resolved=bool(done[0]),
                pairs=len(g), gradient=np.linalg.norm(g), **mode_check(mf, c, occ, x[0]))


def run(spec, seed, solver):
    mf = build(spec, False)
    mf.max_cycle = LIMIT
    if solver == 'ordinary':
        mf.kernel(dm0=seed.copy())
        row = dict(status='converged' if mf.converged else 'cycle_limit', macro=int(mf.cycles),
                   fallback=None, stable=None)
    else:
        if solver == 'trah':
            r = trah.kernel(mf, dm0=seed.copy(), max_macro=LIMIT, conv_tol_grad=GRADIENT)
        else:
            start = solver.removesuffix('_stop')
            r = smartscf.kernel(mf, dm0=seed.copy(), start=start, method=METHODS[start],
                                max_macro=LIMIT, conv_tol_grad=GRADIENT,
                                fallback=not solver.endswith('_stop'))
        row = {k: r.get(k) for k in ('status', 'macro', 'fallback', 'stable', 'saddles')}
        row['lowest'] = (r['eigenvalues'] or [None])[0]
        row['transitions'] = [e['kind'] for e in r.get('events', []) if e['kind'] in
                              ('lean_resume', 'trah')]
    dm = mf.make_rdm1()
    fock = mf.get_fock(dm=dm)
    grad = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock))
    row.update(gradient=grad, energy=float(mf.e_tot), s2=float(mf.spin_square()[0]))
    if grad <= GRADIENT:
        test = (curvature(mf, mf.mo_coeff, mf.mo_occ) if spec[3] == 'UHF' else ks_mode(mf))
        row.update(pairs=test['pairs'], independent=test['curvature'][0],
                   residual=test.get('residual', 0.), resolved=test.get('resolved', True),
                   delta_energy=test['energy']-row['energy'], finite=test['finite'],
                   plus=test['delta_plus'], minus=test['delta_minus'])
    return row


def classify(row):
    if row['gradient'] > GRADIENT:
        return 'failed'
    if (not row['resolved'] or row['residual'] > 3.e-6 or abs(row['delta_energy']) > 1.e-8
            or abs(row['finite']-row['independent']) > 1.e-5
            or (row['finite'] < -1.e-5) != (row['independent'] < -1.e-5)):
        return 'unresolved'
    if row['independent'] < -1.e-5:
        return 'saddle'
    if row['status'] != 'converged' or row['stable'] is False:
        return 'failed'
    return 'stable'


def assess(rows):
    """Choose only independently confirmed stable stationary solutions."""
    status = {name: classify(row) for name, row in rows.items()}
    eligible = {n: rows[n]['energy'] for n in rows if status[n] == 'stable'}
    if eligible:
        best = min(eligible.values())
        status.update({name: 'lowest' if energy-best <= TIE else 'higher'
                       for name, energy in eligible.items()})
    return status


def diagnostics(rows):
    status = assess(rows)
    lowest = [name for name, label in status.items() if label == 'lowest']
    energy = min((rows[n]['energy'] for n in lowest), default=None)
    offsets = {n: rows[n]['energy']-energy for n, label in status.items() if label == 'higher'}
    issues = {n: label for n, label in status.items() if label not in ('lowest', 'higher')}
    return dict(energy=energy, lowest=lowest, higher=offsets, issues=issues)


def measure(case):
    spec = CASES[case]
    seed = guess(spec, False)
    rows = {}
    for solver in SOLVERS:
        row = rows[solver] = run(spec, seed, solver)
        print(case, solver, classify(row), row['status'], row['energy'], flush=True)
    return dict(spec=spec, seed_norm=float(np.linalg.norm(seed)), rows=rows)


def collect(directory):
    cases = {}
    for key, spec in CASES.items():
        record = json.loads((directory/(key+'.json')).read_text())
        if tuple(record['spec']) != spec or tuple(record['rows']) != SOLVERS:
            raise ValueError(f'incomplete or inconsistent {key} runs')
        record['diagnostics'] = diagnostics(record['rows'])
        cases[key] = record
    return dict(basis='def2-svp', units='Eh', gradient=GRADIENT, budget=LIMIT, cases=cases)


def report(data):
    print(f"{'case':12s}"+''.join(f'{name:>13s}' for name in SOLVERS))
    for key, item in data['cases'].items():
        status = assess(item['rows'])
        print(f'{key:12s}'+''.join(f'{status[name]:>13s}' for name in SOLVERS))
    print('Lowest independently checked energy (Eh), higher solutions and failed checks')
    for key, item in data['cases'].items():
        rows = item['rows']
        diag = diagnostics(rows)
        best = f"{diag['energy']:.12f}" if diag['energy'] is not None else '--'
        print(f"{key:12s} {best:>18s}    {', '.join(diag['lowest'])}")
        for name, delta in diag['higher'].items():
            print(f"    {name:14s} higher      +{delta:.8f} Eh")
        for name, label in diag['issues'].items():
            row = rows[name]
            mode = f" mode={row['independent']:+.5g}" if 'independent' in row else ''
            print(f"    {name:14s} {label:11s} {row['status']} |g|={row['gradient']:.2g}{mode}")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--cases', nargs='+', choices=tuple(CASES))
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    if opts.run:
        opts.run.mkdir(parents=True, exist_ok=True)
        for label in opts.cases or CASES:
            target = opts.run/(label+'.json')
            target.write_text(json.dumps(measure(label), indent=1, allow_nan=False)+'\n')
    else:
        if opts.collect:
            opts.data.write_text(json.dumps(collect(opts.collect), indent=1, allow_nan=False)+'\n')
        report(json.loads(opts.data.read_text()))
