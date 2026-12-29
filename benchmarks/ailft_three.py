"""Three-shell forward CI vs ORCA 7.0.0 and orbital fits in two Ni systems.

    python benchmarks/ailft_three.py                     # stored CI energies
    python benchmarks/ailft_three.py --decks DIR         # prepare numeric inputs
    python benchmarks/ailft_three.py --extract DIR       # read DIR/<case>/calc.out
    python benchmarks/ailft_three.py --systems [--gpu]   # physical orbitals

The ORCA run can fail in spectroscopy *after* printing the spin-free roots.
Only complete CI outputs are accepted. See docs/M4_AILFT_THREE.md.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from electrolites import ailft, ailft_shells as sh, ailft_three as three

if __package__:
    from . import ailft as one_shell
else:
    import ailft as one_shell

DATA = Path(__file__).with_name('data') / 'ailft_three_orca7.json'
# ORCA uses s, pz, px, py, dz2, dxz, dyz, dx2-y2, dxy.
ORDER = np.array([0, 3, 1, 2, 6, 7, 5, 8, 4])
EV = 27.2113834  # ORCA 7.0.0, independently checked with the noninteracting case
NAMES = ('F0ss', 'F0pp', 'F2pp', 'F0dd', 'F2dd', 'F4dd', 'F0sp', 'G1sp',
         'F0sd', 'G2sd', 'F0pd', 'F2pd', 'G1pd', 'G3pd', 'R2sddd', 'R1sppd', 'R2sdpp')
# Numeric parameters of the Ni(II) -atno28 -1s2p3d_case template.
ATOM = [405.63, 85.88, 54.77, 23.31, 13.89, 9.14, 0., 0., 34.45, .54, 33.03,
        7.76, 6.42, 2.11, .12, 0., 0.]
MODEL = [15.7, 7.9, 1.2, 5.6, 1.25, .83, 8.6, .62, 7.4, .44, 6.2, 1.22,
         1.08, .93, .68, .45, -.69]
CONTROL = {'p_only': {}, 'dd': {'F0dd': 1.}, 'pp': {'F0pp': 1.}, 'ss': {'F0ss': 1.},
           'pd': {'F0pd': 1.}, 'test_sp': {'G1sp': .62}, 'r1': {'R1sppd': .45},
           'r2': {'R2sdpp': -.69}, 'rd': {'R2sddd': .68}}
TWO = ('pd0', 'pd1')
CASES = ('orig', 'orig_drop', 'ras', 'ras_drop', 'all', 'all_drop', 'all0', *CONTROL, *TWO)


def parameters(case):
    """The V entries in ORCA order, radial integrals in eV and RAS restriction."""
    if case in TWO:
        # Numeric 2p3d template with only F0dd varied, in the same executable.
        radial = {k: x for k, x in zip(NAMES, ATOM) if 's' not in k}
        radial['F0dd'] = float(case[-1])
        return {(i, i): (0. if i < 3 else 1138.35) for i in range(8)}, radial, False
    restricted = case.startswith(('orig', 'ras'))
    if case.startswith('orig'):
        diag = [0.] + [7656.31]*3 + [8794.66]*5
        radial = dict(zip(NAMES, ATOM))
    else:
        diag = [0., 15.1, 16.2, 16.9, 30.4, 31.6, 32.35, 33.6, 30.8]
        radial = dict(zip(NAMES, MODEL))
        if case in CONTROL:
            radial = dict.fromkeys(NAMES, 0.) | CONTROL[case]
    if case.endswith('_drop'):
        radial['F0dd'] = 0.
    if case == 'all0':
        radial.update({k: 0. for k in NAMES if k.startswith('R')})
    v = {}
    if case.startswith('all'):
        v = {(4, 0): .27, (2, 1): -.18, (5, 3): .22, (7, 4): -.31}
    v.update({(i, i): x for i, x in enumerate(diag)})
    return v, radial, restricted


def deck(case):
    v, p, restricted = parameters(case)
    field = ''.join(f'  {i}   {j} "{x:.9f}"\n' for (i, j), x in v.items())
    params = ''.join(f'{k} = {z:.8f}\n' for k, z in p.items())
    ras = 'DoRAS true\nRAS(16:4 1/5/0 0)' if restricted else 'DoRAS false'
    roots = '50, 140' if case.startswith('orig') else '36, 45'
    absorb = 'true' if case.startswith('orig') else 'false'
    n, label = 16, '1s2p3d'
    if case in TWO:
        n, label, roots, ras, absorb = 14, '2p3d', '25, 30', '', 'true'
    return (f'%lft\nNEl= {n}\nLFTCase {label}\nMult= 3, 1\nNRoots= {roots}\n{ras}\n'
            f'PARAMETERS\n{params}end\nFUNCTIONS\n{field}end\nDoABS {absorb}\nend\n'
            '*xyz 2 3\nNi 0 0 0\n*\n')


def extract(case, path):
    """Check the printed parameters, multiplicities and root counts first."""
    text = path.read_text()
    v, p, restricted = parameters(case)
    if not re.search(r'Program Version\s+7\.0\.0\b', text):
        raise ValueError(f'{path} expected ORCA 7.0.0')
    params = {k: float(x) for k, x in re.findall(
        r'^ +\d+ +([FGR]\d[SPD]+) +([-0-9.]+) *$', text, flags=re.M)}
    entries = {(int(i), int(j)): float(x) for i, j, x in re.findall(
        r'^ +\d+ +H\((\d+),(\d+)\) +([-0-9.]+)', text, flags=re.M)}
    if params != {k.upper(): x for k, x in p.items()} or entries != v:
        raise ValueError(f'{path} unexpected LFT parameters')
    counts = (30, 35) if restricted else (36, 45)
    if case in TWO:
        counts = (25, 30)
    roots = list(re.finditer(r'^ROOT +(\d+): +E= +([-0-9.]+) Eh', text, flags=re.M))
    if ([int(r[1]) for r in roots] != [j for n in counts for j in range(n)]
            or re.findall(r'Solving CI problem for multiplicity +(\d+)', text) != ['3', '1']):
        raise ValueError(f'{path} incomplete or unexpected spin-free CI roots')
    if 'FATAL ERROR' in text[:roots[-1].end()]:
        raise ValueError(f'{path} failed before CI was complete')
    after = text[roots[-1].end():]
    status = 'no fatal error detected'
    if 'FATAL ERROR' in after:
        n = 8 if case in TWO else 9
        if f'BLAS_Trace: INPUT DIMENSIONS A=0,0 B={n},{n}' not in after:
            raise ValueError(f'{path} unrecognized error after CI')
        status = 'BLAS_Trace failed after CI'
    return {'status': status, 'roots_Eh': [float(r[2]) for r in roots]}


def forward(case, drop=False):
    v, p, restricted = parameters(case)
    h = np.zeros((9, 9))
    order = ORDER[1:] if case in TWO else ORDER
    for (i, j), x in v.items():
        a, b = order[i], order[j]
        h[a, b] = h[b, a] = x
    if drop:  # Diagnostic only. Never change the orbital fit or production model.
        p['F0dd'] = 0.
    if case in TWO:
        # Closed spectator 1s with zero energy and no couplings. Match the
        # requested root counts of the complete 14-electron two-shell CI.
        s = three.spectrum(h, p, 16, limits={'1s': (2, 2)})
        return np.r_[s[1][:25], s[0][:30]]
    s = three.spectrum(h, p, 16, core_holes=1 if restricted else None)
    return np.r_[s[1], s[0]]


def compare(data):
    ref = {k: EV*np.array(x['roots_Eh']) for k, x in data.items()}
    print('ORCA 7.0.0 spin-free CI in eV')
    print('Status after the CI calculation:', {x['status'] for x in data.values()})
    print('case            roots   max absolute   max relative to ground   max absolute if F0dd=0')
    for case in CASES:
        e = forward(case)
        y = ref[case]
        err = np.max(abs(e-y))
        gap = np.max(abs((e-e.min())-(y-y.min())))
        zero = np.max(abs(forward(case, True)-y)) if parameters(case)[1]['F0dd'] else err
        print(f'{case:16s} {len(e):3d} {err:17.9g} {gap:22.9g} {zero:21.9g}')
    for a, b in ([('orig', 'orig_drop'), ('ras', 'ras_drop'), ('all', 'all_drop'), TWO]
                 + [('p_only', k) for k in CONTROL if k != 'p_only']):
        print(f'{a} vs {b} ORCA max shift {np.max(abs(ref[a]-ref[b])):.10g} eV')


def systems(gpu):
    """The same real orbitals for CPU and GPU, no imported ORCA matrices."""
    if gpu:
        import cupy as cp
        print('Device', cp.cuda.runtime.getDeviceProperties(0)['name'])
    for name in ('Ni2+', 'NiW2'):
        mf, mo = one_shell.reference(name)
        one = ailft.ailft(mf, 8, mo_coeff=mo, conv_tol=1.e-11)
        mo, cols, ne = sh.add_shell(mf, one, '2p')
        cols['1s'] = [0]
        print(name, 'MO indices', cols)
        for holes in (None, 1):
            for b in (('cpu', 'gpu') if gpu else ('cpu',)):
                x = three.three_shell(mf, mo, cols, ne+2, core_holes=holes, backend=b)
                f = x.casci
                print(f'{name} holes={holes} {b} rank={f.rank}/{f.nparameter} '
                      f'matrix RMS={f.matrix_rms:.10g} Eh energy RMS={f.energy_rms:.10g} Eh')
                print('Radial parameters (Eh)', f.slater)
                if b == 'cpu':
                    cpu = x
                else:
                    def diff(a, b):
                        return np.nanmax(abs(a-b))
                    print('CPU/GPU max |difference| (Eh) h1, h2, V, energies',
                          diff(cpu.h1, x.h1), diff(cpu.h2, x.h2), diff(cpu.casci.v, f.v),
                          max(diff(cpu.casci.energies[s], e) for s, e in f.energies.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--systems', action='store_true')
    modes.add_argument('--decks', type=Path)
    modes.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true', help='repeat orbital fits on GPU')
    args = parser.parse_args()
    if args.systems:
        systems(args.gpu)
    elif args.decks:
        for case in CASES:
            d = args.decks/case
            d.mkdir(exist_ok=True, parents=True)
            (d/'calc.lft.inp').write_text(deck(case))
    else:
        if args.extract:
            data = {k: extract(k, args.extract/k/'calc.out') for k in CASES}
            args.data.write_text(json.dumps(data, indent=2) + '\n')
        compare(json.loads(args.data.read_text()))


if __name__ == '__main__':
    main()
