"""Three-shell SOC matrix fits, spin-mixed levels and ORCA 7.0.0 controls.

    python benchmarks/ailft_three_soc.py --systems [--gpu]
    python benchmarks/ailft_three_soc.py --decks DIR
    python benchmarks/ailft_three_soc.py --extract DIR
    python benchmarks/ailft_three_soc.py [--gpu]  # compare archived numbers

See docs/M4_AILFT_THREE_SOC.md. ORCA is not needed for the archived checks.
"""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf.data.nist import HARTREE2WAVENUMBER as CM

from electrolites import ailft, ailft_shells as sh, ailft_three as three
from electrolites import ailft_three_soc as soc

if __package__:
    from . import ailft_three as base
else:
    import ailft_three as base

DATA = Path(__file__).with_name('data') / 'ailft_three_soc_orca7.json'
EV = base.EV
ORCA_CM = 219474.63107  # ORCA 7.0.0, cm^-1 per Eh


def _compare_devices(cpu, gpu):
    c, g = cpu.soc.blocks[0], gpu.soc.blocks[0]
    if cpu.soc.undetermined != gpu.soc.undetermined:
        raise AssertionError('inconsistent rank')
    errors = {
        'z': np.max(abs(cpu.somf-gpu.somf)),
        'zeta': max(abs(x-gpu.zeta[k]) for k, x in cpu.zeta.items()),
        'SOC': np.max(abs(c.reference-g.reference)),
        'fit': np.max(abs(c.fitted-g.fitted)),
        'E': np.max(abs(c.energies-g.energies)),
        'Efit': np.max(abs(c.fitted_energies-g.fitted_energies)),
    }
    print('max |CPU-GPU| Eh', ' '.join(f'{k}={v:.4g}' for k, v in errors.items()))
    if max(errors.values()) > 5.e-9:
        raise AssertionError(errors)


def systems(gpu):
    """Repeat physical fits using identical input orbitals and exact SOMF."""
    if gpu:
        import cupy as cp
        print('Device', cp.cuda.runtime.getDeviceProperties(0)['name'])
    for name in ('Ni2+', 'NiW2'):
        mf, mo = base.one_shell.reference(name)
        one = ailft.ailft(mf, 8, mo_coeff=mo, soc='exact', conv_tol=1.e-11)
        mo, cols, ne = sh.add_shell(mf, one, '2p')
        two = sh.two_shell(mf, mo, cols, ne, soc='exact')
        print(name, 'MO indices', cols, '1s=0')
        for key, opts in [('full', {}), ('one-hole', {'core_holes': 1}),
                          ('pd', {'limits': {'1s': (2, 2)}}), ('d', {'core_holes': 0})]:
            for backend in (('cpu', 'gpu') if gpu else ('cpu',)):
                start = time.perf_counter()
                x = three.three_shell(mf, mo, cols | {'1s': [0]}, ne+2, soc='exact',
                                      backend=backend, **opts)
                fit = x.soc
                b, = fit.blocks
                gaps = b.energies-b.energies[0]
                fgap = b.fitted_energies-b.fitted_energies[0]
                zeta = [CM*x.zeta[k] for k in fit.parameter_order]
                print(f'{key:9s} {backend} seconds={time.perf_counter()-start:.2f} '
                      f'dim={len(b.states)} rank={fit.rank}/{fit.nparameter} '
                      f'orbital zeta p,d={zeta[0]:.6f},{zeta[1]:.6f} '
                      f'SOC RMS={fit.matrix_rms*CM:.6g} '
                      f'gap RMS={np.sqrt(np.mean((gaps-fgap)**2))*CM:.6g} cm^-1')
                if backend == 'cpu':
                    cpu = x
                    if key == 'pd':
                        print('pd limit max |delta z| Eh', np.max(abs(two.somf-x.somf[:, 1:, 1:])))
                    if key == 'd':
                        print('d limit max |delta z| Eh', np.max(abs(one.somf-x.somf[:, 4:, 4:])))
                else:
                    _compare_devices(cpu, x)


def _simple(kind, *, aniso=False, p='1.0', d='0.25', n=None):
    # Explicit numerical fields. No dependence on template or fit defaults.
    indices = {'spd': range(9), 'pd': range(1, 9), 'p': range(1, 4), 'd': range(4, 9)}[kind]
    header = {'spd': 'LFTCase 1s2p3d', 'pd': 'LFTCase 2p3d',
              'p': 'Shell_PQN= 0, 2, 0, 0', 'd': 'Shell_PQN= 0, 0, 3, 0'}[kind]
    n = n or 2*len(indices)-1
    roots = 'Mult= 3, 1\nNRoots= 36, 45' if n == 16 else f'Mult= 2\nNRoots= {len(indices)}'
    diag = ([0., 15.1, 16.2, 16.9, 30.4, 31.6, 32.35, 33.6, 30.8] if aniso else
            [0.] + [15.]*3 + [30.]*5)
    f = ''.join(f'  {i}   {i} "{diag[j]:.9f}"\n' for i, j in enumerate(indices))
    params = ''.join(f'{k} = 0.00000000\n' for k in base.NAMES if set(k[2:]) <= set(kind))
    z = (f'ZETA_P = {p}\n' if 'p' in kind else '') + (f'ZETA_D = {d}\n' if 'd' in kind else '')
    xyz = '2 3' if n == 16 else '1 2'
    return (f'%lft\nNEl= {n}\n{header}\n{roots}\nDoRAS false\nPARAMETERS\n{params}end\n'
            f'PARAMETERS\n{z}end\nFUNCTIONS\n{f}end\nDoABS false\nend\n'
            f'*xyz {xyz}\nNi 0 0 0\n*\n')


def decks():
    out = {}
    for kind in ('spd', 'pd'):
        for name, kwargs in [('', {}), ('-aniso', {'aniso': True}),
                             ('-p', {'d': '0'}), ('-d', {'p': '0'})]:
            out[kind+name] = _simple(kind, **kwargs)
    out['spd-Cu'] = out['spd'].replace('1 2\nNi', '2 2\nCu')
    out['spd-pqn'] = out['spd'].replace('LFTCase 1s2p3d', 'Shell_PQN= 1, 2, 3, 0')
    out['spd-repeat'] = out['spd']
    out['spd-electron'] = _simple('spd', n=1)
    out['spd-holes'] = _simple('spd', n=16)
    for k in ('p', 'd'):
        for name, value in [('small', '.036749324'), ('quarter', '.25'), ('one', '1.0')]:
            out[k+'-'+name] = _simple(k, **{k: value})
    out['p-electron'] = out['p-quarter'].replace('NEl= 5', 'NEl= 1')
    out['p-label'] = out['p-quarter'].replace('Shell_PQN= 0, 2, 0, 0', 'LFTCase 2p')
    for k in ('all_drop', 'ras_drop', 'orig', 'orig_drop'):
        params = 'PARAMETERS\nZETA_P = 11.341\nZETA_D = 0.085\nend\n'
        out[k] = base.deck(k).replace('FUNCTIONS', params+'FUNCTIONS')
    return out


def _entries(deck):
    params = {k: float(v) for k, v in re.findall(
        r'^([FGR]\d[spd]+|ZETA_[PD]) = ([.\d-]+)$', deck, re.M)}
    field = {(int(i), int(j)): float(x) for i, j, x in re.findall(
        r'^ +(\d+) +(\d+) "([.\d-]+)"', deck, re.M)}
    electrons = int(re.search(r'NEl= (\d+)', deck)[1])
    return params, field, electrons


def extract(deck, path):
    """Check echoed decks, actual parameters, root counts and completion."""
    text = path.read_text()
    params, field, electrons = _entries(deck)
    names = {k: float(x) for k, x in re.findall(
        r'^ +\d+ +([FGR]\d[SPD]+|ZETA_[PD]) +([-0-9.]+) *$', text, flags=re.M)}
    entries = {(int(i), int(j)): float(x) for i, j, x in re.findall(
        r'^ +\d+ +H\((\d+),(\d+)\) +([-0-9.]+)', text, flags=re.M)}
    echo = [x.strip() for x in re.findall(r'^\| +\d+> (.*)$', text, re.M) if x.strip()]
    if (not re.search(r'Program Version\s+7\.0\.0\b', text) or 'FATAL ERROR' in text
            or 'ORCA TERMINATED NORMALLY' not in text or 'Doing QDPT with ONLY SOC!' not in text
            or echo != [x.strip() for x in deck.splitlines()] + ['****END OF INPUT****']
            or not re.search(fr'Number of electrons += {electrons}\b', text)
            or entries != field or names != {k.upper(): round(v, 6) for k, v in params.items()}):
        raise ValueError(f'{path}: check the version, termination, fields and parameters')
    counts = ((30, 35) if 'DoRAS true' in deck else (36, 45)) if electrons == 16 else (
        1+max(i for i, j in field),)
    mult = ['3', '1'] if electrons == 16 else ['2']
    roots = re.findall(r'^ROOT +(\d+): +E= +([-0-9.]+) Eh', text, re.M)
    if ([int(i) for i, x in roots] != [i for n in counts for i in range(n)]
            or re.findall(r'Solving CI problem for multiplicity +(\d+)', text) != mult):
        raise ValueError(f'{path}: incomplete spin-free CI')
    table = text.split('Eigenvalues:     cm-1')[1].split('The threshold for printing')[0]
    lines = re.findall(r'^ *(\d+): +([.\d-]+) +([.\d-]+)', table, re.M)
    if [int(j) for j, *_ in lines] != list(range(sum(x*int(y) for x, y in zip(counts, mult)))):
        raise ValueError(f'{path}: incomplete set of SOC levels')
    gaps = [float(x) for _, x, y in lines]
    if any(abs(x*EV/ORCA_CM-float(y)) > .000052 for x, (_, _, y) in zip(gaps, lines)):
        raise ValueError(f'{path}: inconsistent printed energy units')
    low = float(re.search(r'Lowest eigenvalue of the SOC matrix: +([-0-9.]+) Eh', text)[1])
    return {'spin_free_Eh': [float(x) for i, x in roots], 'lowest_Eh': low, 'gaps_cm': gaps}


def forward(deck, backend):
    """Use closed spectator shells for the one- and two-shell controls."""
    params, field, n = _entries(deck)
    nmo = 1+max(i for i, j in field)
    indices = {3: base.ORDER[1:4], 5: base.ORDER[4:], 8: base.ORDER[1:], 9: base.ORDER}[nmo]
    limits = {}
    for s in three.layout():
        if s.start not in indices:
            limits[s.label] = (2*s.size, 2*s.size)
            n += 2*s.size
    v = np.zeros((9, 9))
    for (i, j), x in field.items():
        a, b = indices[i], indices[j]
        v[a, b] = v[b, a] = x
    zeta = {'2p': params.pop('ZETA_P', 0.), '3d': params.pop('ZETA_D', 0.)}
    opts = dict(limits=limits, core_holes=1 if 'DoRAS true' in deck else None, backend=backend)
    sf = three.spectrum(v, params, n, **opts)
    return (np.concatenate([sf[s] for s in sorted(sf, reverse=True)]),
            soc.spectrum(v, params, zeta, n, **opts))


def compare(data, gpu):
    print('ORCA 7.0.0 vs Electrolites in eV')
    print('case           levels   max spin-free   lowest SOC   max SOC gap    ORCA max Kramers gap')
    largest = 0.
    for name, deck in decks().items():
        x = data[name]
        sf, e = forward(deck, 'cpu')
        if gpu:
            gf, g = forward(deck, 'gpu')
            largest = max(largest, np.max(abs(gf-sf)), np.max(abs(g-e)))
        ref = np.array(x['gaps_cm'])*EV/ORCA_CM
        dsf = np.max(abs(sf-EV*np.array(x['spin_free_Eh'])))
        de = e[0]-EV*x['lowest_Eh']
        dg = np.max(abs((e-e[0])-ref))
        kr = ''
        if _entries(deck)[2] % 2:
            kr = f'{np.max(abs(ref[::2]-ref[1::2])):.9f}'
            if np.max(abs(e[::2]-e[1::2])) > 2.e-9:
                raise AssertionError('lost Kramers degeneracy')
        print(f'{name:15} {len(e):4} {dsf:15.7g} {de:12.7g} {dg:13.7g}    {kr}')
        if name != 'orig' and dsf > 3.e-9:
            raise AssertionError(f'{name}: inconsistent spin-free controls')
        if name.startswith(('pd', 'd-')) and dg > 8.e-7:
            raise AssertionError(f'{name}: inconsistent one- or two-shell control')
    if gpu:
        print(f'Maximum CPU/GPU absolute difference {largest:.6g} eV')
        if largest > 1.e-8:
            raise AssertionError('CPU/GPU mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--systems', action='store_true')
    mode.add_argument('--decks', type=Path)
    mode.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.systems:
        return systems(args.gpu)
    if args.decks:
        for name, text in decks().items():
            path = args.decks / name
            path.mkdir(exist_ok=True, parents=True)
            (path / 'calc.inp').write_text(text)
        return
    if args.extract:
        out = {k: extract(v, args.extract / k / 'calc.out') for k, v in decks().items()}
        args.data.write_text(json.dumps(out, indent=1)+'\n')
    compare(json.loads(args.data.read_text()), args.gpu)


if __name__ == '__main__':
    main()
