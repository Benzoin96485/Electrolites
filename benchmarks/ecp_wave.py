"""Finite wavelength absorption of O 1s transitions with scalar ECPs."""
import argparse
import json
from pathlib import Path
import re

from benchmarks.ecp_transient import inputs as initial, repeats, run, solve
from electrolites import xas

DATA = Path(__file__).with_name('data')/'ecp_wave_orca7.json'


def inputs():
    for key, deck in [*initial(), *repeats()]:
        if key in ('hio_tda', 'iooh_td10', 'io_tda6', 'teo_tda', 'iooh_loc0'):
            yield key, deck.replace('  ETol ', '  DoFullSemiclassical true\n  ETol ')


def collect(root):
    data = {}
    for key, deck in inputs():
        folder = root/key
        text = (folder/'calc.out').read_text()
        if (deck != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text):
            raise ValueError(f'incomplete input or output in {folder}')
        count = int(re.search(r'NRoots (\d+)', deck)[1])
        for label, n in [('ABSORPTION', count), ('TRANSIENT ABSORPTION', 10)]:
            if label.startswith('TRANSIENT') and 'DoTrans All' not in deck:
                continue
            result = {}
            for key_out, kind in [('f_semiclassical', label),
                                  ('R_semiclassical_cgs', label.replace('ABSORPTION', 'CD'))]:
                block = text.split(kind+' SPECTRUM VIA FULL SEMI-CLASSICAL', 1)[1]
                found = re.findall(r'^ +(\d+)-\d+A +-> +(\d+)-\d+A +(.*)$',
                                   '\n'.join(block.splitlines()[:n+5]), re.M)
                pairs = [[int(a), int(b)] for a, b, _ in found]
                ev = [float(s.split()[0]) for _, _, s in found]
                if (len(found) != n or len(set(map(tuple, pairs))) != n
                        or result.setdefault('pairs', pairs) != pairs
                        or result.setdefault('energy_ev', ev) != ev):
                    raise ValueError(f'mismatched {key} transitions for {kind}')
                result[key_out] = [float(s.split()[3]) for _, _, s in found]
            if label == 'ABSORPTION':
                data[key] = dict(result, input=deck)
            else:
                data[key]['transient'] = result
    return data


def compare(key, ref, gpu=False, points=110, grid=None):
    td = solve(key, gpu)
    td.nstates = len(ref['energy_ev'])
    loc = '_loc' in key
    window = (0, 0, -1, -1)
    if td.mol.spin:
        window = window, window
    results = {}
    for path in ('canonical', 'center', 'straight'):
        a = xas.analyze(td, window, xasloc=(0, 1) if loc else None,
                        core_fock='orbital' if loc else 'projected', ecp_path=path,
                        angular_points=points, multipoles=True, semiclassical=True,
                        ecp_grid=grid if path != 'canonical' else None,
                        transient='all' if 'transient' in ref else None)
        for mode, out, native in [('ground', a, ref), ('pairs', a.get('transient'), ref.get('transient'))]:
            if native is None:
                continue
            pairs = list(zip(out['initial'], out['final'])) if mode == 'pairs' else [
                (0, i+1) for i in range(td.nstates)]
            ix = [pairs.index(tuple(ij)) for ij in native['pairs']]
            f = out['f_semiclassical'][ix]
            results.setdefault(path, {})[mode] = dict(
                energy_ev=float(abs(out['energy_ev'][ix]-native['energy_ev']).max()),
                difference=float(abs(f-native['f_semiclassical']).max()),
                R_semiclassical_cgs=float(abs(out['R_semiclassical_cgs'][ix]-native['R_semiclassical_cgs']).max()),
                higher_orders=float(abs(f-out['f_second_velocity'][ix]).max()))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--write', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--points', type=int, default=110)
    p.add_argument('--grid', type=int, nargs=2, metavar=('NRAD', 'NANG'))
    p.add_argument('systems', nargs='*')
    args = p.parse_args()
    if args.orca:
        if args.root is None:
            p.error('--orca requires a fresh --root')
        run(args.root, args.orca, args.jobs, inputs())
    data = collect(args.root) if args.root else json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for key in args.systems or data:
        print(key, compare(key, data[key], args.gpu, args.points, args.grid), flush=True)
