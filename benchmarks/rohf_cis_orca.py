"""Extract or regenerate the paired ORCA 7.0.0 ROHF input and output controls."""
import argparse
import json
from pathlib import Path
import re


DATA = Path(__file__).with_name('data') / 'rohf_cis_orca7.json'
FAILURES = ('Invalid subblock requested', 'Rebuilding of the RPA subspace failed',
            'the ROHF CIS/RPA equations have not converged')


def _spectrum(text, gauge, n):
    title = f'ABSORPTION SPECTRUM VIA TRANSITION {gauge} DIPOLE MOMENTS'
    block = text.split(title)[1].split('SPECTRUM')[0]
    rows = re.findall(r'^ +0-\d+A +-> +(\d+)-\d+A +([-\d.]+) +[-\d.]+ +[-\d.]+ +([-\d.]+)',
                      block, re.M)
    if [int(r[0]) for r in rows] != list(range(1, n+1)):
        raise ValueError(f'incomplete {gauge} spectrum')
    return [float(r[1]) for r in rows], [float(r[2]) for r in rows]


def _vectors(states, tda):
    pattern = (r'(\d+)\(\d+\) -> +(\d+)\(\d+\) +: +[0-9.]+ \('
               + (r'c= +([-\d.]+)' if tda else r'x\+y= +([-\d.]+),x-y= +([-\d.]+)'))
    rows = []
    for state in states:
        coeff = {(int(i), int(a)): list(map(float, vals))
                 for i, a, *vals in re.findall(pattern, state)}
        if len(coeff) != len(states) or (rows and coeff.keys() != rows[0].keys()):
            raise ValueError('need complete eigenvectors, check TPrint')
        rows.append(coeff)
    pairs = sorted(rows[0])
    keys = ['x'] if tda else ['plus', 'minus']
    return dict(pairs=[list(p) for p in pairs],
                **{key: [[r[p][j] for p in pairs] for r in rows] for j, key in enumerate(keys)})


def extract(directory):
    deck = (directory / 'calc.inp').read_text()
    text = (directory / 'calc.out').read_text()
    if not re.search(r'Program Version +7\.0\.0 ', text):
        raise ValueError('expected ORCA 7.0.0')
    n = int(re.search(r'NRoots +(\d+)', deck)[1])
    dim = int(re.search(r'Dimension of the eigenvalue-problem +\.\.\. +(\d+)', text)[1])
    e0 = float(re.search(r'^Total Energy +: +([-\d.]+) Eh', text, re.M)[1])
    groups = re.findall(r'operator +\d+: +(\d+) orbitals +(\d+) electrons n\(mue\)', text)
    if len(groups) != 2:
        raise ValueError('missing ROHF occupation groups')
    result = dict(input=deck, dimension=dim, scf_energy=e0,
                  orbital_electron_counts=[list(map(int, group)) for group in groups])
    if 'ORCA TERMINATED NORMALLY' not in text:
        for reason in FAILURES:
            if reason in text and 'error termination in CIS' in text:
                return dict(result, failure=reason)
        raise ValueError(f'unrecognized failure in {directory}')
    states = re.split(r'^STATE +\d+: +E=', text, flags=re.M)[1:]
    if len(states) != n:
        raise ValueError(f'incomplete root list in {directory}')
    e, fl = _spectrum(text, 'ELECTRIC', n)
    ev, fv = _spectrum(text, 'VELOCITY', n)
    if e != ev:
        raise ValueError('inconsistent spectrum energies')
    if n == dim:
        result['vectors'] = _vectors(states, 'TDA true' in deck)
    return dict(result, energy_ev=e, f_length=fl, f_velocity=fv)


def collect(root):
    data = {}
    for group in ('tiny', 'base', 'high'):
        for path in sorted((root / group).glob('*-tda')):
            name = group+'/'+path.name[:-4]
            data[name] = {mode: extract(root / (name+'-'+mode)) for mode in ('tda', 'rpa')}
    if len(data) != 24:
        raise ValueError('expected all 24 TDA/RPA pairs')
    # Keep the relaxed-threshold rerun separate from the failed RPA solve.
    data['windows/h4'] = {mode: extract(root / ('windows/h4-'+mode)) for mode in ('tda', 'rpa')}
    return data


def probes(data):
    """Supplementary orbital-window inputs derived from the original jobs."""
    def window(deck, bounds, both=False):
        lines = ''.join(f' OrbWin[{index}] = {bounds}\n' for index in range(1+int(both)))
        return deck.replace('%cis\n', '%cis\n'+lines)

    for mode in ('tda', 'rpa'):
        for name, n in [('nh2', 4), ('ch2', 3)]:
            deck = data['base/'+name][mode]['input']
            automatic = deck.replace(' NoFrozenCore', '')
            for tag, inp in [
                ('windows/sv', window(deck, f'{n},-1,-1,-1')),
                ('windows/dv', window(deck, f'0,{n-1},5,-1')),
                ('windows/dsv', window(deck, '1,-1,-1,-1')),
                ('ranges/core', window(automatic, '1,-1,-1,-1')),
                ('ranges/auto', automatic),
                ('ranges/both', window(deck, f'1,{n-1},5,23', True)),
            ]:
                group, label = tag.split('/')
                yield f'{group}/{name}-{label}-{mode}', inp
        deck = data['base/h2op'][mode]['input'].replace('! ROHF', '! RHF')
        deck = deck.replace('xyz 1 2', 'xyz 0 1')
        yield 'ranges/rhf-ref-'+mode, deck
        yield 'ranges/rhf-explicit-'+mode, window(deck, '1,4,5,23')
        yield 'ranges/rhf-core-'+mode, window(deck, '1,-1,-1,-1')


def ranges(root):
    data = collect(root)
    results = {}
    for name, deck in probes(data):
        directory = root / name
        if (directory / 'calc.inp').read_text() != deck:
            raise ValueError(f'probe input changed in {name}')
        mol, _, mode = directory.name.split('-')
        if mol == 'rhf':
            text = (directory / 'calc.out').read_text()
            if 'ORCA TERMINATED NORMALLY' not in text:
                raise ValueError(f'incomplete RHF run in {name}')
            dim = re.search(r'Dimension of the .*eigenvalue problem +\.\.\. +(\d+)', text)
            e, _ = _spectrum(text, 'ELECTRIC', 6)
            results[name] = dict(dimension=int(dim[1]), energy_ev=e)
        else:
            row = extract(directory)
            full = data['base/'+mol][mode]
            equal = {k: row[k] == full[k] for k in ('energy_ev', 'f_length', 'f_velocity')}
            results[name] = dict(dimension=row['dimension'], equal_to_full=equal)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', type=Path, help='write inputs to new subdirectories')
    group.add_argument('--read', type=Path, help='extract raw outputs as JSON on stdout')
    group.add_argument('--ranges', type=Path, help='check supplementary orbital-window probes')
    args = parser.parse_args()
    if args.write:
        data = json.loads(DATA.read_text())
        decks = {name+'-'+mode: row['input'] for name, pair in data.items()
                 for mode, row in pair.items()}
        decks.update(probes(data))
        for name, inp in decks.items():
            directory = args.write / name
            directory.mkdir(exist_ok=False, parents=True)
            (directory / 'calc.inp').write_text(inp)
    elif args.ranges:
        print(json.dumps(ranges(args.ranges), indent=2))
    else:
        print(json.dumps(collect(args.read), indent=2))
