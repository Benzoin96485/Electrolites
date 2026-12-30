"""Rebuild the ORCA 7 distant-pair controls, or parse an existing run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import subprocess

from benchmarks.dlpno_distant_audit import geometry


# Tag, requested reference, spectator, spectator z coordinate in angstrom.
SPECTATORS = [('bare', 'RHF', None, 0.), ('rad', 'ROHF', 'H', 45.),
              ('far', 'ROHF', 'H', 80.), ('rev', 'ROHF', 'H', -45.),
              ('qro', 'UHF', 'H', 45.), ('he', 'RHF', 'He', 45.)]


def deck(ref, atoms, spin, basis='def2-SVP', method='CCSD', off=False):
    opts = '%mdci TCutDOij 0 end' if off else ''
    xyz = ''.join(f'{s} {x:.12f} {y:.12f} {z:.12f}\n' for s, x, y, z in atoms)
    return (f'! {ref} DLPNO-{method} {basis} def2-SVP/C VeryTightSCF NormalPNO NoAutoStart\n'
            f'{opts}\n* xyz 0 {spin+1}\n{xyz}*\n')


def cases():
    for d in (10, 14):
        base, _, _ = geometry('closed', d)
        for tag, ref, atom, z in SPECTATORS:
            atoms = base+[(atom, 0., 0., z)] if atom else base
            for mode in ('reg', 'off'):
                yield f'{tag}{d}_{mode}', deck(ref, atoms, int(atom == 'H'), off=mode == 'off')
        for tag, case in (('cl', 'closed'), ('db', 'doublet'), ('tr', 'triplet')):
            atoms, _, spin = geometry(case, d)
            if spin:
                yield f'{tag}{d}_cc', deck('ROHF', atoms, spin)
            yield f'{tag}{d}_mp2', deck('UHF' if spin else 'RHF', atoms, spin, method='MP2')
    for d in (6, 7, 8):
        atoms, _, _ = geometry('crossed', d)
        for label, method in [('cc', 'CCSD'), ('mp2', 'MP2')]:
            yield f'x{d}_{label}', deck('RHF', atoms, 0, 'STO-3G', method)


def ledger_cases():
    for kind in ('hfld', 'led'):
        header = 'HFLD' if kind == 'hfld' else 'DLPNO-CCSD LED NormalPNO'
        opts = 'DoLEDHF True' if kind == 'hfld' else ''
        for name in ('closed', 'doublet', 'triplet'):
            ref = 'RHF' if name == 'closed' else 'ROHF'
            for d in (10, 14):
                atoms, nleft, spin = geometry(name, d)
                xyz = ''.join(f'{s}({1+(i>=nleft)}) {x:.12f} {y:.12f} {z:.12f}\n'
                              for i, (s, x, y, z) in enumerate(atoms))
                for prefix, cut in [('', ''), ('off-', 'TCutDOij 0 ')]:
                    inp = (f'! {header} {ref} def2-SVP def2-SVP/C NoRI NoCOSX VeryTightSCF NoAutoStart\n'
                           f'%mdci PrintLevel 3 {cut}{opts} end\n* xyz 0 {spin+1}\n{xyz}*\n')
                    yield f'{prefix}{kind}-{name}-{d}', inp


def read(text, off):
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError('Incomplete calculation')
    version = re.search(r'Program Version\s+(\S+)', text)[1]
    scf = float(re.search(r'Total Energy\s+:\s+(-?\d+\.\d+) Eh', text)[1])
    total = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
    terms = {k: float(v) for k, v in re.findall(
        r'E\(CORR\)\((strong-pairs|weak-pairs)\)\s+\.\.\.\s+(\S+)', text)}
    row = dict(version=version, scf=scf, total=total, **terms)
    if 'Inter-fragment dispersion' in text:
        row['dispersion'] = float(re.search(r'Inter-fragment dispersion\s+(\S+)', text)[1])
    if 'Intra weak pairs' in text:
        intra = float(re.search(r'Intra weak pairs.*?sum=\s+(\S+)', text)[1])
        inter = float(re.search(r'Inter weak pairs\s+(\S+)', text)[1])
        strong = float(re.search(r'(?m)^Dispersion \(strong pairs\)\s+(\S+)', text)[1])
        row.update(intra_weak=intra, inter_weak=inter, dispersion=strong+inter,
                   weak_residual=row['weak-pairs']-intra-inter)
    if off:
        assert float(re.search(r'TCutDOij:\s+(\S+)', text)[1]) == 0.
        return row
    # The FIRST report follows dipole screening. Later reports can include
    # crude MP2 eliminations, which must not be summed with this quantity.
    block = re.split(r'TCutPre\s+=\s+\S+', text, maxsplit=1)[1]
    key = r'sum of pair energies estimated for screened out pairs'
    before, values = re.split(key, block, maxsplit=1, flags=re.I)
    counts = re.findall(r'(\d+) OF\s+(\d+) (?:[AB]{2} )?PAIRS WERE SKIPPED', before)
    if values.startswith(':'):
        dip = [float(v) for v in re.findall(
            r'(?:alpha|beta)/(?:alpha|beta)\s+\.\.\.\s+(\S+) Eh', values[:250])]
        assert len(dip) == 3
    else:
        dip = [float(re.search(r'\.\.\.\s+(\S+) Eh', values[:96])[1])]
    return dict(row, skipped=[int(n) for n, _ in counts],
                candidates=[int(n) for _, n in counts], dipole=sum(dip))


def calculate(job, *, work, orca):
    name, inp = job
    folder = work/name
    if orca:
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'calc.inp').write_text(inp)
        with (folder/'calc.out').open('w') as f:
            subprocess.run([orca, 'calc.inp'], cwd=folder, check=True, stdout=f,
                           stderr=subprocess.STDOUT)
    if (folder/'calc.inp').read_text() != inp:
        raise ValueError(f'Different input for {name}')
    return name, read((folder/'calc.out').read_text(), name.endswith('_off') or name.startswith('off-'))


def compare(runs):
    out = {}
    for d in (10, 14):
        for tag, *_ in SPECTATORS:
            label = f'{tag}{d}'
            on, off = runs[label+'_reg'], runs[label+'_off']
            assert abs(on['scf']-off['scf']) < 1.e-10
            delta = on['total']-off['total']
            ref = runs[f'bare{d}_reg']
            baseline = ref['total']-runs[f'bare{d}_off']['total']
            out[label] = dict(dipole_ratio=on['dipole']/ref['dipole'],
                              on_minus_off=delta, double_difference=delta-baseline,
                              strong_delta=on['strong-pairs']-off['strong-pairs'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--orca', type=Path, help='Run new cases. Omit to read existing outputs.')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--ledger', action='store_true',
                        help='Run HFLD and LED with and without dipole prescreening.')
    args = parser.parse_args()
    run = partial(calculate, work=args.work, orca=args.orca.resolve() if args.orca else None)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = dict(pool.map(run, ledger_cases() if args.ledger else cases()))
    archive = dict(unit='Eh', runs=rows)
    if not args.ledger:
        archive['comparison'] = compare(rows)
    print(json.dumps(archive, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
