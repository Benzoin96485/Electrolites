"""ORCA 7 probes of DoTriplet plus core selection, outside ADC2 support.

    python -m benchmarks.radc_triplet_cvs_orca "$SCRATCH/oxygen-triplet" --run
    python -m benchmarks.radc_triplet_cvs_orca "$SCRATCH/oxygen-triplet"

Set ORCA_PATH to the directory containing the licensed executable for --run.
No ADC2 root is assigned from an accepted keyword or a zero exit code.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from .adc_core_valence_orca import input_deck
from .radc_triplet_orca import execute

DATA = Path(__file__).parent/'data'/'radc_triplet_cvs_orca7.json'


def inputs():
    for name in ('all', 'docvs', 'target', 'full', 'steom'):
        text = input_deck(name).replace('NRoots 4', 'NRoots 4 DoTriplet true')
        yield name, text



def read(folder, deck):
    data = (folder/'calc.inp').read_bytes()
    if data != deck.encode():
        raise ValueError('input differs from the triplet probe')
    rc = int((folder/'rc').read_text())
    raw = (folder/'calc.out').read_bytes()
    out = raw.decode()
    version = re.search(r'Program Version\s+(\S+)', out)
    ok = rc == 0 and 'ORCA TERMINATED NORMALLY' in out and 'error termination' not in out.lower()
    row = dict(case=folder.name, version=version[1] if version else None, status=rc, normal=ok,
               input_sha256=sha256(data).hexdigest(), output_sha256=sha256(raw).hexdigest(),
               svd_error='Error, in SVD compression' in out, roots=[])
    if not ok:
        return row
    steom = folder.name == 'steom'
    label = 'STEOM-CCSD RESULTS (TRIPLETS)' if steom else 'ADC(2) RESULTS (RHS)'
    section = out.partition(label)[2]
    roots = re.finditer(r'^IROOT=\s+(\d+):\s+([-\d.]+) au\s+([-\d.]+) eV(.*)$', section, re.M)
    for match in list(roots)[:4]:
        block = section[match.end():].split('IROOT=', 1)[0]
        root = dict(index=int(match[1]), hartree=float(match[2]), ev=float(match[3]))
        if steom:
            spin = re.search(r'<S\*\*2> =\s+([-\d.]+)', match[4])
            active = re.search(r'Percentage Active Character\s+([\d.]+)', block)
            root.update(spin_square=float(spin[1]) if spin else None,
                        active_percent=float(active[1]) if active else None)
            block = block.partition('Excitation in Canonical Basis')[2]
        amp = re.findall(r'^\s*([-\d.]+)\s+(\d+)\s+->\s+(\d+)', block.split('\n\n')[0], re.M)
        if amp:
            x, i, j = max(amp, key=lambda a: abs(float(a[0])))
            root.update(leading=[int(i), int(j), float(x)])
        row['roots'].append(root)
    if not steom:
        spectrum = out.partition('SPECTRUM FOR RIGHT TRANSITION MOMENTS')[2]
        lines = re.findall(r'^\s*0-1A\s*->\s*(\d+)-(\d+)A\s+([-\d.]+)\s+\S+\s+\S+\s+([-\d.]+)',
                           spectrum, re.M)
        row['right_length'] = [[int(i), int(m), float(e), float(f)] for i, m, e, f in lines[:4]]
    return row


def compare():
    """Contrast native labels with independent adcc valence and CVS roots."""
    from pyscf.data.nist import HARTREE2EV
    from .adc_core_valence import WATER
    from .adc_df import ao_fit
    from .radc_cvs import external_states
    from .radc_triplet import reference
    from .radc_triplet_cvs import mixed

    mf = reference(basis='cc-pvdz', atom=WATER)
    eri = ao_fit(mf.mol)
    row = dict(case='spin-controls')
    for name, ncvs, triplet in [('singlet', 0, False), ('triplet', 0, True), ('core', 1, True)]:
        ad = external_states(mf, ncvs, 4, eri, triplet=triplet)
        row[name+'_ev'] = (ad.excitation_energy*HARTREE2EV).tolist()
    core, x, delta = mixed(mf, nroots=4, fit=True, adcc=True)
    row.update(projected_core_ev=(core.E*HARTREE2EV).tolist(),
               t1_absorption_ev=x['energy_ev'][x['initial'] == 0].tolist(), errors=delta)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--run', action='store_true')
    p.add_argument('--adcc', action='store_true')
    args = p.parse_args()
    if args.run:
        args.directory.mkdir(parents=True)
    for case, text in inputs():
        folder = args.directory/case
        if args.run:
            execute((folder, text))
        print(json.dumps(read(folder, text)), flush=True)
    if args.adcc:
        print(json.dumps(compare()), flush=True)


if __name__ == '__main__':
    main()
