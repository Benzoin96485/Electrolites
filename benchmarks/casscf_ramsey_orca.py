"""Probe ORCA 7 nuclear moment response in a small CASSCF(2,2) singlet.

Use --write to generate separate inputs, --orca /absolute/path/to/orca
to generate and run them, or neither to re-read a completed directory.
"""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks.casscf_ramsey import H3, reference
from electrolites import casscf_ramsey

PAIRS = [(0, 1), (0, 2), (1, 2)]
FLAGS = ('ssall', 'ssfc', 'sssd', 'sspso', 'ssdso')
CASES = {('cas' if cas else 'hf')+('' if f == 'ssall' else '-'+f): (cas, f)
         for cas in (False, True) for f in FLAGS}
CASES.update({'cas-shift': (True, 'shift'), 'cas-ssdso-shift': (True, 'ssdso,shift')})
CAS = """%casscf
 NEl 2
 NOrb 2
 Mult 1
 NRoots 1
end
"""


def deck(name):
    cas, flag = CASES[name]
    xyz = H3.replace('; ', '\n')
    return f"""! RHF 6-31G NoAutoStart VeryTightSCF Bohrs NoSym AutoAux
{CAS if cas else ''}* xyz 1 1
{xyz}
*
%eprnmr
 Ori 0.0, 0.0, 0.0
 Tol 1e-10
 PrintReducedCoupling true
 Nuclei = all H {{ {flag} }}
end
"""


def parse(log, prop):
    normal = 'ORCA TERMINATED NORMALLY' in log
    error = re.search(r'ERROR \(CASSCFRESP\): (.*)', log)
    if error:
        return dict(error=error[1])
    if not normal:
        raise ValueError('ORCA did not finish and no CASSCF response diagnostic was found')
    energy = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[-1])
    enabled = bool(re.search(r'Spin-spin couplings\s+\.\.\. YES .*3 pairs', log))
    table = 'NMR SPIN-SPIN COUPLING CONSTANTS' in log
    shield = 'CHEMICAL SHIELDING SUMMARY' in log
    data = dict(energy=energy, enabled=enabled, table=table, shielding=shield)
    if '&pairsTotalSSCIso' in prop:
        info = prop.split('&pairsInfo', 1)[1].splitlines()[3:6]
        rows = prop.split('&pairsTotalSSCIso', 1)[1].splitlines()[3:6]
        result = {}
        for pair, value in zip(info, rows):
            index, a, za, b, zb = map(int, pair.split())
            row, j = value.split()
            if index != int(row) or za != zb or za != 1:
                raise ValueError('unexpected ORCA pair metadata')
            result[min(a, b), max(a, b)] = float(j)
        if set(result) != set(PAIRS):
            raise ValueError('expected exactly three distinct proton pairs')
        data['j'] = np.array([result[p] for p in PAIRS])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    for name in CASES:
        folder = args.path/name
        if args.write or args.orca:
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'r.inp').write_text(deck(name))
        if args.orca:
            # A property-specific refusal is one of the expected outcomes.
            with (folder/'r.out').open('w') as out:
                subprocess.run([args.orca.resolve(), 'r.inp'], cwd=folder, stdout=out,
                               stderr=subprocess.STDOUT, check=False)
    if args.write and not args.orca:
        return
    mc = reference('h3')
    hf = casscf_ramsey.spin_spin(mc._scf, pairs=PAIRS)
    for name, (cas, flag) in CASES.items():
        folder = args.path/name
        if (folder/'r.inp').read_text() != deck(name):
            raise ValueError(f'unexpected input in {folder}')
        prop = folder/'r.property.txt'
        info = parse((folder/'r.out').read_text(), prop.read_text() if prop.exists() else '')
        print(name, info)
        if 'j' in info and not cas:
            key = 'total' if flag == 'ssall' else flag[2:]
            err = np.max(abs(hf['J_iso'][key]-info['j']))
            print(f'  max RHF |delta J| = {err:.4g} Hz')
        if cas and 'energy' in info:
            print(f"  CASSCF energy difference = {mc.e_tot-info['energy']:.3g} Eh")


if __name__ == '__main__':
    main()
