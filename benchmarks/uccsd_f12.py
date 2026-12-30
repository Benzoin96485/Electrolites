"""Canonical UHF CCSD(2)F12 and external ORCA spin diagnostics.

    python -m benchmarks.uccsd_f12 --write-inputs /scratch/uhf
    python -m benchmarks.uccsd_f12 --check-outputs /scratch/uhf
    python -m benchmarks.uccsd_f12
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyscf import cc

from benchmarks.ccsd_f12 import DATA as RHF_DATA, FITTING, MP2_DATA, orca_input, read_orca
from benchmarks.mp2_f12 import reference
from electrolites._population import host
from electrolites.ccsd_f12 import UCCSDF12

DATA = MP2_DATA.with_name('uccsd_f12_orca7.json')
CASES = {'he': 'DT', 'ne': 'DT', 'h2o': 'DT', 'nh2': 'DT', 'ch3': 'D', 'o2': 'D'}


def diagnostic(f12):
    """Independent -sum |C_ab|²/gap by spin, with a direct product projection.

    This is a probe of the ORCA discrepancy, outside the energy implementation.
    No CC amplitudes enter. All occupied rows and columns are removed, then
    all virtual-virtual products within the orbital basis are excluded.
    """
    sp = f12.space
    if sp.nspin != 2:
        raise ValueError('spin diagnostic needs a UHF result')
    same, opposite = 0., 0.
    n = sp.nobs
    for s, t in ((0, 0), (0, 1), (1, 1)):
        o, p = sp.nocc[s], sp.nocc[t]
        es, et = f12.mo_energy[s], f12.mo_energy[t]
        for i, a in enumerate(sp.act[s]):
            for j, b in enumerate(sp.act[t]):
                if s == t and i <= j:
                    continue
                x, y = sp.start[s] + i, sp.start[t] + j
                r = host(sp.pair('f', x, y, s, t))
                if s != t:
                    w = (3 * r + host(sp.pair('f', y, x, s, t))) / 8
                else:
                    w = (r - r.T) / (4 * np.sqrt(2))
                w[:o, :] = 0
                w[:, :p] = 0
                w[:n, :n] = 0
                cab = (sp.fock[s] @ w + w @ sp.fock[t])[o:n, p:n]
                gap = es[o:, None] + et[None, p:] - es[a] - et[b]
                if np.any(gap <= 0):
                    raise ValueError('positive gaps required for the quadratic diagnostic')
                shift = float(np.sum(cab**2 / gap))
                if s == t:
                    same -= shift
                else:
                    opposite -= shift
    return opposite, same


def unrestricted_input(case, zeta, method):
    text = orca_input(case, zeta, method).replace('! ', '! UHF ', 1)
    return text.replace('* xyz 0 1', f"* xyz {case['charge']} {case['spin'] + 1}")


def compare(name, zeta, data, archive, rhf):
    case = data['cases'][name]
    mf = reference(case, data['basis'][zeta])
    if not case['spin']:
        # Identical, deliberately unpolarized alpha and beta orbitals.
        mf = mf.to_uhf()
    solver = cc.UCCSD(mf, frozen=case['frozen'] or None)
    solver.run(conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=100)
    if not solver.converged:
        raise RuntimeError('UCCSD not converged')
    triples = solver.ccsd_t()
    for method, approx in (('ri', 'C'), ('rid', 'D')):
        f12 = UCCSDF12(solver, None if name == 'he' else f'cc-pv{zeta}z-f12-optri',
                       FITTING[zeta], gamma=data['gamma'][zeta], approximation=approx).run()
        e0, ec, ef, es, et = archive[name][zeta][method]
        extra = ef - f12.e_f12
        os, ss = diagnostic(f12)
        controls = max(abs(mf.e_tot - e0), abs(f12.e_ccsd - ec),
                       abs(f12.e_cabs - es), abs(triples - et))
        closed = ef - rhf[name][zeta][method][2] if name in rhf else np.nan
        print(f'{name:4} {zeta} {approx} ' + ' '.join(f'{x:13.6e}' for x in
              (f12.e_f12, extra, os, ss, extra-os, extra-os-ss, controls, closed)), flush=True)


def main():
    data = json.loads(MP2_DATA.read_text())
    rhf = json.loads(RHF_DATA.read_text())['energies']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', choices=tuple(CASES), default=list(CASES))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--write-inputs', type=Path)
    mode.add_argument('--check-outputs', type=Path)
    args = p.parse_args()
    if not args.write_inputs:
        stored = json.loads(DATA.read_text())
        archive = stored['energies']
        if not args.check_outputs:
            print('case n B   F12         ORCA-local    OS probe      SS probe     '
                  'after OS      after both     controls      ORCA U-R')
    for name in args.cases:
        for zeta in CASES[name]:
            if not (args.write_inputs or args.check_outputs):
                compare(name, zeta, data, archive, rhf)
                continue
            for key in ('ri', 'rid'):
                label = f'{name}_{zeta}_{key}'
                if args.write_inputs:
                    out = args.write_inputs / label
                    out.mkdir(parents=True, exist_ok=True)
                    inp = unrestricted_input(data['cases'][name], zeta, key)
                    (out / 'calc.inp').write_text(inp)
                else:
                    path = args.check_outputs / label / 'calc.out'
                    delta = np.abs(read_orca(path) - archive[name][zeta][key])
                    spin = re.search(r'Expectation value of <S\*\*2>\s*:\s*([-.\d]+)',
                                     path.read_text())
                    if not spin or abs(float(spin[1]) - stored['s2'][name][zeta]) > 1e-6:
                        raise ValueError(f'{path}: spin expectation differs from archive')
                    print(f'{label:10}  {delta.max():10.3e}')
                    if not np.all(delta <= 1e-8):
                        raise ValueError(f'{path}: rerun differs from archive by {delta}')


if __name__ == '__main__':
    main()
