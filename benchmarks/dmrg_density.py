"""Unrelaxed and QD densities on identical fixed-orbital hydrogen chains."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import dmrg_nevpt2 as base
from electrolites import dmrg_density as density
from electrolites.dmrg_nevpt2 import DMRGQDNEVPT2

DATA = Path(__file__).with_name('data')/'dmrg_density_orca7.json'
CHAINS = (4, 5, 6, 7, 8)


def deck(k, mode, solver='csf'):
    qd = mode == 'qd'
    if mode not in ('qd', 'full', 'first'):
        raise ValueError('unknown density control')
    text = base.chain_deck(k, solver, 'SC' if qd else 'FIC')
    text = text.replace('NoIter MORead', 'KeepDens NoIter MORead')
    if qd:
        text = text.replace('NRoots 1', 'NRoots 2')
        spec = """    QDType QD_VanVleck
    QDPopulationAnalysis true
    QDNatOrbs true"""
    else:
        label = 'Unrelaxed' if mode == 'full' else 'FirstOrder'
        spec = f"""    Density {label}
    NatOrbs True
    D3TPre 0
    D4TPre 0"""
    return text.replace('_NEVPT2\nend', f"""_NEVPT2
 PrintLevel 4
 PTSettings
{spec}
 end
end""")


def _read(log, k, mode):
    dipoles = re.findall(r'Total Dipole Moment\s*:(.+)', log)
    if mode == 'qd':
        text = log.split('QD-NEVPT2 Results')[-1]
        totals = re.findall(r'Total Energy \(E0\+dE\)\s*:\s*E\s*=\s*(\S+)', text)
        rows = text.split('State-specific QD-NEVPT2 natural orbitals')[-1]
        occ = re.findall(r'N\(occ\)\s*=\s*(.+)', rows)
        spectra = text.split('QD-NEVPT2 UV, CD spectra and dipole moments')[-1]
        trans = re.search(r'^\s*0-\d+A\s+->\s+1-\d+A\s+(.+)$', spectra, re.M)
        if ('(Van Vleck)' not in text or len(totals) != 2 or len(occ) != 2
                or len(dipoles) != 5 or not trans):
            raise ValueError('incomplete QD result')
        return dict(energies=list(map(float, totals)),
                    occupations=[list(map(float, row.split())) for row in occ],
                    dipoles=[list(map(float, d.split())) for d in dipoles[-2:]],
                    transition=list(map(float, trans[1].split()[-3:])))
    occ = log.split('Natural Orbital Occupation Numbers:')[-1]
    occ = re.findall(r'N\[\s*\d+\] =\s*(-?[\d.]+)', occ)
    norms = re.findall(r'NORM=\s*([\d.]+)', log)
    if (len(occ) != 2*k or len(dipoles) != 3 or (mode == 'full' and not norms)
            or 'Level              : Unrelaxed density' not in log):
        raise ValueError('incomplete state density')
    return dict(occupations=list(map(float, occ)), dipole=list(map(float, dipoles[-1].split())),
                norm=float(norms[-1]) if norms else None,
                energy=base._read(log, 'csf')['total'])


def collect(root, k, orca=None):
    path = root/f'h{k}'
    text = base.chain_deck(k)
    log = base._native(path/'ref', 'hf', text, orca)
    if 'SCF CONVERGED AFTER' not in log:
        raise ValueError('missing HF starting point')
    row = dict(input=text, scf=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[-1]))
    for mode in ('full', 'first', 'qd'):
        text = deck(k, mode)
        log = base._native(path/mode, 'calc', text, orca, path/'ref'/'hf.gbw')
        row[mode] = dict(input=text, **_read(log, k, mode))
    return row


PROBES = ('min', 'nat', 'fo', 'foNat', 'plain', 'base')


def probe_deck(k, mode):
    """The minimal first/full pair differ by the density keyword alone."""
    if mode not in PROBES:
        raise ValueError('unknown probe')
    if mode == 'base':
        return base.chain_deck(k, 'tight', 'FIC')
    text = deck(k, 'first' if mode in ('fo', 'foNat') else 'full', 'tight')
    if mode not in ('nat', 'foNat'):
        text = text.replace('    NatOrbs True\n', '')
    if mode in ('min', 'fo'):
        text = text.replace('    D3TPre 0\n    D4TPre 0\n', '')
        text = text.replace('KeepDens ', '').replace(' PrintLevel 4\n', '')
    return text


def probes(root, k, orca=None):
    """Record the observed BLOCK outcome, without requiring an external failure."""
    import shutil
    import subprocess

    path = root/f'h{k}'
    seed = path/'ref'/'hf.gbw'
    out = {}
    for mode in PROBES:
        target = path/mode
        text = probe_deck(k, mode)
        if orca:
            target.mkdir()
            shutil.copyfile(seed, target/'hf.gbw')
            (target/'calc.inp').write_text(text)
            with (target/'calc.out').open('w') as log:
                r = subprocess.run([orca, 'calc.inp'], cwd=target, stdout=log,
                                   stderr=subprocess.STDOUT)
            print(k, mode, r.returncode, flush=True)
        log = (target/'calc.out').read_text()
        if (text != (target/'calc.inp').read_text() or seed.read_bytes() != (target/'hf.gbw').read_bytes()
                or 'Program Version 7.0.0' not in log or 'Reading from BLOCK' not in log):
            raise ValueError(f'wrong input or missing BLOCK output in {target}')
        normal = 'ORCA TERMINATED NORMALLY' in log
        row = dict(normal=normal)
        if normal:
            row['energy'] = base._read(log, 'tight')['total']
            if mode == 'foNat':
                row.update(_read(log, k, 'first'))
        elif re.search(r'Incorizing ADC\s*\.\.\.\s*ORCA finished by error termination in CASSCF', log):
            row['last_stage'] = 'Incorizing ADC'
        else:
            raise ValueError(f'unrecognized termination in {target}')
        out[mode] = row
    return out


def _error(x, y):
    return float(np.max(abs(np.asarray(x) - y)))


def _determinant_control(k, row, result):
    """Evaluate the published operator order and a single index interchange."""
    from electrolites import nevpt2_density as d
    from electrolites.fic_nevpt2_gpu import FICNEVPT2

    mc = base.reference(k, full_ci=True)
    pt = FICNEVPT2(mc, backend='cpu')
    pt.canonical_active = False
    pt.h_class = 'store'
    pt.kernel()
    amp = d.amplitudes(pt)
    out = {}
    for label in ('direct', 'swapped'):
        if label == 'swapped':
            amp['E'] = amp['E'].swapaxes(1, 3)
        nc, nv = mc.ncore, mc.mol.nao-mc.ncore-mc.ncas
        dm, norm = d.unrelaxed_rdm1s(pt.ci, mc.ncas, mc.nelecas, amp, nc, nv)
        check = d.Density(mc.mol, pt.mo_coeff, dm, norm, pt.e_tot)
        out[label] = dict(mps_density=_error(result.dm1_ao, check.dm1_ao),
                          dipole=_error(check.dipole(), row['dipole']),
                          occupations=_error(check.occupations, row['occupations']))
    return out


def compare(k, row, backend='cpu'):
    mc = base.reference(k, nroots=2)
    qd = DMRGQDNEVPT2(mc, backend=backend, contraction='sc', keep_rdm4=True, h_class='store')
    qd.kernel()
    pt = qd.pts[0]
    mixed = density.state_densities(qd)
    dip = mixed.dipole()
    nc = mc.ncore
    occ = [mixed.natural_orbitals(i)[0][nc:nc+4] for i in range(2)]
    target = row['qd']
    out = dict(hf=abs(mc._scf.e_tot-row['scf']),
               qd_energy=_error(qd.e_tot, target['energies']),
               qd_occupations=_error(occ, target['occupations']),
               qd_dipole=_error(dip[[0, 1], [0, 1]], target['dipoles']),
               transition=min(_error(dip[0, 1]*sign, target['transition']) for sign in (1, -1)))
    for mode in ('first', 'full'):
        result = density.density(pt, order=mode)
        x = row[mode]
        out[mode] = dict(energy=abs(pt.e_tot-x['energy']),
                         dipole=_error(result.dipole(), x['dipole']),
                         occupations=_error(result.occupations, x['occupations']))
        if mode == 'full' and mc.ncore >= 2:
            out.update(_determinant_control(k, x, result))
        if x['norm'] is not None:
            out[mode]['norm'] = abs(1.+result.norm-x['norm'])
        if mode == 'first' and 'probes' in row:
            v = row['probes']['foNat']
            out['block_first'] = dict(energy=abs(pt.e_tot-v['energy']),
                                       dipole=_error(result.dipole(), v['dipole']),
                                       occupations=_error(result.occupations, v['occupations']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run', type=Path)
    group.add_argument('--collect', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('sizes', nargs='*', type=int)
    args = p.parse_args()
    sizes = args.sizes or CHAINS
    if set(sizes)-set(CHAINS) or (args.collect and tuple(sizes) != CHAINS):
        p.error('use 4 through 8, in that order for collection')
    if args.run or args.collect:
        if args.run and not args.orca:
            p.error('supply --orca /path/to/orca')
        root = args.run or args.collect
        orca = args.orca.resolve() if args.run else None
        rows = {}
        for k in sizes:
            row = rows[f'h{k}'] = collect(root, k, orca)
            if k <= 6:
                row['probes'] = probes(root, k, orca)
        if args.collect:
            DATA.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=rows), indent=1)+'\n')
        return
    data = json.loads(DATA.read_text())['cases']
    for k in sizes:
        print(k, json.dumps(compare(k, data[f'h{k}'], 'gpu' if args.gpu else 'cpu')), flush=True)


if __name__ == '__main__':
    main()
