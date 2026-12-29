"""Scaled ZORA single-point controls. Run as python -m benchmarks.scaled_zora.

Use --inputs DIR, run ORCA and orca_2json for each input there, then
--collect DIR to re-extract the numerical comparison (see M6_DKH_ZORA.md).
Neither program is needed to replay the stored data.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks import dkh_zora
from electrolites._population import host
from electrolites.scalar_rel import scalar_relativistic, scaled_zora

DATA = Path(__file__).with_name('data') / 'scaled_zora_orca7.json'
C = dkh_zora.C_ORCA
MODELS = ('ar_model', 'ar_zora', 'ar_keyword')
CASES = ('ar', 'ar_fast', *MODELS, 'ca19', 'hbr', 'hbr_1c')


def ion(z, n=23):
    """A one-electron ion in n even-tempered s functions."""
    basis = [[0, (.02 * z**2 * 2.**k, 1.)] for k in range(n)]
    return gto.M(atom=[[z, (0., 0., 0.)]], basis=basis, charge=z - 1, spin=1, verbose=0)


def dirac(z, c=C):
    """Exact point-nucleus 1s energy (rest energy removed) and small/large norm ratio."""
    gamma = np.sqrt(1 - (z / c)**2)
    return -z**2 / (1 + gamma), (z / c / (1 + gamma))**2


def orca_input(name, scale):
    """Keep every other option identical within each pair."""
    if name not in CASES:
        raise ValueError(name)
    toggle = f' ScaleZORA {str(scale).lower()}'
    if name.startswith('hbr'):
        case = 'zora_nuc_1c' if name.endswith('_1c') else 'zora_nuc'
        inp = dkh_zora.orca_input('hbr_con', case).split('%eprnmr')[0]
        inp = inp.replace('%rel\n', f'%rel\n{toggle}\n')
    else:
        if name == 'ca19':
            body = ['%basis', ' NewGTO Ca']
            for k in range(23):
                body += ['  S 1', f'  1 {8 * 2**k:.6f} 1.0']
            body += [' end', ' DelECP Ca', 'end', '* xyz 19 2', 'Ca 0 0 0', '*']
            method = 'UHF'
        else:
            body = ['* xyz 0 1', 'Ar 0 0 0', '*']
            method = 'RHF def2-SVP'
        # The simple keyword and explicit Method select different default
        # fitted densities in ORCA 7.0.0. Test both and override the latter.
        if name == 'ar_keyword':
            method = 'RHF ZORA def2-SVP'
            control = [toggle]
        elif name == 'ar_zora':
            control = [' Method ZORA', ' ModelPot 1,1,1,1,0', ' ModelDens rhoZORA', toggle]
        else:
            potential = '1,1,1,1,0' if name == 'ar_model' else '1,0,0,0'
            control = [toggle, ' Method ZORA', f' ModelPot {potential}']
            if name == 'ar_fast':
                control.append(' C 200.0')
        inp = '\n'.join([f'! {method} NoRI NoCOSX VeryTightSCF',
                         '%scf Thresh 1e-14 TCut 1e-15 end',
                         '%rel', *control, 'end',
                         '%method IntAcc 12 end', *body, ''])
    return inp + '%output Print[P_OrbEn] 2 end\n'


def solve(name, gpu=False):
    if name == 'ca19':
        mol = ion(20)
    elif name.startswith('ar'):
        mol = gto.M(atom='Ar 0 0 0', basis='def2-svp', verbose=0)
    elif name.startswith('hbr'):
        mol = dkh_zora.molecule('hbr_con', 'zora_nuc')
    else:
        raise ValueError(name)
    # The ion has one electron and needs only a generalized eigenproblem.
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    ref = scalar_relativistic(mf, 'zora', light_speed=200. if name == 'ar_fast' else C,
                              potential='model' if name in MODELS else 'nuclear',
                              one_centre=name.endswith('_1c'),
                              grid=(500, 50) if name == 'ca19' else (300, 302))
    ref.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not ref.converged:
        raise RuntimeError(f'{name} SCF did not converge')
    result = scaled_zora(ref)
    i = np.argmin(host(result['unscaled']))
    return {k: float(host(v).flat[i]) for k, v in result.items()}


def _read_pair(directory, name):
    """Extract the printed 1s entry and check every GBW eigenvalue in a pair."""
    energies, entries = [], []
    for scale in (False, True):
        stem = directory / f'{name}_{int(scale)}'
        expected = orca_input(name, scale)
        out = stem.with_suffix('.out').read_text()
        if (stem.with_suffix('.inp').read_text() != expected
                or f'ScaleZORA {str(scale).lower()}' not in out
                or 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out
                or 'ZORA(MP)' not in out):
            raise ValueError(f'{stem} needs the matching ORCA 7 input and complete output')
        speed = float(re.search(r'Speed of light used\s+\.\.\.\s+(\S+)', out)[1])
        if speed != (200. if name == 'ar_fast' else C):
            raise ValueError(f'unexpected speed of light for {stem}')
        terms = re.search(r'Terms included in model potential: (.*)', out)[1].strip()
        model = '+V(e,N)+V(C)+V(Xa)+V(VWN-V)' if name in MODELS else '+V(e,N)'
        if terms != model or ('One center approximation for ZORA is active' in out) != name.endswith('_1c'):
            raise ValueError(f'unexpected potential or atomic approximation for {stem}')
        if name in MODELS:
            density = re.search(r'Loading the fitted atomic densities\s+\((\w+)\)', out)[1]
            if density != ('DKH4' if name == 'ar_model' else 'ZORA'):
                raise ValueError(f'unexpected model density for {stem}')
        total = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[-1])
        table = out.rsplit('ORBITAL ENERGIES', 1)[-1]
        core = float(re.search(r'^\s*0\s+[12]\.0000\s+(-?\d+\.\d+)', table, re.M)[1])
        data = json.loads(stem.with_suffix('.json').read_text())
        orbitals = data['Molecule']['MolecularOrbitals']
        e = np.array([row['OrbitalEnergy'] for row in orbitals['MOs']])
        if orbitals['EnergyUnit'] != 'Eh' or e.size == 0 or not np.isfinite(e).all():
            raise ValueError(f'invalid orbital data for {stem}')
        energies.append(e)
        entries.append(dict(total=total, printed=core, gbw=float(e[0])))
    a, b = energies
    if a.shape != b.shape:
        raise ValueError('unequal dimensions across ScaleZORA inputs')
    return dict(off=entries[0], on=entries[1], count=int(a.size),
                max_change=float(abs(b - a).max()))


def inputs(directory):
    directory.mkdir(exist_ok=True, parents=True)
    for name in CASES:
        for scale in (False, True):
            path = directory / f'{name}_{int(scale)}.inp'
            path.write_text(orca_input(name, scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--gpu', action='store_true')
    group.add_argument('--inputs', type=Path)
    group.add_argument('--collect', type=Path)
    args = parser.parse_args()
    if args.inputs:
        inputs(args.inputs)
        return
    if args.collect:
        data = {name: _read_pair(args.collect, name) for name in CASES}
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    archive = json.loads(DATA.read_text())
    print('1s orbital energies in Eh. ORCA columns use orca_2json on the final GBW.')
    print('case           unscaled         scaled         Q_1s       ORCA off        ORCA on  max change')
    local = {}
    for name in CASES:
        key = 'ar_model' if name in MODELS else name
        if key not in local:
            local[key] = solve(key, args.gpu)
        result, row = local[key], archive[name]
        print(f"{name:<10} {result['unscaled']:14.8f} {result['mo_energy']:14.8f} "
              f"{result['small_norm2']:12.9f} {row['off']['gbw']:14.8f} "
              f"{row['on']['gbw']:14.8f} {row['max_change']:10.2e}")
    print('For the three model densities compare the toggle only. The atomic fits differ.')


if __name__ == '__main__':
    main()
