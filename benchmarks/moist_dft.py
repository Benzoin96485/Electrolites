"""Compare relaxed MOIST energy and gradient increments to ORCA 7.0.0.

python -m benchmarks.moist_dft --decks DIR             # inputs only
python -m benchmarks.moist_dft --extract DIR           # read completed ORCA jobs
python -m benchmarks.moist_dft [--gpu]                 # stored references
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from electrolites import moist, pressure
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'moist_dft_orca7.json'
WATER = 'O 0 0 .12\nH 0 .77 -.47\nH .1 -.75 -.46'
AMIDOGEN = 'N 0 0 .1\nH .1 .8 -.52\nH 0 -.82 -.5'
# molecule, 2S and ORCA method line
SYSTEMS = {'h2o': (WATER, 0, 'RKS PBE0 NOCOSX NORI DEFGRID3'),
           'nh2': (AMIDOGEN, 1, 'UKS PBE0 NOCOSX NORI DEFGRID3'),
           'nh2ro': (AMIDOGEN, 1, 'ROHF')}
SYSTEMS['nh2check'] = SYSTEMS['nh2']
CASES = [(key, env) for key in SYSTEMS for env in ('vac', 'drop', 'iso', 'mix')
         if key != 'nh2ro' or env in ('vac', 'iso')]


def deck(key, env):
    atoms, spin, method = SYSTEMS[key]
    model = opts = ''
    if env != 'vac':
        model = ' CPCM(water)'
        if env != 'drop':
            model += ' ISODENSITY'
        if env == 'mix':
            model += ' GOSTSHYP(10GPa) PV(2GPa)'
        opts = '%moist\n Num_Leb 170\n %drop\n  WLeb_Prune 0\n end\nend\n'
    # Avoid requiring a 1e-14 DIIS error on the unrestricted quadrature.
    convergence = 'VeryTightSCF' if key in ('nh2', 'nh2check') else 'ExtremeSCF'
    control = '%scf MaxIter 250 end\n'
    if key == 'nh2check':
        control = ('%scf\n MaxIter 250\n ConvCheckMode 0\n TolE 1e-12\n'
                   ' TolRMSP 1e-9\n TolMaxP 1e-8\n TolErr 1e-10\nend\n')
    return (f'! {method} def2-SVP {convergence} NoSOSCF EnGrad NoAutoStart{model}\n'
            f'{opts}{control}* xyz 0 {spin+1}\n{atoms}\n*\n')


def extract(key, env, directory):
    """Archive only terminated, converged jobs with complete analytic gradients."""
    p = directory/f'{key}_{env}'
    text = (p/'calc.out').read_text()
    echo = re.findall(r'^\| *\d+> (.*)$', text, flags=re.M)
    if ((p/'calc.inp').read_text().strip() != deck(key, env).strip()
            or echo[:-1] != deck(key, env).splitlines()
            or not re.search(r'Program Version\s+7\.0\.0\b', text)
            or 'ORCA TERMINATED NORMALLY' not in text
            or 'SCF CONVERGED AFTER' not in text or 'SCF NOT CONVERGED' in text):
        raise ValueError(f'{p} wrong input or incomplete ORCA 7.0.0 calculation')
    values = [s for s in (p/'calc.engrad').read_text().splitlines()
              if s.strip() and not s.lstrip().startswith('#')]
    energy = float(values[1])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-0-9.]+)', text)[-1])
    if int(values[0]) != 3 or len(values) != 14 or abs(energy-final) > 1.e-10:
        raise ValueError(f'{p} unexpected gradient file')
    geom = np.array([row.split() for row in values[11:]], dtype=float)
    atoms = gto.format_atom(SYSTEMS[key][0], unit='Angstrom')
    target = [[gto.charge(element), *xyz] for element, xyz in atoms]
    if not np.allclose(geom, target, rtol=0., atol=1.e-7):
        raise ValueError(f'{p} unexpected engrad geometry')
    terms = {label: float(x) for label, x in re.findall(
        r'^ +(CPCM|GOSTSHYP|PV) +: +([-0-9.]+) Eh', text, flags=re.M)}
    expected = {'CPCM', 'GOSTSHYP', 'PV'} if env == 'mix' else set() if env == 'vac' else {'CPCM'}
    if set(terms) != expected:
        raise ValueError(f'{p} wrong MOIST components')
    residual = {name: [float(x), float(tol)] for name, x, tol in re.findall(
        r'Last (.+?) +\.\.\. +([0-9.eE+\-]+) +Tolerance : +([0-9.eE+\-]+)', text)}
    if 'Orbital Gradient' not in residual:
        raise ValueError(f'{p} no SCF convergence report')
    return dict(energy=energy, gradient=list(map(float, values[2:11])), terms=terms,
                scf_value_tolerance=residual)


def run(key, env, *, gpu=False, grid=(140, 590)):
    atoms, spin, method = SYSTEMS[key]
    mol = gto.M(atom=atoms, spin=spin, basis='def2-svp', verbose=0)
    if method == 'ROHF':
        mf = scf.ROHF(mol)
    else:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc='pbe0')
        mf.grids.atom_grid, mf.grids.prune = grid, None
    if gpu:
        mf = mf.to_gpu()
    if env != 'vac':
        mf = moist.attach(mf, 'C-PCM', 78.355, cavity='DROP' if env == 'drop' else 'ISODENSITY',
                          point_potential=True, lebedev_order=21, scheme='ORCA7')
    if env == 'mix':
        mf = pressure.attach(mf, gostshyp=10., pv=2.)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-7, 120
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge for {key} {env}')
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    g = host(grad.kernel()).ravel()
    names = {'CPCM': 'e_solvent', 'PV': 'e_pv', 'GOSTSHYP': 'e_gostshyp'}
    terms = {k: float(mf.scf_summary[name]) for k, name in names.items()
             if name in mf.scf_summary}
    return dict(energy=float(mf.e_tot), gradient=g, terms=terms)


def compare(data, gpu=False):
    print('Errors vs ORCA 7 in Eh and Eh/bohr. Increment means solution minus vacuum.')
    print('case              energy   max|grad|   increment E   max|increment grad|   max|term|')
    results = {}
    for key, env in CASES:
        if gpu and key == 'nh2ro':
            continue
        case = f'{key}_{env}'
        ref = data[case]
        target = ('nh2' if key == 'nh2check' else key, env)
        if target not in results:
            results[target] = run(*target, gpu=gpu)
        x = results[target]
        de, dg = x['energy']-ref['energy'], x['gradient']-ref['gradient']
        if env == 'vac':
            e0, g0 = de, dg
        term = max((abs(x['terms'][k]-v) for k, v in ref['terms'].items()), default=0.)
        print(f'{case:14s}{de:10.2e} {abs(dg).max():11.2e} {de-e0:13.2e} '
              f'{abs(dg-g0).max():21.2e} {term:11.2e}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--decks', type=Path)
    mode.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.decks:
        for key, env in CASES:
            d = args.decks/f'{key}_{env}'
            d.mkdir(parents=True, exist_ok=True)
            (d/'calc.inp').write_text(deck(key, env))
    elif args.extract:
        data = {f'{k}_{e}': extract(k, e, args.extract) for k, e in CASES}
        args.data.write_text(json.dumps(data, indent=2)+'\n')
    else:
        compare(json.loads(args.data.read_text()), args.gpu)


if __name__ == '__main__':
    main()
