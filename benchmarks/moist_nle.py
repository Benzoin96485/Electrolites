"""Nonlocal electrostatics, fixed model parameters and the analytic ion limit.

python -m benchmarks.moist_nle [--decks DIR | --extract DIR]
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from electrolites import moist
from .moist import BOHR, EPS_INF

DATA = Path(__file__).with_name('data')/'moist_nle_orca7.json'
EPS = 78.355
ORDER = {110: 17, 194: 23, 590: 41, 1202: 59}
RADIUS = 2.724/BOHR
LENGTH = 20./BOHR
SOLUTES = {'na': (1, 'Na 0 0 0'), 'water': (0, 'O 0 0 .12\nH 0 .77 -.47\nH .1 -.75 -.46')}
CASES = [(key, points, setting) for key in SOLUTES for points in ORDER
         if key == 'na' or points == 110 for setting in ('default', 'fixed', 'local')
         if setting == 'fixed' or points in (110, 590)]


def deck(key, points, setting):
    charge, atoms = SOLUTES[key]
    eps = EPS if setting == 'local' else EPS_INF
    optical = '' if setting == 'default' else f'  Eps_Inf {eps}\n'
    return ('! RHF def2-SVP VeryTightSCF NoSOSCF EnGrad NoAutoStart NONLOCAL(water)\n'
            f'%moist\n Num_Leb {points}\n ESP gaussian\n %drop\n  WLeb_Prune 0\n end\n'
            f' %nonlocal\n  Lambda 20.0\n{optical} end\nend\n%scf MaxIter 250 end\n'
            f'* xyz {charge} 1\n{atoms}\n*\n')


def extract(path, inp):
    text = (path/'calc.out').read_text()
    echo = re.findall(r'^\| *\d+> (.*)$', text, flags=re.M)
    if (echo[:-1] != inp.splitlines() or 'ORCA TERMINATED NORMALLY' not in text
            or not re.search(r'Program Version\s+7\.0\.0\b', text)
            or 'SCF CONVERGED AFTER' not in text or 'SCF NOT CONVERGED' in text
            or 'MOIST GRADIENT' not in text):
        raise ValueError(f'{path} wrong input or incomplete ORCA calculation')

    def value(name):
        return float(re.findall(name+r' +([0-9.eE+\-]+)', text)[-1])

    return dict(energy=value('FINAL SINGLE POINT ENERGY'), model=value('MOIST Solvation +:'),
                orbital_gradient=value(r'Last Orbital Gradient +\.\.\.'))


def run(key, points, high, nle_source=None, gpu=False, tolerance=1.e-7):
    charge, atoms = SOLUTES[key]
    mol = gto.M(atom=atoms, charge=charge, basis='def2-svp', verbose=0)
    bare = scf.RHF(mol)
    if gpu:
        bare = bare.to_gpu()
        bare.direct_scf = False
    mf = moist.attach(bare, 'NLE', EPS, eps_inf=high, correlation_length=LENGTH,
                      lebedev_order=ORDER[points], scheme='ORCA7', nle_source=nle_source)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, tolerance
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {key} {points} {high}')
    model = mf.scf_summary['e_solvent']
    diagnostics = ''
    if key == 'na':
        # Continuum solution for a unit point charge, then its discrete layers.
        kappa = np.sqrt(EPS/high)/LENGTH
        exact = (.5/RADIUS)*(1./EPS-1.+(1./high-1./EPS)/(1.+kappa*RADIUS))
        v = mf.with_solvent._xp.ones(points)/RADIUS
        discrete = float(.5*v @ mf.with_solvent.model.charges(v, -v/RADIUS))
        diagnostics = f' {exact:14.10f} {discrete-exact:10.2e} {model-discrete:10.2e}'
    return mf.e_tot, model, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--decks', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--nle-source', choices=('potential', 'mixed'))
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--tolerance', type=float, default=1.e-7, help='SCF gradient threshold')
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    refs, cache = {}, {}
    if not (args.decks or args.extract):
        refs = json.loads(args.data.read_text())
        print('All energies in Eh. Differences are Electrolites minus ORCA 7.0.0.')
        print('case              model            dTotal     dModel      exact ion  grid-exact SCF-grid')
    for key, points, setting in CASES:
        name = f'{key}_{setting}_{points}'
        if args.decks:
            path = args.decks/name
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(deck(key, points, setting))
        elif args.extract:
            refs[name] = extract(args.extract/name, deck(key, points, setting))
        else:
            # The solvent default is shown to six decimals. Compare to that
            # printed value, and separately set the exact same value in ORCA.
            params = (key, points, EPS if setting == 'local' else EPS_INF)
            if params not in cache:
                cache[params] = run(*params, nle_source=args.nle_source, gpu=args.gpu,
                                    tolerance=args.tolerance)
            energy, model, diagnostics = cache[params]
            ref = refs[name]
            print(f"{name:18s}{model:14.10f} {energy-ref['energy']:10.2e}"
                  f" {model-ref['model']:10.2e}{diagnostics}", flush=True)
    if args.extract:
        args.data.write_text(json.dumps(refs, indent=2)+'\n')


if __name__ == '__main__':
    main()
