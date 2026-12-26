"""Thermal GFN2 stationary states, orbital rotations and derivative tests."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logit, xlogy

from benchmarks import gfn_alpb as systems, gfn_cuh2 as cu, gfn_parameters as gf
from electrolites.xtb import _KB

ARCHIVE = Path(__file__).with_name('data')/'gfn_stability.json'
TEMPERATURES = (10, 100, 200, 250, 275, 290, 300, 310, 325, 350,
                375, 400, 425, 450, 475, 476, 477, 500, 600, 1000)
NEAR_O = (415, 420, 423, 424, 428, 430, 431, 432, 433, 434, 435)
ANGLES = (1, 5, 15, 30, 40, 45, 60, 75, 90)


def cases():
    for name, t, mode in product(('cuh2', 'o', 'oh'), TEMPERATURES,
                                ('normal', 'xtbmixer', 'kdiis')):
        mixer = int(mode == 'xtbmixer')
        label = 'kdiis' if mode == 'kdiis' else 'normal'
        yield f'{name}_{t}_{mixer}_{label}_auto', (name, t, mode, None, 0)
    for name, mixer, theta in product(('o', 'cuh2'), (0, 1), ANGLES):
        mode = 'xtbmixer' if mixer else 'normal'
        yield f'{name}_m{mixer}_deg{theta}', (name, 300, mode, theta, 0)
    for k in range(6, 18):
        yield f'kdiis_h{k}', ('cuh2', 300, 'kdiis', None, k)
    for t, theta in product(NEAR_O, (None, 45)):
        yield f'o_{t}_deg{theta or 0}', ('o', t, 'normal', theta, 0)
    for t, theta in product(NEAR_O, (None, 75)):
        yield f'o_{t}_long{theta or 0}', ('o', t, 'long', theta, 0)


def geometry(name, k):
    return (0, 2, cu.geom(k)) if k else systems.SMALL[name]


def deck(name, temp, mode, theta, k):
    kw = ' KDIIS' if mode == 'kdiis' else ''
    mixer = 'true' if mode == 'xtbmixer' else 'false'
    opts = (f'UseXTBMixer {mixer} SmearTemp {temp} ConvCheckMode 0 TolE 1e-12 '
            'TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 600 ')
    if mode == 'long':
        opts = opts.replace('MaxIter 600 ', 'MaxIter 4500 DampFac 0.0 ')
    if theta is not None:
        orbitals = '0, 1' if name == 'o' else '5, 6'
        opts += f'Rotate {{{orbitals}, {theta}}} end '
    q, mult, atoms = geometry(name, k)
    return (f'! Native-GFN2-xTB PrintMOs VeryTightSCF EnGrad{kw}\n%scf {opts}end\n'
            f'* xyz {q} {mult}\n'+atoms.replace(';', '\n')+'\n*\n')


def sample(folder, case, exe=None):
    spec = deck(*case)
    if exe:
        folder.mkdir(parents=True)
        try:
            gf._invoke(folder, exe, spec)
        except subprocess.CalledProcessError:
            pass  # check the expected SCF failure below
    t = (folder/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', t.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in t or (folder/'calc.inp').read_text() != spec
            or '\n'.join(echo).rstrip() != spec.rstrip()):
        raise ValueError(f'{folder}: version or input mismatch')
    cycles = re.findall(r'SCF (NOT )?CONVERGED AFTER\s+(\d+) CYCLES', t)
    if len(cycles) != 1:
        raise ValueError(f'{folder}: missing or ambiguous SCF convergence')
    fail, count = cycles[0]
    if (fail and 'error termination in LEANSCF' in t
            and 'FINAL SINGLE POINT ENERGY' not in t and not (folder/'calc.engrad').exists()):
        return {'converged': False, 'cycles': int(count)}
    if fail or 'ORCA TERMINATED NORMALLY' not in t or t.count('FINAL SINGLE POINT ENERGY') != 1:
        raise ValueError(f'{folder}: unexpected termination')
    name, temp, mode, theta, k = case
    r = gf._parse(folder, t, name, geometry=geometry(name, k))
    occ, eps = np.array(r['orbitals'][0]).T
    ne = {'cuh2': 13, 'o': 6, 'oh': 7}[name]
    if abs(occ.sum()-ne) > .0003:
        raise ValueError(f'{folder}: charge mismatch')
    return dict(converged=True, cycles=int(count), energy=r['energy'],
                gradient=r['gradient'], occ=occ.tolist(), eps=eps.tolist())


def kappa():
    """Evaluate the isolated oxygen 2p radial moment by Gaussian products."""
    from electrolites.gfn_parameters import parameters, _data_path
    o = parameters(2)['element']['O']
    slot = o['shells'].index('2p')
    ng = o['ngauss'][slot]
    # 2p is row 5 of the tabulated STO-nG expansions.
    coeff, exp = np.load(_data_path()/'basis'/'sto-ng'/f'sto-{ng}g.npy')[:, 5]
    a = exp*o['slater'][slot]**2
    sums = a[:, None]+a
    s = (2*np.sqrt(a[:, None]*a)/sums)**2.5
    r2 = coeff@(s*2.5/sums)@coeff/(coeff@s@coeff)
    return -.72*o['qkernel']*r2**2


def temperature(x, n, coupling):
    """Stationary transfer with occupations x and n−1 copies of y."""
    y = (1-x)/(n-1)
    return coupling/_KB*(x-y)/(logit(x)-logit(y))


def difference(x, n, temp, coupling):
    f = np.full(n, (1-x)/(n-1))
    f[0] = x
    ds = xlogy(f, n*f)+xlogy(1-f, (1-f)/(1-1/n))
    return -.5*coupling*np.sum((f-1/n)**2)+_KB*temp*ds.sum()


def critical_temperatures(coupling):
    def t(x):
        return temperature(x, 3, coupling)
    peak = minimize_scalar(lambda x: -t(x), bounds=(1/3+1.e-6, 1-1.e-6), method='bounded',
                           options={'xatol': 1.e-13}).x
    xc = brentq(lambda x: difference(x, 3, t(x), coupling), peak, 1-1.e-12)
    return dict(oh=coupling/(4*_KB), oxygen_equal=2*coupling/(9*_KB),
                oxygen_crossing=t(xc), oxygen_split=t(peak))


def replay(data, full):
    if set(data) != dict(cases()).keys():
        raise ValueError('incomplete thermal control set')
    print('converged', Counter(r['converged'] for r in data.values()))
    for name in ('o', 'oh', 'cuh2'):
        for key in (f'{name}_300_1_normal_auto', f'{name}_300_0_normal_auto',
                    f'{name}_300_0_kdiis_auto', f'{name}_m0_deg45'):
            if key in data:
                r = data[key]
                print(key, r.get('energy'), r.get('occ'))
    for i, step in enumerate(cu.STEPS):
        plus, minus = [data[f'kdiis_h{6+2*i+j}']['energy'] for j in (0, 1)]
        print('CuH2 KDIIS dE/dz', step, (plus-minus)*gf.BOHR/(2*step))
    if full:
        from electrolites.gfn import GFN
        k = kappa()
        print('coupling', k, critical_temperatures(k))
        for name in ('o', 'oh', 'cuh2'):
            mf = GFN(systems.molecule('startup', name), 2, resolve_degeneracy=False).run()
            opt = mf.minimum()
            print(name, 'initial', mf.e_tot, mf.stability(2).eigenvalues,
                  'lower', opt.mf.e_tot, opt.stability.eigenvalues)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument('--run', type=Path)
    choice.add_argument('--extract', type=Path)
    ap.add_argument('--orca', default=os.environ.get('ORCA_PATH'))
    ap.add_argument('--archive', type=Path, default=ARCHIVE)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    root = args.run or args.extract
    if root:
        exe = None
        if args.run:
            exe = Path(args.orca or '.').resolve()
            if exe.is_dir():
                exe /= 'orca'
            if not exe.is_file():
                ap.error('provide a valid ORCA executable')
            args.run.mkdir(parents=True, exist_ok=False)

        def task(pair):
            key, case = pair
            return key, sample(root/key, case, exe)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            data = dict(pool.map(task, cases()))
        rows = [json.dumps(k)+': '+json.dumps(v, allow_nan=False) for k, v in data.items()]
        args.archive.write_text('{\n'+',\n'.join(rows)+'\n}\n')
    replay(json.loads(args.archive.read_text()), args.full)


if __name__ == '__main__':
    main()
