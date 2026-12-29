"""Test if reported CuH2 GFN2 energies, gradients and orbitals agree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks import gfn_alpb, gfn_parameters as gf

ARCHIVE = Path(__file__).with_name('data')/'gfn_cuh2.json'
MODES = ('minimal', 'print', 'tight', 'std', 'tightstd')
STEPS = (1.e-6, 2.e-6, 5.e-7, 2.e-7, 1.e-7, 5.e-8)  # Angstrom


def cases():
    yield from product(range(8), MODES)
    yield from product(range(8, 6+2*len(STEPS)), ('tight', 'tightstd'))


def geom(k):
    base = gfn_alpb.SMALL['cuh2'][2]
    cu, h1, h2 = base.split(';')
    if k == 1:
        return ';'.join((cu, h2, h1))
    if k == 2:
        return ';'.join((h1, cu, h2))
    if k == 3:
        return 'Cu 0 0 0;H .01 1.45 .04;H .15 -1.45 .02'
    if k in (4, 5):
        return base.replace('1.45;', ('1.44;' if k == 4 else '1.46;'))
    if k >= 6:
        z = 1.45+(-1 if k % 2 else 1)*STEPS[(k-6)//2]
        return base.replace('1.45;', format(z, '.6f' if k < 8 else '.10f')+';')
    return base


def deck(k, mode):
    kw = '' if mode == 'minimal' else ' PrintMOs'
    opts = 'UseXTBMixer false ' if mode.endswith('std') else ''
    if mode.startswith('tight'):
        kw += ' VeryTightSCF EnGrad'
        opts += 'ConvCheckMode 0 TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 500 '
    scf = f'%scf {opts}end\n' if opts else ''
    return f'! Native-GFN2-xTB{kw}\n{scf}* xyz 0 2\n'+geom(k).replace(';', '\n')+'\n*\n'


def _coefficients(text):
    raw = text.split('MOLECULAR ORBITALS (RHF, ROHF)')[-1].splitlines()
    rows = [line.split() for line in raw
            if re.match(r'^\s*\d+(Cu|H)\s+\d+[spd]', line)][:22]
    expected = ['1dz2', '1dxz', '1dyz', '1dx2y2', '1dxy', '1s', '1pz', '1px', '1py', '1s', '1s']
    if [r[1] for r in rows] != 2*expected:
        raise ValueError('unexpected MO labels')
    a = np.array([r[2:] for r in rows[:11]], float)
    b = np.array([r[2:] for r in rows[11:]], float)
    c = np.column_stack((a, b))
    if c.shape != (11, 11) or not np.isfinite(c).all():
        raise ValueError('invalid coefficient table')
    return c.tolist()


def extract(folder, k, mode, executable=None):
    spec = deck(k, mode)
    if executable:
        folder.mkdir(parents=True)
        try:
            gf._invoke(folder, executable, spec)
        except subprocess.CalledProcessError:
            pass  # validate the failing controls below
    t = (folder/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', t.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in t or (folder/'calc.inp').read_text() != spec
            or '\n'.join(echo).rstrip() != spec.rstrip()):
        raise ValueError(f'{folder}: version or input mismatch')
    cycles = re.findall(r'SCF (NOT )?CONVERGED AFTER\s+(\d+) CYCLES', t)
    final = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', t)
    if len(cycles) != 1:
        raise ValueError(f'{folder}: missing or ambiguous convergence check')
    status, count = cycles[0]
    if (status and not final and 'error termination in LEANSCF' in t
            and not (folder/'calc.engrad').exists()):
        return dict(converged=False, cycles=int(count))
    if status or 'ORCA TERMINATED NORMALLY' not in t or len(final) != 1:
        raise ValueError(f'{folder}: unexpected SCF failure')
    block = t.split('ORBITAL ENERGIES')[-1].split('MOLECULAR ORBITALS')[0]
    table = np.array([line.split()[:3] for line in block.splitlines()
                      if re.match(r'^\s*\d+\s+[-.\d]+\s+[-.\d]+', line)], float)
    if (table.shape != (11, 3) or not np.array_equal(table[:, 0], np.arange(11))
            or abs(table[:, 1].sum()-13) > .001):
        raise ValueError(f'{folder}: invalid orbital table')
    occ, eps = table[:, 1:].T
    gap = min(eps[occ < .5])-max(eps[occ > .5])
    r = dict(converged=True, cycles=int(count), energy=float(final[0]), gap=float(gap))
    if mode.startswith('tight'):
        ref = gf._parse(folder, t, 'cuh2', geometry=(0, 2, geom(k)))
        r['gradient'] = ref['gradient']
        if k == 0:
            r.update(charges=np.asarray(ref['populations'])[:, 0].tolist(),
                     orbitals=ref['orbitals'][0], coefficients=_coefficients(t))
    return r


def derivatives(data, mode):
    for i, step in enumerate(STEPS):
        plus, minus = [data[f'{6+2*i+j}_{mode}']['energy'] for j in (0, 1)]
        yield step, (plus-minus)*gf.BOHR/(2*step)


def rebuild(mf, row):
    """Form a density and Fock matrix for the undisplaced geometry."""
    from electrolites.gfn import _thermal
    # ORCA d,s,p order to the spherical PySCF s,p,d order.
    p = np.argsort([6, 7, 5, 8, 4, 0, 3, 1, 2, 9, 10])
    c = np.array(row['coefficients'])[p]
    occ, eps = np.array(row['orbitals']).T
    s = mf.get_ovlp()
    metric = c.T@s@c
    err = np.max(abs(metric-np.eye(11)))
    if err > 3.e-6:
        raise ValueError('printed MO metric inconsistent with geometry or basis')
    d, v = np.linalg.eigh(metric)
    c = c@(v*d**-.5)@v.T
    # These two cases have seven filled alpha orbitals and six beta electrons.
    a = np.minimum(occ, 1.)
    occupations = np.stack((a, occ-a))
    if not np.allclose(occupations.sum(1), (7, 6), atol=1.e-4):
        raise ValueError('ambiguous spin occupations')
    m = mf._model
    dm = m.value((c*occ)@c.T)
    en = float(sum(m.energy(dm).values()))+_thermal(occupations, mf._kt)
    pop = m.populations(dm)
    f = c.T@m.fock(pop).cpu().numpy()@c
    return dict(energy=en, q_cu=float(pop[0][:3].sum()),
                fock_error=float(abs(f-np.diag(eps)).max()), metric_error=float(err))


def replay(data, full):
    if set(data) != {f'{k}_{mode}' for k, mode in cases()}:
        raise ValueError('incomplete scan')
    if full:
        from electrolites.gfn import GFN
        mf = GFN(gfn_alpb.molecule('startup', 'cuh2')).run()
        print('native', mf.e_tot, mf.gradient()[1, 2], mf.charges[0])
    for mode in ('tight', 'tightstd'):
        r = data['0_'+mode]
        print(mode, r['cycles'], r['energy'], r['gap'], r['gradient'][1][2], r['charges'][0])
        for step, g in derivatives(data, mode):
            print(f'{step:.2g} A  {g:.8f} Eh/Bohr')
        if full:
            print(rebuild(mf, r))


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
            key = f'{pair[0]}_{pair[1]}'
            return key, extract(root/key, *pair, executable=exe)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            data = dict(pool.map(task, cases()))
        rows = [json.dumps(k)+': '+json.dumps(v, allow_nan=False) for k, v in data.items()]
        args.archive.write_text('{\n'+',\n'.join(rows)+'\n}\n')
    replay(json.loads(args.archive.read_text()), args.full)


if __name__ == '__main__':
    main()
