"""ORCA 7 PBE-QIDH controls. Write decks, collect, audit or replay orbitals.

Use --write DIR. Run orca case.inp >case.out and orca_2json case.gbw -json
in the individual folders, then use --read DIR --save FILE. Only exported
orbitals at the reference geometry are needed for --replay.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, lib
from scipy.linalg import expm

from .oodh import JK, MOLECULES, run
from .oomp2_regularization import coefficients

DATA = Path(__file__).with_name('data')/'oodh_orca7.json'
STEP = .002
STEPS = ('sp', 'gr', 'm1', 'p1', 'm2', 'p2')
ROUTES = {
    'a': 'NoCOSX NORI RI-MP2',
    'm': 'NoCOSX NORI OO-RI-MP2',
    'j': 'RIJK def2/JK',
    'o': 'RIJK-OO-MP2 def2/JK',
    'd': 'RIJK OO-RI-MP2 def2/JK',
}
EXACT = {'l': 'j', 'i': 'o', 'k': 'd', 'v': 'a', 't': 'm'}
COEFFICIENTS = ('%method\n ScalHFX .6933612743506347\n ScalDFX .3066387256493653\n'
                ' ScalGGAC .6666666666666666\n ScalLDAC .6666666666666666\n ScalMP2C .3333333333333333\nend\n')
CONFIG = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S']}


def route(tag):
    key = tag.removeprefix('u')
    return EXACT.get(key, key)


def series():
    for name in MOLECULES:
        for key in (*ROUTES, *EXACT):
            yield name, key
            if name == 'water' and key in ROUTES:
                yield name, 'u'+key


def inputs(name, tag):
    xyz, spin = MOLECULES[name]
    key = route(tag)
    kw = ('UKS ' if tag.startswith('u') else '')+ROUTES[key]
    for step in STEPS:
        start = '! PBE-QIDH '+kw+(' EnGrad' if step == 'gr' else '')
        start += ' def2-SVP def2-SVP/C NoFrozenCore ExtremeSCF NoAutoStart NoSym DefGrid3\n'
        if tag in EXACT:
            start += COEFFICIENTS
        rows = xyz.split('; ')
        if step[0] in 'pm':
            a = rows[1].split()
            dz = lib.param.BOHR*STEP*int(step[1])*(1 if step[0] == 'p' else -1)
            a[3] = f'{float(a[3])+dz:.15f}'
            rows[1] = ' '.join(a)
        root = 'scaled' if tag in EXACT else 'ctrl'
        yield f'{root}-{name}-{tag}-{step}', start+f'* xyz 0 {spin+1}\n'+'\n'.join(rows)+'\n*\n'


def aligned_inputs():
    """Use Libxc PBE constants and a dense angular rule at the center."""
    control = (' XMuePBE 0.2195149727645171\n CBetaPBE 0.06672455060314922\n'
               ' IntAcc 8\n AngularGrid 7\n GridPruning 0\n')
    for name, tag in series():
        if tag in EXACT:
            continue
        key, inp = list(inputs(name, tag))[1]
        text = inp.replace(' DefGrid3', '').replace('* xyz', '%method\n'+control+'end\n* xyz')
        yield key.replace('ctrl-', 'precise-'), text

def collect_aligned(folder):
    data = {}
    for key, inp in aligned_inputs():
        path = folder/key
        if (path/'case.inp').read_text() != inp:
            raise ValueError(f'input mismatch for {key}')
        name = key.removeprefix('precise-').removesuffix('-gr')
        data[name] = dict(energy=native_energy((path/'case.out').read_text(), key),
                          sha256=sha256(inp.encode()).hexdigest())
    return data


def oxygen_inputs():
    for i, x in enumerate([1.098, 1.102, 1.106, 1.110, 1.114]):
        for tag, method in [('a', 'RI-MP2'), ('m', 'OO-RI-MP2')]:
            for step in ('r', 's'):
                inp = (f'! PBE-QIDH NoCOSX NORI {method} cc-pVTZ cc-pVTZ/C NoFrozenCore '
                       'ExtremeSCF DefGrid3 NoAutoStart NoSym\n')
                if step == 's':
                    inp += COEFFICIENTS
                inp += f'* xyz 1 2\nO 0 0 {-x/2:.5f}\nO 0 0 {x/2:.5f}\n*\n'
                yield f'ox-{i}-{tag}{step}', inp, x


def collect_oxygen(folder):
    raw = {}
    for key, inp, _ in oxygen_inputs():
        path = folder/key
        if (path/'case.inp').read_text() != inp:
            raise ValueError(f'input mismatch for {key}')
        raw[key] = native_energy((path/'case.out').read_text(), key)
    return raw


def oxygen_curve(data, step):
    from .oodh import fit_curve
    rows = []
    for key, _, x in oxygen_inputs():
        if key.endswith('-a'+step):
            rows.append(dict(distance=x, initial=data[key],
                             optimized=data[key[:-2]+'m'+step]))
    return fit_curve(rows)


def native_energy(text, key):
    if ('ORCA TERMINATED NORMALLY' not in text
            or not re.search(r'Program Version\s+7\.0\.0\b', text)):
        raise ValueError(f'incomplete run or wrong executable for {key}')
    energies = re.findall(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', text)
    if len(energies) != 1:
        raise ValueError(f'expected one single point for {key}')
    return float(energies[0])


def write(folder):
    decks = [row for name, tag in series() for row in inputs(name, tag)]
    decks.extend(aligned_inputs())
    decks.extend((key, inp) for key, inp, _ in oxygen_inputs())
    for key, inp in decks:
        path = folder/key
        path.mkdir(parents=True, exist_ok=True)
        source = path/'case.inp'
        if source.exists() and source.read_text() != inp:
            raise ValueError(f'input mismatch for {key}')
        source.write_text(inp)
        (path/'case.json.conf').write_text(json.dumps(CONFIG))


def digest(name, tag):
    return sha256(''.join(inp for _, inp in inputs(name, tag)).encode()).hexdigest()


def collect(folder):
    data = {}
    for name, tag in series():
        es = []
        for key, inp in inputs(name, tag):
            path = folder/key
            if (path/'case.inp').read_text() != inp:
                raise ValueError(f'input mismatch for {key}')
            text = (path/'case.out').read_text()
            es.append(native_energy(text, key))
            if key.endswith('-gr'):
                numbers = [float(v) for line in (path/'case.engrad').read_text().splitlines()
                           if not line.strip().startswith('#') for v in line.split()]
                if numbers[0] != 3 or abs(numbers[1]-es[-1]) > 2.e-11:
                    raise ValueError(f'inconsistent gradient for {key}')
                grad = np.array(numbers[2:11]).reshape(3, 3)
                if ('SMART ORBITAL OPTIMIZER CONVERGED' in text) != (route(tag) == 'o'):
                    raise ValueError(f'unexpected optimization path for {key}')
                if ('ORBITAL ITERATION' in text) != (route(tag) in ('m', 'd')):
                    raise ValueError(f'unexpected orbital iteration for {key}')
        data[name+'-'+tag] = dict(sha256=digest(name, tag), energies=es, gradient=grad.tolist())
    return data


def slopes(row):
    sp, gr, m1, p1, m2, p2 = row['energies']
    if abs(sp-gr) > 5.e-10:
        raise ValueError('different energies in SP and EnGrad')
    a, b = (p1-m1)/(2*STEP), (p2-m2)/(4*STEP)
    return a, b, (4*a-b)/3


def audit(data, report=False):
    if sorted(data) != sorted(name+'-'+tag for name, tag in series()):
        raise ValueError('incomplete benchmark')
    for name, tag in series():
        row = data[name+'-'+tag]
        if digest(name, tag) != row['sha256']:
            raise ValueError(f'wrong input for {name}-{tag}')
        a, b, c = slopes(row)
        g = row['gradient'][1][2]
        if not np.isfinite([a, b, c, g]).all() or abs(a-b) > 1.e-6:
            raise ValueError('nonfinite or inconsistent slopes')
        if report:
            print(name, tag, f"{row['energies'][0]:.12f}", f'{g:.10f} {c:.10f} {g-c:+.3e}')


def probe(model, path, tag, energy):
    """Evaluate native orbitals in the same independent functional.

    The two deleted terms are hypotheses for testing. Neither enters the
    production optimizer. The reference and PT2 grids differ between codes.
    """
    mol, mf = model.mol, model._scf
    z = json.loads((path/'case.json').read_text())['Molecule']
    s, orbitals, _ = coefficients(z)
    if len(orbitals) != len(model.nocc) or abs(s-model.s1).max() > 1.e-7:
        raise ValueError('different AO basis or spin')
    c = []
    for a in orbitals:
        f, u = np.linalg.eigh(a.T @ model.s1 @ a)
        if abs(f-1.).max() > 1.e-6:
            raise ValueError('nonorthogonal export')
        c.append(a @ (u/np.sqrt(f)) @ u.T)
    r = model._evaluate(c)
    q = route(tag)
    delta = r['e_tot']-energy
    if q in ('j', 'a'):
        return dict(offset=delta, reference=r['e_tot']-model.e_initial)
    dp = model.weight*np.array([x @ p @ x.T for x, p in zip(r['c'], r['p'])])
    vp = model._potential_response(r['c'], r['p'])
    j, k = mf.get_jk(mol, dp if model.uhf else dp[0])
    ax = mf._numint.hybrid_coeff(mf.xc)
    vx = vp-(j.sum(axis=0) if model.uhf else j)+(ax/model.weight)*k
    norms = []
    for t, n in enumerate(model.nocc):
        x = r['c'][t]
        f, p = r['fock'][t], r['p'][t]
        raw = r['grad'][t][n:, :n]
        # Occupied/virtual Fock blocks contracted with the PT2 density.
        fp = 2*(f[n:, :n] @ p[:n, :n]-p[n:, n:] @ f[n:, :n])
        xc = 2*x[:, n:].T @ vx[t] @ x[:, :n]
        norms.append([abs(a).max() for a in (raw, raw-.5*fp, raw-fp, raw-fp-.5*xc)])
    full, half, omit, both = np.max(norms, axis=0)
    # Independently change the largest element of the orbital gradient.
    t = int(np.argmax(np.array(norms)[:, 0]))
    n = model.nocc[t]
    vo = r['grad'][t][n:, :n]
    a, i = np.unravel_index(abs(vo).argmax(), vo.shape)
    rot = np.zeros_like(r['fock'][t])
    rot[n+a, i], rot[i, n+a] = 1., -1.
    steps = []
    for h in (-.001, -.0005, .0005, .001):
        trial = r['c'].copy()
        trial[t] = trial[t] @ expm(h*rot)
        steps.append(model._evaluate(trial, False)['e_tot'])
    slope = (steps[0]-8*steps[1]+8*steps[2]-steps[3])/(.006*model.weight)
    return dict(offset=delta, lowering=r['e_tot']-model.e_tot, full=full,
                half=half, omit=omit, omit_and_half_xc=both, signed=vo[a, i],
                slope=slope, angular_error=slope-vo[a, i])


def replay(folder, data, name, fitted, rounded, unrestricted, grid, aligned=False):
    xyz, spin = MOLECULES[name]
    mol = gto.M(atom=xyz, basis='def2-svp', spin=spin, verbose=0)
    model = run(mol, 'def2-svp-ri', grid, jkfit=JK if fitted else None, rounded=rounded,
                unrestricted=unrestricted)
    if fitted:
        tags = 'jod' if rounded else 'lik'
    else:
        tags = 'am' if rounded else 'vt'
    if unrestricted:
        tags = ['u'+k for k in tags]
    delta = None
    for tag in tags:
        key = list(inputs(name, tag))[1][0]
        row = data[name+'-'+tag]
        if aligned:
            key = key.replace('ctrl-', 'precise-')
        result = probe(model, folder/key, tag, row['energy'] if aligned else row['energies'][1])
        if delta is None:
            delta = result['offset']
        result['relative'] = result['offset']-delta
        print(json.dumps(dict(name=name, tag=tag, **result), allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--read', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--aligned', action='store_true', help='replay matched PBE constants')
    p.add_argument('--grid', type=int, default=4)
    p.add_argument('--cases', nargs='+', choices=['water', 'nh2', 'uks-water'],
                   default=['water', 'nh2', 'uks-water'])
    args = p.parse_args()
    if args.aligned and not args.replay:
        p.error('--aligned requires --replay')
    if (args.replay or args.save) and not args.read:
        p.error('--replay and --save require --read')
    if args.write:
        write(args.write)
        return
    result = (dict(atoms=collect(args.read), oxygen=collect_oxygen(args.read),
                   aligned=collect_aligned(args.read))
              if args.read else json.loads(DATA.read_text()))
    data = result['atoms']
    audit(data, report=not args.replay)
    if not args.replay:
        for step in ('r', 's'):
            print('oxygen', step, oxygen_curve(result['oxygen'], step))
    if args.save:
        args.save.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n')
    if args.replay:
        if args.aligned:
            data = result['aligned']
        for case in args.cases:
            u = case.startswith('uks-')
            for fit in (False, True):
                for rounded in ([True] if u or args.aligned else [True, False]):
                    replay(args.read, data, case.removeprefix('uks-'), fit, rounded, u,
                           args.grid, args.aligned)


if __name__ == '__main__':
    main()
