"""Separate SCF and response grid effects in RI-RPA and sigma solvent derivatives."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.lib import param

from benchmarks.rpa_pcm import DATA, compute, deck

NAME = 'water TPSS_W1'
ARCHIVES = {NAME: DATA.with_name('rpa_pcm_grid_orca7.json'),
            'water PBE': DATA.with_name('rpa_pcm_grid_pbe_orca7.json')}
SOLVENTS = ('vac', 'cpcm', 'smd')
GRIDS = ('default', 'scf', 'response', 'both')
STEPS = (-2, -1, 1, 2)
H = .001
SMALL = .00025
F = .0005


def decks(name=NAME):
    """Change the SCF grid, Z-vector grid, or both at the same geometry."""
    for model in SOLVENTS:
        for tag in GRIDS:
            options = ''
            if tag in ('scf', 'both'):
                options += ' AngularGrid 7\n IntAcc 8\n GridPruning 0\n HGridReduced false\n'
            if tag in ('response', 'both'):
                options += ' Z_GridXC 7\n Z_IntAccXC 8\n'
            center = deck(name, model).replace('%method\n', '%method\n'+options)
            key = f'{model}-{tag}'
            if tag != 'default':
                yield key, 'center', center
            if tag in ('default', 'both'):
                energy = center.replace(' EnGrad', '').replace(' Density 2\n', '')
                for j in STEPS:
                    x = .05 + j*H*param.BOHR
                    yield key, f'z{j}', energy.replace('O 0 0 0.05', f'O 0 0 {x:.14f}')
                    y = .587 + j*H*param.BOHR
                    yield key, f'h{j}', energy.replace('H 0 -0.757 0.587',
                                                      f'H 0 -0.757 {y:.14f}')
                    if model == 'smd':
                        x = .05 + j*SMALL*param.BOHR
                        yield key, f's{j}', energy.replace('O 0 0 0.05', f'O 0 0 {x:.14f}')
                    field = f'EField 0,0,{j*F:.7f} EFieldOrigin 0,0,0 '
                    yield key, f'f{j}', energy.replace('%scf ', '%scf '+field)


def write(root, name=NAME):
    for key, tag, inp in decks(name):
        d = root / f'{key}-{tag}'
        d.mkdir(exist_ok=True, parents=True)
        (d/'calc.inp').write_text(inp)


def collect(root, name=NAME):
    out = dict(version='ORCA 7.0.0', system=name, h_bohr=H, h_small_bohr=SMALL,
               field_au=F, records={})
    for key, tag, inp in decks(name):
        d = root / f'{key}-{tag}'
        text = (d/'calc.out').read_text()
        echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
        if ('ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text
                or (d/'calc.inp').read_text() != inp or echo[:-1] != inp.splitlines()
                or echo[-1].strip() != '****END OF INPUT****'):
            raise ValueError(f'{d}: verify job, version and input')
        rec = out['records'].setdefault(key, {})
        e = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
        if tag == 'center':
            dip = re.findall(r'Total Dipole Moment\s*:\s*(\S+)\s+(\S+)\s+(\S+)', text)
            geom = (d/'calc.engrad').read_text()
            g = geom.split('gradient in Eh/bohr\n#\n')[1].split('#')[0].split()
            check = float(geom.split('current total energy in Eh\n#\n')[1].split('#')[0])
            if len(g) != 9 or len(dip) != 2 or abs(check-e) > 2e-11:
                raise ValueError(f'{d}: incomplete results')
            rec.update(e_tot=e, gradient=list(map(float, g)), dipole=list(map(float, dip[-1])))
        else:
            rec[tag] = e
    return out


def d4(x, h):
    a, b, c, d = x
    return (8*(c-b) - (d-a))/(12*h)


def inputs(model, tag, name=NAME):
    data = json.loads(ARCHIVES[name].read_text())
    if (data['system'] != name or data['h_bohr'] != H
            or data['h_small_bohr'] != SMALL or data['field_au'] != F):
        raise ValueError(f'Stale archive for {name}')
    r = data['records'][f'{model}-{tag}']
    if tag == 'default':
        r.update(json.loads(DATA.read_text())['cases'][name][model])
    return r


def summarize(name=NAME):
    for model in SOLVENTS:
        for tag in GRIDS:
            r = inputs(model, tag, name)
            g, mu = r['gradient'][2], r['dipole'][2]
            print(model, tag, 'E', r['e_tot'], 'O_z', g, 'mu_z', mu)
            if 'z1' in r:
                z = d4([r['z'+str(j)] for j in STEPS], H)
                f = -d4([r['f'+str(j)] for j in STEPS], F)
                h = d4([r['h'+str(j)] for j in STEPS], H)
                print('  slopes', z, h, f, 'analytic - FD', g-z, r['gradient'][5]-h, mu-f)
                if 's1' in r:
                    fine = d4([r['s'+str(j)] for j in STEPS], SMALL)
                    print('  smaller O_z step', fine, g-fine)


def run(model, grid, differences=False, name=NAME):
    mp, cds, grad = compute(name, model, grid=grid)
    g = (mp.gradient(grid_response=True) + grad).ravel()
    mu = mp.dip_moment()
    print(model, grid, 'E', mp.e_tot+cds, 'O_z', g[2], 'mu_z', mu[2])
    for tag in GRIDS:
        r = inputs(model, tag, name)
        delta = g-r['gradient']
        print(f'{tag:9s}', 'dE', mp.e_tot+cds-r['e_tot'], 'dgradient', abs(delta).max(),
              'argmax', abs(delta).argmax(), 'dmu', abs(mu-r['dipole']).max())
    if tuple(grid) == (140, 974):
        both = inputs(model, 'both', name)
        for key, value, tol in [('e_tot', mp.e_tot+cds, 3.e-8),
                                ('gradient', g, 2.e-7), ('dipole', mu, 1.e-7)]:
            np.testing.assert_allclose(value, both[key], rtol=0, atol=tol,
                                       err_msg=f'{name} {model} {key}')
    if differences:
        en, ef, eh, es = [], [], [], []
        for j in STEPS:
            delta = np.zeros((3, 3))
            delta[0, 2] = j*H
            r, dc, _ = compute(name, model, grid=grid, displacement=delta)
            en.append(r.e_tot + dc)
            if model == 'smd':
                r, dc, _ = compute(name, model, grid=grid, displacement=delta*(SMALL/H))
                es.append(r.e_tot + dc)
            delta[0, 2], delta[1, 2] = 0., j*H
            r, dc, _ = compute(name, model, grid=grid, displacement=delta)
            eh.append(r.e_tot + dc)
            f, dc, _ = compute(name, model, grid=grid, field=j*F)
            ef.append(f.e_tot + dc)
        print('analytic - FD', g[2] - d4(en, H), g[5] - d4(eh, H), mu[2] + d4(ef, F))
        if es:
            print('small step O_z analytic - FD', g[2] - d4(es, SMALL))
            cds_steps()
        error = (g[2] - (d4(es, SMALL) if es else d4(en, H)), g[5] - d4(eh, H),
                 mu[2] + d4(ef, F))
        np.testing.assert_allclose(error, 0., atol=8.e-8, rtol=0, err_msg=f'{name} {model}')


def cds_steps():
    """Separate the solvent-only CDS slope from the electronic calculation."""
    from pyscf import gto
    from pyscf.solvent import smd
    from benchmarks.rpa import GEOM

    def energy(delta):
        m = gto.M(atom=GEOM['water'][1], basis='def2-svp', verbose=0)
        x = m.atom_coords()
        x[0, 2] += delta
        m.set_geom_(x, unit='Bohr')
        model = smd.SMD(m)
        model.solvent = 'water'
        return smd.get_cds_legacy(model)

    g = energy(0.)[1][0, 2]
    for h in (H, H/2, SMALL, .0001):
        fd = d4([energy(j*h)[0] for j in STEPS], h)
        print('SMD CDS', h, g, fd, 'analytic - FD', g-fd)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--replay', choices=SOLVENTS)
    p.add_argument('--case', choices=ARCHIVES, default=NAME)
    p.add_argument('--grid', nargs=2, type=int, default=[99, 590])
    p.add_argument('--fd', action='store_true')
    a = p.parse_args()
    if a.write:
        write(a.write, a.case)
    elif a.collect:
        print(json.dumps(collect(a.collect, a.case), indent=2, allow_nan=False))
    elif a.replay:
        run(a.replay, tuple(a.grid), a.fd, a.case)
    else:
        summarize(a.case)
