"""Rebuild native RHF checks for charge transport from fresh ORCA 7 outputs.

Use --run /path/to/orca --folder <new scratch directory> to generate.
Use --folder <finished directory> --save <archive> to verify and condense.
The default replays the compact archive with no ORCA dependency.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import gto

from electrolites import displacement_motion as motion
from electrolites import eda_displacement as cd

from .displacement_motion import _scalar
from .eda_ghost_grid import density
from .eda_spin_endpoint import CONFIG
from .mp2_vcd_orca import SCF
from .spinor_raman import maximum

DATA = Path(__file__).with_name('data')/'displacement_motion_orca7.json'
SYSTEMS = {
    'heh': ('He .2 -.4 .3; H .4 -.1 1.75', 1),
    'water': ('O .3 -.2 .1; H .45 1.27 1.16; H .01 -1.67 1.08', 0),
    'co': ('C .2 -.3 .1; O .6 -.7 2.15', 0),
    'lih': ('Li .4 -.3 .1; H -.11 -.6 3.08', 0),
    'peroxide': ('O .2 .1 .3; O .6 -.3 2.92; H .2 1.8 -.15; H 2.28 -.5 3.41', 0),
}
STEPS = (0, -4, -2, -1, 1, 2, 4)
H = .002
Z = np.array([-.28, .35, 1.1])


def case(key):
    atom, q = SYSTEMS[key]
    m = gto.M(atom=atom, basis='def2-svp', charge=q, verbose=0, unit='Bohr')
    v = np.random.default_rng(421).normal(size=(m.natm, 3))
    return m, v/np.linalg.norm(v)


def geometry(key, k):
    mol, v = case(key)
    m = mol.set_geom_(mol.atom_coords()+k*H*v, unit='Bohr', inplace=False)
    geom = '\n'.join(m.atom_symbol(i)+' '+' '.join('%.14f' % x for x in row)
                     for i, row in enumerate(m.atom_coords()))
    task = 'AnFreq' if k == 0 else 'SP'
    deck = (f'! RHF NoRI NoCOSX ExtremeSCF NoSOSCF NoAutoStart NoSym def2-SVP Bohrs {task}\n'
            f'%maxcore 1200\n{SCF}\n%method Z_Tol 1e-11 end\n*xyz {m.charge} 1\n{geom}\n*\n')
    return m, deck


def generate(folder, exe, workers):
    def run(pair):
        key, k = pair
        p = folder/f'{key}-{k}'
        p.mkdir(parents=True)
        (p/'calc.inp').write_text(geometry(key, k)[1])
        (p/'calc.json.conf').write_text(json.dumps(CONFIG))
        for cmd, arg, log in ((exe, 'calc.inp', 'calc.out'),
                              (exe.with_name('orca_2json'), 'calc.gbw', 'export.log')):
            with (p/log).open('w') as out:
                subprocess.run([str(cmd), arg], cwd=p, check=True, timeout=600,
                               stdout=out, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, ((key, k) for key in SYSTEMS for k in STEPS)))


def planes(mol, d, axis, origin, order):
    """Evaluate AO amplitudes on a product grid, independent of Gaussian moments."""
    x, w = np.polynomial.legendre.leggauss(order)
    pos = np.array([0., .1, .25, .45, .8, 1.2, 1.8, 2.5, 4., 6., 10., 16., 26., 45.])
    edges = np.r_[-pos[:0:-1], pos]
    h = .5*np.diff(edges)
    t = (edges[:-1, None]+h[:, None]*(1+x)).ravel()
    u = (w*h[:, None]).ravel()
    e = np.cross(axis, [1., 0., 0.])
    e /= np.linalg.norm(e)
    f = np.cross(axis, e)
    p = (t[None, :, None]*e+t[:, None, None]*f).reshape(-1, 3)+origin
    weights = np.outer(u, u).ravel()
    result = np.zeros(len(Z))
    for j, z in enumerate(Z):
        for i in range(0, len(p), 8192):
            idx = slice(i, i+8192)
            a = mol.eval_gto('GTOval_sph', p[idx]+z*axis)
            result[j] += weights[idx] @ np.einsum('pi,pi->p', a, a @ d)
    return result


def extract(folder, key):
    records = {}
    for k in STEPS:
        p = folder/f'{key}-{k}'
        mol, deck = geometry(key, k)
        out = (p/'calc.out').read_text()
        if (deck != (p/'calc.inp').read_text() or 'Program Version 7.0.0' not in out
                or 'ORCA TERMINATED NORMALLY' not in out
                or 'SCF NOT CONVERGED' in out or 'FINAL SINGLE POINT ENERGY' not in out):
            raise ValueError(f'wrong input or incomplete output at {p}')
        d = density(mol, p/'calc.json', units='Bohrs')
        r = mol.atom_coords()
        n = (r[1]-r[0])/np.linalg.norm(r[1]-r[0])
        g = cd.project(mol, d, Z, axis=n, origin=r[0])
        coarse, fine = [planes(mol, d, n, r[0], order) for order in (10, 15)]
        with mol.with_common_orig(r[0]):
            mu = mol.atom_charges() @ (r-r[0])-np.einsum('aij,ij->a', mol.intor('int1e_r'), d)
        data = dict(input=deck, charge=g.charge.tolist(), density=fine.tolist(),
                    grid=maximum(fine-coarse), integral=maximum(fine-g.density),
                    dipole=mu.tolist())
        if k == 0:
            text = (p/'calc.hess').read_text()
            ls = text.split('$dipole_derivatives\n')[1].splitlines()
            m = 3*mol.natm
            if int(ls[0]) != m:
                raise ValueError('wrong atom count')
            data['apt'] = [list(map(float, s.split())) for s in ls[1:m+1]]
        records[str(k)] = data
    return records


def compare(key, data, gpu=False):
    mol, v = case(key)
    for k in STEPS:
        row = data[str(k)]
        if row['input'] != geometry(key, k)[1]:
            raise ValueError('changed input')
        for field in ('charge', 'density', 'dipole'):
            value = np.asarray(row[field])
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('invalid data')
    x = mol.atom_coords()
    n = (x[1]-x[0])/np.linalg.norm(x[1]-x[0])
    dn = (np.eye(3)-np.outer(n, n)) @ (v[1]-v[0])/np.linalg.norm(x[1]-x[0])
    apt = np.array(data['0']['apt'])
    if apt.shape != (v.size, 3) or not np.isfinite(apt).all():
        raise ValueError('invalid atomic polar tensor')
    theory = v.ravel() @ apt @ n + dn @ data['0']['dipole'] - mol.charge*(v[0] @ n)
    mf = _scalar(mol, 'HF', gpu)
    result = motion.kernel(mf, Z, v, bond=(0, 1))

    def displaced(k):
        q = x+k*H*v
        normal = (q[1]-q[0])/np.linalg.norm(q[1]-q[0])
        r = data[str(k)]
        return np.r_[r['charge'], r['density'], normal @ r['dipole']]

    def difference(k):
        return (-displaced(2*k)+8*displaced(k)-8*displaced(-k)+displaced(-2*k))/(12*k*H)

    fine, coarse = difference(1), difference(2)
    d = result.derivative
    return dict(key=key, gpu=gpu, charge=maximum(d.charge-fine[:3]),
                density=maximum(d.density-fine[3:6]), dipole=maximum(result.dipole-fine[6]),
                step=maximum(fine-coarse), apt=maximum(result.dipole-theory),
                native=float(abs(theory-fine[6])), grid=max(r['grid'] for r in data.values()),
                integral=max(r['integral'] for r in data.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if (args.save or args.run) and not args.folder:
        parser.error('specify a scratch --folder')
    if args.run:
        generate(args.folder, args.run.resolve(), args.workers)
    if args.folder:
        with ThreadPoolExecutor(args.workers) as pool:
            records = dict(zip(SYSTEMS, pool.map(lambda k: extract(args.folder, k), SYSTEMS),
                               strict=True))
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for label in SYSTEMS:
        print(json.dumps(compare(label, records[label], args.gpu), allow_nan=False), flush=True)
