"""Cartesian FC/SD and EFG derivatives against displaced ORCA 7.0.0 tensors.

Run without arguments to replay the saved NH2 reference. To regenerate it use
`--orca /path/to/orca --work /fresh/scratch/dir --save /tmp/results.json`.
The ORCA executable is required only for regeneration. `--fe` selects a
separate 57Fe probe in high-spin FeCl4- against PySCF displacements.
Add `--cosmo` to check the solvated UKS B3LYP5 derivative.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from pyscf import dft, gto, scf

from electrolites import efg_hfc


REFERENCE = Path(__file__).with_name('data')/'efg_hfc_grad_orca7.json'
ELEMENTS = ('N', 'H', 'H')
COORDS = np.array([[.08, -.07, .2], [.22, 1.45, -.91], [-.17, -1.47, -.94]])
DIRECTION = np.array([[.8, .2, -.5], [.05, .8, -.25], [-.1, .1, .3]])
STEPS = (.02, .01, .005)
METHODS = {'UHF': 'UHF', 'PBE0': 'UKS PBE0 DEFGRID3',
           'PBE0-dense': 'UKS PBE0 DEFGRID3'}


class TightDIIS(scf.diis.CDIIS):
    """Keep small SCF residuals above the DIIS linear-dependence threshold.

    A common scale leaves the DIIS minimizer unchanged in exact arithmetic.
    This is used only to converge the independent displacement references.
    """

    def push_err_vec(self, xerr):
        super().push_err_vec(1.e5*xerr)


def deck(method, h):
    geom = '\n'.join(f'{e} {x:.12f} {y:.12f} {z:.12f}'
                     for e, (x, y, z) in zip(ELEMENTS, COORDS+h*DIRECTION))
    grid = ('%method AngularGrid 7 IntAcc 9 GridPruning 0 HGridReduced false end\n'
            if method == 'PBE0-dense' else '')
    return f"""! {METHODS[method]} def2-SVP ExtremeSCF NoSOSCF NoAutoStart NoRI NoCOSX NoSym Bohrs
{grid}%scf
 ConvCheckMode 0
 TolE 1e-12
 TolG 1e-11
 TolX 1e-11
 TolMaxP 1e-11
 TolRMSP 1e-11
 TolErr 1e-11
 MaxIter 200
 Thresh 1e-14
 Tcut 1e-15
end
* xyz 0 2
{geom}
*
%eprnmr
 Nuclei = all N {{ aiso, adip, fgrad, rho }}
 Nuclei = all H {{ aiso, adip, fgrad, rho }}
end
"""


def extract(folder):
    out = (folder/'sp.out').read_text()
    if not all(x in out for x in ('ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER',
                                  'Program Version 7.0.0')):
        raise ValueError(f'need a converged ORCA 7.0.0 output in {folder}')
    prop = (folder/'sp.property.txt').read_text()

    def tensor(section, name):
        part = prop.split('$SCF_'+section+'_Tensor\n')[1].split('$End')[0]
        order = re.findall(r'&NUC \[&Type "Integer"\]\s+(\d+)', part)
        if order != ['0', '1', '2']:
            raise ValueError('unexpected nucleus order')
        arrays = part.split('&'+name+' [')[1:]
        result = [[list(map(float, r.split()[1:])) for r in a.splitlines()[3:6]]
                  for a in arrays]
        if np.shape(result) != (3, 3, 3):
            raise ValueError('missing Cartesian tensors')
        return result

    factors = [float(s) for s in re.findall(r'&PFAC \[&Type "Double"\]\s+(\S+)', prop)]
    rho = [float(s) for s in re.findall(r'RHO\(0\)=\s*(\S+)', out)]
    if len(factors) != 3 or len(rho) != 3:
        raise ValueError('missing conversion factors or densities')
    return dict(A=tensor('A', 'ARaw'), V=tensor('EFG', 'V'), prefactor=factors, rho0=rho)


def regenerate(executable, work):
    work.mkdir(exist_ok=False, parents=True)
    data = {}
    for method in METHODS:
        data[method] = []
        for step in STEPS:
            pair = []
            for h in (-step, step):
                folder = work/f'{method}_{h:+.3f}'
                folder.mkdir()
                print(folder, flush=True)
                (folder/'sp.inp').write_text(deck(method, h))
                with (folder/'sp.out').open('w') as fp:
                    subprocess.run([executable.resolve(), 'sp.inp'], cwd=folder,
                                   stdout=fp, stderr=subprocess.STDOUT, check=True)
                pair.append(extract(folder))
            data[method].append(dict(step=step, minus=pair[0], plus=pair[1]))
    return dict(orca='7.0.0', geometry_bohr=COORDS.tolist(), direction=DIRECTION.tolist(),
                methods=data)


def analytic(method, gpu=False, grid_level=None):
    mol = gto.M(atom=list(zip(ELEMENTS, COORDS)), unit='Bohr', spin=1,
                basis='def2-svp', verbose=0)
    if method == 'UHF':
        mf = scf.UHF(mol)
    else:
        mf = dft.UKS(mol, xc='PBE0')
        if grid_level is None:
            mf.grids.atom_grid = (110, 770)
            mf.grids.prune = None
        else:
            mf.grids.level = grid_level
        mf.small_rho_cutoff = 0.
    mf.chkfile = None
    mf.direct_scf = False
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 2e-11
    mf.diis_space = 16
    mf.max_cycle = 200
    mf.kernel()
    if gpu:
        mf = mf.to_gpu()
    t = time.perf_counter()
    results = efg_hfc.gradients(mf, tol=1e-11)
    print(method, results[0]['backend'], 'elapsed', round(time.perf_counter()-t, 3),
          'max orbital residual', f"{results[0]['response_residual']:.2e}")
    tensors = {key: np.einsum('sax...,ax->s...', np.array([r['d'+key] for r in results]),
                              DIRECTION) for key in ('A', 'V', 'rho0')}
    return tensors, np.array([r['prefactor'] for r in results])


def compare(method, rows, ours, pfac):
    opfac = np.array(rows[0]['plus']['prefactor'])
    print(method, 'PFAC relative difference', pfac/opfac-1)

    def errors(data):
        delta = data['A'] - ours['A']
        delta_common = data['A'] * (pfac/opfac)[:, None, None] - ours['A']
        fc = np.trace(delta_common, axis1=1, axis2=2)/3
        sd = delta_common - np.eye(3)*fc[:, None, None]
        vals = [delta, fc, sd, data['V']-ours['V'], data['rho0']-ours['rho0']]
        print(' '.join(f'{np.max(abs(x)):.4e}' for x in vals))

    print('h or extrapolation     A(default)   FC(matched) SD(matched)  V  rho0')
    prev = None
    for h, row in zip(STEPS, rows, strict=True):
        plus, minus = row['plus'], row['minus']
        if row['step'] != h or not all(np.array_equal(p['prefactor'], opfac)
                                       for p in (plus, minus)):
            raise ValueError('inconsistent ORCA data')
        central = {k: (np.array(plus[k])-minus[k])/(2*h) for k in ours}
        print(f'h={h:.3f} ', end='')
        errors(central)
        if prev is not None:
            print('extrapol. ', end='')
            errors({k: (4*central[k]-prev[k])/3 for k in ours})
        prev = central


def iron(gpu, cosmo=False, grid_level=None, order=11):
    path = Path(__file__).with_name('molecules')/'tmc_fecl4.xyz'
    mol = gto.M(atom=str(path), spin=5, charge=-1, basis='def2-svp', verbose=0)
    step = np.zeros((mol.natm, 3))
    step[:2] = [[-.1, .2, .5], [.4, -.8, .3]]

    def solve(m, dm=None):
        f = dft.UKS(m, xc='B3LYP5') if cosmo else scf.UHF(m)
        f = f.density_fit(auxbasis='def2-universal-jkfit')
        if cosmo:
            from pyscf import solvent
            f = solvent.PCM(f)
            f.with_solvent.method = 'COSMO'
            f.with_solvent.eps = 80.151
            f.with_solvent.surface_discretization_method = 'ISWIG'
            f.with_solvent.lebedev_order = order
            f.grids.level = 0 if grid_level is None else grid_level
            f.small_rho_cutoff = 0
        f.chkfile = None
        f.direct_scf = False
        f.diis_space = 16
        f.conv_tol = 1e-11
        f.conv_tol_grad = 1e-10
        f.max_cycle = 200
        f.kernel(dm0=dm)
        if not f.converged:
            raise RuntimeError('FeCl4- reference did not converge')
        print('energy', f.e_tot, 'S^2', f.spin_square()[0])
        return f

    mf = solve(mol)
    if cosmo:
        print('COSMO', mf.with_solvent.eps, 'points', len(mf.with_solvent.surface['grid_coords']),
              'XC level', mf.grids.level, 'points', len(mf.grids.weights))
    ref = mf.to_gpu() if gpu else mf
    t = time.perf_counter()
    grad = efg_hfc.gradients(ref, atoms=[0], tol=1e-11)[0]
    print('Fe', grad['backend'], 'elapsed', round(time.perf_counter()-t, 3),
          'max orbital residual', grad['response_residual'])
    keys = ('V', 'A', 'A_iso', 'A_dip', 'rho0', 'rho_spin')
    ours = {k: np.einsum('ax...,ax->...', grad['d'+k], step) for k in keys}
    print('analytic', ours)

    def displaced(h):
        m = mol.set_geom_(mol.atom_coords()+h*step, unit='Bohr', inplace=False)
        f = solve(m, mf.make_rdm1())
        result = efg_hfc.efg(f, atoms=[0])[0] | efg_hfc.hfc(f, atoms=[0])[0]
        ao = m.eval_gto('GTOval', m.atom_coords()[:1])[0]
        a, b = np.einsum('i,sij,j->s', ao, f.make_rdm1(), ao)
        result.update(rho0=a+b, rho_spin=a-b)
        return result

    def error(values):
        return ' '.join(f'{k} {np.max(abs(values[k]-ours[k])):.4e}' for k in keys)

    prev = None
    for h in (.012, .006):
        plus, minus = displaced(h), displaced(-h)
        central = {k: (plus[k]-minus[k])/(2*h) for k in keys}
        print(h, error(central))
        if prev is not None:
            print('extrapolated', error({k: (4*central[k]-prev[k])/3 for k in keys}))
        prev = central


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--orca', type=Path)
    ap.add_argument('--work', type=Path)
    ap.add_argument('--save', type=Path)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--fe', action='store_true')
    ap.add_argument('--cosmo', action='store_true', help='B3LYP5 in water for the Fe probe')
    ap.add_argument('--grid-level', type=int, help='replace the default XC grid')
    ap.add_argument('--pcm-order', type=int, default=11, help='COSMO Lebedev order')
    args = ap.parse_args()
    if args.fe or args.cosmo:
        if args.orca:
            ap.error('select either the Fe test or NH2 regeneration')
        iron(args.gpu, args.cosmo, args.grid_level, args.pcm_order)
        raise SystemExit
    if args.orca:
        if args.work is None or args.save is None:
            ap.error('--orca requires --work and --save')
        reference = regenerate(args.orca, args.work)
        args.save.write_text(json.dumps(reference, indent=2)+'\n')
    else:
        reference = json.loads(REFERENCE.read_text())
    if (not np.array_equal(reference['geometry_bohr'], COORDS) or
            not np.array_equal(reference['direction'], DIRECTION)):
        raise ValueError('geometry/direction mismatch')
    for name in ('UHF', 'PBE0'):
        tensors, factors = analytic(name, args.gpu, args.grid_level)
        for key in METHODS:
            if key.startswith(name):
                compare(key, reference['methods'][key], tensors, factors)
