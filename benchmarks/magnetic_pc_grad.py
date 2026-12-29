"""Displaced spin HFC controls for scalar-relativistic nuclear derivatives.

Replay the ORCA 7.0.0 values with python -m benchmarks.magnetic_pc_grad.
Regenerate via --orca /path/to/orca --work /new/scratch/dir --save file.json.
The ORCA matrices use a common prefactor so all derivatives below are in
bohr**-4. Reoptimizing NH2 with --molecule checks the full spin tensor.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf import dft, gto, scf

from benchmarks import efg_hfc_grad as nh
from benchmarks import magnetic_pc as ref
from benchmarks import magnetic_pc_sandhoefer as audit
from electrolites import efg_hfc
from electrolites.scalar_rel import scalar_relativistic


ARCHIVE = Path(__file__).parent / 'data/magnetic_pc_grad_orca7.json'
AXIS = np.array([[.73, .17, -.51], [.16, .52, -.29], [-.33, .15, .28], [.07, -.66, .31]])
STEP = .00125
SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
CASES = ('nr0', 'dkh20', 'dkh11', 'dkh21', 'dkh22', 'dkh22_gauss', 'x2c1', 'x2c2')


def collect(work, orca, save):
    """Run independent one-electron inputs or validate completed output files."""
    data = {}
    for case in CASES:
        rows = {}
        for i in SHIFTS:
            dr = STEP * i * AXIS
            deck = audit.diagnostic_input(case, 'base', displacement=dr)
            path = work / f'{case}_{i:+d}' / 'calc.inp'
            output = path.with_suffix('.out')
            if orca:
                path.parent.mkdir(parents=True)
                path.write_text(deck)
                with open(output, 'w') as f:
                    subprocess.run([str(orca.resolve()), path.name], cwd=path.parent,
                                   stdout=f, stderr=subprocess.STDOUT, check=True)
            if path.read_text() != deck:
                raise ValueError(f'input mismatch for {path}')
            rows[str(i)] = audit.parse(output, case, 'base', displacement=dr)
        print('validated', case, flush=True)
        data[case] = rows
    record = {'program': 'ORCA 7.0.0 UHF, P=1000000 MHz bohr^3, 2S=1, CLi3(14+)',
              'columns': 'energy (Eh), xx, xy, xz, yy, yz, zz (bohr^-3) at C',
              'step': STEP, 'direction': AXIS.tolist(), 'data': data}
    save.write_text(json.dumps(record, indent=2) + '\n')



def _five(values, k, h=STEP):
    return (values[-2*k] - 8*values[-k] + 8*values[k] - values[2*k]) / (12*k*h)


def model(case, shift=0.):
    """Scale the HeH3 diagnostic as in the rotation test, then displace."""
    method, _, finite = ref._options(case)
    xyz, basis, charge = audit._model('base')
    xyz = [(s, r + shift * d) for (s, r), d in zip(xyz, AXIS)]
    mol = gto.M(atom=xyz, basis=basis, unit='Bohr', charge=charge, spin=1, verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    mf = scalar_relativistic(scf.UHF(mol), method, light_speed=ref.C_ORCA)
    mf.chkfile = None
    return mf.run()


def compare(case, rows):
    """Compare all components, then isolate the discrepancies in the printed matrix."""
    method, order, _ = ref._options(case)
    mf = model(case)
    site, = efg_hfc.hfc_grad(mf, [0], directions=AXIS, picture_change=order)
    g = site['dA'][0] / site['prefactor']
    direct, mirrored, printed = {}, {}, {}
    energy = []
    for i in SHIFTS:
        x = model(case, i*STEP)
        da, db = x.make_rdm1()
        a, b, _ = audit.tensors(x.with_x2c, order, da-db)
        direct[i] = a
        mirrored[i] = audit.mirrored(a, b, method)
        printed[i] = audit.unpack(rows[str(i)])
        energy.append(abs(rows[str(i)][0] - x.e_tot))
    def estimates(values):
        coarse, middle, fine = (_five(values, k) for k in (4, 2, 1))
        return coarse, middle, fine, (16 * fine - middle) / 15

    result = []
    for k, d, m, p in zip((4, 2, 1, 0), estimates(direct),
                          estimates(mirrored), estimates(printed)):
        iso, sd = audit.components(g-p)
        result.append(dict(step=k*STEP, energy=max(energy),
                           pauli=np.max(abs(d-g)), iso=abs(iso), sd=np.max(abs(sd)),
                           mirror=np.max(abs(p-m)), asym=np.max(abs(g-g.T))*.5))
    return result


def replay(path=ARCHIVE):
    archive = json.loads(path.read_text())
    if (archive['step'] != STEP or not np.array_equal(archive['direction'], AXIS)
            or set(archive['data']) != set(CASES)):
        raise ValueError('incompatible control data')
    for case in CASES:
        rows = compare(case, archive['data'][case])
        for r in rows:
            print(f'{case:13}', ' '.join(f'{key}={val:.6g}' for key, val in r.items()))
        best = rows[-1]  # zero step denotes the Richardson estimate
        if not (best['energy'] < 2e-9 and best['pauli'] < 6e-8
                and max(best['mirror'], best['iso']) < 6e-7):
            raise AssertionError(f'control failed for {case}: {best}')



def nh2(method, xc, h, *, finite=False, df=False, speed=ref.C_ORCA,
        potential=None, grid=(120, 194), level=0, device=False):
    """Rebuild the NH2 radical at a displaced geometry, using no checkpoint."""
    mol = gto.M(atom=list(zip(nh.ELEMENTS, nh.COORDS+h*nh.DIRECTION)), unit='Bohr',
                spin=1, basis='6-31g', verbose=0)
    if finite:
        mol.set_nuc_mod(0, 13.17)  # broad Gaussian for a sensitive model test
    mf = scf.UHF(mol) if xc == 'HF' else dft.UKS(mol, xc=xc)
    if xc != 'HF':
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    if device:
        mf = mf.to_gpu()
    if method:
        mf = scalar_relativistic(mf, method, light_speed=speed, potential=potential, grid=grid)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.chkfile = None
    if device:
        from gpu4pyscf.scf.diis import CDIIS

        class TightDIIS(CDIIS):
            def push_err_vec(self, xerr):
                super().push_err_vec(1.e5*xerr)

        mf.DIIS = TightDIIS
    else:
        mf.DIIS = nh.TightDIIS
    mf.conv_tol = 1.e-13
    mf.conv_tol_grad = 1.e-10 if device else 1.e-11
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{method} {xc} did not converge at {h}')
    del mf.DIIS
    return mf


def molecule(method, xc, *, picture_change=None, magnetization='charge', **options):
    def solve(x):
        return nh2(method, xc, x, **options)

    settings = dict(picture_change=picture_change, magnetization=magnetization)
    center = solve(0.)
    values = efg_hfc.hfc_grad(center, directions=nh.DIRECTION, **settings)
    factors = np.array([row['prefactor'] for row in values])

    def pack(items, derivative):
        prefix = 'd' if derivative else ''

        def col(row, p):
            return np.r_[row[prefix+'A'].ravel() / p, row[prefix+'rho_spin']]

        return np.stack([col(row, p) for row, p in zip(items, factors)])

    a = pack(values, True)
    h = .0015
    displaced = {i: pack(efg_hfc.hfc(solve(h*i), **settings), False)
                 for i in (-4, -2, -1, 1, 2, 4)}
    errors = [np.max(abs(_five(displaced, k, h)-a)) for k in (2, 1)]
    print(method, xc, options, settings, 'residual', values[0]['response_residual'],
          'h=0.003', errors[0], 'h=0.0015', errors[1], flush=True)
    if not max(errors) < (2.e-6 if options.get('device') else 1.e-7):
        raise AssertionError('displaced spin tensors or spin densities disagree')
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--molecule', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='run NH2 on the device')
    args = parser.parse_args()
    if args.work or args.save or args.orca:
        if not (args.work and args.save):
            parser.error('specify --work and --save when regenerating')
        collect(args.work, args.orca, args.save)
        replay(args.save)
    elif args.molecule or args.gpu:
        for m, x, kw in [
            ('dkh1', 'HF', {}),
            ('dkh2', 'HF', dict(speed=17., finite=True)),
            ('dkh2', 'HF', dict(picture_change=0, df=True)),
            ('x2c', 'HF', dict(picture_change=1)),
            ('x2c', 'HF', dict(finite=True, magnetization='point')),
            ('dkh2', 'PBE0', dict(finite=True, speed=17.)),
            ('x2c', 'PBE0', dict(df=True)),
            ('zora', 'HF', dict(potential='model', speed=12.)),
            ('zora', 'HF', dict(potential='sap', magnetization=3.75)),
            ('zora', 'HF', dict(potential='nuclear', finite=True, speed=12.)),
        ]:
            molecule(m, x, device=args.gpu, **kw)
    else:
        replay()
