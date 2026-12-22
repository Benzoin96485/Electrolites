"""Metal 2p3d RIXS with S-1 states from open-shell donors, by lower-spin space."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

from .rocis_orca import _extract
from .rocis_rixs_widths import _area
from electrolites import rocis, rocis_rixs
from electrolites._population import host
from electrolites._rocis_space import space

# Atoms, charge, 2S and (metal 2p, open 3d donors, acceptors) windows.
SYSTEMS = {
    'vf3': dict(atom='V 0 0 0; F 0 1.73 0; F 1.498224 -.865 0; F -1.498224 -.865 0',
                charge=0, spin=2, window=(5, 7, 24, 25, 0, 34), incident=(505., 535.)),
    # The same molecule with the fluorine 2p and 2s donors.
    'vf3-all': dict(atom='V 0 0 0; F 0 1.73 0; F 1.498224 -.865 0; F -1.498224 -.865 0',
                    charge=0, spin=2, window=(5, 7, 8, 25, 0, 34), incident=(505., 535.)),
    'mnf2': dict(atom='Mn 0 0 0; F 0 0 1.81; F 0 0 -1.81',
                 charge=0, spin=5, window=(4, 6, 19, 23, 0, 28), incident=(635., 670.)),
}
ORCA = Path(__file__).with_name('data') / 'rocis_lower_open_orca7.json'
ROKS = Path(__file__).with_name('data') / 'rocis_lower_roks_orca7.json'
KINDS = (None, 'contracted', 'singles', 'complete')


def reference(name, device='cpu'):
    cfg = SYSTEMS[name]
    mol = gto.M(atom=cfg['atom'], charge=cfg['charge'], spin=cfg['spin'], basis='def2-svp',
                verbose=0)
    mf = scf.ROHF(mol)
    mf.init_guess, mf.level_shift = 'atom', .3
    mf.run(conv_tol=1.e-9, conv_tol_grad=1.e-6, max_cycle=300)
    if not mf.converged:
        dm = mf.make_rdm1()
        mf = scf.ROHF(mol).newton().run(dm, conv_tol=1.e-9, conv_tol_grad=1.e-6)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    if device == 'gpu':
        from gpu4pyscf import scf as gpu_scf
        ref = gpu_scf.ROHF(mol).run(mf.make_rdm1(), conv_tol=1.e-10, conv_tol_grad=1.e-6,
                                    max_cycle=200)
        if not ref.converged:
            raise RuntimeError('ROHF did not converge')
        return ref
    out = scf.ROHF(mol)
    out.mo_coeff, out.mo_occ, out.mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    out.e_tot, out.converged = mf.e_tot, True
    return out


def run(name, device='cpu', memory=16000., kinds=KINDS, points=(141, 121)):
    cfg = SYSTEMS[name]
    mf = reference(name, device)
    occ, window = host(mf.mo_occ), cfg['window']
    x, y = np.linspace(*cfg['incident'], points[0]), np.linspace(-1., 14., points[1])
    grid = dict(fwhm_ev=.3)
    rows, maps = [], {}
    higher = space(occ, window, None, 1, np.inf, None)['ncsf']
    for kind in kinds:
        spec = None if kind is None else space(occ, window, None, -1, np.inf, kind)
        row = dict(space=kind or 'none', csfs=0 if spec is None else spec['ncsf'],
                   determinants=0 if spec is None else spec['ndet'])
        rows.append(row)
        lower = {} if spec is None else dict(lower=spec['ncsf'], lower_space=kind)
        start = time.perf_counter()
        try:
            r = rocis_rixs.analyze(mf, window, higher=higher, soc_scale=1.,
                                   complete_multiplets=True, max_memory=memory, **lower)
        except MemoryError as err:
            row['skipped'] = str(err)
            continue
        m = rocis_rixs.spectrum(r, x, y, elastic=False, **grid)
        row.update(seconds=time.perf_counter()-start, levels=len(r['energies']),
                   intermediate=len(r['intermediate']), workspace_mb=float(r['workspace_mb']))
        if lower:
            sizes = [len(info['coeff']) for info in r['sectors'].values()]
            k = list(r['sectors']).index(-1)
            e = np.sort(r['root_energy'][sum(sizes[:k]):sum(sizes[:k+1])])
            row['lower_gaps_ev'] = (HARTREE2EV*e[:6]).tolist()
        maps[row['space']] = m['total']
    best = [r['space'] for r in rows if 'levels' in r][-1]
    area = _area(x, y, maps[best])
    for row in rows:
        if row['space'] in maps:
            a = maps[row['space']]
            row.update(relative_l1=_area(x, y, abs(a-maps[best]))/area,
                       area_ratio=_area(x, y, a)/area)
    return dict(system=name, device=device, scf=float(mf.e_tot), window=window, reference=best,
                points=rows)


def orca_read(root):
    """Extract the completed runs. Runs that ended with an error keep only the input."""
    rows = {}
    for path in sorted(root.glob('*/calc.inp')):
        try:
            row = _extract(path.parent)
        except ValueError:
            row = dict(input=path.read_text(), failure='abnormal termination')
        for key in ('f_length', 'f_velocity', 'corrected', 'final'):
            row.pop(key, None)
        rows[path.parent.name] = row
    return rows


def orca_mf(row):
    text = row['input']
    charge, mult, atom = re.search(r'\* xyz (-?\d+) (\d+)\n(.*?)\n\*', text, re.S).groups()
    mol = gto.M(atom=atom, charge=int(charge), spin=int(mult)-1, verbose=0,
                basis=re.search(r'ROHF (\S+)', text)[1])
    window = tuple(map(int, re.search(r'OrbWin = (\S+)', text)[1].split(',')))
    return scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200), window


def roks_mf(row):
    """The ROKS reference of a DFT/ROCIS deck. ORCA's BHLYP is half HF, half B88 with LYP."""
    from .rocis_dft_orca import build, reference as key
    atom, charge, spin, basis, xc = key(row['input'])
    xc = '.5*HF+.5*B88,LYP' if xc == 'BHLYP' else xc
    return build((atom, charge, spin, basis, xc)).run(conv_tol=1.e-11, conv_tol_grad=1.e-8,
                                                      max_cycle=150)


def roks_compare(mf, row):
    """Distance of each published S-1 root from the nearest root of the HS driver.

    ORCA adds open-to-open flips to the space. With c3=0 every state is
    a single configuration, so its other roots must include all of ours.
    """
    from .rocis_dft_orca import options
    opts = options(row['input'], len(mf.mo_occ))
    opts.pop('classes')
    ground = 0.
    if row['dimensions'][0] > 1:
        ground = np.linalg.eigvalsh(rocis.matrices(mf, **opts)['hamiltonian'])[0]
    h = rocis.matrices(mf, spin_change=-1, lower_space='contracted_external',
                       lower_exchange='published', **opts)
    e = np.linalg.eigvalsh(h['hamiltonian'])-ground
    low = np.array([x for m, x in row['roots'] if m == mf.mol.spin-1])
    return dict(scf=row['scf']-mf.e_tot, orca=row['dimensions'][1], dimension=len(e),
                error=float(abs(low[:, None]-e).min(axis=0).max()))


def orca_compare(row):
    """Largest differences of the S-1 gaps from the contracted and singles spaces."""
    mf, window = orca_mf(row)
    low = np.array([e for m, e in row['roots'] if m == mf.mol.spin-1])
    try:
        ground = np.linalg.eigvalsh(rocis.matrices(mf, orbwin=window)['hamiltonian'])[0]
    except ValueError:  # only open donors and acceptors
        ground = 0.
    out = dict(scf=row['scf']-mf.e_tot, dimension=row['dimensions'][1], roots=len(low),
               residual=row['last_residual'][1])
    for kind in ('contracted', 'singles'):
        try:
            h = rocis.matrices(mf, orbwin=window, spin_change=-1, lower_space=kind)['hamiltonian']
        except ValueError:
            continue
        e = np.linalg.eigvalsh(h)-ground
        n = min(len(e), len(low))
        out[kind] = dict(dimension=len(e), error=float(abs(e[:n]-low[:n]).max()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', default='vf3,mnf2,vf3-all')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--memory', type=float, default=16000.)
    parser.add_argument('--orca-read', type=Path, help='extract a tree of completed ORCA runs')
    parser.add_argument('--orca', action='store_true', help='compare with the stored ORCA runs')
    args = parser.parse_args()
    if args.orca_read:
        print(json.dumps(orca_read(args.orca_read), sort_keys=True, indent=0))
        raise SystemExit
    if args.orca:
        for key, item in json.loads(ORCA.read_text()).items():
            print(key, item['failure'] if 'failure' in item else json.dumps(orca_compare(item)))
        for key, item in json.loads(ROKS.read_text()).items():
            print(key, json.dumps(roks_compare(roks_mf(item), item)), flush=True)
        raise SystemExit
    for item in args.systems.split(','):
        print(json.dumps(run(item, args.device, args.memory)), flush=True)
