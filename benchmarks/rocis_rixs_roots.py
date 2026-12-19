"""Compare RIXS root scans with separate calculations and ORCA 7.0.0 root series."""
import argparse
import json
from pathlib import Path
import re
import resource
import sys
import time
import tracemalloc

import numpy as np
from pyscf import gto

from .rocis import _solve_scf, peak
from .rocis_rixs import DATA, reconstruct
from .rocis_rixs_orca import _extract
from electrolites import rocis_convergence, rocis_rixs

MAPS = ('total', 'direct', 'interference')
NH2 = 'N 0 0 0; H 0 .802 .614; H 0 -.803 .617'
PH2 = 'P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962'


def _ch2():
    """Triplet CH2 from a stored ORCA control, as in benchmarks.rocis."""
    deck = json.loads(DATA.read_text())['batch/ch2-001206-011']['input']
    spec, *atoms, _ = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, spec.split())
    if charge:
        raise ValueError('expected neutral CH2')
    return '; '.join(atoms), deck.split()[2], mult-1


# Name, geometry, basis, 2S, window, parent options, cutoffs, incident and second axes.
SYSTEMS = {
    'nh2': dict(atom=NH2, basis='def2-svp', spin=1, window=(0, 0, 1, 3, 0, 6), parent={},
                counts=[(12, 0, 0), (16, 0, 0), (17, 0, 0), (18, 0, 0), (19, 0, 0), (None, 0, 0)],
                incident=(402., 421., 128), loss=(-1., 35., 128)),
    'ch2': dict(window=(0, 0, 1, 2, 0, 5), parent=dict(higher=3, lower=18, lower_space='core'),
                counts=[(None, 3, 18), (None, 0, 18), (None, 3, 12), (None, 0, 0),
                        (17, 3, 15), (15, 1, 13), (14, 2, 13), (14, 2, 12)],
                incident=(284., 310., 128), loss=(-1., 30., 128)),
    'ph2': dict(atom=PH2, basis='def2-svp', spin=1, window=(2, 4, 5, 7, 0, 14),
                parent=dict(higher=36),
                counts=[(None, 36, 0), (None, 0, 0), (70, 24, 0), (60, 18, 0), (55, 12, 0),
                        (50, 0, 0), (45, 0, 0)],
                incident=(130., 155., 256), loss=(-1., 40., 257)),
}


def _scf(system, device):
    if system == 'ch2':
        atom, basis, spin = _ch2()
    else:
        cfg = SYSTEMS[system]
        atom, basis, spin = cfg['atom'], cfg['basis'], cfg['spin']
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    if device == 'gpu':
        from gpu4pyscf import scf
    else:
        from pyscf import scf
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'{system} SCF did not converge')
    return mf


def _sync(device):
    if device == 'gpu':
        import cupy
        cupy.cuda.Device().synchronize()


def _peak(device, call):
    """Peak bytes in use during call: NumPy buffers or CuPy pool blocks, in MB."""
    if device != 'gpu':
        tracemalloc.start()
        try:
            call()
            return tracemalloc.get_traced_memory()[1]/1.e6
        finally:
            tracemalloc.stop()
    import cupy

    class Hook(cupy.cuda.MemoryHook):
        name = 'peak'
        used = peak = 0

        def malloc_postprocess(self, **kw):
            self.used += kw['mem_size']
            self.peak = max(self.peak, self.used)

        def free_postprocess(self, **kw):
            self.used -= kw['mem_size']

    hook = Hook()
    with hook:
        call()
    return hook.peak/1.e6


def run(system, device, repeat):
    cfg = SYSTEMS[system]
    x = np.linspace(*cfg['incident'])
    y = np.linspace(*cfg['loss'])
    opts = dict(gamma_ev=.4, fwhm_ev=.4)
    t = time.perf_counter()
    mf = _scf(system, device)
    timing = dict(scf=time.perf_counter()-t)
    common = dict(soc_scale=1., complete_multiplets=True)
    t = time.perf_counter()
    parent = rocis_rixs.analyze(mf, cfg['window'], **cfg['parent'], **common)
    _sync(device)
    timing['parent'] = time.perf_counter()-t
    runs = []
    for _ in range(repeat+1):
        t = time.perf_counter()
        scan = rocis_convergence.rixs(parent, cfg['counts'], x, y, **opts)
        runs.append(time.perf_counter()-t)
    timing.update(scan_first=runs[0], scan_median=float(np.median(runs[1:])))
    # Measure separately so that tracing does not affect the timing.
    used = _peak(device, lambda: rocis_convergence.rixs(parent, cfg['counts'], x, y, **opts))
    memory = dict(scan_peak_mb=used, workspace_mb=scan['workspace_mb'])
    scale = float(scan['reference']['total'].max())
    rows, separate = [], 0.
    for point in scan['points']:
        row = dict(requested=point['requested'], retained=point['retained'],
                   min_level_shift=float(point['level_shift'].min()))
        if 'excluded' in point:
            row['excluded'] = point['excluded']
            rows.append(row)
            continue
        n, higher, lower = point['retained']
        kw = dict(cfg['parent'], higher=higher, lower=lower)
        if not lower:
            kw.pop('lower_space', None)
        t = time.perf_counter()
        exact = rocis_rixs.analyze(mf, cfg['window'], n, **kw, **common)
        maps = rocis_rixs.spectrum(exact, x, y, **opts)
        separate += time.perf_counter()-t
        own = float(maps['total'].max())
        row.update(intermediate=len(point['intermediate']), inelastic=len(point['inelastic']),
                   relative_l1=point['relative_l1'], peak=point['peak'],
                   peak_ratio=point['peak'][2]/scale, area_ratio=point['area']/scan['area'],
                   level_error=float(abs(point['energies']-exact['energies']).max()),
                   same_partition=bool(np.array_equal(point['intermediate'], exact['intermediate'])
                                       and np.array_equal(point['inelastic'], exact['inelastic'])),
                   map_error={k: float(abs(point[k]-maps[k]).max())/own for k in MAPS},
                   map_error_parent={k: float(abs(point[k]-maps[k]).max())/scale for k in MAPS},
                   closure=float(abs(point['total']-point['direct']-point['interference']).max()))
        rows.append(row)
    timing['separate'] = separate
    sizes = dict(mixed=len(parent['energies']), initial=len(parent['populations']),
                 intermediate=len(parent['intermediate']), inelastic=len(parent['inelastic']),
                 sectors={k: v['retained_roots'] for k, v in parent['sectors'].items()},
                 grid=[len(x), len(y)])
    memory['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1.e3
    return dict(system=system, device=device, backend=scan['backend'], window=cfg['window'],
                parent=cfg['parent'], sizes=sizes, peak=scale, area=scan['area'],
                timing=timing, memory=memory, points=rows)


ORCA = Path(__file__).with_name('data') / 'rocis_rixs_roots_orca7.json'
# Stored control, replacement window, ORCA NRoots including the CI
# ground, and incident and loss grids in eV. The first count of each
# series lies below the core band.
SERIES = {
    'nh2': ('pilot/nh2-18-0-1', None, (16, 17, 18, 19, 20, 21), (402., 421.), (-1., 35.)),
    'ch2': ('batch/ch2-001206-011', '0,0,1,2,0,5', (15, 16, 17, 18, 20, 22),
            (284., 310.), (-1., 30.)),
    'ph2': ('batch/ph2-2457010-011', None, (16, 17, 19, 22, 25, 28, 31),
            (130., 146.), (-1., 35.)),
}


def decks(root):
    """Write ORCA inputs that differ from the stored controls only in NRoots."""
    data = json.loads(DATA.read_text())
    for system, (case, window, counts, *_) in SERIES.items():
        base = data[case]['input']
        if window:
            base = re.sub(r'OrbWin = .*', f'OrbWin = {window}', base)
        old = re.search(r'NRoots \d+', base)[0]
        for n in counts:
            path = root/system/f'nroots-{n:02d}'
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(base.replace(old, f'NRoots {n}'))


def collect(root):
    rows = {}
    for system, (_, _, counts, _, _) in SERIES.items():
        for n in counts:
            path = root/system/f'nroots-{n:02d}'
            rows[f'{system}/{path.name}'] = _extract(path)
    return rows


def _area(x, y, z):
    return float(np.trapezoid(np.trapezoid(z, y, axis=1), x))


def orca(system, rows, size=128):
    """Separate algorithm, truncation and ORCA differences on one root series."""
    _, _, counts, incident, loss = SERIES[system]
    keys = [f'{system}/nroots-{n:02d}' for n in counts]
    full = rows[keys[-1]]
    deck = full['input']
    mf = _solve_scf(deck.split('* xyz ')[1], deck.split()[2])
    win = tuple(map(int, re.search(r'OrbWin = (.*)', deck)[1].split(',')))
    m = mf.mol.spin+1
    x, y = np.linspace(*incident, size), np.linspace(*loss, size)
    opts = dict(gamma_ev=.4, fwhm_ev=.4, complete_multiplets=False)
    # Spin-free maps for the ORCA tables, SOC levels for the mixed states.
    free = rocis_rixs.analyze(mf, win, counts[-1]-1)
    mixed = rocis_rixs.analyze(mf, win, counts[-1]-1, soc_scale=1.)
    reference = reconstruct(full, x, y)[0]
    out = dict(system=system, window=win, scf_error=abs(mf.e_tot-full['scf']),
               grid=[size, size], points=[])
    for n, key in zip(counts, keys):
        row = rows[key]
        cut = [(n-1, 0, 0)]
        a = rocis_convergence.rixs(free, cut, x, y, **opts)['points'][0]
        b = rocis_convergence.rixs(mixed, cut, x, y, **opts)['points'][0]
        point = dict(nroots=n)
        if 'excluded' in row:
            point.update(orca=row['excluded'], free=a.get('excluded'), soc=b.get('excluded'))
            out['points'].append(point)
            continue
        total, direct = reconstruct(row, x, y)
        orca_l1 = _area(x, y, abs(total-reference))/_area(x, y, reference)
        point.update(
            intermediate=[row['intermediate'], len(a['intermediate'])//m],
            final=[row['final'], len(a['inelastic'])//m],
            root_error=peak(free['root_energy'][:n]-row['roots']),
            soc_levels=len(row['levels']),
            soc_error=peak(b['energies']-b['energies'][0]-row['levels']),
            soc_intermediate=[row['soc_intermediate'], len(b['intermediate'])],
            total=peak(a['total']-total)/peak(total),
            direct=peak(a['direct']-direct)/peak(direct),
            relative_l1=[orca_l1, a['relative_l1']['total']],
            soc_relative_l1=b['relative_l1']['total'])
        out['points'].append(point)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', default='nh2,ch2,ph2')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--repeat', type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--orca-decks', type=Path, help='write the ORCA root series')
    mode.add_argument('--orca-read', type=Path, help='extract the ORCA root series')
    mode.add_argument('--orca', action='store_true', help='compare with the stored ORCA series')
    args = parser.parse_args()
    if args.orca_decks:
        decks(args.orca_decks)
        sys.exit()
    if args.orca_read:
        items = [json.dumps(k)+': '+json.dumps(v) for k, v in collect(args.orca_read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
        sys.exit()
    if args.orca:
        rows = json.loads(ORCA.read_text())
        out = {name: orca(name, rows) for name in args.systems.split(',')}
    else:
        out = {name: run(name, args.device, args.repeat) for name in args.systems.split(',')}
    json.dump(out, sys.stdout, indent=1, default=lambda a: a.tolist() if hasattr(a, 'tolist') else str(a))
    print()
