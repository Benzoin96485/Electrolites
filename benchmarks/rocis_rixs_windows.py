"""RIXS maps versus the valence donor and acceptor windows, with separate solves and ORCA 7.0.0."""
import argparse
import json
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

from .rocis import _solve_scf, peak
from .rocis_rixs import DATA, reconstruct
from .rocis_rixs_orca import _extract
from .rocis_rixs_roots import MAPS, PH2, _area, _peak, _sync
from electrolites import rocis_convergence, rocis_rixs
from electrolites._rocis_space import space

# Geometry, charge, 2S, windows (parent first), S+1 in the parent, incident and loss axes.
SYSTEMS = {
    'ph2': dict(atom=PH2, charge=0, spin=1, higher=True,
                windows=[(2, 4, 5, 7, 0, 27), (2, 4, 5, 7, 0, 20), (2, 4, 5, 7, 0, 14),
                         (2, 4, 5, 7, 0, 10), (2, 4, 6, 7, 0, 27), (2, 4, 7, 7, 0, 27)],
                incident=(130., 155., 256), loss=(-1., 40., 257)),
    'tio+': dict(atom='Ti 0 0 0; O 0 0 1.62', charge=1, spin=1, higher=True,
                 # No edge may split a degenerate pi or delta pair.
                 windows=[(3, 5, 6, 13, 0, 44), (3, 5, 6, 13, 0, 34), (3, 5, 6, 13, 0, 23),
                          (3, 5, 6, 13, 0, 19), (3, 5, 10, 13, 0, 44), (3, 5, 11, 13, 0, 44),
                          (3, 5, 11, 13, 0, 23), (3, 5, 11, 13, 0, 19)],
                 incident=(460., 495., 281), loss=(-1., 25., 105)),
    'tif3': dict(atom='Ti 0 0 .05; F 1.78 0 0; F -.90 1.55 0; F -.86 -1.53 0', charge=0, spin=1,
                 higher=True,
                 windows=[(5, 7, 8, 23, 0, 72), (5, 7, 8, 23, 0, 50), (5, 7, 8, 23, 0, 38),
                          (5, 7, 8, 23, 0, 28), (5, 7, 15, 23, 0, 72), (5, 7, 15, 23, 0, 38)],
                 incident=(460., 495., 281), loss=(-1., 25., 105)),
}
OPTIONS = dict(gamma_ev='natural', fwhm_ev=.4)


def _scf(cfg, device):
    from pyscf import gto, scf
    mol = gto.M(atom=cfg['atom'], basis='def2-svp', charge=cfg['charge'], spin=cfg['spin'],
                verbose=0)
    # Metal energies fluctuate near 1e-11 Eh, so tighter limits are not reliable.
    mf = scf.ROHF(mol).run(conv_tol=1.e-10, conv_tol_grad=1.e-7, max_cycle=200)
    if device == 'gpu':
        from gpu4pyscf import scf as gpu_scf
        mf = gpu_scf.ROHF(mol).run(mf.make_rdm1(), conv_tol=1.e-10, conv_tol_grad=1.e-7,
                                   max_cycle=200)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    return mf


def full_counts(occ, window, higher):
    """All roots of the reference-spin and optional S+1 sectors."""
    up = space(occ, window, None, 1, np.inf, None)['ncsf'] if higher else 0
    return dict(nroots=None, higher=up)


def run(system, device='cpu', limit=4000., check=None):
    """Scan all windows and repeat the first check of them (default all) from scratch."""
    cfg = SYSTEMS[system]
    x, y = np.linspace(*cfg['incident']), np.linspace(*cfg['loss'])
    t = time.perf_counter()
    mf = _scf(cfg, device)
    timing = dict(scf=time.perf_counter()-t)
    from electrolites._population import host
    occ = host(mf.mo_occ)
    common = dict(soc_scale=1., complete_multiplets=True, max_memory=limit)
    windows = cfg['windows']
    t = time.perf_counter()
    parent = rocis_rixs.analyze(mf, windows[0], **full_counts(occ, windows[0], cfg['higher']),
                                **common)
    _sync(device)
    timing['parent'] = time.perf_counter()-t
    t = time.perf_counter()
    scan = rocis_convergence.rixs_windows(parent, windows, x, y, max_memory=limit, **OPTIONS)
    timing['scan'] = time.perf_counter()-t
    memory = dict(workspace_mb=scan['workspace_mb'])
    if len(parent['energies']) < 3000:
        memory['scan_peak_mb'] = _peak(device, lambda: rocis_convergence.rixs_windows(
            parent, windows, x, y, max_memory=limit, **OPTIONS))
    scale = peak(scan['reference']['total'])
    rows, separate = [], 0.
    for k, point in enumerate(scan['points']):
        row = dict(window=point['window'], retained=point['retained'],
                   levels=len(point['energies']), edge_gap=point['edge_gap'])
        rows.append(row)
        if 'excluded' in point:
            row['excluded'] = point['excluded']
            continue
        row.update(intermediate=len(point['intermediate']), inelastic=len(point['inelastic']),
                   relative_l1=point['relative_l1']['total'], peak=point['peak'],
                   peak_ratio=point['peak'][2]/scale, area_ratio=point['area']/scan['area'],
                   ground_shift=point['ground_shift'])
        if check is not None and k >= check:
            continue
        t = time.perf_counter()
        exact = rocis_rixs.analyze(mf, point['window'],
                                   **full_counts(occ, point['window'], cfg['higher']), **common)
        maps = rocis_rixs.spectrum(exact, x, y, **OPTIONS)
        separate += time.perf_counter()-t
        own = peak(maps['total'])
        row.update(level_error=peak(point['energies']-point['ground_shift']-exact['energies']),
                   width_error_ev=peak(point['gamma_ev']-maps['gamma_ev']),
                   same_partition=bool(np.array_equal(point['intermediate'], exact['intermediate'])
                                       and np.array_equal(point['inelastic'], exact['inelastic'])),
                   map_error={k: peak(point[k]-maps[k])/own for k in MAPS})
    timing['separate'] = separate
    memory['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1.e3
    return dict(system=system, device=device, backend=scan['backend'],
                core_level=parent['core_level'], area=scan['area'], peak=scale,
                timing=timing, memory=memory, points=rows)


ORCA = Path(__file__).with_name('data') / 'rocis_rixs_windows_orca7.json'
TIO = '1 2\nTi 0 0 0\nO 0 0 1.62\n*\n'
# Stored control, windows (largest first), and incident and loss grids in eV.
SERIES = {
    'nh2': ('pilot/nh2-18-0-1', [(0, 0, 1, 3, 0, 12), (0, 0, 1, 3, 0, 10), (0, 0, 1, 3, 0, 8),
                                (0, 0, 1, 3, 0, 6), (0, 0, 1, 3, 0, 5), (0, 0, 2, 3, 0, 12),
                                (0, 0, 3, 3, 0, 12)], (402., 440.), (-1., 60.)),
    'ch2': ('batch/ch2-001206-011', [(0, 0, 1, 2, 0, 10), (0, 0, 1, 2, 0, 8), (0, 0, 1, 2, 0, 6),
                                    (0, 0, 1, 2, 0, 5), (0, 0, 2, 2, 0, 10)],
            (284., 320.), (-1., 50.)),
    'ph2': ('batch/ph2-2457010-011', [(2, 4, 5, 7, 0, 14), (2, 4, 5, 7, 0, 12), (2, 4, 5, 7, 0, 10),
                                     (2, 4, 6, 7, 0, 14), (2, 4, 7, 7, 0, 14)],
            (130., 155.), (-1., 40.)),
    'tio+': (None, [(3, 5, 10, 13, 0, 20), (3, 5, 10, 13, 0, 19), (3, 5, 10, 13, 0, 17),
                    (3, 5, 11, 13, 0, 20), (3, 5, 12, 13, 0, 20)], (460., 495.), (-1., 35.)),
}


def _deck(case, window, data):
    deck = data[case or 'batch/ph2-2457010-011']['input']
    if case is None:
        deck = deck.split('* xyz ')[0]+'* xyz '+TIO
    charge, mult = map(int, deck.split('* xyz ')[1].splitlines()[0].split())
    electrons = {'N': 7, 'C': 6, 'P': 15, 'H': 1, 'Ti': 22, 'O': 8}
    n = sum(electrons[line.split()[0]] for line in deck.split('* xyz ')[1].splitlines()[1:-1])-charge
    single = mult-1
    occ = np.r_[np.full((n-single)//2, 2), np.ones(single, dtype=int), np.zeros(200, dtype=int)]
    count = space(occ, window, None, 0, np.inf, None)['ncsf']
    deck = re.sub(r'OrbWin = .*', 'OrbWin = '+','.join(map(str, window)), deck)
    return re.sub(r'NRoots \d+', f'NRoots {count}', deck)


def _name(window):
    return '-'.join(map(str, window))


def decks(root):
    """Write ORCA inputs that keep every root of each window."""
    data = json.loads(DATA.read_text())
    for system, (case, windows, *_) in SERIES.items():
        for win in windows:
            path = root/system/_name(win)
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(_deck(case, win, data))


def collect(root):
    return {f'{system}/{_name(win)}': _extract(root/system/_name(win))
            for system, (_, windows, *_) in SERIES.items() for win in windows}


def orca(system, rows, size=128):
    """Spin-free maps from ORCA moments, and SOC levels, for each window."""
    _, windows, incident, loss = SERIES[system]
    full = rows[f'{system}/{_name(windows[0])}']
    deck = full['input']
    mf = _solve_scf(deck.split('* xyz ')[1], deck.split()[2])
    if not mf.converged:
        # The TiO+ energy fluctuates above the 1e-13 Eh limit of the light molecules.
        mf.run(mf.make_rdm1(), conv_tol=1.e-11, conv_tol_grad=1.e-9)
    m = mf.mol.spin+1
    x, y = np.linspace(*incident, size), np.linspace(*loss, size)
    opts = dict(gamma_ev=.4, fwhm_ev=.4)
    kw = dict(complete_multiplets=True)
    free = rocis_convergence.rixs_windows(rocis_rixs.analyze(mf, windows[0], **kw), windows,
                                          x, y, **opts)
    mixed = rocis_convergence.rixs_windows(rocis_rixs.analyze(mf, windows[0], soc_scale=1., **kw),
                                           windows, x, y, **opts)
    reference = reconstruct(full, x, y)[0]
    out = dict(system=system, scf_error=abs(mf.e_tot-full['scf']), points=[])
    for win, a, b in zip(windows, free['points'], mixed['points']):
        row = rows[f'{system}/{_name(win)}']
        point = dict(window=win, roots=len(row.get('roots', ())))
        out['points'].append(point)
        if 'excluded' in row or 'excluded' in a:
            point.update(orca=row.get('excluded'), free=a.get('excluded'))
            continue
        total, direct = reconstruct(row, x, y)
        point.update(
            intermediate=[row['intermediate'], len(a['intermediate'])//m],
            final=[row['final'], len(a['inelastic'])//m],
            root_error=peak(a['root_energy']-row['roots']),
            soc_error=peak(b['energies']-b['energies'][0]-row['levels']),
            soc_intermediate=[row['soc_intermediate'], len(b['intermediate'])],
            total=peak(a['total']-total)/peak(total), direct=peak(a['direct']-direct)/peak(direct),
            relative_l1=[_area(x, y, abs(total-reference))/_area(x, y, reference),
                         a['relative_l1']['total']],
            soc_relative_l1=b['relative_l1']['total'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--memory', type=float, default=4000., help='workspace limit in MB')
    parser.add_argument('--check', type=int, help='number of windows to repeat separately')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--orca-decks', type=Path, help='write the ORCA window series')
    mode.add_argument('--orca-read', type=Path, help='extract the ORCA window series')
    mode.add_argument('--orca', action='store_true', help='compare with the stored ORCA series')
    args = parser.parse_args()
    if args.orca_decks:
        decks(args.orca_decks)
        sys.exit()
    if args.orca_read:
        items = [json.dumps(k)+': '+json.dumps(v) for k, v in collect(args.orca_read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
        sys.exit()
    names = args.systems.split(',') if args.systems else list(SERIES if args.orca else SYSTEMS)
    if args.orca:
        rows = json.loads(ORCA.read_text())
        out = {name: orca(name, rows) for name in names}
    else:
        out = {name: run(name, args.device, args.memory, args.check) for name in names}
    json.dump(out, sys.stdout, indent=1, default=lambda a: a.tolist() if hasattr(a, 'tolist') else str(a))
    print()
