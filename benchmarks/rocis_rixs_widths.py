"""Core-hole widths that follow each RIXS level, and the ORCA 7.0.0 width-range check."""
import argparse
import json
import time

import numpy as np
from pyscf import gto
from pyscf.data.nist import ALPHA, HARTREE2EV

from .rocis import peak
from .rocis_rixs_roots import PH2, _peak
from electrolites import rocis_convergence, rocis_rixs

MAPS = ('total', 'direct', 'interference')

# Geometry, charge, 2S, RIXS window, parent options, cutoffs, incident and loss axes.
SYSTEMS = {
    'tio+': dict(atom='Ti 0 0 0; O 0 0 1.62', charge=1, spin=1, window=(3, 5, 11, 13, 0, 24),
                 parent=dict(higher=60), counts=[(None, 60, 0), (None, 40, 0), (None, 20, 0)],
                 incident=(460., 495., 281), loss=(-1., 25., 105)),
    'ph2': dict(atom=PH2, charge=0, spin=1, window=(2, 4, 5, 7, 0, 14), parent=dict(higher=36),
                counts=[(None, 36, 0), (70, 24, 0), (50, 0, 0)],
                incident=(130., 155., 256), loss=(-1., 40., 257)),
}


def _scf(cfg, device):
    mol = gto.M(atom=cfg['atom'], basis='def2-svp', charge=cfg['charge'], spin=cfg['spin'],
                verbose=0)
    from pyscf import scf
    mf = scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=200)
    if device == 'gpu':
        # Direct GPU energies fluctuate near 1e-12 Eh. Start from the CPU
        # density and accept a 1e-7 orbital gradient on the device.
        from gpu4pyscf import scf as gpu_scf
        mf = gpu_scf.ROHF(mol).run(mf.make_rdm1(), conv_tol=1.e-10, conv_tol_grad=1.e-7,
                                   max_cycle=200)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    return mf


def _bands(result, rule):
    """Mean widths of the levels dominated by each core level."""
    v = result['intermediate']
    holes = result['level_holes'][:, v]
    out = {}
    for k, name in enumerate(result['core_level']['levels']):
        mine = holes[k] > .5*holes.sum(axis=0)
        out[name] = dict(levels=int(mine.sum()),
                         mean_width_ev=float(rule['gamma_ev'][mine].mean()) if mine.any() else None)
    return out


def _windows(result):
    """Best single energy boundary between the two levels of a p shell.

    Count the levels, and the absorption strength, whose majority core
    level lies on the wrong side of the boundary that minimizes them.
    """
    v = result['intermediate']
    if len(result['core_level']['levels']) != 2:
        return None
    upper = result['level_holes'][0, v] > result['level_holes'][1, v]
    strength = np.bincount(result['final'], result['f_length'], len(result['energies']))[v]
    wrong = [(np.sum(upper[:k])+np.sum(~upper[k:]),
              strength[:k][upper[:k]].sum()+strength[k:][~upper[k:]].sum())
             for k in range(len(v)+1)]
    k = int(np.argmin([w[0] for w in wrong]))
    return dict(misassigned_levels=int(wrong[k][0]), levels=len(v),
                misassigned_strength=float(wrong[k][1]/strength.sum()))


def _resolvent(parent, x, y, rule, fwhm, natural):
    """Total map with the full width operator in the intermediate space.

    The library keeps the diagonal of sum_j width_j n_j. Here the
    propagator is (diag(E_V) - i G/2 - E_I - x)^-1 with all of G, solved
    on each incident point. 'diagonal' repeats it with the library
    widths and must reproduce spectrum.
    """
    e, p, v, f = (parent[k] for k in ('energies', 'populations', 'intermediate', 'inelastic'))
    ops, vec, d = parent['hole_operators'], parent['vectors'][:, v], parent['dipoles']
    w = [rule['level_widths_ev'][k] for k in parent['core_level']['levels']]
    op = w[0]*ops[0] if len(w) == 1 else w[0]*ops[0]+w[1]*(ops[1]-ops[0])
    g = vec.conj().T @ op @ vec/HARTREE2EV
    inc, loss = x/HARTREE2EV, y/HARTREE2EV
    width = fwhm/HARTREE2EV
    scale = 8*np.pi/9*ALPHA**4*inc[:, None]*np.maximum(inc[:, None]-loss, 0.)**3
    emit = d[:, f[:, None], v]
    maps = {}
    for name, k in (('full', np.diag(e[v])-.5j*g),
                    ('diagonal', np.diag(e[v]-.5j*natural['gamma_ev']/HARTREE2EV))):
        total = np.zeros((len(x), len(y)))
        for i in np.flatnonzero(p):
            lines = np.empty((len(f), len(x)))
            for j, xi in enumerate(inc):
                m = np.linalg.solve(k-(e[i]+xi)*np.eye(len(v)), d[:, v, i].T)
                lines[:, j] = p[i]*(abs(emit @ m)**2).sum(axis=(0, 2))
            profile = width/(((e[f]-e[i])[:, None]-loss)**2+(.5*width)**2)
            total += lines.T @ profile
        maps[name] = total*scale
    area = _area(x, y, maps['diagonal'])
    return dict(relative_l1=_area(x, y, abs(maps['full']-maps['diagonal']))/area,
                peak_ratio=float(peak(maps['full'])/peak(maps['diagonal'])),
                diagonal_check=float(peak(maps['diagonal']-natural['total'])/peak(natural['total'])))


def _area(x, y, a):
    return float(np.trapezoid(np.trapezoid(a, y, axis=1), x))


def run(system, device='cpu'):
    """Natural widths against constant ones and separate solves for each cutoff."""
    cfg = SYSTEMS[system]
    start = time.perf_counter()
    mf = _scf(cfg, device)
    timing = dict(scf=time.perf_counter()-start)
    opts = dict(soc_scale=1., complete_multiplets=True, **cfg['parent'])
    start = time.perf_counter()
    parent = rocis_rixs.analyze(mf, cfg['window'], **opts)
    timing['parent'] = time.perf_counter()-start
    start = time.perf_counter()
    rule = rocis_rixs.core_widths(parent)
    timing['core_widths'] = time.perf_counter()-start
    x, y = np.linspace(*cfg['incident']), np.linspace(*cfg['loss'])
    grid = dict(fwhm_ev=.3, block_size=32)
    natural = rocis_rixs.spectrum(parent, x, y, **grid)
    area = _area(x, y, natural['total'])
    widths = rule['level_widths_ev']
    constant = {}
    for name, value in [*widths.items(), ('mean', float(np.mean(list(widths.values()))))]:
        a = rocis_rixs.spectrum(parent, x, y, gamma_ev=value, **grid)
        constant[name] = dict(gamma_ev=value,
                              relative_l1=_area(x, y, abs(a['total']-natural['total']))/area,
                              peak_ratio=float(peak(a['total'])/peak(natural['total'])))
    start = time.perf_counter()
    resolvent = _resolvent(parent, x, y, rule, grid['fwhm_ev'], natural)
    timing['resolvent'] = time.perf_counter()-start
    start = time.perf_counter()
    scan = rocis_convergence.rixs(parent, cfg['counts'], x, y, **grid)
    timing['scan'] = time.perf_counter()-start
    memory = _peak(device, lambda: rocis_convergence.rixs(parent, cfg['counts'][1:2], x, y, **grid))
    estimate = rocis_convergence.rixs(parent, cfg['counts'][1:2], x, y, **grid)['workspace_mb']
    points = []
    for point in scan['points']:
        row = dict(requested=list(point['requested']), retained=list(point['retained']))
        if 'excluded' in point:
            points.append(dict(row, excluded=point['excluded']))
            continue
        n, higher, lower = point['retained']
        exact = rocis_rixs.analyze(mf, cfg['window'], n, higher=higher, lower=lower,
                                   soc_scale=1., complete_multiplets=True)
        maps = rocis_rixs.spectrum(exact, x, y, **grid)
        row.update(gamma_error=float(abs(point['gamma_ev']-maps['gamma_ev']).max()),
                   map_error=float(max(peak(point[k]-maps[k]) for k in MAPS)/peak(maps['total'])),
                   relative_l1=point['relative_l1']['total'],
                   spread_ev=point['width_spread_ev'], coupling=point['width_coupling'])
        points.append(row)
    return dict(system=system, device=device, backend=parent['backend'], nao=mf.mol.nao,
                levels=len(parent['energies']), intermediate=len(parent['intermediate']),
                core_level={k: v for k, v in parent['core_level'].items() if k != 'atoms'},
                level_widths_ev=widths, bands=_bands(parent, rule), windows=_windows(parent),
                spread_ev=rule['spread_ev'], coupling=rule['coupling'],
                hole_operator_mb=parent['hole_operators'].nbytes/1.e6,
                constant=constant, resolvent=resolvent, grid=[len(x), len(y)], timing=timing,
                scan_peak_mb=memory, scan_estimate_mb=estimate, points=points)


def _load(path):
    """An orca_mapspc RIXS plane as (incident, second, intensity[incident, second])."""
    a = np.loadtxt(path)
    x, y = np.unique(a[:, 0]), np.unique(a[:, 1])
    if np.allclose(a[:len(y), 0], a[0, 0]):
        return x, y, a[:, 2].reshape(len(x), len(y))
    return x, y, a[:, 2].reshape(len(y), len(x)).T


def splice(ranged, low, high, bound, axis):
    """Compare a paras.inp map with constant-width maps joined at bound.

    ranged, low and high are orca_mapspc *_rixs.dat files of the same
    data with two width ranges, and with the lower and upper width alone.
    axis is 'incident' or 'second'. Return the largest differences
    relative to the ranged map, with the boundary on either side.
    """
    x, y, z = _load(ranged)
    a, b = _load(low)[2], _load(high)[2]
    coord = (x[:, None] if axis == 'incident' else y[None, :])
    return {rule: float(abs(np.where(test, a, b)-z).max()/abs(z).max())
            for rule, test in (('upper_inclusive', coord <= bound), ('upper_exclusive', coord < bound))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', default='tio+,ph2')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--orca-splice', nargs=5, metavar=('RANGED', 'LOW', 'HIGH', 'BOUND', 'AXIS'),
                        help='check an orca_mapspc paras.inp plane against constant-width planes')
    args = parser.parse_args()
    if args.orca_splice:
        *files, bound, axis = args.orca_splice
        print(json.dumps(splice(*files, float(bound), axis)))
    else:
        for name in args.systems.split(','):
            print(json.dumps(run(name, args.device)), flush=True)
