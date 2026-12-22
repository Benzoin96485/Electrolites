"""RIXS maps with the whole core-hole width operator, against linear solves."""
import argparse
import json
import time

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from .rocis import peak
from .rocis_rixs_widths import _area
from .rocis_rixs_windows import SYSTEMS, _scf, full_counts
from electrolites import rocis_convergence, rocis_rixs
from electrolites._population import host

MAPS = ('total', 'direct', 'interference')


def width_operator(result, widths):
    """The width matrix (Hartree) between intermediate levels."""
    ops, vec = result['hole_operators'], result['vectors'][:, result['intermediate']]
    w = [widths[k] for k in result['core_level']['levels']]
    op = w[0]*ops[0] if len(w) == 1 else w[0]*ops[0]+w[1]*(ops[1]-ops[0])
    return vec.conj().T @ op @ vec/HARTREE2EV


def solve(result, x, y, widths, fwhm_ev, *, emission=False, elastic=False, pol=None):
    """Total map from one linear system per initial level and incident energy.

    No pole of the resolvent enters. y is a loss or an emission grid (eV).
    """
    e, p, v, f, d = (result[k] for k in ('energies', 'populations', 'intermediate',
                                         'inelastic', 'dipoles'))
    if elastic:
        f = np.r_[np.arange(len(p)), f]
    k = np.diag(e[v]).astype(complex)-.5j*width_operator(result, widths)
    inc, second, width = x/HARTREE2EV, y/HARTREE2EV, fwhm_ev/HARTREE2EV
    emit = d[:, f[:, None], v]
    out = np.zeros((len(x), len(y)))
    for i in np.flatnonzero(p):
        for j, xi in enumerate(inc):
            m = np.linalg.solve(k-(e[i]+xi)*np.eye(len(v)), d[:, v, i].T)
            t = emit @ m
            if pol is not None:
                t = np.einsum('r,rfl,l->f', np.conj(pol[1]), t, pol[0])[None, :, None]
            lines = p[i]*(abs(t)**2).sum(axis=(0, 2))
            loss = xi-second if emission else second
            out[j] += lines @ (width/(((e[f]-e[i])[:, None]-loss)**2+(.5*width)**2))
    scattered = second if emission else np.maximum(inc[:, None]-second, 0.)
    return out*(1. if pol is not None else 8*np.pi/9)*ALPHA**4*inc[:, None]*scattered**3


def _timed(call):
    start = time.perf_counter()
    out = call()
    return out, time.perf_counter()-start


def run(system, device='cpu', max_memory=4000):
    cfg = SYSTEMS[system]
    mf = _scf(cfg, device)
    occ, window = host(mf.mo_occ), cfg['windows'][0]
    parent, seconds = _timed(lambda: rocis_rixs.analyze(
        mf, window, soc_scale=1., complete_multiplets=True, max_memory=max_memory,
        **full_counts(occ, window, True)))
    timing = dict(parent=seconds)
    x, y = np.linspace(*cfg['incident']), np.linspace(*cfg['loss'])
    opts = dict(fwhm_ev=.4)
    # First calls include device compilation.
    rocis_rixs.spectrum(parent, x[:2], y[:2], mix_widths=True, **opts)
    level, timing['level_map'] = _timed(lambda: rocis_rixs.spectrum(parent, x, y, **opts))
    mixed, timing['mixed_map'] = _timed(
        lambda: rocis_rixs.spectrum(parent, x, y, mix_widths=True, **opts))
    rule = mixed['core_widths']
    some = np.linspace(0, len(x)-1, 8).astype(int)
    exact, timing['solve_8_points'] = _timed(
        lambda: solve(parent, x[some], y, rule['level_widths_ev'], .4))
    scan, timing['scan'] = _timed(lambda: rocis_convergence.rixs_windows(
        parent, cfg['windows'], x, y, mix_widths=True, max_memory=max_memory, **opts))
    points = [dict(window=list(p['window']), relative_l1=p['relative_l1']['total'],
                   condition=p['poles']['condition']) for p in scan['points']]
    # The smallest window against its own calculation.
    k = int(np.argmin([len(p['energies']) for p in scan['points']]))
    point, small = scan['points'][k], cfg['windows'][k]
    ref = rocis_rixs.analyze(mf, small, soc_scale=1., complete_multiplets=True, max_memory=max_memory,
                             **full_counts(occ, small, True))
    maps = rocis_rixs.spectrum(ref, x, y, mix_widths=True, **opts)
    area = _area(x, y, level['total'])
    return dict(system=system, device=device, levels=len(parent['energies']),
                intermediate=len(parent['intermediate']), level_widths_ev=rule['level_widths_ev'],
                coupling=rule['coupling'], condition=mixed['poles']['condition'],
                solve_error=float(peak(mixed['total'][some]-exact)/peak(mixed['total'])),
                relative_l1={m: _area(x, y, abs(mixed[m]-level[m]))/area for m in MAPS},
                area_ratio=_area(x, y, mixed['total'])/area,
                peak_ratio=float(peak(mixed['total'])/peak(level['total'])),
                largest_change=float(peak(mixed['total']-level['total'])/peak(level['total'])),
                separate_error=max(float(peak(point[m]-maps[m])/peak(maps['total']))
                                   for m in MAPS),
                workspace_mb=scan['workspace_mb'], timing=timing, points=points)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--systems', default='ph2,tio+')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--memory', type=float, default=8000.)
    args = parser.parse_args()
    for name in args.systems.split(','):
        print(json.dumps(run(name, args.device, args.memory)), flush=True)
