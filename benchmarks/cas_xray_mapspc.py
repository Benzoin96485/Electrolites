"""Independent tests of the ORCA 7.0.0 CASSCF SOC RIXS plot files.

Pass the input tree from benchmarks.cas_xray_rixs as --paths. Use a new
scratch directory for --run. No original input, output or operator changes.
The empirical model below is only a diagnostic for the plotted planes.
See docs/M4_CAS_XRAY_MAPSPC.md.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from benchmarks import cas_xray as bench
from benchmarks import cas_xray_rixs as legs

DATA = Path(__file__).with_name('data')/'cas_xray_mapspc_orca7.json'
EV = 27.2113834  # eV/Eh in these ORCA 7.0.0 plots
SUFFIX = '.inel.casscf.rixssoc'
WINDOWS = {
    'ti': (4975, 4984, 0, 4), 'ti_l': (471, 481, 0, 4),
    'nh2': (402, 406, 0, 30), 'mno4d': (656, 676, 3, 8),
    'mno4': (6529, 6539, 654, 677),
}
PROBE = (469, 475, -1, 5)


def read_maps(folder, window):
    """Check axes, finiteness and closure, then return the two independent maps."""
    x, y = np.linspace(*window[:2], 41), np.linspace(*window[2:], 41)
    mesh = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    planes = []
    for part in ('total', 'direct', 'interference'):
        a = np.loadtxt(folder/('case'+SUFFIX+'.'+part+'_rixs.dat'))
        if (a.shape != (mesh.shape[0], 3) or not np.isfinite(a).all()
                or np.max(abs(a[:, :2]-mesh)) > 5.1e-5):
            raise ValueError(f'unexpected {part} grid or data')
        planes.append(a[:, 2].reshape(len(x), len(y)))
    total, direct, interference = planes
    if (total.max() <= 0 or np.max(abs(total-direct-interference))
            > 1e-11*max(total.max(), abs(direct).max())):
        raise ValueError('inconsistent RIXS planes')
    return (x, y), total, direct


def plot(exe, path, window, gamma=.4, width=.35, q=None, mode='RIXS'):
    """Use an isolated directory without any auxiliary plotting parameters."""
    cmd = [str(exe), path.name, mode, *[f'-x{j}{v}' for j, v in enumerate(window)],
           f'-w{gamma}', f'-g{width}', '-l0', '-l1', '-n41', '-m41']
    if q is not None:
        cmd.append(f'-q{q}')
    log = subprocess.run(cmd, cwd=path.parent, capture_output=True, text=True, check=True)
    (path.parent/'plot.log').write_text(log.stdout+log.stderr)
    if 'All Done' not in log.stdout or log.stdout.count('Lorenzian Linewidth') != 2:
        raise ValueError('expected normal termination and two Lorentzian width reports')
    return read_maps(path.parent, window)


def model(e, paths, weights, grid, gamma=.4, width=.35, q=1.):
    """Compare the absolute and complex denominators using identical products.

    There is one row of weights per initial-final pair. The last two
    planes use the same weights with and without the observed loss factor.
    Input energies are in Eh, both grid axes and widths in eV.
    """
    x, loss = grid
    result = np.zeros((4, len(x), len(loss)))
    modulus, complex_pole, direct, bare = result
    for (i, f, v, a), w in zip(paths, weights, strict=True):
        z = (e[v, None]-e[i])*EV-x-.5j*gamma
        delta = (e[f]-e[i])*EV-loss
        lorentz = width/(delta**2+(.5*width)**2)
        damped = lorentz*np.exp(-(delta/q)**2)/q
        for plane, denominator in ((modulus, abs(z)), (complex_pole, z)):
            amp = np.einsum('vab,vx->xab', a, 1/denominator)
            plane += np.outer(np.sum(abs(amp)**2, axis=(1, 2)), damped)
        component = w @ (1/abs(z)**2)
        direct += np.outer(component, damped)
        bare += np.outer(component, lorentz/q)
    return result*x[:, None]*(x[:, None]-loss)**3


def probe(values):
    """Generate a complete 20-field file with nonnegative last column.

    One initial state, one final state, one or two paths. Only xy is
    active, so the repeated xx slot in molecular exports cannot matter.
    """
    n = len(values)
    text = ['$casscf_socrixs', '1', f'{n} 1']
    text += [f'{-100+(472+.7*j)/EV:.12e}' for j in range(n)]
    text.append(f'1 {n} 0 1 -100.0 {-100+2/EV:.12e}')
    for j, value in enumerate(values):
        a = np.zeros(9, complex)
        a[1] = 1e-3*value
        row = [*a.real, *a.imag, abs(a[1])**2]
        text.append(str(j+2)+' '+' '.join(f'{x:.12e}' for x in row))
    return '\n'.join([*text, '-1', ''])


def _target(directory):
    directory.mkdir(parents=True)
    return directory/('case'+SUFFIX)


def controls(exe, root):
    """One normalization from the single-pole maximum for all maps."""
    reports = {}
    for name, values, opts in [
            ('single', [1], {}), ('equal', [1, 1], {}), ('opposite', [1, -1], {}),
            ('plus_i', [1, 1j], {}), ('minus_i', [1, -1j], {}),
            ('common_phase', [1j, 1j], {}), ('other_widths', [1], dict(gamma=.7, width=.7)),
            ('q5', [1], dict(q=5.)), ('q02', [1], dict(q=.2)), ('soc', [1, 1], {})]:
        path = _target(root/name)
        path.write_text(probe(values))
        e, raw, w = bench.read_rixs(path, weights=True)
        mode = 'RIXSSOC' if name == 'soc' else 'RIXS'
        grid, total, direct = plot(exe, path, PROBE, mode=mode, **opts)
        prediction = model(e, raw, w, grid, **opts)
        if name == 'single':
            scale = float(total.max()/prediction[0].max())
        pred, causal, signed, lorentz = scale*prediction
        reports[name] = dict(modulus=legs._error(total, pred),
                             complex_pole=legs._error(total, causal),
                             direct=legs._error(direct, signed),
                             bare_loss=legs._error(direct, lorentz),
                             total_peak=total.max(), direct_peak=direct.max())
    return scale, reports


def replace_weights(source, target, weights):
    """Write a copy changing only the twentieth field of each product."""
    values = iter(weights.ravel())
    with source.open() as original, target.open('x') as copy:
        for line in original:
            if len(line.split()) == 20:
                head, last = line.rsplit(None, 1)
                line = line[:line.index(last, len(head))]+f'{next(values):.12e}\n'
            copy.write(line)
    if next(values, None) is not None:
        raise ValueError('too few path records')


def audit(exe, source, root, window, scale):
    e, paths, weights = bench.read_rixs(source, weights=True)
    # Check the LAST column before comparing any plane. Rank one recovers
    # the unprinted imaginary xx. The norm is unchanged by conjugating
    # either vector in the product.
    restored = np.stack([bench.rank_one(a) for _, _, _, a in paths])
    signed = (restored**2).real.sum(axis=(2, 3))
    positive = (abs(restored)**2).sum(axis=(2, 3))
    path = _target(root/'original')
    shutil.copyfile(source, path)
    grid, total, direct = plot(exe, path, window)
    copy = _target(root/'positive')
    replace_weights(path, copy, positive)
    _, unchanged, check = plot(exe, copy, window)
    pred, causal, original, bare = scale*model(e, paths, weights, grid)
    after = scale*model(e, paths, positive, grid)[2]
    return dict(products=weights.size, negative_weights=int((weights < 0).sum()),
                signed=legs._error(weights, signed), squared_norm=legs._error(positive, weights),
                negative_direct=int((direct < 0).sum()), minimum_direct=direct.min(),
                total_peak=total.max(), direct_absolute_peak=abs(direct).max(),
                modulus=legs._error(total, pred), complex_pole=legs._error(total, causal),
                direct=legs._error(direct, original), bare_loss=legs._error(direct, bare),
                copy_direct=legs._error(check, after), negative_copy=int((check < 0).sum()),
                copy_total=legs._error(total, unchanged))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, required=True,
                        help='input from benchmarks.cas_xray_rixs --run')
    parser.add_argument('--run', type=Path, required=True, help='new scratch path for plots')
    parser.add_argument('--mapspc', type=Path, required=True, help='ORCA 7.0.0 orca_mapspc')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    exe = args.mapspc.resolve(strict=True)
    args.run.mkdir(parents=True)
    scale, tests = controls(exe, args.run/'controls')
    rows = {}
    for name, config in legs.inputs().items():
        folder = args.paths/name
        for step, run in config['runs'].items():
            out = (folder/(step+'.out')).read_text()
            if ((folder/(step+'.inp')).read_text() != run['input']
                    or 'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out):
                raise ValueError(f'expected a completed ORCA 7.0.0 run in {name}/{step}')
            window = WINDOWS[{'xas_l': 'ti_l', 'xas_k_edge': 'mno4'}.get(step, name)]
            key = name+'/'+step
            rows[key] = audit(exe, folder/(step+SUFFIX), args.run/key, window, scale)
            print(key, json.dumps(rows[key], allow_nan=False), flush=True)
    report = dict(scale=scale, controls=tests, cases=rows)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
