"""Reproduce ORCA 7.0.0 TORQ and MVEC comparisons. See M3_ANISO_TORQUE.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import numbers
from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from electrolites.aniso import KB_CM, MUB_CM
from electrolites.aniso_torque import J_MOL, vectors

DATA = CUT.with_name('aniso_torque_orca7.json')
NAMES = ('example', 'fixed', 'omit', 'plain', 'combined', 'direction', 'rotation',
         'cut', 'zero', 'cobalt')


def _check(actual, expected, tol=5.01e-4):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0.)


def read(settings, text):
    if 'SINGLE_ANISO ENDED  OK' not in text:
        raise ValueError('missing success marker')
    start, end, count = re.search(r'^HINT\s+(.+)', settings, re.M)[1].split()
    fields = np.linspace(float(start), float(end), int(count))
    fields[fields == 0] = .0001
    temperatures = np.array(re.search(r'^TMAG\s+(.+)', settings, re.M)[1].split()[1:], float)
    lines = text.splitlines()
    result = dict(fields=fields.tolist(), temperatures=temperatures.tolist())
    if '\nTORQ\n' in settings:
        intervals = int(re.search(r'^TORQ\s+(\d+)', settings, re.M)[1])
        angles = np.linspace(0., 360., intervals+1)
        indices = [i for i, line in enumerate(lines) if 'rotation in the YZ plane' in line]
        if len(indices) != 1 + len(temperatures)*len(fields) or 'in the domain 0-180 deg.' not in text:
            raise ValueError('inconsistent angle tables')
        tables = []
        for j, i in enumerate(indices):
            if j:
                b, t = divmod(j-1, len(temperatures))
                _check([numbers(lines[i-3])[0], numbers(lines[i-2])[0]],
                       [fields[b], temperatures[t]], 5.01e-5)
            rows = np.array([numbers(s) for s in lines[i+2:i+3+intervals]])
            _check(rows[:, 0], angles)
            tables.append(rows[:, 1:].reshape((-1, 3, 3)))
        directions = tables[0]
        _check(np.linalg.norm(directions, axis=-1), 1., 1.e-10)
        result.update(angles=angles.tolist(), scan=directions.tolist(),
                      torque=np.array(tables[1:]).reshape(len(fields), len(temperatures),
                                                         len(angles), 3, 3).tolist())
    if '\nMVEC\n' in settings:
        mvec = settings.split('\nMVEC\n')[1].splitlines()
        nd = int(mvec[0])
        dirs = np.array([line.split() for line in mvec[1:1+nd]], float)
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        indices = [i for i, line in enumerate(lines) if 'Magnetization Vector' in line]
        if len(indices) != nd * len(temperatures):
            raise ValueError('missing direction')
        tables = []
        for j, i in enumerate(indices):
            t, d = divmod(j, nd)
            _check(numbers(' '.join(lines[i-5:i-2])), dirs[d], 1.e-12)
            _check(numbers(lines[i-2])[0], temperatures[t])
            rows = np.array([numbers(s) for s in lines[i+2:i+2+len(fields)]])
            _check(rows[:, 0], fields)
            tables.append(rows[:, 1:])
        result.update(directions=dirs.tolist(),
                      mvec=np.array(tables).reshape(len(temperatures), nd, len(fields), 4).tolist())
    return result


def collect(root):
    archive, _ = replay()
    cases = {}
    for name in NAMES:
        native = root / 'native' / name
        driver = root / name
        settings = (native / 'co.anisoinp').read_text()
        output = (native / 'utility.out').read_text()
        code = int((native / 'utility.status').read_text())
        data = next(native.glob('*.anisofile'))
        cobalt = name == 'cobalt'
        if hashlib.sha256(data.read_bytes()).hexdigest() != archive['sha256'][int(cobalt)]:
            raise ValueError('mismatched electronic data')
        case = cases[name] = dict(standalone=settings)
        if not cobalt:
            case['input'] = (driver / 'co.inp').read_text()
            text = (driver / 'co.out').read_text()
            if (int((driver / 'co.status').read_text()) != 0 or 'ORCA TERMINATED NORMALLY' not in text
                    or data.read_bytes() != (driver / data.name).read_bytes()
                    or settings != (driver / 'co.anisoinp').read_text()):
                raise ValueError(f'driver failed {name}')
        if name == 'example':
            marker = 'error: MVEC  vector   1 has the modulus = Zero.'
            if (code != 128 or any(marker not in s or 'SINGLE_ANISO ENDED  OK' in s
                                   for s in (text, output))
                    or 'STOP 128' not in (driver / 'co.err').read_text()):
                raise ValueError('unexpected zero-vector behavior')
            continue
        row = read(settings, output)
        if code or (not cobalt and row != read(settings, text)):
            raise ValueError(f'driver/standalone disagreement {name}')
        case.update(row)
    if cases['example']['input'].replace('MVEC_z 0.00', 'MVEC_z 1.00') != cases['fixed']['input']:
        raise ValueError('only the first z projection should change')
    return dict(sha256=archive['sha256'], cases=cases)


def _virtual(m, t, b, dirs):
    """First-order omitted amplitudes for this separated two-state benchmark."""
    t, b = np.broadcast_arrays(t, b)
    t, b = t[..., None, None], b[..., None, None]
    op = m.moment
    low = np.einsum('...a,aij->...ij', dirs, op[:, :2, :2])
    e, u = np.linalg.eigh(np.diag(m.energies_cm[:2]) + MUB_CM*b[..., None, None]*low)
    udag = u.conj().swapaxes(-2, -1)
    p = np.exp((e[..., :1]-e)/(KB_CM*t[..., None]))
    p /= p.sum(axis=-1, keepdims=True)
    a = udag[..., None, :, :] @ op[:, :2, :2] @ u[..., None, :, :]
    moment = -np.einsum('...aii,...i->...a', a.real, p)
    off = udag[..., None, :, :] @ op[:, :2, 2:]
    h = np.einsum('...aij,...a->...ij', off, dirs)
    gap = m.energies_cm[2:] - e[..., None]
    if np.min(gap) < 1.e-4:
        raise ValueError('separated subspaces required')
    corr = np.einsum('...aij,...ij,...i->...a', off, h.conj()/gap, p)
    return moment + 2*MUB_CM*b[..., None]*corr.real


def compare(saved):
    previous, co = replay()
    if saved['sha256'] != previous['sha256']:
        raise ValueError('mismatched electronic archive')
    systems = [model(co), model(previous['cobalt'])]
    for name, row in saved['cases'].items():
        if name in ('example', 'plain'):
            continue
        m = systems[int(name == 'cobalt')]
        t, b = np.array(row['temperatures']), np.array(row['fields'])
        stats = {}
        if 'torque' in row:
            dirs, ref = np.array(row['scan']), np.array(row['torque'])
            v = vectors(m, t[:, None, None], b[:, None, None, None], dirs)
            torque = v.torque_j_mol
            if name == 'cut':
                virtual = _virtual(m, t, b[:, None], dirs)
                stats['full_torque_diff'] = abs(torque-ref).max()
                torque = J_MOL*np.cross(virtual, v.vector_t)
            # Six significant digits in each printed torque component.
            half_unit = .5*10.**(np.floor(np.log10(np.maximum(abs(ref), 1.e-300)))-5)
            stats.update(torque=abs(torque-ref).max(), count=ref.size,
                         excess=np.maximum(0., abs(torque-ref)-half_unit).max())
        if 'mvec' in row:
            dirs, ref = np.array(row['directions']), np.array(row['mvec'])
            v = vectors(m, t[:, None, None], b, dirs[:, None, :])
            moment = v.moment_mu_b
            if name == 'cut':
                moment = _virtual(m, t, b[:, None], dirs[:, None, :])[:, :, :, 0].transpose(1, 2, 0, 3)
            contributions = moment*dirs[:, None, :]
            stats.update(moment=abs(moment-ref[..., :3]).max(),
                         weighted=abs(contributions-ref[..., :3]).max(),
                         total=abs(contributions.sum(axis=-1)-ref[..., 3]).max(), mvec=ref.size)
        yield name, stats


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collect', type=Path)
    args = ap.parse_args()
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'), allow_nan=False)+'\n')
    for key, result in compare(json.loads(DATA.read_text())):
        print(key, ' '.join(f'{k}={v:.7g}' for k, v in result.items()))
