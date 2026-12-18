"""Analytic one-mode test of ORCA 7.0.0 ESD with the program's own moments."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist
from scipy.integrate import trapezoid
from scipy.special import dawsn, factorial

from benchmarks.rraman import read_hessian
from benchmarks.vibrations import write_fixture

DATA = Path(__file__).with_name('data')/'esd_ht_orca7.json'
POINTS = (524288, 1048576)
MODE = 2  # the 1122 cm^-1 mode, zero-based
FLAGS = ('ABS', 'FLUOR', 'ECD', 'CPF', 'CPP1', 'CPP2', 'CPP3')


def _vectors(text, size):
    pairs = re.findall(r'\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\)', text)
    return [complex(float(a), float(b)) for a, b in pairs[:size]]


def _read(path, key, points, shift):
    text = (path/'calc.out').read_text()
    deck = (path/'calc.inp').read_text()
    flag = key[:3] if key.startswith('CPP') else key
    if (any(s not in text for s in ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY',
                                    'ORCA ESD FINISHED WITHOUT ERROR'))
            or any(s not in deck for s in (f'ESD({flag})', 'lines gauss', 'samefreq true',
                                          'usej false', 'delq 0.01', 'fastder false'))
            or (flag == 'CPP' and 'iroot '+key[-1] not in deck)):
        raise ValueError(f'unexpected calculation in {path}')

    def number(label):
        return float(text.split(label)[1].split()[0])

    if (number('Temperature used:') != 0 or number('0-0 energy difference:') != 40000
            or number('Inhomogeneous linewidth is:') != 40 or number('Number of points:') != points):
        raise ValueError(f'wrong model in {path}')
    block = text.split('The K vector (dimensionless) is:')[1].split('----\n')[1].split('\n\n')[0]
    k = [float(line.split()[1]) for line in block.splitlines() if line.strip()]
    expected = np.zeros(6)
    expected[MODE] = -shift if key == 'FLUOR' else shift
    if not np.allclose(k, expected, atol=2e-6):
        raise ValueError(f'unexpected K in {path}')
    size = 3 if key in ('ABS', 'FLUOR') else 6
    table = [_vectors(text.split('Reference transition dipole (x,y,z):')[1], size)]
    for i, block in enumerate(text.split('<<Displacing mode ')[1:]):
        sign = '+' if i % 2 == 0 else '-'
        if not block.startswith(f'{i//2+1} ({sign})>>'):
            raise ValueError(f'wrong central difference order in {path}')
        table.append(_vectors(block.split('>>')[1], size))
    values = np.asarray(table)
    if values.shape != (13, size) or not np.isfinite(values).all() or np.any(values == -10-10j):
        raise ValueError(f'missing moment in {path}')
    x, y, fc, ht = np.loadtxt(path/'calc.spectrum', skiprows=1).T
    if (not np.isfinite([x, y, fc, ht]).all() or np.any(np.diff(x) <= 0) or x[0] <= 0 or
            max(abs(y-fc-ht)) > 2e-6*abs(np.array([y, fc, ht])).max()):
        raise ValueError(f'invalid spectrum in {path}')
    row = dict(key=key, shift=shift, printed_k=k, real=values.real.tolist(), imag=values.imag.tolist())
    rates = {}
    if key not in ('ECD', 'ABS'):
        rates = dict(printed=number('rate constant is'), integrated=float(trapezoid(y/x, x)))
    return row, rates, x, fc, ht


def _folders(key, shift):
    for points in POINTS:
        leaf = f'{key}-{points}'
        yield Path('shift')/f'{shift}-{leaf}' if shift else Path('null')/leaf


def extract(root, *, full_grid=False):
    """Read paired runs and preserve all input files for the control experiment."""
    base = root/'null'/'CPF-1048576'
    gs = (base/'gs.hess').read_text()
    freq = read_hessian(base, (base/'calc.inp').read_text(), 'gs.hess')['frequency'][-6:]
    decks, surfaces, cases = {}, {}, {}
    for shift in (0., .45, -.45):
        for key in FLAGS[:4] if shift else FLAGS:
            coarse, fine = [root/d for d in _folders(key, shift)]
            for path, n in zip((coarse, fine), POINTS):
                deck = (path/'calc.inp').read_text().replace(f'npoints {n}', 'npoints 1048576')
                es = (path/'es.hess').read_text()
                if (decks.setdefault(key, deck) != deck or (path/'gs.hess').read_text() != gs
                        or surfaces.setdefault(str(shift), es) != es or (not shift and es != gs)
                        or es.split('$atoms')[0] != gs.split('$atoms')[0]):
                    raise ValueError(f'inconsistent inputs in {path}')
            row, rates, x, fc, ht = _read(fine, key, POINTS[1], shift)
            ref, rates0, x0, fc0, ht0 = _read(coarse, key, POINTS[0], shift)
            if row != ref or not np.array_equal(x, x0):
                raise ValueError(f'inconsistent time grids in {fine}')
            idx = np.arange(len(x))
            if not full_grid:
                # Keep both wings and the full range of the fundamental progression.
                idx = np.union1d(np.flatnonzero(abs(x-40000.) < 4600.), idx[::100])
            row.update(grid=x[idx].tolist(), fc=fc[idx].tolist(), ht=ht[idx].tolist(),
                       coarse_fc=fc0[idx].tolist(), coarse_ht=ht0[idx].tolist(),
                       rates=rates, coarse_rates=rates0, grid_size=len(x))
            cases[f'{key}/{shift}'] = row
    return dict(version='ORCA 7.0.0', frequency=freq, decks=decks, surfaces=surfaces, cases=cases)


def inputs(data, root):
    for row in data['cases'].values():
        for path, n in zip(_folders(row['key'], row['shift']), POINTS):
            folder = root/path
            folder.mkdir(parents=True, exist_ok=False)
            deck = data['decks'][row['key']].replace('npoints 1048576', f'npoints {n}')
            (folder/'calc.inp').write_text(deck)
            (folder/'gs.hess').write_text(data['surfaces']['0.0'])
            (folder/'es.hess').write_text(data['surfaces'][str(row['shift'])])


def moments(row):
    table = np.array(row['real'])+1j*np.array(row['imag'])
    return table[0], (table[1::2]-table[2::2])/.02


def sticks(freq, row, *, reverse=False):
    """Real oscillator integrals with exactly one displaced mode, in printed units."""
    mu, slope = moments(row)
    emission = row['key'] not in ('ABS', 'ECD')
    delta = row['shift']

    def strength(d):
        if d.shape[-1] == 3:
            return np.sum(abs(d)**2, axis=-1)
        r = np.sum(d[..., :3]*d[..., 3:].conj(), axis=-1).imag
        return 4*(nist.ALPHA if emission else 1.)*r

    # The displaced mode has S <= 0.10125. For all other modes a linear
    # operator connects the vacuum only to itself and one quantum.
    n = np.arange(14 if delta else 1)
    s = delta**2/2
    prob = np.exp(-s)*s**n/factorial(n)
    direction = -1 if emission else 1
    x = -direction*(delta/2+n/delta) if delta else np.zeros(1)
    if reverse:
        x = -x
    energy = 40000+direction*freq[MODE]*n
    fc = prob*strength(mu)
    ht = prob*strength(mu+x[:, None]*slope[MODE])-fc
    other = np.arange(len(freq)) != MODE if delta else np.ones(len(freq), bool)
    side = energy[:, None]+direction*np.asarray(freq)[other]
    intensity = .5*prob[:, None]*strength(slope[other])
    return np.r_[energy, side.ravel()], np.r_[fc, np.zeros(side.size)], np.r_[ht, intensity.ravel()]


def profiles(freq, row, *, reverse=False):
    """Evaluate Gaussian lines and a separate odd dispersion test without a Fourier grid."""
    emission = row['key'] not in ('ABS', 'ECD')
    w = np.asarray(row['grid'])
    e, fc, ht = sticks(freq, row, reverse=reverse)
    sigma = 40.
    z = (w[:, None]-e)/(np.sqrt(2.)*sigma)
    gaussian = np.exp(-z*z)/(sigma*np.sqrt(2*np.pi))
    dispersion = -np.sqrt(2.)*dawsn(z)/(np.pi*sigma)
    wn = nist.HARTREE2WAVENUMBER
    rate = None
    if emission:
        factor = 4*nist.ALPHA**3*nist.HARTREE2J/(3*nist.HBAR*wn**3)
        scale = factor*w**4
        rate = float(factor*((e**3+3*e*sigma**2) @ (fc+ht)))
    else:
        scale = 2*w/(3*wn)*np.pi*nist.ALPHA**2*nist.BOHR_SI*nist.AVOGADRO/(10*np.log(10.))
    return scale*(gaussian @ fc), scale*(gaussian @ ht), scale*(dispersion @ ht), rate


def compare(freq, row):
    def error(a, b):
        return float(max(abs(a-b))/max(abs(b)))

    fc, ht, odd, rate = profiles(freq, row)
    _, reverse, odd_reverse, reversed_rate = profiles(freq, row, reverse=True)
    ref = 2*np.asarray(row['ht'])-row['coarse_ht']
    base = 2*np.asarray(row['fc'])-row['coarse_fc']
    result = dict(fc=error(fc, base), gaussian=error(ht, ref), dispersion=error(odd, ref),
                  gaussian_reverse=error(reverse, ref), dispersion_reverse=error(odd_reverse, ref),
                  raw_gaussian=error(ht, np.array(row['ht'])), raw_dispersion=error(odd, np.array(row['ht'])))
    if rate is not None:
        result.update({key: 2*value-row['coarse_rates'][key] for key, value in row['rates'].items()})
        result.update(gaussian_rate=rate, reversed_rate=reversed_rate)
    return result


def plot(data, path):
    """Show the signed HT component on the original grid against both line shapes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.25), sharey=True)
    for ax, key, sign, title in zip(axes, ('ECD', 'CPF'), (1, -1), ('CD', 'Circular fluorescence')):
        row = data['cases'][key+'/0.0']
        energy = 40000.+sign*data['frequency'][MODE]
        x = np.asarray(row['grid'])-energy
        ref = 2*np.asarray(row['ht'])-row['coarse_ht']
        smooth = dict(row, grid=np.linspace(energy-125, energy+125, 501))
        _, normal, odd, _ = profiles(data['frequency'], smooth)
        scale = max(abs(normal))
        ax.axhline(0., color='#a4afbd', linewidth=.9)
        ax.axvline(0., color='#a4afbd', linewidth=.9, linestyle=':')
        ax.plot(smooth['grid']-energy, normal/scale, color='#036a77', lw=2.3, label='Gaussian sum')
        ax.plot(smooth['grid']-energy, odd/scale, color='#ce550d', lw=2., label='Dispersion test')
        ax.scatter(x, ref/scale, color='#182236', s=30, zorder=4, label='ORCA 7.0.0 (two grids)')
        ax.set(title=title, xlim=(-125, 125), ylim=(-1.15, 1.15),
               xlabel=f'Offset from {energy:,.2f} cm⁻¹ (cm⁻¹)')
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].set_ylabel('Signed HT signal / Gaussian peak magnitude')
    fig.suptitle('HSOH at 0 K  •  coincident minima  •  1,122 cm⁻¹ mode', fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, .98))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--write-inputs', type=Path)
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--full-grid', action='store_true')
    args = parser.parse_args()
    if args.extract:
        write_fixture(args.data, extract(args.extract, full_grid=args.full_grid))
    else:
        data = json.loads(args.data.read_text())
        if args.write_inputs:
            inputs(data, args.write_inputs)
        elif args.plot:
            plot(data, args.plot)
        else:
            for key, row in data['cases'].items():
                print(json.dumps(dict(case=key, **compare(data['frequency'], row)), allow_nan=False))
