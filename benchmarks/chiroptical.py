"""Compare signed vibronic CD and CPL spectra with ORCA 7.0.0 ESD."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from benchmarks.rraman import read_hessian
from benchmarks.vibrations import inputs, scf_driver, write_fixture
from benchmarks.vibronic import _samples
from electrolites import chiroptical, vibronic

DATA = Path(__file__).with_name('data')/'chiroptical_orca7.json'
_JOULE = nist.HARTREE2J/nist.HARTREE2WAVENUMBER


def _displacements(text, flag, d, m):
    """Preserve raw complex phases at both finite-difference geometries."""
    table = text.split('The K vector (dimensionless) is:')[1].split('----\n')[1].split('\n\n')[0]
    k = [float(row.split()[1]) for row in table.splitlines() if row.strip()]
    if flag == 'CPP':
        # The triplet inputs use Q_t = Q_g + K. Invert to the ground frame.
        k = [-x for x in k]
    values = []
    for block in text.split('<<Displacing mode ')[1:]:
        pairs = re.findall(r'\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\)', block.split('>>')[1])[:6]
        label = f"{len(values)//2+1} ({'-' if len(values)%2 else '+'})>>"
        if not block.startswith(label) or len(pairs) != 6:
            raise ValueError('unexpected displacement order or missing moments')
        values.append([complex(*map(float, pair)) for pair in pairs])
    vectors = np.array([np.r_[d, m], *values])
    if len(values) != 2*len(k) or not np.isfinite(vectors).all():
        raise ValueError('incomplete moment derivatives')
    return dict(displacement=k, real=vectors.real.tolist(), imag=vectors.imag.tolist())


def _read(path):
    text = (path/'calc.out').read_text()
    deck = (path/'calc.inp').read_text()
    if ('Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or 'ORCA ESD FINISHED WITHOUT ERROR' not in text):
        raise ValueError(f'unfinished reference in {path}')

    def number(label):
        return float(text.split(label)[1].split()[0])

    def vector(tag):
        lines = text.split('Reference transition '+tag+'dipole (x,y,z):')[1].splitlines()[:3]
        return np.array([complex(*map(float, line.strip().strip(',()').split())) for line in lines])

    flag = re.search(r'ESD\((ECD|CPF|CPP)\)', deck)[1]
    d, m = vector(''), vector('magnetic ')
    if np.any(m == -10-10j):
        raise ValueError(f'unset magnetic dipole in {path}')
    x, y, fc, ht = np.loadtxt(path/'calc.spectrum', skiprows=1, ndmin=2).T
    if (len(x) < 2 or x[0] <= 0 or x[-1] <= x[0] or not np.isfinite([x, y, fc, ht]).all()
            or not np.allclose(x, np.linspace(x[0], x[-1], len(x)), atol=2e-6, rtol=0.)
            or np.max(abs(y-fc-ht)) > 2e-6*np.max(np.abs([y, fc, ht])) or not y.any()):
        raise ValueError(f'invalid signed spectrum in {path}')
    line = re.search(r'lines (\w+)', deck)[1]
    info = dict(grid=[x[0], x[-1], len(x)], temperature=number('Temperature used:'),
                gamma=0. if line == 'gauss' else number('Homogeneous linewidth is:'),
                sigma=0. if line == 'lorentz' else number('Inhomogeneous linewidth is:'),
                e00=number('0-0 energy difference:'), npoints=int(number('Number of points:')))
    level = dict(flag=flag, rotatory_strength=float(np.vdot(m, d).imag))
    if 'doht true' in deck:
        level['moments'] = _displacements(text, flag, d, m)
    if flag != 'ECD':
        level['rate'] = number('rate constant is')
    if flag == 'CPP':
        energy, root = re.search(r'E\(SOC CIS\)\s*=\s*(\S+) Eh \(SOC Root\s+(\d+)\)', text).groups()
        if int(root) != int(re.search(r'iroot (\d+)', deck)[1]):
            raise ValueError(f'unexpected mixed state in {path}')
        level['level'] = float(energy)
    return deck, info, level, y


def _groups(fine):
    # Retain separate diagnostics at the displaced minimum when the same
    # root can be tracked. Preserve anomalous defaults in the raw archive.
    for path in sorted(fine.glob('*-CPF')):
        name = path.name[:-4]
        paths = [path.name]
        if not name.endswith('-ht'):
            paths.append(name+'-ECD')
        yield name, paths, 'ground'
    for path in sorted(fine.glob('cpp*-1')):
        name = path.name[:-2]
        yield name, [f'{name}-{i}' for i in (1, 2, 3)], 'ground'
    for name in ('hsoh-ah', 'tdhf-ah', 'hsoh-ht'):
        yield name.replace('-ht', '-ecdht'), [name+'-ECD'], 'excited'


def extract(fine, coarse, *, full_grid=False):
    """Read paired time grids. Retain signed values in the original ORCA units."""
    cases = {}
    for name, paths, center in _groups(fine):
        source = fine/paths[0]
        deck = (source/'calc.inp').read_text()
        row = read_hessian(source, deck, 'gs.hess')
        triplet = 'ESD(CPP)' in deck
        row.update(tda='tda true' in deck, state=int(re.search(r'iroot (\d+)', deck)[1]),
                   nroots=int(re.search(r'nroots (\d+)', deck)[1]), triplet=triplet,
                   ht_step=float(re.search(r'delq (\S+)', deck)[1]) if 'doht true' in deck else None,
                   dipole_origin=center, channels=[])
        for i, tag in enumerate(paths):
            inp, info, level, y = _read(fine/tag)
            other, control, sample, y0 = _read(coarse/tag)
            n, n0 = info['npoints'], control.pop('npoints')
            if (n != 2*n0 or inp.replace(f'npoints {n}', f'npoints {n0}') != other
                    or info != dict(control, npoints=n)
                    or any((fine/tag/f).read_bytes() != (coarse/tag/f).read_bytes()
                           for f in (['gs.hess', 'es.hess'] if (fine/tag/'es.hess').exists() else ['gs.hess']))):
                raise ValueError(f'inconsistent time grids for {tag}')
            if 'rate' in sample:
                level['coarse_rate'] = sample.pop('rate')
            if (any(level[k] != v for k, v in sample.items())
                    or any(row.get(k, v) != v for k, v in info.items())
                    or (source/'gs.hess').read_bytes() != (fine/tag/'gs.hess').read_bytes()):
                raise ValueError(f'inconsistent surfaces for {tag}')
            if triplet:
                if inp != deck.replace('iroot 1', f'iroot {i+1}') or (
                        source/'es.hess').read_bytes() != (fine/tag/'es.hess').read_bytes():
                    raise ValueError(f'inconsistent triplet inputs for {tag}')
            elif i:
                expected = deck.replace('ESD(CPF)', 'ESD(ECD)')
                if (re.sub(r' tmdip [^\n]+', ' ', inp) != expected or ' tmdip ' not in inp
                        or level['rotatory_strength'] != row['channels'][0]['rotatory_strength']):
                    raise ValueError(f'unmatched CD and fluorescence moments for {tag}')
            row.update(info, coarse_npoints=n0)
            idx = np.arange(len(y)) if full_grid else _samples(abs(y))
            level.update(folder=tag, index=idx.tolist(), values=y[idx].tolist(), coarse_values=y0[idx].tolist())
            row['channels'].append(level)
        if triplet and np.any(np.diff([r['level'] for r in row['channels']]) < 0):
            raise ValueError(f'unordered sublevels for {name}')
        cases[name] = row
    if not cases:
        raise ValueError('no chiroptical references')
    return dict(version='ORCA 7.0.0', cases=cases)


def run(row, *, gpu=False, native=False, include_spin=False, spectral_backend='cpu'):
    """Recompute both moments, energy, gradient and optional Hessian independently."""
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=gpu, level=7)
    options = {k: row[k] for k in ('temperature', 'gamma', 'sigma', 'tda', 'state', 'triplet', 'ht_step')}
    if row['triplet']:
        options.update(include_spin=include_spin, resolve_splitting=False)
    else:
        options.update(dipole_origin=row['dipole_origin'])
    return chiroptical.run(mf, row['nroots'], grid=np.linspace(*row['grid']), mass=mass,
                           hessian=None if native else h, spectral_backend=spectral_backend, **options)


def replay_ht(row, *, align=False, spectral_backend='cpu'):
    """Replay printed displaced moments with raw or common-phase differences.

    This checks the sensitivity of the reference. The electronic driver
    tracks actual state overlaps instead of phases of moment vectors.
    """
    if row['ht_step'] is None:
        raise ValueError('the reference lacks displaced moments')
    dipoles, slopes = [], []
    k = row['channels'][0]['moments']['displacement']
    for channel in row['channels']:
        moments = channel['moments']
        if moments['displacement'] != k:
            raise ValueError('sublevels must share a displacement')
        vectors = np.array(moments['real'])+1j*np.array(moments['imag'])
        mu, displaced = vectors[0], vectors[1:].reshape(len(k), 2, 6)
        if align:
            overlap = displaced @ mu.conj()
            if np.any(abs(overlap) == 0.):
                raise ValueError('cannot fix the phase of a dark transition')
            displaced *= (overlap.conj()/abs(overlap))[:, :, None]
        dipoles.append(mu)
        slopes.append((displaced[:, 0]-displaced[:, 1])/(2*row['ht_step']))
    mu, deriv = (np.array(x) if row['triplet'] else x[0] for x in (dipoles, slopes))
    return chiroptical.spectrum(row['frequency'][-len(k):], k, row['e00'], mu[..., :3], mu[..., 3:],
                                dipole_derivative=deriv[..., :3], magnetic_derivative=deriv[..., 3:],
                                dipole_origin=row['dipole_origin'], grid=np.linspace(*row['grid']),
                                gamma=row['gamma'], sigma=row['sigma'], temperature=row['temperature'],
                                backend=spectral_backend)


def compare_moments(row, result, *, align=False):
    """Propagate two sets of moments under the same physical model on the full grid.

    The reference uses ORCA's printed gap, K and slopes. The electronic
    calculation still obtains all of those quantities independently.
    """
    reference = replay_ht(row, align=align)
    if not np.array_equal(result['grid'], reference['grid']):
        raise ValueError('moment comparison requires the same spectral grid')
    metrics = {}
    for i, channel in enumerate(row['channels']):
        def signal(r):
            if channel['flag'] == 'CPP':
                return r['sublevel_cpl'][i], r['sublevel_differential_rates'][i]
            if channel['flag'] == 'ECD':
                return r['cd'], None
            return r['cpl'], r['differential_rate']

        a, rate = signal(result)
        b, expected = signal(reference)
        values = dict(spectrum=float(abs(a-b).max()/abs(b).max()))
        if expected is not None:
            values.update(rate=float(abs(rate/expected-1)), reference_rate=float(expected))
        metrics[channel['folder']] = values
    return metrics


def ht_diagnostic(result, flag, index=0):
    """Test a dispersive HT contribution on the parallel ORCA 7 controls.

    This numerical diagnostic is separate from the physical oscillator sum.
    For the positive-time convention in vibronic, replace FC + L + Q
    by FC + i (s L + Q), where L and Q are linear and quadratic in the
    moment slopes and s is -1 for CPF, +1 for ECD and CPP. Separately
    test FC + s L + Q for the scalar rate printed by the program.
    """
    if flag not in ('CPF', 'ECD', 'CPP') or 'magnetic_derivative' not in result:
        raise ValueError('expected an ECD, CPF or CPP derivative calculation')
    if 'duschinsky' in result or not np.array_equal(result['mode_frequency'], result['excited_frequency']):
        raise ValueError('diagnostic requires parallel equal-frequency modes')

    def value(key):
        return result[key][index] if flag == 'CPP' else result[key]

    cd = flag == 'ECD'
    mu = chiroptical._pack(value('transition_dipole'), value('magnetic_dipole'))
    deriv = chiroptical._pack(value('dipole_derivative'), value('magnetic_derivative'))
    freq, k = result['mode_frequency'], result['displacement']
    if result['dipole_origin'] == 'excited':
        mu -= k @ deriv
    if flag == 'CPF':
        mu = -mu
    grid, energy = result['grid'], value('e00')
    gamma, sigma = result['gamma'], result['sigma']
    stop = 84/(gamma+np.hypot(gamma, np.sqrt(84.)*sigma))
    span = max(abs(grid-energy))+(3+.5*k @ k)*max(freq)+gamma+sigma
    count = max(8, int(np.ceil(stop*span/8)))
    width = stop/count
    nodes, weights = np.polynomial.legendre.leggauss(16)
    t = width*(np.arange(count)[:, None]+.5*(1+nodes))
    corr = vibronic._parallel(t.ravel(), freq, k, mu, deriv, result['temperature']*vibronic._KT,
                              paired=True)
    fc = value('rotatory_strength')*corr[:, -2 if cd else -1]
    signed = corr[:, 2 if cd else 5]
    curve = fc+1j*(signed-fc)
    weight = width/(2*np.pi)*weights*np.exp(-gamma*t-.5*(sigma*t)**2)
    scale = 4*nist.ALPHA*weight.ravel()
    curve *= scale
    density = vibronic._fourier(t, curve[:, None], grid-energy, width)[:, 0]
    if cd:
        return vibronic._EPS*vibronic._OSC*grid*density, None
    # The dispersive spectrum and the printed scalar rate appear to use
    # different quadratures. Never use this pair as physical observables.
    rate = vibronic._moments(t.ravel(), np.column_stack((curve, signed*scale)), grid, energy, 1)[0, 1]
    return vibronic._RATE*grid**4*_JOULE*density, float(rate)


def compare(row, result, *, diagnose_ht=False):
    """Maximum absolute error divided by peak magnitude, with no fitted scale."""
    def error(prediction, target):
        return float(abs(prediction-target).max()/abs(target).max())

    metrics = {}
    for i, channel in enumerate(row['channels']):
        flag = channel['flag']
        y = np.array(channel['values'])
        limit = 2*y-channel['coarse_values']
        if flag == 'CPP':
            profile = result['sublevel_cpl'][i]
            rate = result['sublevel_differential_rates'][i]
            rot = result['rotatory_strength'][i]
        else:
            profile = result['cd' if flag == 'ECD' else 'cpl']
            rate, rot = result['differential_rate'], result['rotatory_strength']
        # ORCA 7.0.0 ESD prints ECD with the magnetic operator in atomic
        # units and emission in photon rate times photon wavenumber.
        scale = nist.ALPHA if flag == 'ECD' else _JOULE
        pred = profile[channel['index']]/scale
        values = dict(spectrum=error(pred, y), spectrum_limit=error(pred, limit),
                      rotatory_absolute=float(abs(rot-channel['rotatory_strength'])))
        if flag != 'ECD':
            raw = channel['rate']
            values.update(rate=float(abs(rate/raw-1)),
                          rate_limit=float(abs(rate/(2*raw-channel['coarse_rate'])-1)))
        if diagnose_ht and row['ht_step'] is not None:
            trial, signed = ht_diagnostic(result, flag, i)
            z = trial[channel['index']]/scale
            values.update(diagnostic=error(z, y), diagnostic_limit=error(z, limit))
            if signed is not None:
                values.update(diagnostic_rate=float(abs(signed/raw-1)),
                              diagnostic_rate_limit=float(abs(signed/(2*raw-channel['coarse_rate'])-1)))
        metrics[channel['folder']] = values
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--coarse', type=Path)
    parser.add_argument('--full-grid', action='store_true')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--case', action='append')
    parser.add_argument('--gpu', action='store_true', help='use GPU electronic structure')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu',
                        help='select the profile integrator independently of the electronic driver')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    parser.add_argument('--include-spin', action='store_true')
    parser.add_argument('--diagnose-ht', action='store_true', help='also test the dispersive HT convention')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--replay-ht', choices=['raw', 'aligned'], help='use printed moments in HT cases')
    source.add_argument('--compare-moments', choices=['raw', 'aligned'],
                        help='also compare HT profiles with a physical sum using printed moments')
    args = parser.parse_args()
    if args.extract:
        if not args.coarse:
            parser.error('--extract requires --coarse')
        write_fixture(args.data, extract(args.extract, args.coarse, full_grid=args.full_grid))
        return
    if args.fast_jk:
        if not args.gpu:
            parser.error('--fast-jk requires --gpu')
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    cases = json.loads(args.data.read_text())['cases']
    for name in args.case or cases:
        row = cases[name]
        if (args.replay_ht or args.compare_moments) and row['ht_step'] is None:
            if args.case:
                parser.error(f'{name} has no printed displaced moments')
            continue
        if args.replay_ht:
            result = replay_ht(row, align=args.replay_ht == 'aligned', spectral_backend=args.spectral_backend)
        else:
            result = run(row, gpu=args.gpu, native=args.native_hessian, include_spin=args.include_spin,
                         spectral_backend=args.spectral_backend)
        report = dict(case=name, backend=result.get('backend', 'modes'),
                      spectral_backend=result['spectral_backend'], e00=np.asarray(result['e00']).tolist(),
                      metrics=compare(row, result, diagnose_ht=args.diagnose_ht))
        if args.compare_moments:
            report['moment_phase'] = args.compare_moments
            report['same_model'] = compare_moments(row, result, align=args.compare_moments == 'aligned')
        print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
