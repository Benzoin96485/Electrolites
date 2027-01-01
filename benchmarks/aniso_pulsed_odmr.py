"""Replay gated Ramsey, Rabi and Hahn plus the Oshnik archive metadata check."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from benchmarks.aniso_odmr import X, Z, nv
from electrolites.aniso_pulsed_odmr import Pulse, PulsedODMR

# Table II in arXiv 2501.11481v2, in order of relative depth. Both columns in µs.
TABLE = {'H': [[1.1, 247.01], [1.8, 209.20], [2.3, 186.60],
               [2.5, 254.42], [2.43, 349.23], [2.21, 189.08]],
         'NH': [[2.67, 135.48], [2.35, 97.97], [4.64, 539.28],
                [4.84, 522.87], [2., 122.84], [2.28, 321.93]]}


@dataclass
class Scan:
    name: str
    carrier: float
    t: np.ndarray
    data: np.ndarray
    fit: np.ndarray
    envelope: np.ndarray


def archive(path):
    groups = {}
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith('Data/Spin coherence/') or not name.endswith('.txt'):
                continue
            region = 'NH' if '/No Hole Region/' in name else 'H'
            index = int(re.search(r'NV ?(\d+)/', name)[1])
            kind = 'ramsey' if '_Ramsey_' in name else 'echo'
            carrier = float(re.search(r'_([\d.]+)_GHz', name)[1])*1000
            with z.open(name) as fp:
                header = fp.readline().strip()
                if header != b'tau [ns],Data,Fit,Envelope':
                    raise ValueError(f'unexpected header in {name}')
                x, d, y, a = np.loadtxt(fp, delimiter=',').T
            # Echo axis interpreted in µs. Also retain the literal ns check.
            t = x/1000 if kind == 'ramsey' else x
            record = groups.setdefault((region, index), {})
            if kind in record:
                raise ValueError(f'duplicate file {name}')
            record[kind] = Scan(name, carrier, t, d, y, a)
    return groups


def envelope(scan):
    """Recover the fitted time constant from the authors' Envelope column."""
    t, a = scan.t, scan.envelope
    y = (a-a.mean())/np.ptp(a)

    def residual(p):
        offset, amp, decay, exponent = p
        return offset+amp*np.exp(-(t/decay)**exponent)-y

    result = least_squares(residual, [y[-1], y[0]-y[-1], .5*t.max(), 1.7],
                           bounds=([-100., -100., .01, .3], [100., 100., 5000., 5.]),
                           xtol=1.e-13, ftol=1.e-13, gtol=1.e-13, x_scale='jac')
    if not result.success or max(abs(result.fun)) > 1.e-7:
        raise ValueError(f'envelope unresolved for {scan.name}')
    return result.x[2:]


def reconcile(groups):
    for region, table in TABLE.items():
        data = []
        for i in range(1, 7):
            row = groups[region, i]
            data.append([envelope(row[kind])[0] for kind in ('ramsey', 'echo')])
        observed = np.asarray(data)
        error = abs(observed[:, None, :]/np.asarray(table)-1.)
        _, match = linear_sum_assignment(error.sum(2))
        print(region, 'directory to table row', match+1)
        delta = abs(observed-np.asarray(table)[match])
        print('max discrepancy us', delta.max(0))
        for i, (r, e) in enumerate(observed, 1):
            print(region, i, 'Ramsey,echo if literal ns', r, .001*e, 'echo if us', e)
        yield region, match+1, observed


def revival(scan):
    """Estimate the dominant echo revival period directly from Data."""
    from scipy.signal import lombscargle

    # A broad interval containing periods implied by both frequency labels
    # and the nominal axial field. No Fit or Envelope information enters.
    grid = np.linspace(1./80, 1./12., 6001)
    spec = lombscargle(scan.t, scan.data-scan.data.mean(), 2*np.pi*grid)
    return 1./grid[spec.argmax()]


def _ramsey_fit(t, y, nominal):
    """Fit a simplified triplet on training points before pulse simulation."""
    # Keep the splitting fixed to the NV 14N benchmark hyperfine magnitude.
    modulation = (1.+2.*np.cos(2*np.pi*2.14*t))/3.

    def design(p):
        freq, decay, exponent = p
        v = modulation*np.exp(-(t/decay)**exponent+2j*np.pi*freq*t)
        return np.stack([np.ones(len(t)), v.real, v.imag], axis=1)

    def residual(p):
        m = design(p)
        return m @ np.linalg.lstsq(m, y, rcond=None)[0]-y

    # Multiple local minima from the three hyperfine components.
    lo, hi = max(.1, nominal-4.), nominal+4.
    trials = [[v, 2., 2.] for v in np.arange(lo+.01, hi, .09)]
    trial = min(trials, key=lambda p: np.linalg.norm(residual(p)))
    fit = least_squares(residual, trial, bounds=([lo, .2, .5], [hi, 10., 4.]))
    return fit.x


def _quadratures(field, rf, t, backend):
    s = PulsedODMR(nv(field*Z, hyperfine=True), 20., [0., .3])
    b = np.sqrt(2.)*20./28025.
    p = Pulse(.0125, b)
    out = np.array([s.run(rf, [p, Pulse(.0125, b, phase)], [t], backend=backend).photons
                    for phase in np.arange(4)*np.pi/2])
    return (out[:2]-out[2:]).T


def check_ramsey(ramsey, echo, backend):
    """Every fourth point held back. Only use Data columns for fits."""
    t, y, rf = ramsey.t, ramsey.data, ramsey.carrier
    train = np.arange(len(t)) % 4 != 3
    y = (y-y[train].mean())/y[train].std()
    detuning, decay, exponent = _ramsey_fit(t[train], y[train], rf-echo.carrier)
    window = np.exp(-(t/decay)**exponent)
    inferred = (2870.-rf+detuning)/28025.
    filename = (2870.-echo.carrier)/28025.
    errors = []
    for b in [.0085, filename, inferred]:
        quad = _quadratures(b, rf, t, backend)
        m = np.column_stack([np.ones(len(t)), quad*window[:, None]])
        beta = np.linalg.lstsq(m[train], y[train], rcond=None)[0]
        errors.append(np.sum((y[~train]-m[~train] @ beta)**2))
    return (len(y[~train]), float(y[~train] @ y[~train]), *errors, detuning, decay, exponent,
            filename*1.e3, inferred*1.e3, revival(echo))


def raw(path, backend):
    groups = archive(path)
    list(reconcile(groups))
    table = []
    for key in sorted(groups):
        r = check_ramsey(backend=backend, **groups[key])
        table.append(r)
        print(*key, 'RMSE vs const', np.sqrt(np.array(r[2:5])/r[1]),
              'detuning, T*, exponent, B(file,fit), revival', np.round(r[5:], 5))
    tab = np.array(table)
    total = tab.sum(axis=0)
    print('held out', total[0], 'pooled normalized RMSE', np.sqrt(total[1:5]/total[0]),
          'improved on baseline', (tab[:, 4] < tab[:, 1]).sum())
    return tab


def _train(study, f, backend, steps):
    b = np.sqrt(2)*10./28025.
    half = Pulse(.025, b, polarization=X)
    full = Pulse(.05, b, polarization=X)
    t = np.arange(201)*.001
    tau = np.arange(201)*.0111

    def run(pulses, delays=()):
        return study.run(f, pulses, delays, backend=backend, steps_per_cycle=steps).contrast

    rabi = run([Pulse(t, b)])
    ramsey = run([half, half], [tau])
    hahn = run([half, full, half], [tau, tau])
    print(steps, 'p_ground, photons, Rabi peak', study.ground_probability, study.reference,
          max(rabi), 'max echo contrast', max(hahn))
    return np.stack([rabi, ramsey, hahn])


def carbon(backend):
    """Pure-dephasing 13C example with an analytic instantaneous-pulse limit."""
    from benchmarks.aniso_odmr import triplet, hf, RATES, MU_N_MHZ_T, ODMR

    field, a, delta = .0045, .045, -.01
    gn = 10.704/MU_N_MHZ_T
    site = hf.Nucleus(.5, gn, [[0., 0., 0.], [0., 0., 0.], [a, 0., delta]])
    ground = triplet(nuclei=(site,))
    excited = triplet(1420., nuclei=(hf.Nucleus(.5, gn, 0.),))
    model = ODMR(ground, excited, RATES, Z*field, nuclear_reset_per_us=.05)
    s = PulsedODMR(model, 20., [0., .3])
    n0 = 10.704*field
    n1 = np.hypot(a, n0+delta)
    tau = np.arange(401)*.01/n0
    f = 2870.-field*28025.
    ideal = 1.-2.*(a/n1*np.sin(np.pi*n1*tau)*np.sin(np.pi*n0*tau))**2
    curves = []
    for v in [1.5, 3., 5., 8.]:
        b = v*np.sqrt(2.)/28025.
        half, full = Pulse(.25/v, b), Pulse(.5/v, b)
        plus = s.run(f, [half, full, half], [tau, tau], backend=backend).photons
        minus = s.run(f, [half, full, Pulse(.25/v, b, np.pi)], [tau, tau],
                      backend=backend).photons
        measured = (plus-minus)/(plus[0]-minus[0])
        print('13C MHz', v, 'period', 2./n0, 'max residual', max(abs(measured-ideal)),
              'RMS', np.mean((measured-ideal)**2)**.5, 'revivals', measured[::100])
        curves.append(measured)
    return np.array([ideal, *curves])


def sequences(backend, run_nh):
    study = PulsedODMR(nv(.0045*Z, hyperfine=True), 20., [0., .3])
    profiles = [_train(study, 2870.-28025.*.0045, backend, n) for n in (16, 32, 64)]
    print('16-32 and 32-64 change', abs(np.diff(profiles, axis=0)).max(axis=2))
    arrays = dict(nv=np.asarray(profiles), carbon=carbon(backend))
    if run_nh:
        from benchmarks.aniso_odmr import nh_tensors, triplet, RATES, resonances
        from electrolites.aniso_odmr import ODMR
        from electrolites.aniso_hyperfine_epr import Nucleus

        ref, calc = nh_tensors()
        f = resonances(ref, .005)[1]
        es = triplet(1420., nuclei=(Nucleus(1., .403761, 0.),))
        for key, gs in [('archived', ref), ('computed', calc)]:
            system = ODMR(gs, es, RATES, .005*Z, nuclear_reset_per_us=.05)
            study = PulsedODMR(system, 20., [0., .3])
            arrays[key] = _train(study, f, backend, 64)
        print('NH MHz, max delta by sequence at common carrier', f,
              abs(arrays['archived']-arrays['computed']).max(axis=1))
    return arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    p.add_argument('--nh', action='store_true')
    p.add_argument('--zip', type=Path)
    p.add_argument('--output', type=Path)
    opt = p.parse_args()
    result = sequences(opt.backend, opt.nh)
    if opt.zip:
        result['raw'] = raw(opt.zip, opt.backend)
    if opt.output:
        np.savez(opt.output, **result)


if __name__ == '__main__':
    main()
