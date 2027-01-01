"""Tests of pulsed-field kinetics and periodic heating. See M3_MAGRELAX_HYSTERESIS.md."""
import argparse

import numpy as np
from scipy.constants import hbar, k, physical_constants
from scipy.integrate import solve_ivp
from scipy.special import expit

from benchmarks.magrelax_quadratic import FE
from electrolites import aniso, aniso_tunneling as qt, magrelax as mr


def doublet(temperature, times, field, decay, g=2.):
    """Two fixed spin labels, including through zero field."""
    b = np.zeros((len(times), 3))
    b[:, 2] = field
    m = np.zeros((len(times), 3, 2))
    m[:, 2, :] = [g/2, -g/2]
    e = -aniso.MUB_CM*np.einsum('ta,tai->ti', b, m)
    x = g*aniso.MUB_CM*field/(aniso.KB_CM*temperature)
    rate = np.zeros((len(times), 2, 2))
    rate[:, 0, 1] = decay*expit(x)
    rate[:, 1, 0] = decay*expit(-x)
    rate[:, 1, 1] = -rate[:, 0, 1]
    rate[:, 0, 0] = -rate[:, 1, 0]
    return mr.FieldSweep(temperature, times, b, e, m, rate)


def harmonic(points=256, hz=100., amplitude=1.e-4, decay=490., temperature=3.):
    t = np.linspace(0., 1./hz, points+1)
    b = amplitude*np.cos(2*np.pi*hz*t)
    drive = doublet(temperature, t, b, decay)
    r = drive.run(periodic=True)
    signal = np.fft.rfft(r.moment_mu_b[:-1, 2])[1]*2/points/amplitude*aniso.MOLAR
    return r, signal


def v6(temperature, points=256, amplitude=14.):
    """Illustrative 21 ms half-sine using the fitted V6 acoustic rate."""
    g, half = 1.95, .021
    residual = {1.7: 200., 4.2: 500.}[temperature]
    mu = physical_constants['Bohr magneton'][0]
    prefactor = 3*(g*mu)**3*(.35*k)**2/(2*np.pi*1930*3000.**5*hbar**4)

    def field(t):
        return amplitude*np.sin(np.pi*t/half)

    def rate(b):
        y = g*mu*b/(2*k*temperature)
        return residual+prefactor*np.divide(b**3, np.tanh(y), out=np.zeros_like(b), where=y != 0.)

    def rhs(t, y):
        b = field(t)
        return rate(b)*(np.tanh(g*mu*b/(2*k*temperature))-y)

    ts = np.linspace(0., half, points+1)
    b = field(ts)
    b[-1] = 0.
    ref = solve_ivp(rhs, (0., half), [0.], method='DOP853', t_eval=ts, atol=1.e-13, rtol=1.e-11)
    if not ref.success:
        raise RuntimeError(ref.message)
    result = doublet(temperature, ts, b, rate(b), g).run()
    return result, result.moment_mu_b[:, 2]/(g/2), ref.y[0]


def crossing(edge=.2, speed=3.e7, coupling=0.):
    """One isolated crossing. The diabatic slope difference is 2 mu_B."""
    op = np.zeros((3, 2, 2))
    op[2] = [[0., 1.], [1., 0.]]
    spin = aniso.SpinOrbitModel([0., .01], np.zeros_like(op), op)
    model = mr.SpinPhononModel.from_spin_orbit(spin, [2.], coupling*op[2:])
    times = np.array([0., 2*edge/speed])
    b = np.array([[0., 0., -edge], [0., 0., edge]])
    return spin, model, times, b


def iron(points=32, panels=0, amplitude=.08, hz=1400., backend='cpu'):
    model = mr.SpinPhononModel.load_npz(FE)
    ts = np.linspace(0., 1./hz, points+1)
    field = np.tile([.123, .056, .31], (len(ts), 1))
    field[:, 2] += amplitude*np.cos(2*np.pi*hz*ts).round(14)
    grid = mr.RamanGrid(0., 800., panels, width=1., backend=backend) if panels else None
    opts = dict(min_gap=.001, shape='damped', fwhm=10., raman=grid)
    drive = mr.FieldSweep.from_model(model, 20., ts, field, **opts)
    r = drive.run(periodic=True)
    ac = mr.ac_susceptibility(model.rates(20., field=[.123, .056, .31], **opts), hz)
    linear = ac.project([0., 0., 1.]).susceptibility_cm3_mol
    obs = np.fft.rfft(r.moment_mu_b[:-1, 2])[1]*2/points/amplitude*aniso.MOLAR
    return drive, r, obs, linear


def report(backend, fe):
    for n in (64, 128, 256, 512):
        r, chi = harmonic(n)
        print('Debye', n, chi, 'work', r.work_cm.sum())
    for t in (1.7, 4.2):
        for n in (128, 256, 512, 1024):
            r, m, ref = v6(t, n)
            print('V6', t, n, 'error', max(abs(m-ref)), 'end', m[-1], 'work', r.work_cm.sum())
    spin, model, ts, b = crossing()
    w = mr.FieldSweep.from_model(model, 4., ts, b, tunnels={0: 0})
    exact = qt.propagate(spin, [-.2, .2], [0., 0., 1.], 3.e7)
    print('passage', w.passages, w.run([1., 0.]).populations[-1], 'direct', exact.populations)
    if fe:
        for panels, sizes in [(0, [32, 64, 128, 256]), (200, [32]), (400, [32, 64, 128]), (800, [64])]:
            for n in sizes:
                drive, r, obs, ac = iron(n, panels, backend=backend)
                print('Fe', n, panels, 'gap', min(drive.gap_bound_cm), 'eta', max(drive.adiabatic_bound),
                      'work', r.work_cm.sum(), 'quad', r.magnetic_work_cm.sum(),
                      'heat', r.heat_cm.sum(), 'chi', obs, 'linear', ac)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fe', action='store_true')
    p.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    args = p.parse_args()
    report(args.device, args.fe)
