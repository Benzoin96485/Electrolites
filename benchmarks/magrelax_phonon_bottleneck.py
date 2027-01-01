"""Resonant packet dynamics, V15 recovery and a projected FeCl4- model."""
from itertools import product

import numpy as np
from scipy.constants import physical_constants
from scipy.optimize import brentq

from benchmarks.magrelax_quadratic import FE
from electrolites import aniso, magrelax as mr

# Table I of Chiorescu et al., https://arxiv.org/pdf/cond-mat/0212181
FIELDS = np.array([.014, .070])
TEMPERATURES = np.array([.05, .15])
PAPER_THEORY = np.array([[8716., 1323.], [3675., 997.]])
PAPER_FIT = np.array([[1507., 551.], [3883., 970.]])
MU = physical_constants['Bohr magneton in K/T'][0]


def recovery_time(t, field, *, alpha=130., delta0=.08, g=2.):
    gap_kelvin = np.hypot(delta0, g*MU*field)
    return alpha*(np.tanh(gap_kelvin/(2*t))/gap_kelvin)**2


def invert(times):
    """Invert two times at T and 3T. Gives gap in K and alpha in s K^2."""
    r = np.sqrt(times[0]/times[1])
    y = np.sqrt((3-r)/(3*r-1))
    gap = 2*TEMPERATURES[1]*np.arctanh(y)
    return np.array([gap, times[1]*(gap/y)**2])


def rounded_intervals():
    """Envelope from rounding four tabulated theory times to the nearest s."""
    rows = []
    for delta in product([-.5, .5], repeat=4):
        values = PAPER_THEORY+np.array(delta).reshape(2, 2)
        (d1, a1), (d2, a2) = map(invert, values)
        g2 = (d2*d2-d1*d1)/(FIELDS[1]**2-FIELDS[0]**2)
        delta0 = np.sqrt(d1*d1-g2*FIELDS[0]**2)
        rows.append([d1, a1, d2, a2, delta0, np.sqrt(g2)/MU,
                     np.sqrt(d2*d2-.08**2)/(MU*FIELDS[1])])
    return np.array([np.min(rows, axis=0), np.max(rows, axis=0)])


def alpha_ratio_bounds(intervals=256):
    """Allow both common temperatures to vary by 0.005 K and times by 0.5 s."""
    def scaled(t_ratio, times):
        r = np.sqrt(times[0]/times[1])
        # x = Delta/(2*T_high) increases with T_high/T_low and decreases with r.
        x = brentq(lambda u: np.tanh(t_ratio*u)/np.tanh(u)-r, 1.e-12, 10., xtol=1.e-14)
        return times[1]*(x/np.tanh(x))**2

    # alpha/(4*T_high^2) bounds on each cell of the allowed ratio interval.
    grid = np.linspace(.145/.055, .155/.045, intervals+1)
    bounds = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        low = [scaled(a, t+[.5, -.5]) for t in PAPER_THEORY]
        high = [scaled(b, t+[-.5, .5]) for t in PAPER_THEORY]
        bounds.append([low[0]/high[1], high[0]/low[1]])
    return np.min(bounds, axis=0)[0], np.max(bounds, axis=0)[1]


def doublet(gap_k, temperature, tau1_s, tau_ph_s, b):
    """Two-level reduction with specified thermal spin relaxation and capacity ratio."""
    gap_cm = gap_k*aniso.KB_CM
    down = 1./(tau1_s*(1+np.exp(-gap_k/temperature)))
    direct = mr.population([0., gap_cm], [[0., down], [0., 0.]], temperature)
    modes = np.tanh(gap_k/(2*temperature))**2/b
    return mr.PhononBottleneck(direct, modes, 1./tau_ph_s)


def v15(tau1_s=.01, tau_ph_s=1.e-6):
    """Table I with the two additional times chosen solely to reach the strong limit."""
    slow = np.zeros_like(PAPER_THEORY)
    exact = np.zeros_like(slow)
    for i, field in enumerate(FIELDS):
        for j, t in enumerate(TEMPERATURES):
            gap = np.hypot(.08, 2*MU*field)
            b = recovery_time(t, field)/tau_ph_s
            bath = doublet(gap, t, tau1_s, tau_ph_s, b)
            slow[i, j] = 1./bath.linearized().gap_rate
            a = (1+b)*tau_ph_s+tau1_s
            exact[i, j] = .5*(a+np.sqrt(a*a-4*tau_ph_s*tau1_s))
    return slow, exact


def implicit(b):
    """Approach the nonlinear strong-bottleneck implicit recovery curve."""
    t1, tph = .01, .1
    bath = doublet(1., 1., t1, tph, b)
    x0 = .7
    polarization = np.tanh(.5)
    p = .5*(1.+np.array([1., -1.])*x0*polarization)
    n = (bath.equilibrium_n+.5)/x0-.5
    u = np.linspace(0., 3., 31)
    trace = bath.run(u*b*tph, populations=p, occupations=n)
    x = (trace.populations[:, 0]-trace.populations[:, 1])/polarization
    ref = np.array([brentq(lambda z: z-x0+np.log((1-z)/(1-x0))+t, x0, .99999) for t in u])
    return trace, x, ref


def iron(raman=True, backend='cpu'):
    """Illustrative finite packets for the six calculated FeCl4- levels."""
    model = mr.SpinPhononModel.load_npz(FE)
    grid = mr.RamanGrid(0., 800., 400, width=1., backend=backend) if raman else None
    r = model.rates(20., field=[.123, .056, .31], fwhm=10., shape='damped',
                    min_gap=.001, raman=grid)
    bath = mr.PhononBottleneck.from_relaxation(r, .01, 1.e4)
    times = np.r_[0., np.geomspace(1.e-10, .1, 129)]
    trace = bath.run(times, populations=bath.equilibrium[::-1])
    return r, bath, trace


def report():
    print('V15 fit and theory columns', PAPER_FIT, PAPER_THEORY)
    print('Eq. 1 recomputed', recovery_time(TEMPERATURES, FIELDS[:, None]))
    print('inverse gap,alpha', [invert(x) for x in PAPER_THEORY])
    print('rounding d1,a1,d2,a2,d0,g,g70', rounded_intervals())
    print('common temperature alpha ratio bounds', alpha_ratio_bounds())
    print('finite model and exact linear poles', v15())
    for b in (10., 100., 1000., 10000.):
        trace, x, ref = implicit(b)
        print('b', b, 'max deviation from implicit solution', abs(x-ref).max(),
              'energy residual', abs(trace.first_law_error_cm).max())
    for include_raman in (False, True):
        r, bath, trace = iron(include_raman)
        corr = bath.linearized().correlation(r.magnetic_moments[2])
        print('FeCl4- Raman', include_raman, len(bath.packet_cm), 'packets',
              'z integral times fixed/finite', r.magnetic_correlation([0, 0, 1.]).integral_time,
              corr.integral_time, 'moment endpoints', trace.moment_mu_b[[0, -1], 2],
              'energy residual', abs(trace.first_law_error_cm).max(),
              'entropy produced', trace.entropy_production_kb[-1])


if __name__ == '__main__':
    report()
