"""Zhu-Nakamura (ZN) spin-crossing probabilities along a one-dimensional
path: tunnelling below the crossing and the Stueckelberg phases above it,
valid from weak to strong coupling (Zhu & Nakamura, J. Chem. Phys. 101,
10630 (1994); 102, 7448 (1995); Zhu, Teranishi & Nakamura, Adv. Chem.
Phys. 117, 127 (2001); in NAST: Dergachev et al., Top. Curr. Chem. 380, 15
(2022), NAST manual v2 §2.2).

Two spin-diabatic potentials V_a(r), V_b(r) along the path coordinate r
(bohr) with reduced mass mu, coupled by a constant H_SO, give the spin-
adiabatic potentials E_1 <= E_2 (eigenvalues of [[V_a, H], [H, V_b]]).  The
crossing is

* sloped (Landau-Zener type) when dV_a/dr and dV_b/dr have the same sign
  at the crossing: the minimum gap at R_0, the turning points T_1^0 on E_1
  and T_2^0 on E_2 at (E_1(R_0) + E_2(R_0))/2, and
  d^2 = (E_2 - E_1)(T_1^0) (E_2 - E_1)(T_2^0) / (E_2 - E_1)(R_0)^2,
  a^2 = sqrt(d^2 - 1) hbar^2 / (mu (T_2^0 - T_1^0)^2 (E_2 - E_1)(R_0)),
  b^2 = sqrt(d^2 - 1) (E - (E_1 + E_2)(R_0) / 2) / ((E_2 - E_1)(R_0) / 2);
  P = 4 p (1 - p) sin^2(psi), the double-passage spin-flip probability;
* peaked (nonadiabatic-tunnelling type) when they have opposite signs: the
  top E_t of E_1 at R_t, the bottom E_b of E_2 at R_b,
  gamma = (E_b - E_t) / (E_2 - E_1)((R_t + R_b) / 2),
  a^2 = (1 - gamma^2) hbar^2 / (mu (R_b - R_t)^2 (E_b - E_t)),
  b^2 = (E - (E_b + E_t) / 2) / ((E_b - E_t) / 2);
  P = the probability of passing from one side of the crossing to the
  other along E_1 (that is, of changing spin), through the barrier below
  E_t (tunnelling), and with the resonances of the E_2 well above E_b.

For linear diabatic potentials these a^2, b^2 are exactly the diabatic
ones NAST's Landau-Zener and weak-coupling formulas use (a^2 = |dg| g /
(16 mu H^3), b^2 = (E - E_X) |dg| / (2 H g)); :func:`linear_model` builds
that path from the MECP's gradients, so ZN applies to every workflow run.

The formulas, phases and branches are those of NAST (``source/zn_*.f90``,
Copyright (c) 2026 Sergey A. Varganov, Claudia E. Avalos; MIT licence, its
text in the repository's NOTICE), ported here, with these differences:

* roots and extrema by bracketing (Brent) instead of NAST's secant and
  golden-section iterations from guesses; phase integrals by adaptive
  quadrature (``quadrature='simpson'``: NAST's 1000-step Simpson rule);
* the peaked case's W integral, int_0^inf cos(t^3/3 - beta t - c t /
  (h4 + d t)) dt, on the ray t = s exp(i pi/6), where the integrand decays
  as exp(-s^3/3), instead of NAST's single-precision QUADPACK sum over
  8 million subintervals of a truncated range;
* for gamma -> 1 (R_t = R_b) NAST takes a^2 = (E_2'' - E_1'') / (4 mu
  (E_b - E_t)); the limit of the general expression is (E_2''(R_b) -
  E_1''(R_t)) hbar^2 / (4 mu (E_b - E_t)^2) (``nast=True`` keeps NAST's);
* the Stokes phase phi_S: NAST's complex Gamma function reads an
  uninitialised variable for a purely imaginary argument and, in the builds
  here, returns phi = arg Gamma(i delta/pi) - pi/4 instead (see
  :func:`stokes_phase`); this changes P in the sloped case above the
  middle of the gap (b^2 > 0) and in the peaked case above E_b
  (``nast_cgamma=True`` reproduces it);
* NAST adds, for a^2 < 1 in the peaked case, a correction read from a
  table (``omega_grid_small_aa``) that is not in its distribution: not
  applied (:attr:`ZNModel.warnings` says so).

Accuracy, against the exact solution of the sloped linear model
(:func:`coupled_channel_sloped`) and, for the peaked case, the first-order
(weak-coupling) result (``tests/test_isc_zn.py``): the peaked formulas --
the same in MESMER's independent ZN implementation -- agree with WC in weak
coupling; the sloped ones are within 25 % for a^2 <~ 4, where WC fails, but
in weak coupling fall short a little below the crossing (0.4x at a^2 = 450,
b^2 ~ -5) and, for a^2 ~ 1e6, everywhere (0.01-0.7x), where WC is exact to
first order.  For a sloped crossing with a^2 >> 1 use WC.
"""
import math

import numpy as np
from scipy import integrate, optimize, special

from electrolites.isc.kinetics import AMUTOAU, AUTOCM, PI


_GL = np.polynomial.legendre.leggauss(128)
_GAUSS = (0.5 * PI * (_GL[0] + 1.0), 0.5 * PI * _GL[1])     # nodes, weights on [0, pi]


def bfunc(x):
    """B(x) = 2 pi x^(2x) e^(-2x) / (x Gamma(x)^2)."""
    x = float(x)
    if x <= 0.0:
        return 0.0
    return math.exp(math.log(2.0 * PI) + 2.0 * x * math.log(x) - 2.0 * x
                    - math.log(x) - 2.0 * math.lgamma(x))


def stokes_phase(delta, nast_cgamma=False):
    """phi_S = -delta/pi + (delta/pi) ln(delta/pi) - arg Gamma(i delta/pi)
    - pi/4 (modulo pi, which the probabilities do not see): pi/4 at
    delta -> 0, 0 at delta -> infinity.

    ``nast_cgamma``: what NAST computes instead.  Its ``cgamma``
    (``math_functions.f``) tests ``X1 .LT. 0`` with X1 set only for a
    negative real part: for z = i delta/pi the test reads an uninitialised
    variable, and in the NAST builds here it takes the reflection branch --
    returning arg Gamma(-z) = -arg Gamma(z) -- and copies the uninitialised
    X1, Y1 back into its arguments, so the caller's delta/pi becomes ~1e-309
    and the first two terms vanish: phi = arg Gamma(i delta/pi) - pi/4.
    (Undefined behaviour; it reproduces NAST's output here bin for bin.)"""
    a = delta / PI
    if a <= 0.0:
        return -0.25 * PI if nast_cgamma else 0.25 * PI
    arg = float(special.loggamma(1j * a).imag)
    if nast_cgamma:
        return arg - 0.25 * PI
    return -a + a * math.log(a) - arg - 0.25 * PI


def _w_integral(beta, c, h4, d):
    """int_0^inf cos(t^3/3 - beta t - c t / (h4 + d t)) dt."""
    if beta < 12.0:
        rot = np.exp(1j * PI / 6.0)

        def f(s):
            t = s * rot
            return (np.exp(1j * (t ** 3 / 3.0 - beta * t - c * t / (h4 + d * t))) * rot).real
        top = (3.0 * 60.0) ** (1.0 / 3.0) + 2.0 * math.sqrt(max(beta, 0.0))
        val, _ = integrate.quad(f, 0.0, top, limit=400, epsabs=1e-12, epsrel=1e-10)
        return val
    # large beta: the ray integrand grows as exp(beta s / 2) before it decays;
    # integrate on the real axis between the zeros of the phase's derivative
    # region and an oscillatory tail
    def g(t):
        return math.cos(t ** 3 / 3.0 - beta * t - c * t / (h4 + d * t))
    tmax = 2.0 * math.sqrt(beta) + 30.0
    n = int(40 * tmax ** 3) + 1000
    edges = np.linspace(0.0, tmax, min(n, 200000))
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        tot += integrate.quad(g, lo, hi, limit=50)[0]
    return tot


class ZNModel:
    """Two spin-diabatic potentials along a 1-D path and their ZN
    probabilities.

    ``va``, ``vb``: callables r (bohr, numpy arrays) -> energy (Eh);
    ``soc_cm1``: |H_SO|; ``redmass_amu``: the path's reduced mass;
    ``limits``: (r_min, r_max) holding the crossing and every turning point
    needed; ``quadrature``: 'quad' (adaptive), 'gauss' (128-point
    Gauss-Legendre after x = (1 - cos t)/2, which removes the square-root
    end points; 20x faster, same digits for smooth potentials) or
    'simpson' (NAST's 1000 steps);
    ``nast``: keep NAST's gamma -> 1 expression; ``nast_cgamma``: NAST's
    Stokes phase (see :func:`stokes_phase`), for parity only;
    ``levels``: optional callable e -> every r with V_a, V_b and H having
    e as an eigenvalue (the roots of (V_a - e)(V_b - e) = H^2), which
    replaces the grid search for turning points (the linear model's are
    those of a quadratic)."""

    def __init__(self, va, vb, soc_cm1, redmass_amu, limits, quadrature='quad',
                 nast=False, ngrid=4001, nast_cgamma=False, levels=None):
        self.va, self.vb = va, vb
        self.levels = levels
        self.h = abs(float(soc_cm1)) / AUTOCM
        self.mu = float(redmass_amu) * AMUTOAU
        self.lim = (float(limits[0]), float(limits[1]))
        if self.lim[0] >= self.lim[1]:
            raise ValueError('ZN: limits must be (r_min, r_max), r_min < r_max')
        if self.h == 0.0:
            raise ValueError('ZN: zero coupling')
        self.quadrature = quadrature
        self.nast = nast
        self.nast_cgamma = nast_cgamma
        self.warnings = []
        self.grid = np.linspace(self.lim[0], self.lim[1], ngrid)
        d = va(self.grid) - vb(self.grid)
        sc = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
        if sc.size == 0:
            raise ValueError('ZN: the diabatic potentials do not cross between the limits')
        if sc.size > 1:
            self.warnings.append(f'{sc.size} crossings between the limits; the first is used')
        i = sc[0]
        self.xcross = optimize.brentq(lambda x: va(x) - vb(x), self.grid[i], self.grid[i + 1],
                                      xtol=1e-14, rtol=1e-14)
        da = self._deriv(va, self.xcross)
        db = self._deriv(vb, self.xcross)
        if da * db == 0.0:
            raise ValueError('ZN: a diabatic potential is flat at the crossing')
        self.kind = 'sloped' if da * db > 0 else 'peaked'
        if self.kind == 'sloped':
            self._setup_sloped()
        else:
            self._setup_peaked()

    # -- potentials -----------------------------------------------------------

    @staticmethod
    def _deriv(f, x, h=1e-4):
        """NAST's six-point first derivative (``der_spin_diab``)."""
        p = [f(x + k * h) for k in (1, 2, 3)]
        m = [f(x - k * h) for k in (1, 2, 3)]
        return (p[2] - 9 * p[1] + 45 * p[0] - m[2] + 9 * m[1] - 45 * m[0]) / (60.0 * h)

    @staticmethod
    def _deriv2(f, x, h=1e-4):
        y = [f(x + k * h) for k in (-3, -2, -1, 0, 1, 2, 3)]
        return (2 * y[6] - 27 * y[5] + 270 * y[4] - 490 * y[3] + 270 * y[2]
                - 27 * y[1] + 2 * y[0]) / (180.0 * h * h)

    def e1(self, x):
        a, b = self.va(x), self.vb(x)
        return 0.5 * (a + b) - np.sqrt(0.25 * (a - b) ** 2 + self.h ** 2)

    def e2(self, x):
        a, b = self.va(x), self.vb(x)
        return 0.5 * (a + b) + np.sqrt(0.25 * (a - b) ** 2 + self.h ** 2)

    def _extremum(self, f, sign):
        """The minimum (sign=+1) or maximum (-1) of f nearest the crossing."""
        x0 = self.xcross
        g = lambda x: sign * f(x)
        w = 1e-9
        while True:
            w *= 10.0
            lo, hi = max(x0 - w, self.lim[0]), min(x0 + w, self.lim[1])
            dlo = self._deriv(g, lo)
            dhi = self._deriv(g, hi)
            if dlo < 0.0 < dhi:
                break
            if lo == self.lim[0] and hi == self.lim[1]:
                raise ValueError('ZN: no extremum of the adiabatic potential '
                                 'around the crossing within the limits')
        r = optimize.minimize_scalar(g, bounds=(lo, hi), method='bounded',
                                     options={'xatol': 1e-13})
        return float(r.x), float(f(r.x))

    def _roots(self, f, e):
        """All roots of f(x) = e between the limits (``levels``: all roots)."""
        if self.levels is not None:
            r = np.asarray(self.levels(e), dtype=float)
            other = self.e2 if f == self.e1 else self.e1
            keep = [x for x in r if abs(f(x) - e) <= abs(other(x) - e)]
            return np.array(sorted(keep))
        y = f(self.grid) - e
        idx = np.nonzero(np.sign(y[:-1]) * np.sign(y[1:]) <= 0)[0]
        out = []
        for i in idx:
            if y[i] == 0.0:
                out.append(float(self.grid[i]))
                continue
            out.append(optimize.brentq(lambda x: f(x) - e, self.grid[i], self.grid[i + 1],
                                       xtol=1e-14, rtol=1e-15))
        return np.array(sorted(set(out)))

    def _root_near(self, f, e, x0, side=0):
        """The root of f(x) = e nearest x0 (side -1: below x0, +1: above);
        beyond the limits if there is none within them (NAST, too, follows
        a turning point past limitR, with a warning)."""
        grid = self.grid
        for widen in ((0.0,) if self.levels is not None else (0.0, 0.5, 1.0, 2.0, 4.0)):
            if widen:
                w = widen * (self.lim[1] - self.lim[0])
                self.grid = np.linspace(self.lim[0] - w, self.lim[1] + w,
                                        int(len(grid) * (1 + 2 * widen)))
            try:
                r = self._roots(f, e)
            finally:
                self.grid = grid
            if side < 0:
                r = r[r <= x0]
            elif side > 0:
                r = r[r >= x0]
            if r.size:
                return float(r[np.argmin(np.abs(r - x0))])
        return None

    def _action(self, f, e, x1, x2):
        """int |2 mu (e - f(x))|^(1/2) dx between x1 and x2."""
        lo, hi = min(x1, x2), max(x1, x2)
        if hi - lo <= 0.0:
            return 0.0
        k = lambda x: np.sqrt(np.abs(2.0 * self.mu * (e - f(x))))
        if self.quadrature == 'simpson':
            n = 1000
            x = lo + (hi - lo) / n * np.arange(n + 1)
            c = np.where(np.arange(n + 1) % 2 == 1, 4.0, 2.0)
            c[0] = c[-1] = 1.0
            return float(np.sum(c * k(x)) * (hi - lo) / n / 3.0)
        if self.quadrature == 'gauss':
            # x = a + (b - a)(1 - cos t)/2 smooths the sqrt at turning points;
            # split at the crossing, where weak coupling leaves a near-kink
            t, w = _GAUSS
            cuts = [lo] + ([self.xcross] if lo < self.xcross < hi else []) + [hi]
            tot = 0.0
            for a, b in zip(cuts[:-1], cuts[1:]):
                x = a + 0.5 * (b - a) * (1.0 - np.cos(t))
                tot += float(np.dot(w, k(x) * np.sin(t)) * 0.5 * (b - a))
            return tot
        return float(integrate.quad(k, lo, hi, limit=200, epsabs=1e-12, epsrel=1e-10)[0])

    # -- sloped (Landau-Zener type) ------------------------------------------

    def _setup_sloped(self):
        self.r0, _ = self._extremum(lambda x: self.e2(x) - self.e1(x), +1)
        r0 = self.r0
        self.e1r0, self.e2r0 = float(self.e1(r0)), float(self.e2(r0))
        ex = 0.5 * (self.e1r0 + self.e2r0)
        t1 = self._root_near(self.e1, ex, r0)
        t2 = self._root_near(self.e2, ex, r0)
        if t1 is None or t2 is None:
            raise ValueError('ZN: turning points at the crossing energy outside the limits')
        self.t10, self.t20 = t1, t2
        gap = lambda x: float(self.e2(x) - self.e1(x))
        self.dd = gap(t1) * gap(t2) / (self.e2r0 - self.e1r0) ** 2
        self.aa = math.sqrt(self.dd - 1.0) / (self.mu * (t2 - t1) ** 2 * (self.e2r0 - self.e1r0))

    def _bb_sloped(self, e):
        return 2.0 * math.sqrt(self.dd - 1.0) * (e - 0.5 * (self.e1r0 + self.e2r0)) \
            / (self.e2r0 - self.e1r0)

    def _zero_phase(self, bb):
        """NAST ``zn_zero_phase``: sigma_0, delta_0 of the sloped case."""
        aa, dd = self.aa, self.dd
        gam1 = 0.9 * math.sqrt(dd - 1.0)
        gam2 = 7.0 * math.sqrt(dd) / 16.0
        pre = math.sqrt(2.0 / aa) * PI / 4.0
        tp = math.sqrt((bb + gam1) ** 2 + gam2)
        tm = math.sqrt((bb - gam1) ** 2 + gam2)
        fp = math.sqrt(tp + (bb + gam1)) + math.sqrt(tm + (bb - gam1))
        fm = math.sqrt(tp - (bb + gam1)) + math.sqrt(tm - (bb - gam1))
        bx = bb - 0.9553
        ex = 2.2 * bx * abs(bx) ** 0.57
        g2c = 0.45 * math.sqrt(dd) / (1.0 + 1.5 * math.exp(ex)) if ex < 700.0 else 0.0
        tp2 = math.sqrt((bb + gam1) ** 2 + g2c)
        tm2 = math.sqrt((bb - gam1) ** 2 + g2c)
        fmc = math.sqrt(tp2 - (bb + gam1)) + math.sqrt(tm2 - (bb - gam1))
        bn = bb - 0.16 * bx / math.sqrt(bb ** 2 + 1.0)
        tp3 = math.sqrt((bn + gam1) ** 2 + gam2)
        tm3 = math.sqrt((bn - gam1) ** 2 + gam2)
        fpc = math.sqrt(tp3 + (bn + gam1)) + math.sqrt(tm3 + (bn - gam1))
        den = fp ** 2 + fm ** 2
        return pre * fmc / den, pre * fpc / den

    def _p_sloped(self, e, regime=None):
        aa = self.aa
        bb = self._bb_sloped(e)
        s0, d0 = self._zero_phase(bb)
        if regime is None:
            regime = 0 if e < self.e1r0 else (1 if e < self.e2r0 else 2)
        t1 = self._root_near(self.e1, e, self.r0)
        t2 = self._root_near(self.e2, e, self.r0)
        if t1 is None or t2 is None:
            return float('nan')
        a1 = self._action(self.e1, e, self.r0, t1)
        a2 = self._action(self.e2, e, self.r0, t2)
        if regime == 0:
            delta, sigma = -a1 + a2 + d0, s0
        elif regime == 1:
            sigma, delta = a1 + s0, a2 + d0
        else:
            sigma, delta = a1 - a2 + s0, d0
        if bb < 0.0:
            g2 = 3.0 * sigma * math.log(1.2 + aa) / (delta * PI) - 1.0 / aa
            g1 = 1.8 * aa ** 0.23 * math.exp(-delta)
            bt = bfunc(sigma / PI)
            if delta > 300.0:       # deep tunnelling: p -> e^(-2 delta) / B, psi -> sigma
                return 4.0 * math.sin(sigma) ** 2 * math.exp(-2.0 * delta) / bt
            ure = math.cos(sigma) * (math.sqrt(bt) * math.exp(delta)
                                     - g1 * math.sin(sigma) ** 2)
            uim = (-(g1 * math.sin(sigma) * math.cos(sigma)) ** 2 * math.exp(-2.0 * delta) / bt
                   + bt * math.exp(2.0 * delta) + 2.0 * g1 * math.cos(sigma) ** 2 - g2)
            uim = math.sin(sigma) * math.sqrt(max(uim, 0.0))
            phase = math.atan(uim / ure) if ure != 0.0 else 0.5 * PI
            p = 1.0 / (1.0 + bt * math.exp(2.0 * delta) - g2 * math.sin(sigma) ** 2)
            return 4.0 * p * (1.0 - p) * math.sin(phase) ** 2
        corr = 5.0 * aa ** 0.25 * 10.0 ** (-sigma) / (0.8 + aa ** 0.25)
        phi = stokes_phase(delta * (1.0 + corr), self.nast_cgamma)
        c = math.sqrt(2.0 / (1.0 + math.sqrt(1.0 + bb ** -2.0 * (0.4 * aa + 0.7))))
        p = math.exp(-0.25 * PI * c / math.sqrt(bb * aa))
        return 4.0 * p * (1.0 - p) * math.sin(phi + sigma) ** 2

    # -- peaked (nonadiabatic-tunnelling type) --------------------------------

    def _setup_peaked(self):
        self.rb, self.eb = self._extremum(self.e2, +1)
        self.rt, self.et = self._extremum(self.e1, -1)
        h = 0.5 * (self.rt + self.rb)
        de = self.eb - self.et
        dr = self.rb - self.rt
        self.gamma = de / float(self.e2(h) - self.e1(h))
        if abs(self.gamma - 1.0) < 1e-8:
            d2 = self._deriv2(self.e2, self.rb) - self._deriv2(self.e1, self.rt)
            self.aa = d2 / (4.0 * self.mu * de * (1.0 if self.nast else de))
        else:
            self.aa = (1.0 - self.gamma ** 2) / (self.mu * dr ** 2 * de)
        if math.sqrt(self.aa) < 1.0:
            self.warnings.append(f'a = {math.sqrt(self.aa):.3g} < 1: NAST adds a tabulated '
                                 'correction between E_t and E_b (not available, not applied)')

    def _bb_peaked(self, e):
        return 2.0 * (e - 0.5 * (self.eb + self.et)) / (self.eb - self.et)

    @staticmethod
    def _sigma_formula(aa, bb):
        """pi / (16 a |b|) (6 + 10 (1 - b^-4)^(1/2))^(1/2) / (1 + (1 - b^-4)^(1/2))."""
        t = math.sqrt(max(1.0 - 1.0 / bb ** 2, 0.0))
        t = math.sqrt(6.0 + 10.0 * t) / (1.0 + t)
        return PI * t / (16.0 * math.sqrt(abs(bb) * aa))

    def _p_peaked(self, e, regime=None):
        aa = self.aa
        bb = self._bb_peaked(e)
        if regime is None:
            regime = 0 if e < self.et else (1 if e <= self.eb else 2)
        if regime == 0:
            sigma = self._sigma_formula(aa, bb)
            x1 = self._root_near(self.e1, e, self.rt, -1)
            x2 = self._root_near(self.e1, e, self.rt, +1)
            if x1 is None or x2 is None:
                return float('nan')
            delta = self._action(self.e1, e, x1, x2)
            sc = (1.0 - 0.32 * 10.0 ** (-2.0 / aa) * math.exp(-delta)) * sigma
            t = bfunc(sc / PI) * math.exp(-2.0 * delta)
            q = 1.0 + 0.5 * math.sqrt(aa) / (1.0 + math.sqrt(aa)) * t
            return t / (q ** 2 + t)
        if regime == 1:
            h4 = 0.61 * math.sqrt(2.0 + bb)
            h3 = (math.sqrt(aa) - 3.0 * bb) * math.sqrt(1.23 + bb) / (math.sqrt(aa) + 3.0)
            h2 = 1.0 + 0.38 * (1.0 + bb) ** (1.2 - 0.4 * bb) / aa
            a13 = aa ** (1.0 / 3.0)
            w = h2 / a13 * _w_integral(bb / a13, h3 / a13, h4, math.sqrt(aa) ** (1.0 / 3.0))
            return w * w / (1.0 + w * w)
        delta = self._sigma_formula(aa, bb)
        x1 = self._root_near(self.e2, e, self.rb, -1)
        x2 = self._root_near(self.e2, e, self.rb, +1)
        if x1 is None or x2 is None:
            return float('nan')
        sigma = self._action(self.e2, e, x1, x2)
        phi = stokes_phase(delta, self.nast_cgamma)
        h1 = 0.23 * aa ** 0.25 * 40.0 ** (-sigma) / (aa ** 0.25 + 0.75)
        q = bb ** -2.0 * (0.72 - 0.62 * aa ** (1.43 / 2.0))
        p = math.exp(-0.25 * PI * math.sqrt(2.0 / (1.0 + math.sqrt(max(1.0 - q, 0.0))))
                     / math.sqrt(bb * aa))
        c2 = 4.0 * math.cos(sigma - phi - h1) ** 2
        return c2 / (c2 + p * p / (1.0 - p)) if p < 1.0 else 0.0

    # -- public -----------------------------------------------------------------

    def probability(self, energies, regimes=None):
        """P_ZN at each absolute energy (Eh) of ``energies``; ``regimes``
        (0 below, 1 between, 2 above the gap at the crossing) overrides the
        energy ranges (NAST decides them on its integer bins)."""
        e = np.atleast_1d(np.asarray(energies, dtype=float))
        f = self._p_sloped if self.kind == 'sloped' else self._p_peaked
        reg = [None] * e.size if regimes is None else list(regimes)
        return np.array([f(float(x), r) for x, r in zip(e, reg)])

    def summary(self):
        d = dict(kind=self.kind, xcross=self.xcross, a=math.sqrt(self.aa),
                 soc_cm1=self.h * AUTOCM, redmass_amu=self.mu / AMUTOAU)
        if self.kind == 'sloped':
            d.update(r0=self.r0, t1=self.t10, t2=self.t20, d2=self.dd,
                     gap_cm1=(self.e2r0 - self.e1r0) * AUTOCM)
        else:
            d.update(rt=self.rt, rb=self.rb, gamma=self.gamma,
                     gap_cm1=(self.eb - self.et) * AUTOCM)
        return d


# ---------------------------------------------------------------------------
# NAST's input conventions (&polynomials) and the workflow's linear model
# ---------------------------------------------------------------------------

def _poly(c):
    c4, c3, c2, c1, c0 = (float(v) for v in c)
    return lambda x: c4 * x ** 4 + c3 * x ** 3 + c2 * x ** 2 + c1 * x + c0


def nast_probability(hs, ls, limit_l, limit_r, soc_cm1, redmass_amu, maxn,
                     zpe_r_cm1=0.0, zpe_x_cm1=0.0, quadrature='simpson', nast=True,
                     nast_cgamma=False):
    """NAST's ``ZhN``: the ZN probability of bins i = 1..maxn (1 cm-1, the
    energy i above the origin plus ZPE_R - ZPE_X), for the quartic diabatic
    potentials ``hs`` = (hs4, ..., hs0), ``ls`` along r in [limitL, limitR].
    The origin (NAST ``set_origin``) is the limit where the second-lowest of
    the four end-point energies lies; energies count from the upper
    adiabatic state there (sloped) or the lower (peaked).  Returns (P with
    P[0] unused, the :class:`ZNModel`)."""
    va, vb = _poly(hs), _poly(ls)
    m = ZNModel(va, vb, soc_cm1, redmass_amu, (limit_l, limit_r), quadrature=quadrature,
                nast=nast, nast_cgamma=nast_cgamma)
    ends = [(float(va(limit_l)), limit_l), (float(vb(limit_l)), limit_l),
            (float(va(limit_r)), limit_r), (float(vb(limit_r)), limit_r)]
    origin = sorted(ends, key=lambda t: -t[0])[2][1]
    i = np.arange(1, maxn + 1)
    en = i / AUTOCM + (zpe_r_cm1 - zpe_x_cm1) / AUTOCM
    j = np.rint(en * AUTOCM).astype(int)
    if m.kind == 'sloped':
        e0 = float(m.e2(origin))
        lo = math.ceil((m.e1r0 - e0) * AUTOCM)
        hi = math.ceil((m.e2r0 - e0) * AUTOCM)
        reg = np.where(j < lo, 0, np.where(j < hi, 1, 2))
    else:
        e0 = float(m.e1(origin))
        lo = math.ceil((m.et - e0) * AUTOCM)
        hi = math.ceil((m.eb - e0) * AUTOCM)
        reg = np.where(i < lo, 0, np.where(i <= hi, 1, 2))
    p = np.zeros(maxn + 1)
    p[1:] = m.probability(e0 + en, reg)
    m.origin, m.bins = origin, (lo, hi)
    return p, m


def slopes(grad, gradmean, kind):
    """The diabatic slopes (F_a, F_b), F_a - F_b = |dg| > 0, |F_a F_b| =
    gbar^2, from a crossing's |dg|, gbar and kind ('peaked': opposite
    signs)."""
    g, gm = float(grad), float(gradmean)
    if kind == 'peaked':
        disc = g * g - 4.0 * gm * gm
        if disc < -1e-12 * g * g:
            raise ValueError(f'|dg| {g} < 2 gbar {2 * gm}: not a peaked crossing')
        fa = 0.5 * (g + math.sqrt(max(disc, 0.0)))
    else:
        fa = 0.5 * (g + math.sqrt(g * g + 4.0 * gm * gm))
    return fa, fa - g


def linear_model(grad, gradmean, kind, soc_cm1, redmass_amu, e_range_cm1,
                 quadrature='quad'):
    """The ZN model of the MECP's local linear diabatic potentials, E_X = 0
    at r = 0, along the mass-weighted gradient-difference direction (the
    model behind NAST's Landau-Zener and weak-coupling formulas), with
    limits wide enough for turning points at energies (relative to E_X)
    within ``e_range_cm1`` = (lowest, highest)."""
    fa, fb = slopes(grad, gradmean, kind)
    emax = max(abs(float(e_range_cm1[0])), abs(float(e_range_cm1[1])), 10.0 * abs(soc_cm1)) \
        / AUTOCM
    xl = 2.0 * emax / min(abs(fa), abs(fb)) + 1.0
    h2 = (abs(soc_cm1) / AUTOCM) ** 2

    def levels(e):
        # (fa x - e)(fb x - e) = H^2: fa fb x^2 - e (fa + fb) x + e^2 - H^2 = 0
        a, b, c = fa * fb, -e * (fa + fb), e * e - h2
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return []
        q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
        return [q / a, c / q] if q != 0.0 else [0.0]
    return ZNModel(lambda x: fa * x, lambda x: fb * x, soc_cm1, redmass_amu, (-xl, xl),
                   quadrature=quadrature, ngrid=20001, levels=levels)


def zn_probability(cr, kind, nbins, estep=1.0, emin_cm1=None, quadrature='gauss'):
    """Per bin (index 0 unused) the ZN probability of the linear model at
    the crossing ``cr`` (:class:`kinetics.Crossing`, energies on the
    workflow's grid: bin i at i*estep above the reactant's zero-point
    level, E - E_X = i*estep - threshold).  Bins more than ``emin_cm1``
    below the threshold (default: all) are evaluated too -- the tunnelling
    probability decays there as exp(-2 delta)."""
    p = np.zeros(nbins + 1)
    if cr.soc_cm1 == 0.0:
        return p, None
    thr = cr.threshold_cm1
    rel = np.arange(1, nbins + 1) * estep - thr
    m = linear_model(cr.grad, cr.gradmean, kind, cr.soc_cm1, cr.redmass_amu,
                     (rel.min(), rel.max()), quadrature=quadrature)
    use = np.ones(nbins, bool) if emin_cm1 is None else rel >= -abs(emin_cm1)
    vals = m.probability(rel[use] / AUTOCM)
    vals[~np.isfinite(vals)] = 0.0
    p[1:][use] = np.clip(vals, 0.0, 1.0)
    return p, m


# ---------------------------------------------------------------------------
# reference: the sloped linear model solved numerically
# ---------------------------------------------------------------------------

def _inv2(m):
    a, b, c, d = m[0][0], m[0][1], m[1][0], m[1][1]
    det = a * d - b * c
    return ((d / det, -b / det), (-c / det, a / det))


def _mul2(x, y):
    return ((x[0][0] * y[0][0] + x[0][1] * y[1][0], x[0][0] * y[0][1] + x[0][1] * y[1][1]),
            (x[1][0] * y[0][0] + x[1][1] * y[1][0], x[1][0] * y[0][1] + x[1][1] * y[1][1]))


def coupled_channel_sloped(grad, gradmean, soc_cm1, redmass_amu, e_cm1, ppw=80,
                           reach=1000.0):
    """The exact double-passage spin-flip probability of the sloped linear
    model (:func:`linear_model`), E - E_X = ``e_cm1`` (cm-1, scalar or
    array), by the coupled-channel equations: renormalized Numerov
    (``ppw`` points per shortest wavelength) from deep in the region both
    diabats close, to where the adiabatic states have separated
    (``reach`` H / |dg| beyond the outer turning point), matched there to
    flux-normalized WKB waves on the adiabatic states.  P = |S_12|^2.  A
    reference for :class:`ZNModel` (whose sloped-case formulas below the
    crossing are only approximate, see docs/SPIN_CROSSING_PLAN.md); about
    0.1-1 s per energy."""
    fa, fb = slopes(grad, gradmean, 'sloped')
    if fa < 0:                         # make both slopes positive (mirror r)
        fa, fb = -fb, -fa
    mu = redmass_amu * AMUTOAU
    h = abs(soc_cm1) / AUTOCM
    out = []
    for ec in np.atleast_1d(np.asarray(e_cm1, float)):
        e = ec / AUTOCM
        xr = max(e / fa, e / fb) + 6.0 * (2.0 * mu * fb) ** (-1.0 / 3.0) + 0.05
        xl = min(e / fa, e / fb) - max(reach * h / (fa - fb), 3.0)
        kmax = math.sqrt(2.0 * mu * (e - min(fa * xl, fb * xl)))
        n = int((xr - xl) / (2.0 * PI / kmax / ppw)) + 2
        xs = np.linspace(xr, xl, n)    # right (closed) -> left (open)
        st = xs[0] - xs[1]
        c = st * st / 12.0             # Numerov: T = (h^2/12) W, psi'' = W psi
        w11 = 2.0 * mu * (fa * xs - e) * c
        w22 = 2.0 * mu * (fb * xs - e) * c
        w12 = 2.0 * mu * h * c
        rinv = ((0.0, 0.0), (0.0, 0.0))
        for i in range(1, n - 1):
            u = _inv2(((1.0 - w11[i], -w12), (-w12, 1.0 - w22[i])))
            r = ((12.0 * u[0][0] - 10.0 - rinv[0][0], 12.0 * u[0][1] - rinv[0][1]),
                 (12.0 * u[1][0] - rinv[1][0], 12.0 * u[1][1] - 10.0 - rinv[1][1]))
            rinv = _inv2(r)
        r = np.array(r)                # F_{n-1} F_{n-2}^{-1}, F = (1 - T) psi
        tm = [np.array([[1.0 - w11[j], -w12], [-w12, 1.0 - w22[j]]]) for j in (n - 2, n - 1)]
        vec, kk = [], []
        for x in xs[n - 2:]:
            ev, cv = np.linalg.eigh(np.array([[fa * x, h], [h, fb * x]]))
            if vec and np.dot(vec[-1][:, 0], cv[:, 0]) < 0:
                cv[:, 0] *= -1
            if vec and np.dot(vec[-1][:, 1], cv[:, 1]) < 0:
                cv[:, 1] *= -1
            vec.append(cv)
            kk.append(np.sqrt(2.0 * mu * (e - ev)))
        ph = 0.5 * (kk[0] + kk[1]) * (xs[n - 1] - xs[n - 2])
        plus = [np.diag(kk[0] ** -0.5).astype(complex), np.diag(kk[1] ** -0.5 * np.exp(1j * ph))]
        minus = [plus[0], np.diag(kk[1] ** -0.5 * np.exp(-1j * ph))]
        a = tm[1] @ vec[1] @ plus[1] - r @ tm[0] @ vec[0] @ plus[0]
        b = tm[1] @ vec[1] @ minus[1] - r @ tm[0] @ vec[0] @ minus[0]
        s = -np.linalg.solve(a, b)
        out.append(abs(s[0, 1]) ** 2)
    return np.array(out)
