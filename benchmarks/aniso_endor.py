"""Pulsed ENDOR checks for Si:P, blind spots and native NH2 tensors."""
import json

import numpy as np
from scipy.optimize import brentq

from benchmarks import aniso_hyperfine_epr as native
from electrolites import aniso_endor as end, aniso_hyperfine_epr as hf

Z = np.array([0., 0., 1.])
GN_H = native.GN[1]
SI_FIELD = .3442
SI_G = 1.9985
SI_GAMMA = 17.23
SI_A = 117.53


def phosphorus():
    """Donor electron and 31P. Frequencies in MHz."""
    gn = SI_GAMMA/(end.MUB_MHZ_T*hf.MU_N_OVER_MU_B)
    p = hf.Nucleus(.5, gn, SI_A)
    return hf.from_tensors(.5, [p], g=SI_G)


def breit_rabi():
    # Exact energies for S=I=1/2 in order |mixed ->, |-->, |mixed +>, |++>.
    x, y = end.MUB_MHZ_T*SI_G*SI_FIELD, SI_GAMMA*SI_FIELD
    delta = SI_A*SI_A/(2*(np.hypot(x+y, SI_A)+x+y))
    return np.array([SI_A/2+y+delta, SI_A/2-y-delta]), x+SI_A/2+delta


def phosphorus_spectrum(steps=32, pulse=13.):
    freq, carrier = breit_rabi()
    s = end.Spectrometer(phosphorus(), SI_FIELD*Z, carrier, 4.5)
    b1 = s.rf_pi_t(2, 3, pulse)
    x = freq[1]+np.linspace(-.12, .12, 241)
    r = s.davies(x, tau_us=.3, rf_us=pulse, rf_b1_t=b1, prep_us=.12, echo_pi_us=.06, steps=steps)
    return s, r


def width(result):
    """FWHM of the connected lobe about the strongest grid point."""
    y = result.contrast
    x = result.rf_mhz
    peak = np.argmax(y)
    left = np.flatnonzero(y[:peak] < .5*y[peak])[-1]
    right = peak+np.flatnonzero(y[peak:] < .5*y[peak])[0]

    def half(i, j):
        return x[i]+(.5*y[peak]-y[i])*(x[j]-x[i])/(y[j]-y[i])

    return half(right-1, right)-half(left, left+1)


def weak(a=2., field=.35):
    """Purely secular hyperfine coupling, one proton."""
    sys = hf.from_tensors(.5, [hf.Nucleus(.5, GN_H, [0., 0., a])], g=2.)
    return end.Spectrometer(sys, field*Z, 2*end.MUB_MHZ_T*field, 6., rf_drive=sys.nuclear[0])


def suppression(tau):
    spec = weak()
    rf = spec.energies_mhz[1]-spec.energies_mhz[0]
    return spec.mims(rf, tau_us=tau, rf_us=10., rf_b1_t=spec.rf_pi_t(0, 1, 10.)).contrast[0]


def nh2(tag='nh2', steps=32):
    """One excitation addressed using archived ORCA electron and nuclear tensors."""
    system = native.system(json.loads(native.DATA.read_text())[tag])
    b = .34*Z
    s = end.Spectrometer(system, b, 9510., 6.)
    # Select the strongest microwave connection from the lowest state.
    upper = s.band_size+np.argmax(abs(s.mw_interband_mhz_t[:, 0]))
    carrier = s.energies_mhz[upper]-s.energies_mhz[0]
    s = end.Spectrometer(system, b, carrier, 6.)
    # Pick the strongest RF coupling from that upper state.
    rf = abs(s.rf_operator_mhz_t[upper, s.band_size:]).copy()
    rf[upper-s.band_size] = 0.
    other = s.band_size+np.argmax(rf)
    f = abs(s.energies_mhz[other]-s.energies_mhz[upper])
    b1 = s.rf_pi_t(other, upper, 8.)
    r = s.davies([f-.12, f, f+.12], tau_us=.4, rf_us=8., rf_b1_t=b1,
                 prep_us=.12, echo_pi_us=.1, steps=steps)
    return s, r


def report():
    freqs, carrier = breit_rabi()
    print('Si:P exact RF and MW', freqs, carrier)
    pulse_width = brentq(lambda x: np.sin(np.pi*np.hypot(1., x)/2)**2/(1+x*x)-.5, 0., 1.5)
    print('isolated rectangular pi pulse FWHM', pulse_width/13.)
    for steps in (16, 32, 64):
        s, r = phosphorus_spectrum(steps)
        i = r.contrast.argmax()
        print('Si:P', steps, 'B1', s.rf_pi_t(2, 3, 13.), 'peak', r.rf_mhz[i],
              r.contrast[i], 'FWHM', width(r))
    for tau in (0., .125, .25, .375, .5, .75):
        print('Mims tau, numeric, ideal', tau, suppression(tau), np.sin(2*np.pi*tau)**2)
    for name in ('nh2', 'nh2-manual'):
        for steps in (32, 64, 128):
            s, r = nh2(name, steps)
            print(name, steps, 'overlap', s.band_overlap, 'MW', s.microwave_mhz,
                  'RF', r.rf_mhz, 'contrast', r.contrast)


if __name__ == '__main__':
    report()
