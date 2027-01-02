"""Wavefunction, two-spin and nitrogen-labeled semiquinone ESEEM checks."""
import numpy as np

from benchmarks.aniso_hyperfine_epr import GN
from electrolites import aniso_endor as end, aniso_eseem as es, aniso_hyperfine_epr as hf

QB_MW = 9688.
QB_FIELD = .3454
# Fig. 5A and 5B, https://pmc.ncbi.nlm.nih.gov/articles/PMC2929005/
QB_AXIAL = ([2.45, 2.45, 1.4], [.45, .45, 1.05])
QB_RHOMBIC = ([1.7, 2.1, 2.5], [.4, .525, 1.025])
QB_OBSERVED = ([2.53, .49], [1.83, 1.16])
ISOTOPES = {i: hf.KramersSite(.5, GN[1 if i else 15]) for i in range(3)}


def amidogen():
    """Minimal CAS(5,4) example for the hyperfine and g matrices."""
    from pyscf import gto, scf
    from electrolites.cas_magnetic import CASReference

    mol = gto.M(atom='N 0 0 0; H .84 0 .56; H -.84 0 .56', basis='6-31g', spin=1, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-11)
    if not mf.converged:
        raise ArithmeticError('ROHF did not converge')
    return CASReference(mf, 4, 5, {.5: 3, 1.5: 1}).interaction('cas')


def radical(system):
    field = np.array([.7, -.8, 1.])
    field *= .34/np.linalg.norm(field)
    s = end.Spectrometer(system, field, 9539., 6., microwave_axis=[.8, .7, 0.])
    t = .001*np.arange(128)
    echo = es.hyscore(s, t, t, tau_us=.023, pi2_us=.006)
    return s, echo


def pair(a, b=7.):
    """Sz(A Iz + B Ix) and isotropic Zeeman terms."""
    proton = hf.Nucleus(.5, GN[1], [[0., 0., 0.], [0., 0., 0.], [b, 0., a]])
    field = .35
    sys = hf.from_tensors(.5, [proton], g=2.)
    s = end.Spectrometer(sys, [0., 0., field], 2*end.MUB_MHZ_T*field, 6.)
    z = GN[1]*end.MUB_MHZ_T*hf.MU_N_OVER_MU_B*field
    f, g = np.hypot(z+np.array([a/2, -a/2]), b/2)
    return s, f, g, (b*z/(f*g))**2


def pair_formula(a, t, tau):
    """The in-phase components for ideal pulses without relaxation."""
    _, f, g, k = pair(a)

    def wave(freq, delay):
        return np.sin(np.pi*freq*delay)**2

    hahn = 1-2*k*wave(g, t)*wave(f, t)
    stim = 1-k*(wave(g, tau)*wave(f, t+tau)+wave(f, tau)*wave(g, t+tau))
    return hahn, stim


def semiquinone(a, *, dt=.020, order=23, azimuths=2):
    """Independent powder component for one 15N, 256 by 256 samples."""
    g = QB_MW/(QB_FIELD*end.MUB_MHZ_T)
    system = hf.from_tensors(.5, [hf.Nucleus(.5, GN[15], a)], g=g)
    t = np.arange(256)*dt
    return es.powder(system, QB_FIELD, QB_MW, 70., es.hyscore, order=order,
                     azimuths=azimuths, t1_us=t, t2_us=t, tau_us=.136, pi2_us=.016)


def peak(trace, *, sign=1, padding=4):
    """Maximum in the sector sign*f1 > f2 > 0, excluding axis ridges."""
    data = trace.spectrum(padding=padding, window='hamming')
    f, g = data.frequency_mhz
    z = abs(data.amplitude)
    z[(sign*f[:, None] <= g[None, :]) | (g[None, :] < .12)] = 0.
    i, j = np.unravel_index(z.argmax(), z.shape)
    return np.array([f[i], g[j]]), z[i, j]/abs(trace.reference)


def report():
    r = amidogen()
    spec, trace = radical(hf.from_kramers(r, ISOTOPES))
    print('15NH2 doublet gap cm^-1', r.levels_cm[2], 'overlap', spec.band_overlap)
    print('intraband bandwidth MHz', trace.bandwidth_mhz, 'normalized echo at 43,75 ns',
          trace.normalized[43, 75])
    for a in (4., 40.):
        s, f, g, k = pair(a)
        t = .01*np.arange(256)
        tau = .042
        x, y = pair_formula(a, t, tau)
        two = es.hahn(s, t)
        three = es.stimulated(s, t, tau_us=tau)
        four = es.hyscore(s, t, t, tau_us=tau)
        print('pair', a, f, g, k, 'max errors', np.max(abs(two.normalized.real-x)),
              np.max(abs(three.normalized.real-y)))
        print('signed peaks', peak(four), peak(four, sign=-1))
    for shape, tensors in [('rhombic', QB_RHOMBIC), ('axial', QB_AXIAL)]:
        for index, a in enumerate(tensors):
            for dt in (.020, .032):
                for order, pol in [(11, 1), (23, 2), (35, 4)]:
                    trace = semiquinone(a, order=order, dt=dt, azimuths=pol)
                    pos, amp = peak(trace)
                    print(shape, index+1, dt, order, pol, 'MHz', pos, 'delta',
                          pos-QB_OBSERVED[index], 'amplitude', amp)


if __name__ == '__main__':
    report()
