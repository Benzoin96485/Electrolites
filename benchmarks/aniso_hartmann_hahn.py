"""Check spin-lock exchange, repeated resets and the London et al. contours."""
import argparse
from pathlib import Path
import re
import zlib

import numpy as np
from scipy.optimize import minimize_scalar

from benchmarks.aniso_odmr import RATES, Triplet, hf, Z, MUB_MHZ_T, MU_N_MHZ_T
from electrolites import aniso
from electrolites.aniso_hartmann_hahn import HartmannHahn, OpticalReset
from electrolites.aniso_odmr import ODMR
from electrolites.aniso_pulsed_odmr import PulsedODMR, _Carrier
from electrolites.aniso_spin_lock import coherent


BARE = 5.76
FIELD = .5375
NOMINAL = 5.88
GAP = .188


def vector(magnitude, angle_deg, bare=BARE):
    """A in MHz for H = -bare*Iz + Sz A.I, angle relative to bare*z + A/2."""
    theta = np.deg2rad(angle_deg)
    x, z = magnitude*np.sin(theta), magnitude*np.cos(theta)
    sine = x/(2.*bare)
    cosine = np.sqrt(1.-sine**2)
    return np.array([cosine*x+sine*z, 0., -sine*x+cosine*z])


def london(a, bare=BARE, *, readout=False):
    """Use the reported bare line as nuclear frequency, independent of g tables."""
    gn = bare/(MU_N_MHZ_T*FIELD)
    site = hf.Nucleus(.5, gn, np.outer(Z, a))
    ground = Triplet([0., 0., 2870./hf.MHZ_PER_CM], 28030./MUB_MHZ_T, (site,))
    optical = None
    if readout:
        es = Triplet([0., 0., 1420./hf.MHZ_PER_CM], 28030./MUB_MHZ_T,
                     (hf.Nucleus(.5, gn, 0.),))
        model = ODMR(ground, es, RATES, FIELD*Z, nuclear_reset_per_us=.05)
        optical = (OpticalReset(model, 20., (0., .3), 1., 1.) if readout == 'finite'
                   else PulsedODMR(model, 20., (0., .3)))
        if readout == 'study':
            return optical
    return HartmannHahn(ground, FIELD*Z, readout=optical)


def _images(pdf, page):
    """Extract indexed images, including pixels under labels and overlays."""
    from pypdf import PdfReader

    raw = PdfReader(pdf).pages[page-1].get_contents().get_data()
    pattern = rb'/W (\d+)\s+/H (\d+)\s+/BPC 8\s+/F/Fl\s+ID '
    planes = []
    for m in re.finditer(pattern, raw):
        nx, ny = map(int, m.groups())
        data = np.frombuffer(zlib.decompress(raw[m.end():]), np.uint8)
        planes.append(data.reshape(ny, nx))
    if [a.shape for a in planes[::2]] != [(13, 98), (13, 34)]:
        raise ValueError('expected the original London et al. Fig. 2 indexed planes')
    return planes[0], planes[2], raw


def _radius(x, y, bare, factor):
    # x is the measured flip-flop frequency and y the optimal Rabi setting.
    # factor=1 labels |A|/2 with x=A_perp/2. factor=2 labels |A|/4
    # with x=A_perp/4 while retaining the A/2 shift in the mean block.
    return np.hypot(x, (y-np.sqrt(bare**2-(factor*x)**2))/factor)


def contours(raw):
    """Fit the six blue labels in the preprint before and after clipping."""
    paths = raw.split(b'0.882813 0.769531 0 0 K')[1].split(b'0 0 0 1 K')[0]
    starts = re.findall(rb'([\d.]+) -([\d.]+) m\n[\d.]+ -[\d.]+ l\n', paths)
    if len(starts) != 981:
        raise ValueError('unexpected contour paths')
    px, py = np.array(starts, float).T
    x = .5*(px-1029.07)/(2801.94-1029.07)
    y = 5.6+.4*(py-4570.42)/(5153.36-4570.42)
    visible = (px >= 1029.07) & (px <= 2801.94) & (py >= 4570.42) & (py <= 5226.45)
    rows = [x, y, visible]
    for use in [np.ones_like(visible), visible]:
        for factor in (1., 2.):
            def cost(bare):
                trial = _radius(x[use], y[use], bare, factor)
                label = np.clip(np.rint(20.*trial), 2., 7.)/20.
                return np.sqrt(np.mean((trial-label)**2))

            # The nearest-label objective is piecewise smooth. First find
            # a global grid minimum and then refine only its neighborhood.
            grid = np.linspace(5.6, 6., 4001)
            b = grid[np.argmin([cost(f) for f in grid])]
            fit = minimize_scalar(cost, bounds=(b-.0002, b+.0002), method='bounded',
                                  options=dict(xatol=1.e-10))
            print('Fig. 2d vertices / factor / fitted bare MHz / label RMS kHz',
                  use.sum(), factor, fit.x, 1000.*fit.fun)
            rows.append(_radius(x, y, fit.x, factor))
    print('red guide MHz', 5.6+.4*(4788.8-4570.42)/(5153.36-4570.42))
    return np.stack(rows)


def acquisition(preprint, accepted):
    colors, fourier, raw = _images(preprint, 3)
    if accepted:
        other, transform, _ = _images(accepted, 4)
        np.testing.assert_array_equal(colors, other)
        np.testing.assert_array_equal(fourier, transform)
        print('APS and preprint agree for both planes')
    # Coordinates from the PDF image transforms and labeled tick marks.
    dt = 1546.53/98.*25./(1530.68)
    t = np.arange(98)*dt
    rabi = 5.6+((6407.22-(np.arange(13)+.5)*566.24/13.)/.998019-5894.05)*.4/(6360.51-5894.05)
    f = .5*((942.9+(np.arange(34)+.5)*1720.2/34.)/.941367-1029.07)/(2801.94-1029.07)
    frabi = 5.6+((4835.9+(12.5-np.arange(13))*752.2/13.)/1.05863-4570.42)*.4/(5153.36-4570.42)
    # Time panel colorbar runs from 0 to 0.4. Pixel amplitudes are limited
    # to the plotting range. The Fourier panel has no amplitude calibration.
    p = colors*.4/63.
    freq = np.linspace(.001, .5/dt, 3001)
    ft = abs((p-p.mean(axis=1, keepdims=True)) @ np.exp(-2j*np.pi*t[:, None]*freq))*2/len(t)
    i = np.argmin(abs(rabi-NOMINAL))
    peak = ft[i].argmax()
    print('Fig. 2c time step, nearest lock MHz, frequency MHz, peak-to-peak',
          dt, rabi[i], freq[peak], np.ptp(p[i]))
    for j in [i, np.argmin(abs(frabi-NOMINAL))]:
        print('Fig. 2d row, lock MHz, saturated frequency pixels MHz',
              j, frabi[j], f[fourier[j] == 63])
    # The panels have different y transforms. Compare equal row numbers
    # and one-row shifts on a fixed set of interior rows.
    freq_probe = abs((p-p.mean(axis=1, keepdims=True)) @ np.exp(-2j*np.pi*t[:, None]*f))
    use = np.arange(2, 11)
    for lo, hi in [(.0, .5), (.15, .25)]:
        bins = (f >= lo) & (f <= hi)
        candidate = freq_probe[use][:, bins].ravel()
        corrs = [np.corrcoef(candidate, fourier[use+shift][:, bins].ravel())[0, 1]
                 for shift in (-1, 0, 1)]
        print('row registration', lo, hi, 'MHz correlations (-1,0,+1)', *corrs)
    print('Fig. 2c near-bath peak MHz', freq[ft[np.argmin(abs(rabi-BARE))].argmax()])
    controls = {}
    for factor in (1, 2):
        model = london(vector(.44*factor, 56.))
        obs = model.run(t, rabi[i])
        signal = obs.bright[:, 0]
        print('magnitude scale', factor, 'time-row correlation', np.corrcoef(signal, p[i])[0, 1])
        controls[f'time_{factor}'] = signal
    return dict(time=t, rabi=rabi, frequency=freq, amplitudes=ft, colors=colors,
                fourier=fourier, plotted_freq=f, plotted_rabi=frabi, unwindowed=freq_probe,
                contours=contours(raw), **controls)


def laboratory(study, carrier, peak, t, axis, repeats, keep, steps, *, diagonal=False):
    """Direct lab-frame cosine lock and explicit per-shot density updates.

    Ideal Y rotations, + shots, z optical axis, x microwave polarization
    and the branch connected to m_s = -1, as in both benchmarks.
    """
    h, x = study.h_mhz, study._drive[0]
    n = len(h)//3
    e, v = np.linalg.eigh(np.trace(h.reshape(3, n, 3, n), axis1=1, axis2=3)/n)
    # Fix the electronic phase by a positive real on-resonance drive.
    i, j, k = np.argmax(abs(v), axis=1)[[1, 2, 0]]
    basis = np.kron(v[:, [i, j, k]], np.eye(n))
    phase = np.angle((basis.conj().T @ x @ basis)[0, n])
    basis[:, n:2*n] *= np.exp(-1j*phase)
    if diagonal:
        # Remove static inter-branch couplings only. Leave both microwave
        # sidebands, the spectator transition and optical gate unchanged.
        mask = np.kron(np.eye(3), np.ones((n, n)))
        h = basis @ (mask*(basis.conj().T @ h @ basis)) @ basis.conj().T
    gate = (basis.conj().T @ study.gate @ basis).reshape(3, n, 3, n)
    c = np.sqrt(.5)
    rotate = np.kron([[c, -c, 0.], [c, c, 0.], [0., 0., 1.]], np.eye(n))
    elapsed = carrier*t
    frame = np.exp(2j*np.pi*np.sign(e[j]-e[i])*elapsed)
    proj = np.einsum('i,ijk->jk', axis, aniso._spin((n-1)/2.))*2./(n-1)
    result = []
    for field in peak:
        lab = _Carrier(h, field*x, carrier, steps)
        u = lab.pulse(np.zeros(1), np.array([elapsed]), np)[0]
        lock = basis.conj().T @ u @ basis
        lock[n:2*n] *= frame
        cycle = rotate @ lock @ rotate
        rho = np.eye(n)/n
        for _ in range(repeats):
            joint = cycle[:, :n] @ rho @ cycle[:, :n].conj().T
            blocks = [joint[a*n:a*n+n, a*n:a*n+n] for a in range(3)]
            rho = keep*sum(blocks)+(1.-keep)*np.eye(n)/n
            rho /= np.trace(rho)
        counts = sum(np.trace(gate[a, :, a, :] @ block) for a, block in enumerate(blocks))
        result.append([np.trace(proj @ rho), np.trace(blocks[0]), counts, np.trace(blocks[2])])
    return np.array(result).real.T


def controls(backend):
    for factor in (1., 2.):
        parallel = NOMINAL-np.sqrt(BARE**2-(factor*GAP)**2)
        print('inverse factor, label kHz, acute angle', factor,
              1000.*_radius(GAP, NOMINAL, BARE, factor),
              np.rad2deg(np.arctan2(factor*GAP, parallel)))
    result = {}
    for factor in (1, 2):
        m = london(vector(.44*factor, 56.))
        pair, = m.crossings()
        print('scale, mean splitting, matrix element, gap', factor, pair.frequency_mhz,
              pair.gap_mhz/2., pair.gap_mhz)
        t = np.linspace(0., 25., 101)
        drive = np.linspace(5.58, 6.04, 47)
        tau, rabi = (a.ravel() for a in np.meshgrid(t, drive))
        signal = m.run(tau, rabi, backend=backend).bright[:, 0]
        two = .5*coherent(tau, rabi, pair.frequency_mhz, pair.gap_mhz)
        print('RMS deviation from isolated crossing', np.mean((two-signal)**2)**.5)
        result[f'scan_{factor}'] = np.stack([tau, rabi, signal, two])

    m = london(vector(.44, 56.), readout=True)
    counts = np.array([1, 2, 3, 5, 10, 50, 500, 1000000])
    for word in ['+', '-', '+-', '-+', '++-']:
        obs = m.run(2.66, NOMINAL, sequence=word, cycles=counts, backend=backend)
        print('word, bright first / last, final Pz', word, obs.bright[0],
              obs.bright[-1], obs.after.polarization[-1])
        result[f'word_{word}'] = np.column_stack([counts, obs.bright, obs.photons,
                                                  obs.before.vector, obs.after.vector])
    for pulse in [None, 15., 40.]:
        obs = m.run(2.66, NOMINAL, sequence='+-', cycles=500, pulse_mhz=pulse,
                    retention=.97, wait_us=.73, backend=backend)
        print('pulse rate, alternating bright, photons', pulse, obs.bright[0], obs.photons[0])
        result[f'pulse_{pulse}'] = np.stack([obs.bright, obs.photons])
    finite = london(vector(.44, 56.), readout='finite')
    for word in ['+', '+-']:
        out = finite.run(2.66, NOMINAL, sequence=word, cycles=counts, backend=backend)
        print('finite reset', word, 'final bright, Pz, photons, pre-reset bright',
              out.bright[-1], out.after.polarization[-1], out.photons[-1], out.reset_bright[-1])
        result[f'optical_{word}'] = np.column_stack([counts, out.bright, out.photons,
                                                    out.reset_bright, out.after.vector])
    model = london(vector(.44, 56.), readout='study')
    lab_rabi = np.linspace(5.6, 6.1, 21)
    check = m.run(2.66, lab_rabi, cycles=16, backend=backend)
    ideal = np.stack([check.after.polarization, check.bright[:, 0], check.photons[:, 0]])
    for steps in (32, 64):
        lab = laboratory(model, m.carrier_mhz, lab_rabi/m.rabi_mhz_t, 2.66, Z, 16, 1., steps)
        full = m.run(2.66, lab_rabi, cycles=16, lab_steps=steps, backend=backend)
        prediction = np.stack([full.after.polarization, full.bright[:, 0], full.photons[:, 0],
                               full.spectator[:, 0]])
        np.testing.assert_allclose(prediction, lab, rtol=0., atol=3.e-8)
        result[f'lab_{steps}'] = np.vstack([lab_rabi, ideal, lab])
        print('London lab steps, max deltas P, bright, photons, spectator', steps,
              *np.max(abs(ideal-lab[:3]), axis=1), lab[3].max())
    return result


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, triplet

    ref, calc = nh_tensors()
    field = .5*np.array([.4, 0., np.sqrt(.84)])
    es = triplet(1420., nuclei=(hf.Nucleus(1., .403761, 0.),))
    scan = np.linspace(25., 60., 141)
    rows = [scan]
    finite_rows, lab_rows, complete, controls = [], [], [], []
    for idx, gs in enumerate((ref, calc)):
        om = ODMR(gs, es, RATES, field, nuclear_reset_per_us=.05)
        s = PulsedODMR(om, 20., (0., .3))
        lock = HartmannHahn(gs, field, readout=s)
        if not idx:
            carrier = lock.carrier_mhz
            peak = scan/lock.rabi_mhz_t
        # Both calculations use the same microwave field and carrier.
        inputs = dict(cycles=16, detuning_mhz=lock.branch_sign*(lock.carrier_mhz-carrier),
                      backend=backend)
        obs = lock.run(.5, peak*lock.rabi_mhz_t, retention=.97, **inputs)
        z = obs.after.polarization
        print('NH carrier, slope, minimum overlap, secular indicator, spectator detuning',
              lock.carrier_mhz, lock.rabi_mhz_t, min(lock.branch_overlap), lock.omitted_ratio,
              lock.spectator_detuning_mhz)
        print('NH most polarized nominal MHz, polarization and photons',
              scan[abs(z).argmax()], z[abs(z).argmax()], obs.photons[abs(z).argmax(), 0])
        rows.extend([z, obs.bright[:, 0], obs.photons[:, 0]])
        coarse = None
        for steps in (64, 128, 256):
            full = lock.run(.5, peak*lock.rabi_mhz_t, retention=.97, lab_steps=steps, **inputs)
            lab = np.stack([full.after.polarization, full.bright[:, 0], full.photons[:, 0],
                            full.spectator[:, 0]])
            if steps == 64:
                direct = laboratory(s, carrier, peak, .5, field/.5, 16, .97, steps)
                print('NH direct lab residual', np.max(abs(lab-direct)))
                np.testing.assert_allclose(lab, direct, rtol=0., atol=1.e-7)
            print('NH lab steps, peak MHz, P, max deltas P, bright, photons, spectator',
                  steps, scan[abs(lab[0]).argmax()], lab[0, abs(lab[0]).argmax()],
                  *np.max(abs(np.array(rows[-3:])-lab[:3]), axis=1), lab[3].max())
            if coarse is not None:
                print('NH lab doubling max deltas', *np.max(abs(lab-coarse), axis=1))
            coarse = lab
        lab_rows.extend(lab)
        control = laboratory(s, carrier, peak, .5, field/.5, 16, .97, 128, diagonal=True)
        print('NH static diagonal peak MHz, P, max P deltas vs secular and full',
              scan[abs(control[0]).argmax()], control[0, abs(control[0]).argmax()],
              max(abs(z-control[0])), max(abs(lab[0]-control[0])))
        controls.extend(control)
        reset = OpticalReset(om, 20., (0., .3), 1., 1.)
        finite = HartmannHahn(gs, field, readout=reset)
        out = finite.run(.5, peak*lock.rabi_mhz_t, **inputs)
        p = out.after.polarization
        print('NH optical peak MHz, P, min / max bright before reinitialization',
              scan[abs(p).argmax()], p[abs(p).argmax()], out.reset_bright.min(),
              out.reset_bright.max())
        finite_rows.extend([p, out.bright[:, 0], out.photons[:, 0], out.reset_bright[:, 0]])
        out = finite.run(.5, peak*lock.rabi_mhz_t, lab_steps=128, **inputs)
        p = out.after.polarization
        print('NH optical lab peak MHz, P, min / max bright before reinitialization',
              scan[abs(p).argmax()], p[abs(p).argmax()], out.reset_bright.min(),
              out.reset_bright.max())
        complete.extend([p, out.bright[:, 0], out.photons[:, 0], out.reset_bright[:, 0]])
    print('NH max deltas P, bright, photons', *np.max(abs(np.array(rows[1:4])-rows[4:]), axis=1))
    print('NH optical max deltas P, bright, photons, pre-reset bright',
          *np.max(abs(np.array(finite_rows[:4])-finite_rows[4:]), axis=1))
    print('NH lab max deltas between tensor sets',
          *np.max(abs(np.array(lab_rows[:4])-lab_rows[4:]), axis=1))
    print('NH optical lab max deltas between tensor sets',
          *np.max(abs(np.array(complete[:4])-complete[4:]), axis=1))
    return np.stack(rows+finite_rows+lab_rows+complete+controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--preprint', type=Path)
    parser.add_argument('--accepted', type=Path)
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.accepted and not args.preprint:
        parser.error('supply --preprint for the --accepted comparison')
    result = controls(args.backend)
    if args.preprint:
        result.update(acquisition(args.preprint, args.accepted))
    if args.nh:
        result['nh'] = molecular(args.backend)
    if args.output:
        np.savez(args.output, **result)


if __name__ == '__main__':
    main()
