"""CO frequency standards and electronic checks of isolated P, Q and R branches.

python -m benchmarks.rotor_band
python -m benchmarks.rotor_band --vpt2 [--gpu]
python -m benchmarks.rotor_band --scan-gradients --hcn
"""
import argparse

import numpy as np

from benchmarks.rotor_lines import MHZ, setup
from electrolites import anharmonic as an
from electrolites import rotor_lines as rl


def co(distortion=True, max_j=4):
    """12C16O, v=1 <- 0 from Tables II and III of Maki et al. (1990)."""
    # Dunham constants in MHz. Keep powers through [J(J+1)]^2.
    y = np.array([[0., 65049353.57, -398363.104, 312.265, 2.1133, .00005],
                  [57898.345, -524.76207, .016109, .0009736, 0., 0.],
                  [-.18352270, .000030276, -.000005332, 0., 0., 0.]])/MHZ

    def state(v):
        g, b, minus_d = y @ ((v+.5)**np.arange(6))
        tau = 4*minus_d*np.einsum('ab,cd->abcd', np.eye(2), np.eye(2))
        return g, dict(rotational=[b]*2, tau=tau)

    g0, lower = state(0)
    g1, upper = state(1)
    # The unit dipole is only for testing the angular factors.
    return rl.band(lower, upper, g1-g0, 1., max_j, distortion=distortion)


def heterodyne():
    """Table I, plus direct evaluation of the omitted terms of Table II in MHz."""
    s = co(max_j=31)

    def omitted(v, j):
        x = v+.5
        jj = j*(j+1)
        return ((.17847e-6-.4361e-8*x)*jj**3
                -(.108218e-11+.2052e-13*x)*jj**4-.1413e-17*jj**5)

    for j, k in ((2, 3), (18, 17), (31, 30)):
        idx = (s['lower'] == j) & (s['upper'] == k)
        freq = s['energy'][idx].item()*MHZ
        yield j, k, freq, freq+omitted(1, k)-omitted(0, j)


def standards():
    # Quoted calibration wavenumbers P(4) ... P(1), R(0) ... R(4), cm^-1.
    return np.array([2127.682455, 2131.631625, 2135.546230, 2139.426122,
                     2147.081183, 2150.856057, 2154.595632, 2158.299760, 2161.968295])


def field(name, gpu=False, grad_tol=1.e-11):
    """VPT2 inputs at the stored water or linear HCN geometry."""
    mf, kw = setup(name, gpu)
    if gpu:
        import cupy as cp
        assert isinstance(mf.mo_coeff, cp.ndarray)
    # Semiquartic constants use second differences of Hessians. Tighten
    # the orbital gradient on the SCF solves at the centre and both signs.
    mf.conv_tol_grad = grad_tol
    if name == 'hcn':
        # Some default DIIS sequences need >100 iterations at 1e-11.
        mf.max_cycle = 300
    return an.force_field(mf, **kw)


def fundamentals(name, gpu=False, grad_tol=1.e-11):
    ff = field(name, gpu, grad_tol)
    spectra = {}
    for mode in range(len(ff['omega'])):
        try:
            spectra[mode] = rl.fundamental(ff, mode, 2, strength_tol=1.e-10)
        except ValueError as exc:
            if name != 'hdo' or mode != 1 or 'mixed GVPT2' not in str(exc):
                raise
            print(name, mode, exc, flush=True)
    assert set(spectra) == ({0, 1, 2} if name == 'h2o' else {0, 2})
    return spectra


def scan_gradients():
    """Separate the sensitivity of a water band origin from rotational offsets."""
    print("H2O mode 1, SCF gradient, quartic_1111, origin, R(0) offset (cm^-1)")
    for tol in (1.e-8, 1.e-9, 1.e-10, 1.e-11, 1.e-12):
        ff = field('h2o', grad_tol=tol)
        s = rl.fundamental(ff, 1, 2)
        origin = s['origin']*an.CM
        line = s['wavenumber'][s['lower'] == 0].item()
        print(tol, ff['quartic'][1, 1, 1, 1]*an.CM, origin, line-origin, flush=True)


def hcn(grad_tol):
    """Check the stretch bands and the exclusion of the degenerate bend."""
    ff = field('hcn', grad_tol=grad_tol)
    v = an.vpt2(ff)
    for mode in (0, 1):
        try:
            rl.fundamental(ff, mode, 2)
        except ValueError as exc:
            if 'isolated harmonic' not in str(exc):
                raise
            print('HCN', mode, exc)
        else:
            raise AssertionError('degenerate bend accepted as an isolated stretch')
    for mode in (2, 3):
        s = rl.fundamental(ff, mode, 2)
        np.testing.assert_equal(s['branch'], list('PPRRR'))
        mu = v['moment'][mode]
        np.testing.assert_allclose(s['strength'], (mu @ mu)*np.array([2, 1, 1, 2, 3]))
        print('HCN', mode, 'origin', s['origin']*an.CM, 'lines', s['wavenumber'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vpt2', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--scan-gradients', action='store_true')
    parser.add_argument('--hcn', action='store_true', help='additional CPU linear control')
    parser.add_argument('--grad-tol', type=float, default=1.e-11,
                        help='SCF orbital gradient for the force fields (original 1e-9)')
    args = parser.parse_args()
    rigid, quartic = co(False), co()
    print('CO, J_lower, standard, rigid, quartic (cm^-1), normalized strength')
    for i, branch in enumerate(quartic['branch']):
        print(branch, quartic['lower'][i], standards()[i], rigid['wavenumber'][i],
              quartic['wavenumber'][i], quartic['strength'][i])
    print('J lower, J upper, quartic, full Dunham series (MHz)')
    for row in heterodyne():
        print(*row)
    if args.scan_gradients:
        scan_gradients()
    if args.hcn:
        hcn(args.grad_tol)
    if args.gpu or args.vpt2:
        checks = []
        for name in ('h2o', 'hdo'):
            cpu = fundamentals(name, grad_tol=args.grad_tol)
            spectra = fundamentals(name, True, args.grad_tol) if args.gpu else cpu
            assert spectra.keys() == cpu.keys()
            for i, s in spectra.items():
                print(name, i, 'origin', s['origin']*an.CM,
                      'P Q R', *(sum(s['branch'] == b) for b in 'PQR'))
                for k in ('wavenumber', 'strength'):
                    print('from J=0', k, s[k][s['lower'] == 0])
                print('closure (e bohr)^2', abs(
                    np.bincount(s['lower'], weights=s['strength'])-s['strength_sum']).max(),
                      flush=True)
                if args.gpu:
                    for key in ('lower', 'upper', 'branch'):
                        np.testing.assert_equal(s[key], cpu[i][key])
                    shift = an.CM*(s['origin']-cpu[i]['origin'])
                    rel = s['wavenumber']-cpu[i]['wavenumber']-shift
                    print('CPU/GPU origin shift, max band offset error', shift, abs(rel).max())
                    for key, tol in [('wavenumber', 1.e-4), ('strength', 1.e-7)]:
                        print('CPU/GPU', key, abs(s[key]-cpu[i][key]).max(), flush=True)
                        checks.append((s[key], cpu[i][key], tol))
        for values, ref, tol in checks:
            np.testing.assert_allclose(values, ref, rtol=0., atol=tol)


if __name__ == '__main__':
    main()
