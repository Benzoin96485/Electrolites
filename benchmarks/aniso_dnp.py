"""Independent controls for docs/M3_ANISO_DNP.md. No remote downloads."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp
from scipy.special import expit

from electrolites import aniso_dnp as dnp, aniso_hyperfine_epr as hf
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
from electrolites.aniso_radical_pair import Radical


def pair(e, n, a, temperature, times, *, secular=0.):
    """Fictitious 1 T experiment with specified signed Zeeman frequencies."""
    h = np.zeros((3, 3))
    h[2, 0], h[2, 2] = a, secular
    site = hf.Nucleus(.5, n/MU_N_MHZ_T, h)
    return dnp.SolidEffect(Radical(e/MUB_MHZ_T, (site,)), [0., 0., 1.], temperature,
                           dnp.Bath(*times[:2]), [dnp.Bath(*times[2:])])


def laboratory(e, n, a, c, omega, f, temp, times):
    """Laboratory-frame periodic state for distinct transition frequencies.

    Build jumps directly in the Zeeman basis and integrate a complete
    microwave period on all 16 matrix units. No rotating frame or RWA.
    """
    spin = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])/2
    sx, sy, sz = np.kron(spin, np.eye(2))
    ix, iy, iz = np.kron(np.eye(2), spin)
    h = e*sz-n*iz+sz @ (a*ix+c*iz)
    w, u = np.linalg.eigh(h)
    gaps = np.sort((w[None, :]-w[:, None]).ravel())
    if np.min(np.diff(gaps[gaps > 0.])) < 1.e-6:
        raise ValueError('this reference requires resolved distinct transition frequencies')
    jumps = []
    for x, y, z, t1, t2 in [(sx, sy, sz, *times[:2]), (ix, iy, iz, *times[2:])]:
        az = np.diag(u.conj().T @ z @ u)
        jumps.append(np.sqrt(2/t2-1/t1)*(u*az) @ u.conj().T)
        for i, j in np.ndindex(4, 4):
            if i == j:
                continue
            ratio = (w[j]-w[i])*1.e6*constants.h/(constants.k*temp)
            strength = sum(abs(u[:, i].conj() @ op @ u[:, j])**2 for op in (x, y))
            jumps.append(np.sqrt(2*strength*expit(ratio)/t1)*np.outer(u[:, i], u[:, j].conj()))
    eye = np.eye(16, dtype=complex)
    units = eye.reshape(16, 4, 4)
    relaxation = np.zeros_like(units)
    for j in jumps:
        k = j.conj().T @ j
        relaxation += j @ units @ j.conj().T-.5*(k @ units+units @ k)

    def evolve(t, y):
        rho = y.reshape(16, 4, 4)
        lab = h+2*omega*np.cos(2*np.pi*f*t)*sx
        coherent = -2j*np.pi*(lab @ rho-rho @ lab)
        return (coherent.reshape(16, 16)+y.reshape(16, 16) @ relaxation.reshape(16, 16)).ravel()

    cycle = solve_ivp(evolve, (0., 1./f), eye.ravel(), method='DOP853', rtol=3.e-12,
                      atol=1.e-14, dense_output=True)
    if not cycle.success:
        raise ArithmeticError(cycle.message)
    propagator = cycle.y[:, -1].reshape(16, 16).T
    fixed_point = np.vstack([propagator-eye, np.eye(4).ravel()])
    initial = np.linalg.lstsq(fixed_point, np.r_[np.zeros(16), 1.], rcond=None)[0]
    t, weight = np.polynomial.legendre.leggauss(12)
    average = cycle.sol((t+1)/(2*f)) @ (weight/2)
    rho = (initial @ average.reshape(16, 16)).reshape(4, 4)
    return np.array([2*np.trace(rho @ op).real for op in (sz, iz)])


def compare_lab():
    e, n, a, c, temp = 50., 2., .7, .2, .0024
    times = (4., 2.5, 200., 10.)
    s = pair(e, n, a, temp, times, secular=c)
    for omega in (.08, .32, 1.6):
        for f in (48.01, 50., 52.03):
            ref = laboratory(e, n, a, c, omega, f, temp, times)
            sig = s.steady(f, omega/e)
            print('lab', omega, f, ref, 'RWA minus lab', np.r_[sig.electron, sig.nuclear[0]]-ref)


def _check(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('provide the exact source file specified in M3_ANISO_DNP.md')


def theoretical(path, backend):
    """Read the two red curves of Rodríguez-Arias et al. Fig. 2, right."""
    import pypdf
    _check(path, 'cb517c63ac079fed4800e7da7083b4cc5631c152c045504d767c7e0b00099a78')
    page = pypdf.PdfReader(str(path)).pages[7]
    form = page['/Resources']['/XObject']['/Im4'].get_data().decode('latin1')
    red = '0.909973 0.000732422 0 SC q 2.630556 0 0 2.62844 75 80 cm '
    parts = ' '.join(form.split()).split(red)[1:]
    for a, part in zip((.04, .16), parts, strict=True):
        xy = re.findall(r'([\d.]+) ([\d.]+) [lm]', part.split('S Q')[0])
        x, y = np.array(xy, float).T
        freq = 93936.4+2*(x-182.125)/(343.73-20.52)
        y = .2*(y-13.215)/(212.973-13.215)
        print('red Fig. 2, B/MHz, vertices, maximum', a, len(x), y.max())
        # Separately test the printed transverse spectral factor and
        # omitting 2 pi from the Hamiltonian relative to dissipation.
        for factor in (1., 2.):
            for rate in (1., 2*np.pi):
                times = np.array([factor*1.e3, 10., factor*1.e8, 5000.])/rate
                s = pair(93900., -36.4, a, 12., times)
                z = s.steady(freq, .1/93900., backend=backend).nuclear[:, 0]
                print('T1 multiplier, rates multiplier', factor, rate, 'max', z.max(),
                      'RMS plotted numbers vs fraction, percent <Iz>',
                      np.mean((y-z)**2)**.5, np.mean((y-50*z)**2)**.5)


def _acquisition(data, index, rows):
    path = f'4_Data/UW_DNP/{index}/'
    for key, td in [('acqu2s', rows), ('acqus', 8652 if index in (100, 300) else 512)]:
        header = data.read(path+key).decode('latin1')
        if int(re.search(r'##\$TD= (\d+)', header)[1]) != td:
            raise ValueError('unexpected acquisition length')
    if any(int(re.search('##\\$'+field+r'= (\d+)', header)[1]) for field in ('BYTORDA', 'DTYPA')):
        raise ValueError('expect little-endian signed integers')
    return np.frombuffer(data.read(path+'ser'), '<i4').reshape(rows, -1)


def _profile(data, scans, anchor, start, stop=170):
    """One real scan coefficient for the two quadratures together."""
    f = np.concatenate([f0+2.5*np.arange(n) for i, n, f0 in scans])
    a = np.vstack([_acquisition(data, i, n) for i, n, f0 in scans])
    signal = a[:, 2*start:2*stop].astype(float)
    vals, u = np.linalg.eigh(signal @ signal.T)
    y = u[:, -1]*np.sign(u[abs(f-anchor).argmin(), -1])
    return f, y/y.max(), vals[-1]/vals.sum()


def trityl_observations(path, *, start_h=68, start_c=74):
    """Vaneeckhaute et al., Zenodo 14338967, the two panels of Fig. 2a,b."""
    _check(path, '1308c2b7f8924bf686766347f6ff2911c3d4ab1886527afcbb1e7a2e1be4251a')
    with ZipFile(path) as data:
        h = _profile(data, [(300, 160, 27900.)], 28010., start_h)
        c = _profile(data, [(400, 41, 27990.), (401, 6, 28090.), (402, 5, 28102.5)],
                     28037.5, start_c)
    return h, c


def saturation(path):
    """Fig. S5d-f controls in stored, phased TopSpin spectra."""
    with ZipFile(path) as data:
        for i in (500, 501, 502):
            base = f'4_Data/UW_DNP/{i}/pdata/1/'
            procs = data.read(base+'procs').decode('latin1')
            nc = int(re.search(r'##\$NC_proc= (-?\d+)', procs)[1])
            sw = float(re.search(r'##\$SW_p= ([\d.]+)', procs)[1])
            y = np.frombuffer(data.read(base+'1r'), '<i4')*2.**nc
            f = np.abs(.5-np.arange(len(y))/len(y))*sw
            ref = y[(f > 15000) & (f < 30000)]
            print('S5', i, '5, 8 kHz minus sideband, sideband SD',
                  *(y[f < width].mean()-ref.mean() for width in (5000, 8000)), ref.std())


def _packet(n, a, omega, backend, step):
    """Axial g shifts and a Voigt distribution about a two-spin response."""
    from scipy.signal import fftconvolve
    from scipy.special import voigt_profile
    e = 2.003*MUB_MHZ_T
    s = pair(e, n, a, 77., [2000., 1., 14.e6, 100.])
    v = np.arange(-round(300/step), round(300/step)+1)*step
    signal = s.steady(e+v, omega/e, backend=backend, batch_size=1024)
    p = signal.nuclear[:, 0]-signal.thermal[1]
    z, w = np.polynomial.legendre.leggauss(32)
    shifts = MUB_MHZ_T*np.sqrt((1-z*z)*2.0032**2+z*z*2.0026**2)-e
    spread = voigt_profile(v[:, None]-shifts, 5./np.sqrt(8*np.log(2)), 1.) @ w
    p = fftconvolve(p, spread/spread.sum(), mode='same')
    return v, p/p.max()


def trityl(path, backend, step):
    observations = trityl_observations(path)
    alternate = trityl_observations(path, start_h=80, start_c=78)
    for (f, data, weight), (_, control, _), n, a in zip(
            observations, alternate, (42.58, 10.71), (1., .1), strict=True):
        print('nuclear MHz', n, 'samples, distinct, rank-1 weight', len(f), len(set(f)), weight)
        for y in (data, control):
            print('max/min MHz, min signal', f[y.argmax()], f[y.argmin()], y.min())
        satellites = np.isin(f, [28007.5, 28010., 28090., 28092.5, 28095.])
        print('outer scan points', np.c_[f, data][satellites])
        for omega in (.5, .0001):
            v, p = _packet(n, a, omega, backend, step)
            for center in (2.003*MUB_MHZ_T, 28052.5):
                z = np.interp(f-center, v, p)
                print('omega1, center, extrema on scan, separation continuous/MHz',
                      omega, center, f[z.argmax()], f[z.argmin()], v[p.argmin()]-v[p.argmax()],
                      'RMS', np.mean((data-z)**2)**.5, 'outer', z[satellites])
    saturation(path)


def molecule(backend):
    from benchmarks.aniso_eseem import amidogen
    from benchmarks.aniso_hyperfine_epr import GN
    from electrolites.kramers import kramers_tensors
    tensors = kramers_tensors(amidogen(), atoms=[0, 1], g_factors={0: GN[15], 1: GN[1]})
    r = Radical.from_kramers(tensors, {0: .5, 1: .5})
    axis = np.array([.36, -.48, .8])
    s = dnp.SolidEffect(r, axis, 77., dnp.Bath(200., .5),
                        [dnp.Bath(1.e5, 40.), dnp.Bath(1.e5, 40.)])
    center = MUB_MHZ_T*np.linalg.norm(axis @ r.g)
    f = np.linspace(-180., 180., 1441)+center
    sig = s.steady(f, 1.e-5, backend=backend)
    print('NH2 spin weights, band overlap, min gap spacing', r.spin_weights,
          s.band_overlap, s.min_bohr_spacing_mhz)
    print('thermal', s.thermal, 'center', center)
    for name, p in zip(('15N', '1H'), sig.enhancement.T, strict=True):
        print('NH2', name, 'extrema (MHz, ratio)', f[p.argmax()], p.max(), f[p.argmin()], p.min())
    if backend == 'gpu':
        cpu = s.steady(f, 1.e-5)
        print('max CPU-GPU enhancement difference', np.max(abs(sig.enhancement-cpu.enhancement)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Zenodo 14338967 Data_codes.zip')
    parser.add_argument('--theory', type=Path, help='arXiv 1712.07895 PDF')
    parser.add_argument('--molecule', action='store_true')
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--step', type=float, default=.025)
    args = parser.parse_args()
    compare_lab()
    if args.theory:
        theoretical(args.theory, args.backend)
    if args.archive:
        trityl(args.archive, args.backend, args.step)
    if args.molecule:
        molecule(args.backend)


if __name__ == '__main__':
    main()
