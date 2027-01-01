"""Independent time, density-matrix and molecular checks for AC susceptibility.

python -m benchmarks.magrelax_ac --checks --cases CH2 H2O+ O2
python -m benchmarks.magrelax_ac --fe /path/to/fe_0.01.npz --device gpu --timing
"""
from time import perf_counter

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.linalg import expm_frechet

from benchmarks.magrelax import FIELD
from electrolites import aniso, magrelax as mr


def random_model(e, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(7, len(e), len(e))) + 1j*rng.normal(size=(7, len(e), len(e)))
    op = .5*(z + z.conj().swapaxes(1, 2))
    return mr.SpinPhononModel(e, [3., 6., 11., 17.], .083*op[:4], op[4:])


def dense_response(q, hz):
    """Matrix-exponential derivatives and the full, unsymmetrized Liouvillian."""
    e, mu, kt = q.energies_cm, q.magnetic_moment, aniso.KB_CM*q.temperature
    n = len(e)
    drho = []
    for op in mu:
        val, grad = expm_frechet(-np.diag(e)/kt, op*aniso.MUB_CM/kt)
        drho.append((grad - val*(np.trace(grad)/np.trace(val)))/np.trace(val))
    drho = np.array(drho).reshape(3, n*n).T
    bohr = np.diag((e[:, None]-e).ravel())*2*np.pi*c*100
    gen = q.dissipator.reshape(n*n, n*n)-1j*bohr
    readout = mu.reshape(3, n*n).conj()*aniso.MOLAR
    response = [readout @ np.linalg.solve(2j*np.pi*f*np.eye(n*n) - gen, -gen @ drho)
                for f in hz]
    return readout @ drho, np.array(response)


def driven_spin(amplitude, device="cpu"):
    """Nonlinear Bloch evolution, instantaneous one-phonon rates, cosine drive.

    The field stays in xz. The y vertex is transverse for the entire cycle,
    so its spin-flip probability is constant. Its bath and direction rotate.
    """
    temperature, g, vertex = 4., aniso.GE, .08
    direction = np.array([.6, 0., .8])
    dc = np.array([0., 0., 1.])
    splitting = g*aniso.MUB_CM
    kt = aniso.KB_CM*temperature
    hz = .82*c*100*splitting
    omega = 2*np.pi*hz

    def rhs(theta, m):
        field = dc + amplitude*np.cos(theta)*direction
        norm = np.linalg.norm(field)
        axis = field/norm
        gap = norm*splitting
        thermal = np.tanh(gap/(2*kt))
        # Lorentzian centered at 1 cm^-1 with FWHM 1 cm^-1.
        density = .5/np.pi/((gap-1.)**2+.25)
        rate = 4*np.pi**2*c*100*vertex**2*density/thermal
        along = m @ axis
        precession = 2*np.pi*c*100*gap*np.cross(axis, m)
        relaxation = rate*((.5*g*thermal-along)*axis - .5*(m-along*axis))
        return (precession+relaxation)/omega

    initial = .5*g*np.tanh(splitting/(2*kt))*dc
    samples = 2*np.pi*(59+np.arange(128)/128)
    trajectory = solve_ivp(rhs, (0., 120*np.pi), initial, method="DOP853", t_eval=samples,
                            rtol=2.e-13, atol=2.e-15)
    if not trajectory.success:
        raise ArithmeticError(trajectory.message)
    trace = trajectory.y - trajectory.y.mean(axis=1, keepdims=True)
    observed = trace @ np.exp(-1j*samples)*(2*aniso.MOLAR/(amplitude*len(samples)))
    spin = aniso._spin(.5)
    model = mr.SpinPhononModel([0., 0.], [1.], [2*vertex*spin[1]], g*spin)
    q = model.secular(temperature, field=dc, fwhm=1.)
    ac = mr.ac_susceptibility(q, hz, device=device)
    return hz, observed, ac.susceptibility_cm3_mol @ direction


def driven_populations(model, bias, hz, amplitude):
    """Propagate a periodically varying population generator over 16 cycles.

    Interpolate the full rates and field-basis moments at three bias
    fields. Track deviations in units of the field amplitude to avoid
    subtracting nearly equal magnetizations during demodulation.
    """
    axis = bias.field/np.linalg.norm(bias.field)
    temp = bias.total.temperature
    sides = [model.rates(temp, field=bias.field+sign*amplitude*axis,
                         min_gap=bias.min_gap, fwhm=bias.fwhm, shape=bias.shape,
                         raman=bias.raman) for sign in (-1, 1)]

    def changes(function):
        lo, hi = map(function, sides)
        odd = (hi-lo)/(2*amplitude)
        even = (hi+lo-2*function(bias))/(2*amplitude)
        return lambda x: x*(odd+x*even)

    p, gen = bias.total.equilibrium, bias.total.generator
    rates = changes(lambda r: r.total.generator)
    moments = changes(lambda r: r.magnetic_moments)

    def rhs(theta, delta):
        return (gen @ delta + rates(np.cos(theta)) @ (p+amplitude*delta))/(2*np.pi*hz)

    samples = 2*np.pi*(15+np.arange(128)/128)
    trajectory = solve_ivp(rhs, (0., 32*np.pi), np.zeros_like(p), method="DOP853",
                            t_eval=samples, rtol=1.e-11, atol=2.e-14)
    if not trajectory.success:
        raise ArithmeticError(trajectory.message)
    trace = [bias.magnetic_moments @ v + moments(x) @ (p+amplitude*v)
             for x, v in zip(np.cos(samples), trajectory.y.T)]
    return np.exp(-1j*samples) @ np.asarray(trace)*(2*aniso.MOLAR/len(samples))


def checks(device):
    hz = [1.3e10, 5.3e10, 9.6e10, 2.4e11]
    worst = np.zeros(4)
    for seed in range(40):
        e = ([0., 2., 6.], [0., 0., 5., 10.], [0., 3., 6., 9.],
             [0., 0., 8., 8.], [0., 1.e-12, 10.])[seed % 5]
        model = random_model(e, seed)
        opts = {}
        if seed % 4 == 0:
            opts["raman"] = mr.RamanGrid(.5, 55., 60, backend=device)
        q = model.secular(10., degenerate_cm=0., **opts)
        result = mr.ac_susceptibility(q, hz, device=device)
        static, response = dense_response(q, hz)
        flux = q.diagonal_block*q.equilibrium
        diff = abs(result.susceptibility_cm3_mol-response)
        worst = np.maximum(worst, [abs(result.isothermal_cm3_mol-static).max(),
                                   diff.max(), (diff/(1+abs(response))).max(),
                                   abs(flux-flux.T).max()/abs(flux).max()])
    print("40 checks, thermal, dynamic, scaled dynamic, relative flux errors", worst)
    for amplitude in (2.e-3, 1.e-3, 5.e-4):
        hz, numeric, linear = driven_spin(amplitude, device)
        print("drive Hz", hz, "amplitude T", amplitude, "max error", abs(numeric-linear).max(),
              "numerical", numeric, "linear", linear)


def electronic(species, device):
    """Recompute zero-point vertices at the fixed STO-3G control geometries."""
    if species == "O2":
        from benchmarks.magrelax import molecule
        ref, h, solve = molecule(species, device)
        out = mr.qdpt_derivatives(ref, h, solve, levels=3, step=.02, extrapolate=True)
    else:
        from benchmarks.soc_phonon import molecule
        from electrolites import soc_phonon
        ref, h, solve = molecule(species, device)
        out = soc_phonon.derivatives(ref, h, solve, levels=1+ref.mol.spin, step=.02, extrapolate=True)
    print(species, "min overlap", out.overlaps.min(), "frequencies", out.model.frequency_cm)
    return out.model


def analyze(name, m, device, *, field=FIELD, panels=None):
    from benchmarks.soc_magnetism import response
    from pyscf.data import nist

    fe = name == "FeCl4-"
    field = np.array(field)
    axis = np.array(FIELD)/np.linalg.norm(FIELD)
    grid = mr.RamanGrid(0., 800. if fe else 5200., panels or (1600 if fe else 20800),
                        backend=device)
    temperature = 20.
    args = dict(field=field, min_gap=.001, shape="damped", fwhm=10., raman=grid)
    q = m.secular(temperature, **args)
    corr = q.magnetic_correlation(axis)
    # A fixed probe and the full loss maximum on a logarithmic grid.
    probe = {"CH2": 1., "H2O+": 1.e-5, "O2": 1., "FeCl4-": 1.e4}[name]
    freq = np.geomspace(1.e-9, 1.e8, 3401)
    out = mr.ac_susceptibility(q, np.r_[0., probe, freq], device=device)
    signal = out.project(axis)
    peak = np.argmax(signal.loss_cm3_mol[2:])+2
    print(name, device, "B", field, "panels", grid.intervals, "stationary", out.stationary_count,
          "slow sector dim", len(q.slow_sector.row), "resolution", q.slow_sector.resolution)
    print("probe Hz", probe, "in-phase", signal.in_phase_cm3_mol[1], "loss", signal.loss_cm3_mol[1],
          "lag deg", np.degrees(signal.phase_lag_rad[1]))
    print("static", signal.in_phase_cm3_mol[0], "adiabatic", axis @ out.adiabatic_cm3_mol @ axis,
          "blocked", axis @ out.blocked_cm3_mol @ axis, "peak Hz", out.hz[peak],
          "peak loss", signal.loss_cm3_mol[peak], "correlation s", corr.integral_time)
    # Independent matrix exponential on the zero-field operators in hartree.
    chi = response(np.diag(m.energies_cm)/nist.HARTREE2WAVENUMBER,
                   m.moment, temperature, field)[-1]
    flux = q.diagonal_block*q.equilibrium
    print("thermal error", abs(chi-out.isothermal_cm3_mol).max(),
          "relative flux imbalance", abs(flux-flux.T).max()/abs(flux).max())
    if fe and not field.any() and grid.intervals == 1600:
        from dataclasses import replace
        from scipy.linalg import block_diag
        rng = np.random.default_rng(2121)
        z = rng.normal(size=(3, 2, 2)) + 1j*rng.normal(size=(3, 2, 2))
        v = block_diag(*np.linalg.qr(z)[0])

        def rotate(a):
            return v.conj().T @ a @ v

        rotated = replace(m, coupling_cm=rotate(m.coupling_cm), moment=rotate(m.moment),
                          moment_derivative=rotate(m.moment_derivative))
        alt = mr.ac_susceptibility(rotated.secular(temperature, **args), out.hz, device=device)
        print("max Kramers rotation error", abs(alt.susceptibility_cm3_mol-out.susceptibility_cm3_mol).max())
    if field.any():
        r = m.rates(temperature, **args)
        pop = mr.ac_susceptibility(r, out.hz, device=device)
        print("one, two, combined gaps", r.one_phonon.gap_rate, r.two_phonon.gap_rate, r.gap_rate,
              "max slow difference", abs(pop.relaxing_cm3_mol-out.relaxing_cm3_mol).max())
        if fe and grid.intervals == 1600:
            for amplitude in (.001, .0005):
                timed = driven_populations(m, r, probe, amplitude)
                print("time-domain population", amplitude, "T", timed,
                      "max error", abs(timed-pop.susceptibility_cm3_mol[1] @ axis).max())


def timing():
    """Identical secular input, host output, including transfers and synchronization."""
    import cupy as cp

    q = random_model(np.arange(18.)**1.14, 955).secular(14.)
    hz = np.geomspace(.001, 2.e12, 32768)
    for device in ("cpu", "gpu"):
        times = []
        for _ in range(4):
            cp.cuda.Device().synchronize()
            start = perf_counter()
            out = mr.ac_susceptibility(q, hz, device=device).susceptibility_cm3_mol
            cp.cuda.Device().synchronize()
            times.append(perf_counter()-start)
        print("32768 frequencies", device, "first", times[0], "warm median", np.median(times[1:]))
        if device == "cpu":
            cpu = out
        else:
            print("max absolute device difference", abs(cpu-out).max(),
                  "max normalized difference", abs((cpu-out)/(1+abs(cpu))).max())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--cases", nargs="+", choices=["CH2", "H2O+", "O2"], default=[])
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--fe", help="model archive from benchmarks.magrelax_fe")
    args = parser.parse_args()
    if not (args.cases or args.checks or args.timing or args.fe):
        parser.error("select --checks, --cases, --fe or --timing")
    if args.checks:
        checks(args.device)
    for name in args.cases:
        analyze(name, electronic(name, args.device), args.device)
    if args.fe:
        fe = mr.SpinPhononModel.load_npz(args.fe)
        for b in (FIELD, [0., 0., 0.]):
            for panels in (1600, 3200):
                analyze("FeCl4-", fe, args.device, field=b, panels=panels)
    if args.timing:
        timing()
