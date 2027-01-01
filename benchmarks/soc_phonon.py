"""Projected-TDA spin-phonon benchmark and direct determinant overlap.

python -m benchmarks.soc_phonon
python -m benchmarks.soc_phonon --device gpu
python -m benchmarks.soc_phonon --equilibrium
python -m benchmarks.soc_phonon --overlap
"""
from itertools import combinations, permutations
from math import comb, sqrt

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.magrelax import FIELD
from benchmarks.soc_magnetism import CHOICE, RADICAL, WATER
from benchmarks.soc_multiplets import Determinants
from electrolites import soc_phonon as sp
from electrolites._population import host

CH2 = 'C 0 0 0; H 0 .997 -.457; H 0 -1.06 -.437'


def molecule(species='CH2', device='cpu', basis='sto-3g', **kwargs):
    """UHF Hessian, independently converged orbitals at each geometry."""
    if species == 'CH2':
        atom, charge, spin, choices = CH2, 0, 2, CHOICE
    elif species == 'H2O+':
        atom, charge, spin, choices = WATER, 1, 1, RADICAL
    else:
        raise ValueError('use CH2 or H2O+')
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    options = dict(**choices, energy_model='projected_hf', spin_spin='full', somf_device=device)
    options.update(kwargs)

    def solve(m):
        mf = scf.UHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=200)
        return sp.frame(mf.to_gpu() if device == 'gpu' else mf, **options)

    mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=200)
    return solve(mol), mf.Hessian().kernel(), solve


def _states(frame, det):
    """Full signed spin-orbital determinant expansion at all M values."""
    mol = frame.mol
    ca, cb = map(host, frame._coeff)
    n = mol.nao
    a, b = mol.nelec
    op = np.zeros((2*n, 2*n))
    op[n:, :n] = cb.T @ mol.intor_symmetric('int1e_ovlp') @ ca
    minus = det.one(op)
    occ = np.r_[:a, n:n+b]
    vir = np.r_[a:n, n+b:2*n]
    smax = .5*min(a+b, 2*n-a-b)
    states = []
    for (change, _), c, x in zip(frame.result.roots, host(frame._c0), host(frame._x)):
        op.fill(0.)
        op[np.ix_(vir, occ)] = x.T
        v = det.one(op)[:, det.ref].toarray().ravel()
        v[det.ref] = c
        spin = .5*mol.spin+change
        for s in np.arange(spin+1, smax+.5):
            v -= minus @ (minus.T @ v)/(s*(s+1)-spin*(spin+1))
        states.append(v)
        for j in range(int(2*spin)):
            v = minus @ v/sqrt((j+1)*(2*spin-j))
            states.append(v)
    return np.stack(states, axis=1) @ frame.result.vectors


def explicit(a, b):
    """Cross-geometry overlap via all determinants, including spectators."""
    n = a.mol.nao
    if n != b.mol.nao or comb(2*n, a.mol.nelectron) > 10000:
        raise ValueError('explicit determinant overlap is a tiny equal-basis benchmark')
    det = Determinants(a.mol.nelec, n)
    left, right = _states(a, det), _states(b, det)
    sab = gto.intor_cross('int1e_ovlp', a.mol, b.mol)
    ca, cb = [host(x).T @ sab @ host(y) for x, y in zip(a._coeff, b._coeff)]
    electrons = a.mol.nelectron
    overlap = np.zeros((left.shape[1], right.shape[1]), complex)

    def minors(matrix, occ):
        i = np.asarray(occ, dtype=int)
        return np.linalg.det(matrix[i[:, None, :, None], i[None, :, None, :]])

    for na in range(max(0, electrons-n), min(n, electrons)+1):
        alpha = list(combinations(range(n), na))
        beta = list(combinations(range(n), electrons-na))
        sel = [det.index[i+tuple(n+k for k in j)] for i in alpha for j in beta]
        x = right[sel].reshape(len(alpha), len(beta), -1)
        y = np.einsum('pq,rs,qst->prt', minors(ca, alpha), minors(cb, beta), x, optimize=True)
        overlap += left[sel].conj().T @ y.reshape(len(sel), -1)
    return overlap


def direct_rate(model, temperature, field, *, fwhm=10., shape='damped', min_gap=.001):
    """Build the complete small population generator and diagonalize it directly."""
    from scipy.constants import c
    cm = nist.HARTREE2WAVENUMBER
    h = np.diag(model.energies_cm).astype(complex)
    v = model.coupling_cm.copy()
    for k, tesla in enumerate(field):
        z = tesla*nist.BOHR_MAGNETON*cm/nist.HARTREE2J
        h += z*model.moment[k]
        v += z*model.moment_derivative[:, k]
    e, u = np.linalg.eigh(h)
    kt = temperature*nist.BOLTZMANN*cm/nist.HARTREE2J
    rates = np.zeros((len(e), len(e)))
    for i, j in combinations(range(len(e)), 2):
        d = e[j]-e[i]
        if d <= min_gap:
            continue
        for op, w in zip(v, model.frequency_cm):
            if shape == 'damped':
                density = (2*w/np.pi/(w*w-d*d-1j*fwhm*d)).imag
            elif shape == 'lorentzian':
                density = (1./np.pi/(w-d-.5j*fwhm)).imag
            else:
                raise ValueError('unrecognized shape')
            strength = abs(u[:, i].conj() @ op @ u[:, j])**2
            bose = 1./np.expm1(d/kt)
            base = 4*np.pi**2*c*100*strength*density
            rates[i, j] += (1+bose)*base
            rates[j, i] += bose*base
    rates -= np.diag(rates.sum(axis=0))
    return rates, np.sort(-np.linalg.eigvals(rates).real)[1]


def field_check(out, trials, field=FIELD, origin=None, first=0):
    """Differentiate unaligned field spectra, using only eigenvalues."""
    model = out.model
    scale = nist.BOHR_MAGNETON*nist.HARTREE2WAVENUMBER/nist.HARTREE2J
    b = scale*np.asarray(field)
    levels = len(model.energies_cm)
    h = np.diag(model.energies_cm)+np.einsum('i,ijk->jk', b, model.moment)
    u = np.linalg.eigh(h)[1]
    v = model.coupling_cm+np.einsum('i,mijk->mjk', b, model.moment_derivative)
    predicted = (u.conj().T @ v @ u).diagonal(axis1=1, axis2=2).real
    measured = []
    for trial in trials:
        q = trial.result
        selection = slice(first, first+levels)
        hb = np.diag(q.levels_cm[selection])+np.einsum(
            'i,ijk->jk', b, q.zeeman(origin)[:, selection, selection])
        measured.append(np.linalg.eigvalsh(hb))
    data = np.asarray(measured).reshape(len(out.modes), len(out.samples), levels)
    h = out.samples[0]
    fd = (data[:, 0]-data[:, 1])/(2*h)
    if len(out.samples) == 4:
        fd = (4*fd-(data[:, 2]-data[:, 3])/(4*h))/3
    error = predicted-fd
    return abs(error-error.mean(axis=1, keepdims=True)).max()


def run(species, device, steps, basis):
    from time import perf_counter

    def clock():
        if device == 'gpu':
            import cupy
            cupy.cuda.Device().synchronize()
        return perf_counter()

    start = clock()
    a, hessian, solve = molecule(species, device, basis)
    print(species, device, 'setup s', clock()-start)
    for step in steps:
        trials = []

        def evaluate(mol):
            b = solve(mol)
            trials.append(b)
            return b

        start = clock()
        out = sp.derivatives(a, hessian, evaluate, levels=a.mol.spin+1, step=step, extrapolate=True)
        elapsed = clock()-start
        m = out.model
        print('step', step, '12 displacements s', elapsed, 'frequencies', m.frequency_cm)
        print('minimum overlaps', out.root_overlaps.min(), out.overlaps.min(),
              'field derivative error', field_check(out, trials))
        print('norms free, SOC, SSC, sum, moment', *(np.linalg.norm(x) for x in
              (out.spin_free_cm, out.soc_cm, out.ssc_cm, m.coupling_cm, m.moment_derivative)))
        print('correction norms', np.linalg.norm(out.correction_cm), np.linalg.norm(out.moment_correction))
        for shape in ('damped', 'lorentzian'):
            obs = m.rates(20., field=FIELD, min_gap=.001, shape=shape)
            _, check = direct_rate(m, 20., FIELD, shape=shape)
            print(shape, 'gap s^-1', obs.gap_rate, 'independent', check, 'correlation s',
                  obs.magnetic_correlation().integral_time, 'far fraction',
                  obs.channels().fraction(minimum=10.))
        if comb(2*a.mol.nao, a.mol.nelectron) <= 10000:
            error = abs(sp.wavefunction_overlap(a, trials[0])-explicit(a, trials[0])).max()
            print('full signed overlap error', error)


def _adaptive_pair(result, f=0, i=1):
    """Full signed-frequency integral for a damped pair, independent quadrature."""
    from scipy.constants import c
    from scipy.integrate import quad

    e = result.total.energies_cm
    grid = result.raman
    if grid.lower_cm != 0 or result.shape != 'damped':
        raise ValueError('requires a zero-cutoff damped bath')
    gamma, nu = result.fwhm, result.frequency_cm
    kt = result.total.temperature*nist.BOLTZMANN*nist.HARTREE2WAVENUMBER/nist.HARTREE2J
    d = e[i]-e[f]
    v = result.coupling_cm
    terms = np.array([np.outer(v[:, k, i], v[:, f, k]) for k in range(len(e))])

    def bath(x):
        # Signed retarded oscillator density times signed Bose weight.
        if x == 0.:
            return 2*gamma*kt/(np.pi*nu**3)
        response = (2*nu/np.pi/(nu**2-x*x-1j*gamma*x)).imag
        return -response/np.expm1(-x/kt)

    def integrand(x):
        y = d-x
        px = (1/(e[i]-e-x+1j*grid.width)).real
        py = (1/(e[i]-e-y+1j*grid.width)).real
        a = np.einsum('k,kab->ab', px, terms)+np.einsum('k,kba->ab', py, terms)
        return 2*np.pi**2*c*100*(bath(x) @ (abs(a)**2) @ bath(y))

    upper = grid.upper_cm
    lo, hi = max(-upper, d-upper), min(upper, d+upper)
    if lo >= hi:
        return 0., 0.
    # Separate both oscillator peaks, the direct resonances and x or y = 0.
    knots = np.r_[-nu, nu, e[i]-e]
    cuts = np.unique(np.r_[knots, d-knots])
    return quad(integrand, lo, hi, points=cuts[(lo < cuts) & (cuts < hi)],
                limit=1000, epsabs=1.e-23, epsrel=2.e-10)


def adaptive_generator(result):
    """Integrate both directions independently, including uphill events."""
    n = len(result.total.energies_cm)
    rates = np.zeros((n, n))
    error = np.zeros_like(rates)
    for f, i in permutations(range(n), 2):
        rates[f, i], error[f, i] = _adaptive_pair(result, f, i)
    rates -= np.diag(rates.sum(axis=0))
    return rates, error


def raman_control(model, device):
    """Two-linear-vertex contribution in the retained three-level space."""
    from electrolites.magrelax import RamanGrid
    for panels in (800, 9600, 19200, 38400):
        grid = RamanGrid(0., 4800., panels, width=1., backend=device)
        r = model.rates(300., field=FIELD, min_gap=.001, shape='damped', raman=grid)
        print('300 K panels', panels, 'one', r.one_phonon.gap_rate, 'two', r.two_phonon.gap_rate,
              'combined', r.gap_rate, 'two 0 <- 1', r.two_phonon.generator[0, 1])
    check, error = adaptive_generator(r)
    flux = check*r.total.equilibrium
    print('adaptive 0 <- 1', check[0, 1], 'max estimated error', error.max(),
          'gap', np.sort(-np.linalg.eigvals(check).real)[1])
    print('max absolute matrix difference', abs(check-r.two_phonon.generator).max(),
          'max equilibrium flux imbalance', abs(flux-flux.T).max())


def equilibrium(device):
    """CH2/def2-SVP at a stationary UHF geometry, varying the projected span."""
    from scipy.optimize import root
    from electrolites import magrelax, soc_response

    def solve(mol):
        mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=150)
        if not mf.converged:
            raise ValueError('UHF optimization snapshot failed to converge')
        return mf

    def geometry(coords):
        y, z = coords
        return gto.M(atom=[('C', [0, 0, 0]), ('H', [0, y, z]), ('H', [0, -y, z])],
                     unit='Bohr', basis='def2-svp', spin=2, verbose=0)

    minimum = root(lambda x: solve(geometry(x)).nuc_grad_method().kernel()[1, 1:],
                   [1.9, -.8], tol=1.e-7)
    mf = solve(geometry(minimum.x))
    grad = abs(mf.nuc_grad_method().kernel()).max()
    if not minimum.success or grad > 1.e-7:
        raise ValueError('expected a stationary CH2 reference')
    h = mf.Hessian().kernel()
    print('CH2 y,z bohr', minimum.x, 'UHF energy', mf.e_tot, 'maximum gradient', grad)
    print('frequencies', magrelax.displacements(mf.mol, h)[0])
    cache = {}

    def space(mol):
        key = mol.atom_coords().tobytes()
        if key not in cache:
            m = solve(mol)
            cache[key] = soc_response.multiplet_space(m if device == 'cpu' else m.to_gpu())
        return cache[key]

    for i, j, k in [(2, 3, 1), (8, 8, 4), (20, 20, 6), (48, 48, 14)]:
        def evaluate(mol):
            return sp.from_space(space(mol), range(1, i+1), lower=range(1, j+1), higher=range(1, k+1),
                                 energy_model='projected_hf', drop_linear=True, spin_spin='full',
                                 somf_device='cpu')

        ref = evaluate(mf.mol)
        out = sp.derivatives(ref, h, evaluate, levels=3, step=.02, extrapolate=True)
        print('counts', i, j, k, 'levels', len(ref.result.labels), 'D', ref.result.zfs().D_cm,
              'overlaps', out.root_overlaps.min(), out.overlaps.min())
        print('norms SOC, SSC, sum, moment', *(np.linalg.norm(x) for x in
              (out.soc_cm, out.ssc_cm, out.model.coupling_cm, out.model.moment_derivative)))
        for shape in ('damped', 'lorentzian'):
            rate = out.model.rates(20., field=FIELD, min_gap=.001, shape=shape)
            _, check = direct_rate(out.model, 20., FIELD, shape=shape)
            print(shape, 'gap', rate.gap_rate, 'independent', check,
                  'correlation', rate.magnetic_correlation().integral_time)

    raman_control(out.model, device)


def overlap_timing():
    """All 866 levels on identical solved CPU snapshots, synchronization included."""
    from time import perf_counter
    import cupy as cp
    from electrolites import magrelax

    a, h, solve = molecule(basis='def2-svp', method='1e', spin_spin=None, drop_linear=True,
                           states=range(1, 159), lower=range(1, 106), higher=range(1, 58))
    _, z = magrelax.displacements(a.mol, h)
    b = solve(a.mol.set_geom_(a.mol.atom_coords()+.02*z[0], unit='Bohr', inplace=False))
    print('levels', len(a.result.energies), len(b.result.energies))
    for device in ('cpu', 'gpu'):
        times = []
        for _ in range(4):
            cp.cuda.Device().synchronize()
            start = perf_counter()
            overlap = sp.wavefunction_overlap(a, b, device=device)
            cp.cuda.Device().synchronize()
            times.append(perf_counter()-start)
        print(device, 'first', times[0], 'median repeat', np.median(times[1:]))
        if device == 'cpu':
            cpu = overlap
        else:
            print('maximum signed difference', abs(overlap-cpu).max())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--equilibrium', action='store_true', help='run the stationary CH2 series')
    mode.add_argument('--overlap', action='store_true', help='time full overlaps on CPU and GPU')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--cases', nargs='+', default=['CH2', 'H2O+'])
    parser.add_argument('--steps', nargs='+', type=float, default=[.02, .01])
    options = parser.parse_args()
    if options.overlap:
        overlap_timing()
    elif options.equilibrium:
        equilibrium(options.device)
    else:
        for species in options.cases:
            run(species, options.device, options.steps, options.basis)
