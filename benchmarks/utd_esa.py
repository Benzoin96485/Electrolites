"""Independent spin-density checks of the two-frequency ESA residue.

Use python -m benchmarks.utd_esa to run the small CPU controls.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from electrolites import ops
from electrolites._population import host
from .utd_population import dense

H3 = 'H 0 0 0; H 0 0 .8; H .8 .1 .21'
NH2 = 'N 0 0 0; H .03 .81 .605; H -.05 -.84 .637'
MODELS = ('uhf', 'lda,vwn', 'pbe', 'pbe0', 'camb3lyp', 'tpss')


def reference(xc='uhf', *, atom=H3, basis='sto-3g', level=0, spin=1, charge=0, gpu=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)
    mf = scf.UHF(mol) if xc == 'uhf' else dft.UKS(mol, xc=xc)
    if gpu:
        mf = mf.to_gpu()
    if xc != 'uhf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12 if gpu else 1.e-13, conv_tol_grad=1.e-8 if gpu else 1.e-9,
           max_cycle=160)
    if not mf.converged:
        raise RuntimeError('unconverged unrestricted reference')
    return mf


def _comm(a, b):
    return a @ b-b @ a


def driven(td, i, j, *, eta=None, eps=None, step=None, interior=0.):
    """Approach both poles with two external fields, independent of analytic kernels.

    The frequency-domain Jacobian covers all MO pairs, including both
    diagonal blocks, for both spins. Build it and the mixed source by
    differencing the unrestricted Fock commutator in all four quadrants.
    """
    mf = td._scf
    c = np.asarray(mf.mo_coeff)
    ct = c.swapaxes(1, 2)
    p0 = np.stack([np.diag(occ) for occ in mf.mo_occ])
    shape, size = p0.shape, p0.size
    f0 = np.stack([np.diag(e) for e in mf.mo_energy])
    omega, alpha, hyb = (mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
                         if hasattr(mf, 'xc') else (0., 1., 1.))

    def potential(dm):
        if not interior:
            return mf.get_veff(dm=dm)
        # One occupied beta orbital can sit at the Fermi-hole-curvature
        # boundary. Probe the physical side only by adding occupation to
        # the virtual space, extrapolating the potential to zero offset.
        vv = c @ (np.eye(shape[-1])-p0) @ ct
        if np.linalg.eigvalsh(dm+interior*vv).min() < 0.:
            raise ValueError('increase interior offset for these finite differences')
        return sum(weight*mf.get_veff(dm=dm+factor*interior*vv)
                   for factor, weight in ((1, 64/21), (2, -8/3), (4, 2/3), (8, -1/21)))

    v0 = potential(mf.make_rdm1())

    def evaluate(d):
        p = p0+d
        dm = c @ p @ ct
        # Semilocal potentials see the symmetric part. Add the exchange
        # of the skew density explicitly, with independent range separation.
        sym = .5*(dm+dm.swapaxes(1, 2))
        field = potential(sym)-v0
        if hyb:
            field -= hyb*mf.get_k(dm=dm-sym, hermi=0)
        if omega:
            field -= (alpha-hyb)*mf.get_k(dm=dm-sym, hermi=0, omega=omega)
        return _comm(f0 + ct @ field @ c, p)

    # The UHF commutator is exactly quadratic, so use large differences
    # to minimize rounding. The semilocal XC terms require small steps.
    hf = not hasattr(mf, 'xc')
    eps = eps or (.1 if hf else 1.e-5)
    step = step or (.1 if hf else .0004)
    eta = eta or (1.e-6 if hf else 2.5e-5)
    increments = np.eye(size).reshape(-1, *shape)*eps
    columns = [evaluate(p)-evaluate(-p) for p in increments]
    jacobian = np.stack(columns).reshape(size, size).T/(2*eps)

    def mixed(a, b):
        def derivative(h):
            p, m = h*(a+b), h*(a-b)
            return (evaluate(p)-evaluate(m)-evaluate(-m)+evaluate(-p))/(4*h*h)
        return (4*derivative(step)-derivative(2*step))/3

    def solve(z, rhs):
        return np.linalg.solve(z*np.eye(size)-jacobian, rhs.ravel()).reshape(shape)

    def coupling(field, root):
        x, y = td.xy[root]
        return sum((field[s, :n, n:]*(x[s]+y[s])).sum() for s, n in enumerate(mf.mol.nelec))

    # Two Hermitian fields with independent alpha and beta blocks.
    fields = np.random.default_rng(763).normal(size=(2, *shape))
    a, b = fields+fields.swapaxes(-1, -2)
    factor = -coupling(a, i)*coupling(b, j)
    if abs(factor) < .01:
        raise ValueError('weak test-field coupling')

    def residue(eta):
        za, zb = -td.e[i]+1j*eta, td.e[j]+1j*eta
        da = 1j*eta*solve(za, _comm(a, p0))
        db = 1j*eta*solve(zb, _comm(b, p0))
        q = mixed(da.real, db.real)-mixed(da.imag, db.imag)
        q = q + 1j*(mixed(da.real, db.imag)+mixed(da.imag, db.real))
        q += 1j*eta*(_comm(a, db)+_comm(b, da))
        return c @ solve(za+zb, q).real @ ct / factor

    return (4*residue(eta)-residue(2*eta))/3


def realtime(td, i, j, step):
    """Identify the beat in four independent nonlinear TD-UHF trajectories."""
    mf = td._scf
    if hasattr(mf, 'xc'):
        raise ValueError('the direct ERI propagator requires UHF')
    c = np.asarray(mf.mo_coeff)
    ct = c.swapaxes(1, 2)
    eri = td.mol.intor('int2e')
    p0 = np.stack([np.diag(occ) for occ in mf.mo_occ])
    f0 = np.stack([np.diag(e) for e in mf.mo_energy])

    def rotation(index):
        x, y = td.xy[index]
        u = np.zeros_like(p0)
        for s, n in enumerate(mf.mol.nelec):
            u[s, n:, :n] = (x[s]+y[s]).T
        return u-u.swapaxes(1, 2)

    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    r = [expm(step*(s*rotation(i)+t*rotation(j))) for s, t in signs]
    start = np.array([u @ p0 @ u.swapaxes(1, 2) for u in r], complex)

    def evolve(time, value):
        p = value.reshape(start.shape)
        d = c @ (p-p0) @ ct
        coulomb = np.einsum('pqrs,xsr->xpq', eri, d.sum(axis=1))
        exchange = np.einsum('pqrs,xyqr->xyps', eri, d)
        f = f0 + ct @ (coulomb[:, None]-exchange) @ c
        return -1j*_comm(f, p).ravel()

    times = np.linspace(0., 100., 401)
    history = solve_ivp(evolve, (0, times[-1]), start.ravel(), t_eval=times,
                        method='DOP853', rtol=2.e-12, atol=1.e-14)
    if not history.success:
        raise RuntimeError(history.message)
    p = history.y.T.reshape(len(times), 4, -1)
    mixed = np.einsum('a,tab->tb', signs.prod(axis=1), p)/(4*step**2)
    delta, total = td.e[j]-td.e[i], td.e[j]+td.e[i]
    if len(td.e) != sum(n*(len(occ)-n) for n, occ in zip(td.mol.nelec, mf.mo_occ)):
        raise ValueError('provide all positive spin-conserving frequencies')
    freqs = np.r_[delta, -delta, total, -total, td.e, -td.e]
    design = np.exp(-1j*np.outer(times, freqs))
    if np.linalg.cond(design) > 100.:
        raise ValueError('poorly conditioned frequency fit')
    coeff = np.linalg.lstsq(design, mixed, rcond=None)[0][0]
    return c @ coeff.reshape(p0.shape) @ ct


def curvature_probe():
    """One spin sits exactly at |grad rho|² = 8 rho tau at the middle point."""
    rho = np.zeros((2, 5, 3))
    rho[:, 0], rho[:, 4], rho[0, 1] = 1., .125, .3
    rho[1, 1] = [0.999, 1., 1.001]
    e, v = dft.libxc.eval_xc('MGGA_X_TPSS', rho, spin=1, deriv=1)[:2]
    return dict(libxc=dft.libxc.libxc_version(), exchange=e.tolist(), vsigma=v[1][:, 2].tolist())


def check(xc, atom=H3, pair=(0, 2)):
    td = dense(reference(xc, atom=atom), False, nroots=4)
    i, j = pair
    x = ops.transient(td, i+1, method='quadratic', return_density=True)
    n = list(x['final']).index(j+1)
    dm = x['spin_transition_density'][:, n]
    exact = driven(td, i, j)
    out = dict(xc=xc, atom=atom, pair=(i+1, j+1), energy=x['energy'][n],
               gap_to_pole=x['pole_distance'][n], f_length=x['f_length'][n],
               f_velocity=x['f_velocity'][n])
    if xc == 'tpss' and atom == H3:
        out.update(unconstrained_error=float(abs(dm-exact).max()), **curvature_probe())
        interior = []
        for offset in (2.e-5, 1.e-5, 5.e-6):
            exact = driven(td, i, j, interior=offset, eps=offset/3, eta=.0001, step=.0002)
            interior.append(float(abs(dm-exact).max()))
        out['interior_errors'] = interior
    out.update(driven=float(abs(dm-exact).max()),
               wrong_direction=float(abs(dm-exact.swapaxes(1, 2)).max()))
    if xc == 'uhf' and atom == H3:
        coarse, fine = [realtime(td, i, j, h) for h in (.001, .0005)]
        out.update(realtime=float(abs(dm-(4*fine-coarse)/3).max()))
    return out


def scan():
    """Physical H3 geometries spanning a pole in the first two roots."""
    for distance in (1.012, 1.016, 1.0168, 1.01695822, 1.0172, 1.018, 1.022):
        atom = H3.replace('H .8 ', f'H {distance} ')
        td = dense(reference(atom=atom), False, nroots=2)
        data = dict(x=distance, detuning=td.e[1]-2*td.e[0],
                    unrelaxed=ops.transient(td, method='unrelaxed')['f_length'][0])
        try:
            data['quadratic'] = ops.transient(td, method='quadratic')['f_length'][0]
        except ValueError as exc:
            if 'quadratic response pole' not in str(exc):
                raise
            data.update(quadratic=None, rejection=str(exc))
        yield data


def _timed(td, gpu, repeat):
    if gpu:
        import cupy as cp

    def clock():
        if gpu:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    elapsed = []
    for _ in range(repeat+1):
        start = clock()
        r = ops.transient(td, 'all', method='quadratic', return_density=True)
        elapsed.append(clock()-start)
    return r, dict(first_s=elapsed[0], warm_s=np.median(elapsed[1:]))


def crossover(repeat):
    """Identical UHF roots on CPU and GPU, independent of SCF and root solver times."""
    import cupy as cp
    for basis in ('sto-3g', '6-31g', 'def2-svp', 'aug-cc-pvdz', 'cc-pvtz'):
        cpu = dense(reference(atom=NH2, basis=basis), False, nroots=5)
        # Include a fresh conventional AO integral build on both sides.
        # CPU SCF may otherwise leave a packed integral tensor behind.
        cpu._scf._eri = None
        gpu = cpu._scf.to_gpu().TDHF()
        gpu.nstates, gpu.converged, gpu.e = cpu.nstates, cpu.converged, cp.asarray(cpu.e)
        gpu.xy = [tuple(tuple(cp.asarray(s) for s in xy) for xy in root) for root in cpu.xy]
        a, host_time = _timed(cpu, False, repeat)
        b, device_time = _timed(gpu, True, repeat)
        if a['backend'] != 'cpu' or b['backend'] != 'gpu':
            raise RuntimeError('expected CPU and GPU unrestricted solvers')
        delta = {key: abs(a[key]-b[key]).max()
                 for key in ('spin_transition_density', 'pole_distance', 'f_length', 'f_velocity')}
        yield dict(basis=basis, nao=cpu.mol.nao, cpu=host_time, gpu=device_time,
                   builder=[r['response_builder'] for r in (a, b)], errors=delta)


def compare(gpu, level, repeat):
    """Six native ORCA root checks and repeated ESA calls on the same references."""
    from .utd_esa_orca import DATA
    from .uxas import CASES, build_reference
    controls = json.loads(DATA.read_text())['controls']
    for system in ('nh2', 'ch2'):
        for xc in ('uhf', 'pbe', 'pbe0'):
            name = system+'-'+xc
            mf = build_reference(CASES[name+'-tda-valence'], gpu=gpu, level=level)
            if gpu:
                solver = mf.TDHF() if xc == 'uhf' else mf.TDDFT()
                td = solver.set(nstates=5, conv_tol=1.e-7, lindep=1.e-18, max_cycle=160).run()
            else:
                # All three PySCF UHF get_ab AO integral blocks are
                # independent of the two matrix builders in ops.
                td = dense(mf, False, nroots=5)
            r, timing = _timed(td, gpu, repeat)
            unrelaxed = ops.transient(td, 'all', method='unrelaxed')
            e = host(td.e)
            record = dict(model=name, level=level, nao=mf.mol.nao, backend=r['backend'],
                          response_builder=r['response_builder'],
                          matrix_residual=(max(r['matrix_residual'])
                                           if 'matrix_residual' in r else None),
                          energy=e.tolist(), root_error=max(abs(e-controls[name+'-full']['energy'])),
                          smallest_distance=min(r['pole_distance']), residual=max(r['root_residual']),
                          response_residual=max(r['response_residual']),
                          f_length=r['f_length'].tolist(), f_velocity=r['f_velocity'].tolist(),
                          unrelaxed=unrelaxed['f_length'].tolist(), initial=r['initial'].tolist(),
                          final=r['final'].tolist(), **timing)
            yield record, r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xc', nargs='+', default=MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compare', action='store_true')
    mode.add_argument('--scan', action='store_true')
    mode.add_argument('--crossover', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('provide at least one timing repetition')
    if args.gpu and not (args.compare or args.crossover):
        parser.error('use --gpu with --compare or --crossover')

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.crossover:
        for data in crossover(args.repeat):
            emit(data)
    elif args.compare and args.gpu:
        for (cpu, x), (gpu, y) in zip(compare(False, args.level, args.repeat),
                                      compare(True, args.level, args.repeat), strict=True):
            if any(cpu[key] != gpu[key] for key in ('model', 'initial', 'final')):
                raise RuntimeError('inconsistent CPU and GPU transition order')
            p, q = x['spin_transition_density'], y['spin_transition_density']
            signs = np.where((p*q).sum(axis=(0, 2, 3)) < 0., -1., 1.)
            delta = {key: abs(x[key]-y[key]).max()
                     for key in ('energy', 'pole_distance', 'f_length', 'f_velocity')}
            delta['spin_density'] = abs(p-q*signs[None, :, None, None]).max()
            emit(cpu)
            emit(gpu | dict(error_to_cpu=delta))
    elif args.compare:
        for data, _ in compare(args.gpu, args.level, args.repeat):
            emit(data)
    elif args.scan:
        for data in scan():
            emit(data)
    else:
        for xc in args.xc:
            for geometry, pair in [(H3, (0, 2)), (NH2, (0, 1))]:
                emit(check(xc, geometry, pair))
