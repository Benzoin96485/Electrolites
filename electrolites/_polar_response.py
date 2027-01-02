"""Matrix-free SCF response to molecular electric and momentum perturbations."""
import numpy as np

from ._hf1e import core_only
from ._population import host


def _solve(aop, b, xp, tol, max_cycle):
    if xp is np:
        from pyscf import lib

        def solve(rhs):
            return lib.krylov(aop, rhs, tol=tol, max_cycle=max_cycle, verbose=0)
    else:
        from .nmr_uks import krylov_refined

        def solve(rhs):
            return krylov_refined(aop, rhs, tol, max_cycle)

    solution = solve(b)
    # Block QR can drop directions when residuals are nearly collinear,
    # especially near a pole. Refine unresolved columns independently.
    for _ in range(3):
        residual = b - solution - aop(solution)
        norms = xp.linalg.norm(residual, axis=1)
        active = np.flatnonzero(host(norms) > tol)
        if not len(active):
            break
        for i in active:
            step = solve(residual[i:i+1]/norms[i])
            solution[i] += step[0]*norms[i]
    return solution


def _one_electron(mf):
    return mf.mol.nelectron == 1 and not hasattr(mf, 'xc')


def _bare_hf_response(mf):
    """Check that the vacuum one-electron response reduces to the core.

    HF1e diagonalizes the core even with a DF wrapper. For iterative UHF,
    J and K cancel on an occupied orbital only if both use the same ERIs.
    RI-J with direct K leaves a density-dependent residual.
    """
    return (_one_electron(mf) and getattr(mf, 'with_solvent', None) is None
            and (not getattr(mf, 'only_dfj', False) or core_only(mf)))


def _orbitals(mf, xp, *, one_electron=False):
    mo_coeff = xp.asarray(mf.mo_coeff)
    mo_occ = host(mf.mo_occ)
    mo_energy = xp.asarray(mf.mo_energy)
    restricted = mo_coeff.ndim == 2
    if restricted:
        mo_coeff, mo_energy, mo_occ = (mo_coeff[None], mo_energy[None],
                                       mo_occ[None])
    nspin = len(mo_coeff)
    occ_fac = 2. if restricted and not one_electron else 1.
    co = [mo_coeff[s][:, mo_occ[s] > 0] for s in range(nspin)]
    cv = [mo_coeff[s][:, mo_occ[s] == 0] for s in range(nspin)]
    e_ai = [mo_energy[s][mo_occ[s] == 0][:, None]
            - mo_energy[s][mo_occ[s] > 0][None, :] for s in range(nspin)]
    if one_electron:
        # PySCF HF1e diagonalizes the core, whereas a regular UHF SCF
        # can put J-K into its virtual block. Use a single consistent
        # one-particle Hamiltonian and no induced two-electron field.
        core = xp.asarray(mf.get_hcore())
        for s, (o, v) in enumerate(zip(co, cv)):
            if o.shape[1] and v.shape[1]:
                h = core if core.ndim == 2 else core[s]
                ev, rotation = xp.linalg.eigh(v.T @ h @ v)
                cv[s] = v @ rotation
                e_ai[s] = ev[:, None]-(o.T @ h @ o)
    return co, cv, e_ai, restricted, occ_fac


def _project(operators, spaces, xp):
    co, cv = spaces[:2]
    return xp.hstack([(v.T @ operators @ o).reshape(len(operators), -1)
                      for o, v in zip(co, cv)])


def _channels(mf, h, spaces, xp, tol, max_cycle, freq=0., odd=False, *,
              orbitals=False, density=False, current=None):
    """Solve in the even and odd combinations (X+Y)/2 and (X-Y)/2.

    At imaginary frequency remove i from the odd combination. For a real
    SCF kernel the symmetric and antisymmetric densities are invariant
    subspaces, so both channels fit in one real, nonsymmetric AO response.
    """
    co, cv, gaps, restricted, fac = spaces
    gap = xp.concatenate([e.ravel() for e in gaps])
    if not gap.size or not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('positive, finite occupied-virtual gaps required')
    w = abs(freq)
    imaginary = bool(np.imag(freq))
    dynamic = w != 0
    if odd and dynamic:
        raise ValueError('the odd source is only used in the static first solve')
    kernel = xp.zeros_like if _bare_hf_response(mf) else mf.gen_response(
        hermi=0 if dynamic or odd else 1)

    def resp(dms):
        dm = dms[0] if restricted else xp.stack(dms)
        induced = xp.asarray(kernel(dm))
        if current is not None and (dynamic or odd):
            # The dynamic density contains both channels. The odd part
            # is the coefficient of the imaginary perturbation.
            anti = dm if odd else .5*(dm-dm.swapaxes(-1, -2))
            induced = induced+current.response(anti)
        return induced[None] if restricted else induced

    def unpack(u):
        offset = 0
        for e in gaps:
            yield u[:, offset:offset+e.size].reshape(len(u), *e.shape)
            offset += e.size

    def densities(u, sign=1):
        for v, a, o in zip(cv, unpack(u), co):
            d = (v @ a @ o.T)*fac
            yield d + sign*d.swapaxes(1, 2)

    def apply(z):
        """Unscaled orbital equations, induced densities and potentials."""
        u = z[:, :gap.size]
        dms = list(densities(u, -1 if odd else 1))
        if dynamic:
            v = z[:, gap.size:]
            for d, dm_odd in zip(dms, densities(v, -1)):
                d += dm_odd
        f = resp(dms)
        vo = xp.hstack([(a.T @ t @ o).reshape(len(z), -1) for a, t, o in zip(cv, f, co)])
        if not dynamic:
            return gap*u + vo, dms, f, None
        ov = xp.hstack([(a.T @ t.swapaxes(1, 2) @ o).reshape(len(z), -1)
                         for a, t, o in zip(cv, f, co)])
        pu = gap*u + .5*(vo+ov)
        even_lhs = pu + (w if imaginary else -w)*v
        odd_lhs = gap*v + .5*(vo-ov) - w*u
        return xp.hstack((even_lhs, odd_lhs)), dms, f, pu

    if dynamic and not imaginary:
        # Bound the preconditioner at a bare orbital gap. The physical
        # shifted equations above retain the requested frequency exactly.
        minus = gap-w
        minus = xp.where(abs(minus) < .1, xp.where(minus < 0, -.1, .1), minus)

    def precondition(z):
        if not dynamic:
            return z/gap
        u, v = xp.split(z, 2, axis=1)
        if imaginary:
            denom = gap**2+w**2
            return xp.hstack(((gap*u-w*v)/denom, (gap*v+w*u)/denom))
        x, y = (u+v)/minus, (u-v)/(gap+w)
        return .5*xp.hstack((x+y, x-y))

    rhs = -xp.hstack((h, xp.zeros_like(h))) if dynamic else -h

    def aop(z):
        block = z.reshape(-1, rhs.shape[1])
        return precondition(apply(block)[0])-block

    sol = _solve(aop, precondition(rhs), xp, tol, max_cycle)
    lhs, dms, f, pu = apply(sol)
    residual = float(abs(lhs-rhs).max())
    if not np.isfinite(residual) or residual > max(1e-7, 20*tol):
        raise RuntimeError(f'unconverged electric response (max residual {residual:.3g})')
    if density:
        # Only the even channel contributes to a real density observable.
        return sum(densities(sol)) if dynamic else sum(dms), residual
    if orbitals:
        return dict(us=list(unpack(sol)), co=co, cv=cv, occ_fac=fac,
                    restricted=restricted, nspin=len(co), dms=dms, v1=f, residual=residual)
    return sol[:, :gap.size], pu, residual


def static_response(mf, int_r, xp, tol, max_cycle):
    """First-order orbitals and densities for atomic response and the 2n+1 rule."""
    spaces = _orbitals(mf, xp, one_electron=_bare_hf_response(mf))
    data = _channels(mf, _project(int_r, spaces, xp), spaces, xp, tol, max_cycle,
                     orbitals=True)
    data['int_r'] = int_r
    return data


def density_response(mf, operators, xp, tol, max_cycle, freq=0., *, current=None):
    """Even spin-summed AO density response to time-even operators."""
    spaces = _orbitals(mf, xp, one_electron=_bare_hf_response(mf))
    return _channels(mf, _project(operators, spaces, xp), spaces, xp, tol, max_cycle,
                     freq, density=True, current=current)


def velocity_response(mf, momentum, xp, tol, max_cycle, freq, dipole=None, *, current=None):
    """Momentum and modified velocity tensors, including the analytic zero limit.

    Write M=A-B, P=A+B, t=M^-1 p and x=(P-z² M^-1)^-1 t. The response
    to momentum is P x. The usual subtracted tensor is proportional to
    t.T @ x. Neither formula needs division by z nor subtraction of two
    near-equal tensors. _channels solves with a negative source.
    """
    spaces = _orbitals(mf, xp, one_electron=_bare_hf_response(mf))
    p = _project(momentum, spaces, xp)
    minus_t, _, r0 = _channels(mf, p, spaces, xp, tol, max_cycle, odd=True, current=current)
    weight = 2*spaces[-1]
    k0 = -weight*(p @ minus_t.T)
    x, px, r = _channels(mf, minus_t, spaces, xp, tol, max_cycle, freq, current=current)
    values = dict(velocity=k0 if freq == 0 else weight*(p @ px.T),
                  velocity_static=k0, modified_velocity=-weight*(minus_t @ x.T),
                  velocity_static_residual=r0, velocity_residual=max(r0, r))
    if dipole is not None:
        length = _project(dipole, spaces, xp)
        values['length_velocity'] = weight*(length @ x.T)
    return values


def susceptibility(mf, operators, xp, tol, max_cycle, freq=0., velocity=False, *, current=None):
    """Return a real response tensor and its unpreconditioned orbital residual."""
    if velocity and freq:
        values = velocity_response(mf, operators, xp, tol, max_cycle, freq, current=current)
        return values['velocity'], values['velocity_residual']
    spaces = _orbitals(mf, xp, one_electron=_bare_hf_response(mf))
    h = _project(operators, spaces, xp)
    u, _, residual = _channels(mf, h, spaces, xp, tol, max_cycle, freq, odd=velocity,
                                current=current)
    return -2*spaces[-1]*(h @ u.T), residual
