"""Matrix-free SCF response to molecular electric and momentum perturbations."""
import numpy as np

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


def _orbitals(mf, xp):
    mo_coeff = xp.asarray(mf.mo_coeff)
    mo_occ = host(mf.mo_occ)
    mo_energy = xp.asarray(mf.mo_energy)
    restricted = mo_coeff.ndim == 2
    if restricted:
        mo_coeff, mo_energy, mo_occ = (mo_coeff[None], mo_energy[None],
                                       mo_occ[None])
    nspin = len(mo_coeff)
    occ_fac = 2. if restricted else 1.
    co = [mo_coeff[s][:, mo_occ[s] > 0] for s in range(nspin)]
    cv = [mo_coeff[s][:, mo_occ[s] == 0] for s in range(nspin)]
    e_ai = [mo_energy[s][mo_occ[s] == 0][:, None]
            - mo_energy[s][mo_occ[s] > 0][None, :] for s in range(nspin)]
    return co, cv, e_ai, restricted, occ_fac


def _response(mf, operators, xp, tol, max_cycle, freq=0., velocity=False, *, orbitals=False):
    """Solve in the even and odd combinations (X+Y)/2 and (X-Y)/2.

    At imaginary frequency remove i from the odd combination. For a real
    SCF kernel the symmetric and antisymmetric densities are invariant
    subspaces, so both channels fit in one real, nonsymmetric AO response.
    """
    co, cv, gaps, restricted, fac = _orbitals(mf, xp)
    gap = xp.concatenate([e.ravel() for e in gaps])
    if not gap.size or not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('positive, finite occupied-virtual gaps required')
    n = len(operators)
    h = xp.hstack([(v.T @ operators @ o).reshape(n, -1) for o, v in zip(co, cv)])
    w = abs(freq)
    imaginary = bool(np.imag(freq))
    dynamic = w != 0
    kernel = mf.gen_response(hermi=0 if dynamic or velocity else 1)

    def resp(dms):
        if restricted:
            return xp.asarray(kernel(dms[0]))[None]
        return xp.asarray(kernel(xp.stack(dms)))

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
        dms = list(densities(u, -1 if velocity else 1))
        if dynamic:
            v = z[:, gap.size:]
            for d, odd in zip(dms, densities(v, -1)):
                d += odd
        f = resp(dms)
        vo = xp.hstack([(a.T @ t @ o).reshape(len(z), -1) for a, t, o in zip(cv, f, co)])
        if not dynamic:
            return gap*u + vo, dms, f
        ov = xp.hstack([(a.T @ t.swapaxes(1, 2) @ o).reshape(len(z), -1)
                         for a, t, o in zip(cv, f, co)])
        even = gap*u + .5*(vo+ov) + (w if imaginary else -w)*v
        odd = gap*v + .5*(vo-ov) - w*u
        return xp.hstack((even, odd)), dms, f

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
    lhs, dms, f = apply(sol)
    residual = float(abs(lhs-rhs).max())
    if not np.isfinite(residual) or residual > max(1e-7, 20*tol):
        raise RuntimeError(f'unconverged electric response (max residual {residual:.3g})')
    if orbitals:
        return dict(us=list(unpack(sol)), co=co, cv=cv, int_r=operators, occ_fac=fac,
                    restricted=restricted, nspin=len(co), dms=dms, v1=f, residual=residual)
    tensor = -2*fac*(h @ sol[:, :h.shape[1]].T)
    return tensor, residual


def static_response(mf, int_r, xp, tol, max_cycle):
    """First-order orbitals and densities for atomic response and the 2n+1 rule."""
    return _response(mf, int_r, xp, tol, max_cycle, orbitals=True)


def susceptibility(mf, operators, xp, tol, max_cycle, freq=0., velocity=False):
    """Return a real response tensor and its unpreconditioned orbital residual."""
    return _response(mf, operators, xp, tol, max_cycle, freq, velocity)
