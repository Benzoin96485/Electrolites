"""Orbital response of a real spin-conserving UHF or UKS excitation."""
from numbers import Real

import numpy as np

from . import _td_grid, _td_response
from ._population import array_module, real_array


def prepare(td, c, occ, tda, *, block_size=4096, max_cycle=80, derivatives=False,
            second=False, nfields=0, fixed=False, max_memory=None, spectrum_only=False):
    """Validate an unrestricted reference and separate any LR-C-PCM fields."""
    from . import _tda_cpcm, _td_reference
    xp = array_module(c)
    if xp is np:
        from pyscf.scf.uhf import UHF
        from pyscf.tdscf.uhf import TDA, TDHF
    else:
        from gpu4pyscf.scf.uhf import UHF
        from gpu4pyscf.tdscf.uhf import TDA, TDHF
        if c.device.id != xp.cuda.runtime.getDevice():
            raise ValueError('activate the GPU holding the reference orbitals')
        if td._scf.mo_coeff.dtype != xp.float64:
            raise NotImplementedError('GPU derivatives require double precision orbitals')
    if not isinstance(td._scf, UHF) or not isinstance(td, (TDA, TDHF)):
        raise NotImplementedError('use native UHF or UKS spin-conserving TDA, TDHF or TDDFT')
    if tda == isinstance(td, TDHF):
        raise ValueError('inconsistent TDA or full TD solver and X/Y amplitudes')
    if getattr(td, 'wfnsym', None) is not None:
        raise NotImplementedError('use the full response space without a symmetry filter')
    bare, solvent = td, None
    if getattr(td._scf, 'with_solvent', None) is not None:
        bare, solvent = _tda_cpcm.prepare(td, unrestricted=True)
    mf = bare._scf
    _td_response._check_environment(bare)
    if (not isinstance(mf.max_memory, Real) or isinstance(mf.max_memory, bool)
            or not np.isfinite(mf.max_memory) or mf.max_memory <= 0):
        raise ValueError('use a positive finite SCF memory limit')
    if mf.e_tot is None or not np.isfinite(float(mf.e_tot)):
        raise ValueError('require a finite SCF energy')
    n = mf.mol.nao
    if tuple(occ.sum(axis=1)) != mf.mol.nelec:
        raise ValueError('inconsistent unrestricted occupations')
    if c.shape != (2, n, n):
        raise NotImplementedError('requires both complete orbital bases')
    if not xp.allclose(c.swapaxes(1, 2) @ mf.get_ovlp() @ c, xp.eye(n), rtol=0., atol=1.e-8):
        raise ValueError('nonorthonormal unrestricted reference orbitals')
    kind, exchange = _td_response._functional(mf)
    pairs = sum(k*(n-k) for k in mf.mol.nelec)
    work = _td_reference._workspace(mf, pairs, kind, block_size, second, bool(exchange), max_cycle,
                                    nfields=nfields, fixed=fixed, full=not tda)
    work += 8.e-6*40*n*n
    if second:
        m = nfields+(0 if fixed else 3*mf.mol.natm)
        # Two independent orbital frames and both AO spin responses.
        work += 8.e-6*(48*m*n*n+6*pairs*pairs+8*m*pairs+128*n*n)
        if kind:
            from . import _tda_grid
            _tda_grid.check(mf, fixed=fixed)
            work += 8.e-6*block_size*(16*m*n+220*m+4800)
    elif spectrum_only:
        # Refine just the first derivative without requiring fourth XC
        # derivatives, Becke Hessians or second surface-integral batches.
        work += 8.e-6*(24*pairs*pairs+12*min(pairs, 32)*n*n+128*n*n)
    if solvent is not None:
        if derivatives or second:
            work += solvent.workspace(second, nfields=nfields, fixed=fixed)
        else:
            g = solvent.size
            work += 8.e-6*(4*g*g+3*g*n*n+10*g)
    if work > (mf.max_memory if max_memory is None else max_memory):
        raise MemoryError(f'estimated TD response workspace {work:.1f} MB exceeds max_memory')
    if xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    if solvent is not None:
        solvent.build()
        solvent.check_ground(mf)
    return bare, solvent, work


def _coupled(response, occupied, virtual, gaps, rhs, xp, tol, max_cycle, solve=None):
    """Solve one coupled system, including occupied and virtual spectators."""
    gap = xp.concatenate([g.ravel() for g in gaps])
    source = xp.concatenate([a.ravel() for a in rhs])
    if not gap.size or not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')

    def density(z):
        parts = xp.split(z.ravel(), [gaps[0].size])
        d = xp.stack([v @ a.reshape(g.shape) @ o.T
                      for a, g, o, v in zip(parts, gaps, occupied, virtual)])
        return d + d.swapaxes(1, 2)

    def potential(dm):
        f = response(dm)
        return xp.concatenate([(v.T @ a @ o).ravel()
                               for a, o, v in zip(f, occupied, virtual)])

    def aop(z):
        return (potential(density(z))/gap).reshape(z.shape)

    if solve is None:
        b = (-source/gap).reshape(1, -1)
        z = _td_response._adjoint(aop, b, tol, max_cycle, xp).ravel()
    else:
        z = solve(source[None])[0]
    d = density(z)
    residual = float(abs(source + gap*z + potential(d)).max())
    if not np.isfinite(residual) or residual > max(1e-8, 20*tol):
        raise RuntimeError(f'unconverged orbital response (residual {residual:.3g})')
    return d*.5, residual


def _frozen(c, energy, active, source, xp):
    """Response between active and frozen orbitals of the same occupation."""
    frozen = c[:, ~active]
    denom = energy[active] - energy[~active, None]
    if bool(xp.any(abs(denom) < 1e-9)):
        raise NotImplementedError('degenerate active and frozen orbitals')
    return frozen @ ((frozen.T @ source)/denom) @ c[:, active].T


def correction(td, state, c, occ, keep, amplitudes, tda, densities, *,
               block_size=4096, tol=1e-10, max_cycle=80, root_tol=1e-6, solvent=None,
               derivatives=False, separate_weights=False, orbital_solver=None, extra_source=None,
               scalar_ecp=False, windows=None):
    """Return the spin AO correction and both unpreconditioned residuals.

    Input amplitudes and densities have already passed the shape, reality
    and metric checks in excited_population.densities.
    """
    mf = td._scf
    _td_response._check_environment(td)
    # At fixed geometry a scalar ECP enters only through the reference
    # Hamiltonian. Its nuclear derivatives are outside this density path.
    allow_ecp = (scalar_ecp and not derivatives and solvent is None
                 and not mf.mol.has_ecp_soc())
    if ((mf.mol.has_ecp() and not allow_ecp) or getattr(mf.mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'with_solvent', None) is not None
            or tuple(occ.sum(axis=1)) != mf.mol.nelec):
        raise NotImplementedError('requires molecular all-electron UHF or UKS')
    if windows is not None and not keep.all():
        raise NotImplementedError('projected adjoints require full spin amplitudes')
    energy = _td_response._energy(td, state)
    kind, exchange = _td_response._functional(mf)
    xp = array_module(c)
    eps = real_array(xp, mf.mo_energy, 'orbital energies')
    if eps.shape != occ.shape:
        raise ValueError('expected one energy per orbital and spin')

    # The transition returned to the caller has X in the ov block. Its
    # transpose minus itself is the antisymmetric X-Y channel in vo order.
    t = densities['transition']
    plus_dm = t + t.swapaxes(1, 2)
    bare = mf.gen_response(hermi=1)
    if solvent is None:
        response = bare
        fp = bare(plus_dm)
    else:
        # A common potential acts on both spins, sourced by their sum.
        # Use the TD dielectric only for the X+Y transition. Orbital-gap
        # derivatives and all SCF rotations see the static reaction field.
        def response(dm):
            return bare(dm)+solvent.response(dm[0]+dm[1])

        fp = bare(plus_dm)+solvent.response(plus_dm.sum(axis=0), transition=True)
    fm = xp.zeros_like(t)
    for coeff, omega in exchange:
        k = mf.get_k(mf.mol, t, hermi=0, omega=omega or None)
        fm += coeff*(k - k.swapaxes(1, 2))

    occupied, virtual, gaps, rhs, errors = [], [], [], [], []
    frozen = xp.zeros_like(t)
    if derivatives:
        columns = xp.empty_like(t)
    for s, (x, y) in enumerate(amplitudes):
        io, iv = occ[s] > 0, occ[s] == 0
        o, v = c[s][:, io], c[s][:, iv]
        eo, ev = eps[s, io], eps[s, iv]
        ko, kv = keep[s, io], keep[s, iv]
        oa, va = o[:, ko], v[:, kv]
        gap = ev[kv, None]-eo[ko]
        p, m = (x+y).T, (x-y).T
        rp = gap*p + va.T @ fp[s] @ oa - energy*m
        rm = gap*m + va.T @ fm[s] @ oa - energy*p
        # TDA solves only the sum of the two channel equations.
        if windows is None:
            errors.extend([.5*(rp+rm)] if tda else [rp, rm])
        else:
            err, doo, dvv = windows[s].project(p, m, rp, rm, tda, eo, ev)
            errors.append(xp.asarray(err))
            # The sum of <P,M> over both spin sectors is one.
            # Each spin Lagrangian contributes half the spatial closed-shell
            # prefactor. Include both same-occupation rotation blocks in
            # the density before applying the coupled alpha/beta response.
            frozen[s] = .5*(o @ doo @ o.T + v @ dvv @ v.T)

        # Derivatives with respect to active occupied and virtual columns.
        do = fp[s].T @ va @ p + fm[s].T @ va @ m
        dv = fp[s] @ oa @ p.T + fm[s] @ oa @ m.T
        if derivatives:
            columns[s] = .5*(do @ oa.T + dv @ va.T)
        b = xp.zeros((v.shape[1], o.shape[1]))
        b[:, ko] += v.T @ do
        b[kv] -= dv.T @ o
        if not ko.all():
            frozen[s] += _frozen(o, eo, ko, do, xp)
        if not kv.all():
            frozen[s] += _frozen(v, ev, kv, dv, xp)
        occupied.append(o)
        virtual.append(v)
        gaps.append(ev[:, None]-eo)
        rhs.append(b)

    err = float(abs(xp.concatenate([r.ravel() for r in errors])).max())
    if not np.isfinite(err) or err > root_tol:
        raise RuntimeError(f'TD eigenvector residual {err:.3g} exceeds {root_tol:.3g}')
    frozen = .5*(frozen + frozen.swapaxes(1, 2))
    f0 = response(densities['difference'] + frozen)
    if extra_source is not None:
        f0 += extra_source
    if kind:
        f0 += _td_grid.unrestricted_kxc(
            mf, kind, densities['ground'], .5*plus_dm, xp, block_size)
    for b, v, o, f in zip(rhs, virtual, occupied, f0):
        b += 2*v.T @ f @ o
    z, residual = _coupled(response, occupied, virtual, gaps, rhs, xp, tol, max_cycle, orbital_solver)
    if derivatives:
        # The symmetric part of the derivative with respect to orbital
        # columns multiplies -dS. Include the occupied and virtual gap
        # blocks, the relaxed charge response, and both transition channels.
        # Keep the same-occupation rotations in total and in f0. The
        # unprojected column derivatives also retain the excluded rows.
        total = densities['unrelaxed'] + z + frozen
        ct = c.swapaxes(1, 2)
        weighted = (c*eps[:, None, :]) @ ct @ mf.get_ovlp() @ total
        columns += (f0+response(z)) @ densities['ground']
        weighted += c @ ct @ columns
        w = .5*(weighted+weighted.swapaxes(1, 2))
        return z + frozen, residual, err, w if separate_weights else w.sum(axis=0)
    return z + frozen, residual, err
