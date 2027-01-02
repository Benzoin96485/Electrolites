"""Restricted TD response and shared orbital equation solvers."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import _td_grid
from ._population import array_module, host, real_array
from .soc_td import _reference


@dataclass
class Response:
    ground: object
    difference: object
    plus: object
    minus: object
    weighted: object
    orbital_residual: float
    root_residual: float
    kind: str | None
    exchange: tuple
    excitation: float
    tda: bool


def _check_environment(td):
    mol = td._scf.mol
    if (getattr(td._scf, 'with_df', None) is not None or
            getattr(td, 'with_solvent', None) is not None or
            hasattr(mol, 'lattice_vectors') or mol.cart or np.any(mol.atom_charges() == 0) or
            getattr(td._scf, 'disp', None) or getattr(td._scf, 'mm_mol', None) is not None):
        raise NotImplementedError('requires conventional molecular HF/KS in a spherical basis')


def _energy(td, state, manifold=()):
    if (not isinstance(state, Integral) or isinstance(state, bool) or state < 1 or
            td.xy is None or td.e is None or state > min(len(td.xy), len(td.e))):
        raise ValueError('choose a computed one-based state')
    flags = np.atleast_1d(host(td.converged))
    if flags.shape != (len(td.xy),) or not flags[state-1]:
        raise ValueError('requested TD root did not converge')
    energies = host(td.e)
    if energies.shape != (len(td.xy),):
        raise ValueError('expected one energy per TD root')
    e = energies[state-1]
    if not np.isrealobj(e) or not np.isfinite(e) or e <= 0:
        raise ValueError('expected a positive real excitation energy')
    outside = np.delete(energies, np.asarray((state, *manifold))-1)
    if np.any(abs(outside-e) < 1e-9):
        raise NotImplementedError('degenerate TD states require a subspace treatment')
    return float(e)


def _amplitudes(td, state, *, manifold=(), scalar_ecp=False):
    mol, occ, no = _reference(td._scf, scalar_ecp=scalar_ecp)
    if scalar_ecp and mol.has_ecp_soc():
        raise NotImplementedError('spin-orbit ECPs require spinors')
    _check_environment(td)
    if not isinstance(getattr(td, 'singlet', None), (bool, np.bool_)):
        raise NotImplementedError('requires a restricted singlet or triplet')
    frozen = getattr(td, 'frozen', None)
    if frozen is not None and not (isinstance(frozen, Integral) and frozen == 0):
        raise NotImplementedError('frozen TD orbitals require additional orbital response')
    e = _energy(td, state, manifold)
    xp = array_module(td._scf.mo_coeff)
    x, y = td.xy[state-1]
    x = real_array(xp, x, 'X')
    tda = np.isscalar(y) and y == 0
    y = xp.zeros_like(x) if tda else real_array(xp, y, 'Y')
    if x.shape != (no, len(occ)-no) or x.shape != y.shape:
        raise ValueError('expected occupied-by-virtual amplitudes')
    if abs(2*float(xp.sum(x*x-y*y))-1.) > 1e-6:
        raise ValueError('invalid restricted X/Y normalization')
    return xp, occ, e, (x+y).T, (x-y).T, tda


def _functional(mf):
    if not hasattr(mf, 'xc'):
        return None, ((1., 0.),)
    from pyscf.dft import libxc
    ni = mf._numint
    kind = ni._xc_type(mf.xc)
    if mf.do_nlc() or kind not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('requires semilocal XC without NLC')
    if kind == 'MGGA' and libxc.needs_laplacian(mf.xc):
        raise NotImplementedError('Laplacian-dependent XC')
    ni.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if omega < 0:
        raise NotImplementedError('negative range separation')
    terms = [(hyb, 0.)]
    if omega:
        terms.append((alpha-hyb, omega))
    return kind, tuple((float(k), float(w)) for k, w in terms if k)


def _adjoint(aop, b, tol, max_cycle, xp):
    """Solve a gap-preconditioned orbital system with one right hand side."""
    if float(xp.linalg.norm(b)) < tol:
        z = xp.zeros_like(b)
    elif xp is np:
        from scipy.sparse.linalg import LinearOperator, gmres
        # Normalized Arnoldi vectors keep late directions above absolute
        # integral screening thresholds, also for metal core orbitals.
        mat = LinearOperator((b.size, b.size), matvec=lambda x: x+aop(x), dtype=b.dtype)
        z, info = gmres(mat, b.ravel(), atol=tol, rtol=0, restart=max_cycle, maxiter=1)
        if info:
            raise RuntimeError('orbital response GMRES did not converge')
    else:
        from .nmr_uks import krylov_refined
        z = krylov_refined(aop, b, tol, max_cycle)
    return z


def _relax(response, o, v, gap, rhs, tol, max_cycle, xp, orbital_solver=None):
    """Solve the charge-channel adjoint and check it before preconditioning."""
    def potential(z):
        d = v @ z.reshape(gap.shape) @ o.T
        return response(d+d.T)

    def aop(z):
        return (2*(v.T @ potential(z) @ o)/gap).reshape(z.shape)

    if orbital_solver is None:
        b = (-rhs/gap).reshape(1, -1)
        z = _adjoint(aop, b, tol, max_cycle, xp).reshape(gap.shape)
    else:
        # A Hessian driver can reuse its CP-SCF matrix. Still check the
        # unpreconditioned equation with the original response action.
        z = orbital_solver(response, o, v, gap, rhs)
    vz = potential(z)
    residual = float(abs(rhs + z*gap + 2*v.T @ vz @ o).max())
    if not np.isfinite(residual) or residual > max(1e-8, 20*tol):
        raise RuntimeError(f'unconverged orbital response (residual {residual:.3g})')
    return z, vz, residual


def solve(td, state, *, block_size=4096, tol=1e-10, max_cycle=80, root_tol=1e-6):
    """Form the relaxed difference density and energy-weighted density."""
    return quadratic(td, _amplitudes(td, state), block_size=block_size, tol=tol,
                     max_cycle=max_cycle, root_tol=root_tol)


def _charge_response(mf, solvent=None):
    """The reference orbitals relax with the static dielectric in both TD regimes."""
    bare = mf.gen_response(singlet=None, hermi=1)
    if solvent is None:
        return bare
    return lambda dm: bare(dm)+solvent.response(dm)


def quadratic(td, amplitudes, partner=None, sign=1, *, block_size=4096, tol=1e-10,
              max_cycle=80, root_tol=1e-6, solvent=None, orbital_solver=None,
              window=None, extra_source=None):
    """Evaluate the response for one root or (I ± F)/sqrt(2).

    The adjoint and weighted density are quadratic forms. For a superposition
    the eigenvector check must mix the two energy-weighted vectors separately.
    A fixed window supplies the occupied/occupied and virtual/virtual
    density terms from the residual outside the selected pair space.
    """
    if (any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1
            for n in (max_cycle, block_size))
            or any(not np.isfinite(t) or t <= 0 for t in (tol, root_tol))):
        raise ValueError('invalid block size, cycle count or residual tolerance')
    xp, occ, energy, plus, minus, tda = amplitudes
    ep, em = energy*plus, energy*minus
    if partner is not None:
        _, _, other, p2, m2, _ = partner
        scale = 1/np.sqrt(2.)
        ep, em = scale*(ep+sign*other*p2), scale*(em+sign*other*m2)
        plus, minus = scale*(plus+sign*p2), scale*(minus+sign*m2)
        energy = .5*(energy+other)
    mf = td._scf
    kind, terms = _functional(mf)
    c = mf.mo_coeff
    o, v = c[:, occ > 0], c[:, occ == 0]
    e = xp.asarray(mf.mo_energy)
    eo, ev = e[occ > 0], e[occ == 0]
    gap = ev[:, None]-eo
    if not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')
    d0 = 2*o @ o.T
    oo = -(plus.T @ plus + minus.T @ minus)
    vv = plus @ plus.T + minus @ minus.T
    p, m = v @ plus @ o.T, v @ minus @ o.T
    fp, fm = xp.zeros_like(d0), xp.zeros_like(d0)
    if kind:
        fp, k = _td_grid.source(mf, kind, d0, (p+p.T)*.5, xp, block_size, td.singlet)
    # Opposite alpha and beta transitions cancel the triplet Coulomb
    # term. The antisymmetric channel carries only exact exchange.
    if td.singlet:
        fp += 2*mf.get_j(mf.mol, p+p.T, hermi=1)
        if solvent is not None:
            fp += 2*solvent.response(p+p.T, transition=True)
    for coeff, omega in terms:
        kp, km = mf.get_k(mf.mol, xp.stack((p, m)), hermi=0, omega=omega or None)
        fp -= coeff*(kp+kp.T)
        fm -= coeff*(km-km.T)
    channels = [(plus, fp), (minus, fm)]
    rp = gap*plus + v.T @ fp @ o - em
    rm = gap*minus + v.T @ fm @ o - ep
    if window is None:
        err = abs((rp+rm)*.5).max() if tda else xp.maximum(abs(rp).max(), abs(rm).max())
    else:
        err, doo, dvv = window.project(plus, minus, rp, rm, tda, eo, ev)
        oo += doo
        vv += dvv
        del doo, dvv
    err = float(err)
    if not np.isfinite(err) or err > root_tol:
        raise RuntimeError(f'TD eigenvector residual {err:.3g} exceeds {root_tol:.3g}')
    diff = o @ oo @ o.T + v @ vv @ v.T
    response = _charge_response(mf, solvent)
    f0 = 2*response(diff)
    if kind:
        f0 += 2*k
    if extra_source is not None:
        f0 += 2*extra_source
    rhs = v.T @ f0 @ o
    for a, f in channels:
        rhs += (v.T @ f @ v).T @ a - a @ (o.T @ f @ o).T
    z, vz, res = _relax(response, o, v, gap, 2*rhs, tol, max_cycle, xp, orbital_solver)
    relax = v @ z @ o.T
    diff += .5*(relax+relax.T)
    # Energy-weighted density for the moving AO metric. Only its
    # symmetric part contributes to the overlap derivative.
    woo = o.T @ (f0+vz) @ o + (oo + 2*xp.eye(len(eo)))*(.5*(eo[:, None]+eo))
    wvv = vv*(.5*(ev[:, None]+ev))
    wvo = z*eo
    for a, f in channels:
        block = v.T @ f @ o
        woo += block.T @ a
        wvv += a @ block.T
        wvo += 2*a @ (o.T @ f @ o).T
    w = o @ woo @ o.T + v @ wvv @ v.T + v @ wvo @ o.T
    return Response(d0, diff, p, m, (w+w.T)*.5, res, err, kind, terms, energy, tda)
