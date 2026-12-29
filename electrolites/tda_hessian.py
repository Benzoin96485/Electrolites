"""Analytic total nuclear Hessians for isolated restricted TDA roots."""
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, lib, scf, tdscf
from pyscf.dft.gen_grid import BLKSIZE

from . import _td_response, _tda_integrals, triplet_grad
from ._nuclear_response import _origin
from ._population import array_module, host
from .soc_td import _action_ab

__all__ = ['analyze', 'kernel', 'gradient']


def _product(a, b):
    """Pairwise Frobenius contractions of nuclear derivatives."""
    return a.reshape(len(a), -1) @ b.reshape(len(b), -1).T


def _change(t, d):
    return t @ d+d @ t.transpose(0, 2, 1)


def _integrals(d):
    if array_module(d) is np:
        return _tda_integrals
    from . import _tda_gpu
    return _tda_gpu


def _bounded_response(mf, action):
    """Limit simultaneous native J/K reductions for uncached SCF integrals."""
    # Without the SCF cache each input can require two thread-local J/K
    # buffers. The native allocator may back them with large pages.
    cpu = array_module(getattr(mf, 'mo_coeff', None)) is np
    limit = 16 if cpu and getattr(mf, '_eri', None) is None else 32

    def apply(batch):
        if len(batch) <= limit:
            return action(batch)
        result = array_module(batch).empty_like(batch)
        for i, j in lib.prange(0, len(batch), limit):
            result[i:j] = action(batch[i:j])
        return result

    return apply


def _potential(mf, p, exchange, singlet=None):
    """Coulomb and exact exchange for a charge or a TDA transition density."""
    charge = singlet is None
    hartree = 1. if charge else 2.*singlet
    out = array_module(p).zeros_like(p)
    if hartree:
        out += hartree*mf.get_j(mf.mol, p, hermi=int(charge))
    for k, omega in exchange:
        out -= (.5 if charge else 1.)*k*mf.get_k(
            mf.mol, p, hermi=int(charge), omega=omega or None)
    return out


def _rhf_matrices(td, o, v, gap):
    """Reuse the standard RHF eightfold ERI cache for both response matrices."""
    mf = td._scf
    eri = mf._eri
    n = len(o)
    npair = n*(n+1)//2
    if (type(td) is not tdscf.rhf.TDA or type(mf) is not scf.hf.RHF
            or {'gen_vind', 'gen_response'} & vars(td).keys()
            or {'gen_response', 'get_j', 'get_k', 'get_jk'} & vars(mf).keys()
            or not isinstance(eri, np.ndarray) or eri.shape != (npair*(npair+1)//2,)
            or eri.dtype != np.float64 or not eri.flags.c_contiguous):
        return None, None
    # A is indexed by (ia,jb) and the orbital Hessian by (ai,bj).
    # Limit the number of half-transformed AO pairs at each step.
    no, nv = o.shape[1], v.shape[1]
    a = np.diag(gap.T.ravel())
    cp = np.diag(gap.ravel())
    for i, j in lib.prange(0, no, max(1, 128//max(no, nv))):
        c = o[:, i:j]
        ov = ao2mo.incore.general(eri, (c, v, o, v), compact=False).reshape(j-i, nv, no, nv)
        oo = ao2mo.incore.general(eri, (c, o, v, v), compact=False).reshape(j-i, no, nv, nv)
        exchange = oo.transpose(0, 2, 1, 3)
        a.reshape(no, nv, no, nv)[i:j] += 2*td.singlet*ov-exchange
        charge = 4*ov-exchange-ov.transpose(0, 3, 2, 1)
        cp.reshape(nv, no, nv, no)[:, i:j] += charge.transpose(1, 0, 3, 2)
    return cp, a


def _charge_matrix(response, o, v, gap):
    """One row per occupied-virtual perturbation, in (ai, bj) order."""
    xp = array_module(o)
    n, no = gap.size, o.shape[1]
    a = xp.diag(gap.ravel())
    for start, stop in lib.prange(0, n, 32):
        i = xp.arange(start, stop)
        z = v[:, i//no].T[:, :, None]*o[:, i % no].T[:, None, :]
        a[start:stop] += (v.T @ response(2*(z+z.transpose(0, 2, 1))) @ o).reshape(len(i), n)
    return a


def _orbitals(mf, o, v, eo, ev, s1, f1, solvent=None, a=None):
    """Solve all CP-SCF right hand sides in a parallel occupied/virtual gauge."""
    xp = array_module(o)
    response = _bounded_response(mf, _td_response._charge_response(mf, solvent))
    o1 = -.5*o @ (o.T @ s1 @ o)
    vo = v.T @ s1 @ o
    f = f1 + response(2*(o1 @ o.T+o @ o1.transpose(0, 2, 1)))
    rhs = v.T @ f @ o-vo*eo
    n = vo.shape[1]*vo.shape[2]
    if a is None:
        a = _charge_matrix(response, o, v, ev[:, None]-eo)
    u = xp.linalg.solve(a.T, -rhs.reshape(-1, n).T).T.reshape(vo.shape)
    o1 += v @ u
    v1 = -.5*v @ (v.T @ s1 @ v)-o @ (vo+u).transpose(0, 2, 1)
    f1 += response(2*(o1 @ o.T+o @ o1.transpose(0, 2, 1)))
    error = xp.max(abs(v.T @ f1 @ o+(ev[:, None]-eo)*u-vo*eo))
    return o1, v1, f1, float(error)


def _excitation(td, energy, x, rhs, min_gap, root_tol, a=None):
    """Reduced resolvent in the complete TDA space, including unsolved roots."""
    xp = array_module(x)
    rhs = rhs.transpose(0, 2, 1).reshape(len(rhs), -1)
    x = x.T.ravel()
    # Form the exact response in batches. A full identity action also
    # materializes one AO transition density per occupied-virtual pair.
    if a is None:
        action = _bounded_response(td._scf, td.gen_vind()[0])
        a, _ = _action_ab(action, x.size, True, xp)
    if not xp.allclose(a, a.T, rtol=0., atol=1e-8):
        raise ValueError('a real symmetric TDA operator is required')
    e, u = xp.linalg.eigh(.5*(a+a.T))
    k = int(xp.argmax(abs(x @ u)))
    keep = xp.arange(len(e)) != k
    gap = float(xp.min(abs(e[keep]-e[k]))) if len(e) > 1 else np.inf
    if gap < max(min_gap, 1.e-9):
        raise ValueError('degenerate or insufficiently isolated TDA root')
    if abs(e[k]-energy) > root_tol or abs(x @ u[:, k]) < 1.-1e-7:
        raise ValueError('TDA root inconsistent with the complete response operator')
    # Differentiate the normalized eigenvector in its orthogonal complement.
    projected = rhs @ u[:, keep]
    dx = (projected/(e[k]-e[keep])) @ u[:, keep].T
    residual = dx @ a-e[k]*dx+rhs-xp.outer(rhs @ u[:, k], u[:, k])
    return 2*rhs @ dx.T, gap, float(abs(residual).max())


def _stationary(mf, r, p, singlet, t, explicit):
    """Integral curvature and transition potential at fixed TDA vector."""
    d, z, w = r.ground, r.difference, r.weighted
    s1, h1, z1, p1 = explicit
    d1, r1, q1, w1 = [_change(t, m) for m in (d, z, p, w)]
    mixed = _product(d1+r1, h1)+_product(d1, z1)+2*_product(q1, p1)-_product(w1, s1)
    s = mf.get_ovlp()
    f, fz = _potential(mf, array_module(d).stack((d, z)), r.exchange)
    f += mf.get_hcore()
    tp = _potential(mf, p, r.exchange, singlet)
    tq = _potential(mf, q1, r.exchange, singlet)
    # Bilinear part of C D C^T when C varies linearly with each coordinate.
    for m, op in ((d, f+fz), (z, f), (p, 2*tp), (w, -s)):
        mixed += _product(t @ m, op @ t)
    v1 = _potential(mf, d1, r.exchange)
    h = _product(d1, v1)
    mixed += _product(r1, v1)
    h += 2*_product(q1, tq)
    h += mixed+mixed.T
    h += _integrals(d).second(mf, d, z, p, w, r.exchange, singlet)
    return h, tp, p1+tq


def _workspace(mf, pairs, kind, block_size, second, hybrid=True):
    """Estimate incremental workspace in decimal MB, excluding the input SCF."""
    mol = mf.mol
    n, m = mol.nao, 3*mol.natm
    # Adjoint Krylov basis and AO densities shared with the gradient.
    words = 80*pairs+40*n*n
    cpu = array_module(mf.mo_coeff) is np
    if second:
        # Cartesian AO derivatives, response matrices and eigensolver work.
        words += 32*m*n*n+6*pairs*pairs
    if second and cpu:
        # The direct ERI pass and batched response actions run separately.
        # At most 11 density contractions, each with nine Cartesian outputs,
        # plus per-thread reductions and a shell quartet integral buffer.
        threads = lib.num_threads()
        shell = int(np.diff(mol.ao_loc_nr()).max())
        direct = 11*9*(1+threads)*n*n+9*threads*shell**4
        transform = 0 if kind else max(128, n)*(n*(n+1)//2+ao2mo.incore.BLOCK)
        words += max(direct, transform, 6*min(32, pairs)*n*n)
    if cpu and mf._eri is None and (mol.incore_anyway or mf._is_mem_enough()):
        # PySCF may build its optional eightfold packed *undifferentiated*
        # ERI cache on the first J/K call if the input did not have one.
        npair = n*(n+1)//2
        words += npair*(npair+1)//2
    if kind:
        nvar = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[kind]
        # The polarized LXC transform carries four spin-component indices.
        derivatives = 2*(2*nvar)**(4 if second else 3)+2*(2*nvar)**2
        # The Becke denominator, numerator and product carry Cartesian
        # Hessians, while individual pair switches touch at most nine axes.
        words += block_size*(24*m*n+(8 if second else 3)*m*m+derivatives+800)
        # The SCF response generator caches rho, Vxc and Fxc over the
        # supplied grid. Include an AO evaluation batch as well.
        points = getattr(mf.grids.weights, 'size', 0)
        words += points*(4*nvar+4*nvar*nvar)
        words += min(points, 1200*BLKSIZE)*n*(2 if kind == 'LDA' else 5)
    extra = 0. if cpu else _integrals(mf.mo_coeff).workspace(mol, pairs, second, hybrid)
    return 8.e-6*words+extra


def _prepare(td, state, block_size, root_tol, max_memory, *, second):
    mf = td._scf
    if max_memory is None:
        max_memory = mf.max_memory
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or any(not isinstance(a, Real) or isinstance(a, bool) or not np.isfinite(a) or a <= 0
                   for a in (root_tol, max_memory))):
        raise ValueError('use positive tolerances, memory limit and integer block size')
    xp = array_module(mf.mo_coeff)
    if xp is not np and mf.mo_coeff.device.id != xp.cuda.runtime.getDevice():
        raise ValueError('activate the GPU holding the reference orbitals')
    solvent = None
    if getattr(mf, 'with_solvent', None) is not None:
        from . import _tda_cpcm
        td, solvent = _tda_cpcm.prepare(td)
        mf = td._scf
    if xp is not np:
        _integrals(mf.mo_coeff).check_reference(td)
    amps = _td_response._amplitudes(td, state)
    _, occ, _, plus, _, tda = amps
    if not tda:
        raise NotImplementedError('requires a Tamm-Dancoff root')
    if getattr(td, 'wfnsym', None) is not None:
        raise NotImplementedError('use the full TDA space without a symmetry filter')
    mol = mf.mol
    if len(occ) != mol.nao:
        raise NotImplementedError('requires a complete orbital basis')
    kind, exchange = _td_response._functional(mf)
    work = _workspace(mf, plus.size, kind, block_size, second, bool(exchange))
    if solvent is not None:
        work += solvent.workspace(second)
    if work > max_memory:
        raise MemoryError(f'estimated TDA derivative workspace {work:.1f} MB exceeds max_memory')
    if xp is not np:
        _integrals(mf.mo_coeff).check_memory(work)
    if kind and second:
        from . import _tda_grid
        _tda_grid.check(mf)
    c = mf.mo_coeff
    if not xp.allclose(c.T @ mf.get_ovlp() @ c, xp.eye(mol.nao), rtol=0., atol=1e-8):
        raise ValueError('nonorthonormal reference orbitals')
    if solvent is not None:
        solvent.build()
    charge = None

    def solve_adjoint(response, o, v, gap, rhs):
        nonlocal charge
        charge = _charge_matrix(_bounded_response(mf, response), o, v, gap)
        return xp.linalg.solve(charge.T, -rhs.ravel()).reshape(gap.shape)

    # Only the full GPU Hessian needs a dense CP-SCF operator here. The
    # gradient alone keeps its matrix-free Krylov adjoint on both backends.
    solver = solve_adjoint if second and xp is not np else None
    r = _td_response.quadratic(td, amps, block_size=block_size, root_tol=root_tol,
                               tol=1e-12, solvent=solvent, orbital_solver=solver)
    g = triplet_grad._contract(td, r, block_size)[0]
    if solvent is not None:
        g += host(solvent.first(r.ground, r.difference, np.sqrt(2.)*r.plus))
        if not np.isfinite(g).all():
            raise RuntimeError('nonfinite C-PCM gradient')
    return g, mf, plus, r, work, solvent, charge


def gradient(td, state=1, *, block_size=512, root_tol=1.e-7, max_memory=None):
    """Total analytic TDA gradient (Hartree/bohr), including LR-C-PCM if present.

    This first-derivative path needs only third XC derivatives. It checks
    the supplied roots and does not diagonalize the full response matrix.
    """
    return _prepare(td, state, block_size, root_tol, max_memory, second=False)[0]


def analyze(td, state=1, *, min_gap=1.e-6, block_size=512, root_tol=1.e-7, max_memory=None):
    """Total energy, gradient and Cartesian Hessian for one excited state.

    The one-based root must be isolated in its spin block. min_gap and
    root_tol are in Hartree. max_memory (MB) bounds the estimated incremental
    workspace, defaulting to the reference setting. Vacuum and linear
    response C-PCM support erf range-separated hybrids and tau-dependent
    meta-GGAs. GPU4PySCF inputs use device response solvers and contractions.
    The returned Hessian and gradient are NumPy arrays on both backends.
    See docs/M3_TDA_HESSIAN.md and docs/M3_TDA_HESSIAN_GPU.md.
    """
    if (not isinstance(min_gap, Real) or isinstance(min_gap, bool)
            or not np.isfinite(min_gap) or min_gap <= 0):
        raise ValueError('use a positive finite min_gap')
    g, mf, plus, r, work, solvent, charge = _prepare(
        td, state, block_size, root_tol, max_memory, second=True)
    mol, energy, kind = mf.mol, r.excitation, r.kind
    x, p = np.sqrt(2.)*plus, np.sqrt(2.)*r.plus
    xp = array_module(mf.mo_coeff)
    c, e, occ = mf.mo_coeff, xp.asarray(mf.mo_energy), xp.asarray(mf.mo_occ)
    o, v = c[:, occ > 0], c[:, occ == 0]
    eo, ev = e[occ > 0], e[occ == 0]
    s = mf.get_ovlp()
    with _origin(mol):
        explicit = _integrals(p).first(mf, r.ground, r.difference, p, r.exchange, td.singlet)
        s1, f1 = explicit[:2]
        f1 = f1.copy()
        if kind:
            from . import _tda_grid
            f1 += _tda_grid.first(mf, kind, r.ground, block_size)
        if solvent is not None:
            f1 += solvent.fock1()
        operator = None
        reused = charge is not None
        if xp is np:
            charge, operator = _rhf_matrices(td, o, v, ev[:, None]-eo)
        o1, v1, f1, cp = _orbitals(mf, o, v, eo, ev, s1, f1, solvent, charge)
        del charge
        t = (o1 @ o.T+v1 @ v.T) @ s
        h, trans, trans1 = _stationary(mf, r, p, td.singlet, t, explicit)
        if kind:
            hxc, txc, txc1 = _tda_grid.second(mf, r, p, td.singlet, t, block_size)
            h += hxc
            trans += txc
            trans1 += txc1
        if solvent is not None:
            hpcm, tpcm, tpcm1 = solvent.second(t)
            h += hpcm
            trans += tpcm
            trans1 += tpcm1
        # Differentiate Fvv X - X Foo + V^T T(P) O at fixed X. Within
        # each orbital block only the metric changes the MO frame.
        foo = o.T @ f1 @ o - .5*(eo[:, None]+eo)*(o.T @ s1 @ o)
        fvv = v.T @ f1 @ v - .5*(ev[:, None]+ev)*(v.T @ s1 @ v)
        rhs = fvv @ x-x @ foo+v.T @ trans1 @ o+v.T @ trans @ o1+v1.transpose(0, 2, 1) @ trans @ o
        response, gap, cptd = _excitation(td, energy, x, rhs, min_gap, root_tol, operator)
    h += response
    asymmetry = float(abs(h-h.T).max())
    if not xp.isfinite(h).all() or not np.isfinite(cp+cptd) or max(cp, cptd, asymmetry) > 1e-7:
        raise RuntimeError(f'inconsistent TDA Hessian or response residual {asymmetry=} {cp=} {cptd=}')
    hessian = (.5*(h+h.T)).reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    result = dict(hessian=host(hessian), gradient=g, energy=float(mf.e_tot)+energy, excitation=energy,
                  backend='cpu' if xp is np else 'gpu',
                  state=int(state), spin='singlet' if td.singlet else 'triplet', separation=gap,
                  root_residual=r.root_residual, orbital_residual=r.orbital_residual,
                  cpscf_residual=cp, cptda_residual=cptd, asymmetry=asymmetry, workspace_mb=work)
    if xp is not np:
        terms = ['one_electron_integrals', 'nuclear_repulsion', 'gradient_assembly']
        if kind and not _tda_grid._slater(mf):
            terms.append('spin_xc_through_lxc')
        if solvent is not None:
            terms.extend(('nucleus_surface_integrals', 'surface_ao_integral_staging'))
        result.update(device=int(c.device.id), host_terms=terms, reused_cpscf=reused)
    if solvent is not None:
        equilibrium = bool(td.equilibrium_solvation if xp is np else td.with_solvent.equilibrium_solvation)
        eps = solvent.pcm.eps
        result['cpcm'] = dict(equilibrium=equilibrium, eps=eps, surface=solvent.method,
                              transition_eps=eps if equilibrium else td.with_solvent.eps,
                              points=solvent.size, ground_energy=solvent.ground_energy,
                              coupling=solvent.coupling)
    return result


def kernel(td, state=1, **kwargs):
    """Return (atom, atom, xyz, xyz) total second derivatives in Hartree/bohr²."""
    return analyze(td, state, **kwargs)['hessian']
