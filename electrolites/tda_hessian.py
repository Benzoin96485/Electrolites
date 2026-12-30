"""Analytic total nuclear Hessians for isolated restricted TDA roots."""
from numbers import Real

import numpy as np
from pyscf import ao2mo, lib, scf, tdscf

from . import _td_reference, _td_response, _tda_integrals, triplet_grad
from ._nuclear_response import _origin
from ._population import array_module, host
from .soc_td import _action_ab

__all__ = ['analyze', 'kernel', 'gradient']


def _product(a, b):
    """Pairwise Frobenius contractions of first derivatives."""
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


def _spectrum(a, x, energy, min_gap, root_tol):
    """Locate a unit-norm reference in the complete, ordered TDA spectrum."""
    xp = array_module(a)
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
    return e, u, k, keep, gap


def _excitation(td, energy, x, rhs, min_gap, root_tol, a=None, *, return_index=False):
    """Reduced resolvent in the complete TDA space, including unsolved roots."""
    xp = array_module(x)
    rhs = rhs.transpose(0, 2, 1).reshape(len(rhs), -1)
    x = x.T.ravel()
    # Form the exact response in batches. A full identity action also
    # materializes one AO transition density per occupied-virtual pair.
    if a is None:
        action = _bounded_response(td._scf, td.gen_vind()[0])
        a, _ = _action_ab(action, x.size, True, xp)
    e, u, k, keep, gap = _spectrum(a, x, energy, min_gap, root_tol)
    # Differentiate the normalized eigenvector in its orthogonal complement.
    projected = rhs @ u[:, keep]
    dx = (projected/(e[k]-e[keep])) @ u[:, keep].T
    residual = dx @ a-e[k]*dx+rhs-xp.outer(rhs @ u[:, k], u[:, k])
    result = (2*rhs @ dx.T, gap, float(abs(residual).max()))
    return (*result, k) if return_index else result


def _stationary(mf, r, p, singlet, t, explicit, *, nuclear_second=True):
    """Integral curvature and transition potential at fixed excitation amplitudes."""
    d, z, w = r.ground, r.difference, r.weighted
    s1, h1, z1, p1 = explicit
    d1, r1, q1 = [_change(t, m) for m in (d, z, p)]
    mixed = _product(d1+r1, h1)
    if s1 is not None:
        # s1, z1 and p1 only have nuclear rows. h1 can also have
        # explicit field rows at the end of the combined batch.
        mixed[:, :len(s1)] += _product(d1, z1)+2*_product(q1, p1)-_product(_change(t, w), s1)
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
    if s1 is not None:
        if nuclear_second:
            h[:len(s1), :len(s1)] += _integrals(d).second(mf, d, z, p, w, r.exchange, singlet)
        tq[:len(s1)] += p1
    return h, tp, tq


def _prepare(td, state, block_size, root_tol, max_memory, *, second, nfields=0, fixed=False,
             full=False, min_gap=None):
    td, amps, solvent, work = _td_reference.prepare(
        td, state, block_size, root_tol, max_memory, second=second, nfields=nfields,
        fixed=fixed, tda_only=not full)
    mf = td._scf
    xp, _, _, _, _, tda = amps
    if full and tda:
        raise NotImplementedError('requires a full TD root with X and Y amplitudes')
    spectrum = None
    if full and second:
        from . import _td_resolvent
        spectrum, amps = _td_resolvent.refine(mf, td.singlet, amps, solvent, min_gap, root_tol)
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
    g = _reference_gradient(td, r, block_size, solvent, fixed)
    return g, mf, amps, r, work, solvent, charge, spectrum


def _reference_gradient(td, r, block_size, solvent, fixed):
    """Prepare the stationary gradient and the solvent charges at this root."""
    if fixed:
        if solvent is not None:
            solvent.potentials(r.ground, r.difference, np.sqrt(2.)*r.plus)
        return None
    g = triplet_grad._contract(td, r, block_size)[0]
    if solvent is not None:
        g += host(solvent.first(r.ground, r.difference, np.sqrt(2.)*r.plus))
        if not np.isfinite(g).all():
            raise RuntimeError('nonfinite C-PCM gradient')
    return g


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
    Use td_point_potential.attach before SCF for point solute potentials.
    See docs/M3_TDA_HESSIAN.md, docs/M3_TDA_HESSIAN_GPU.md and
    docs/M3_TDA_POINT_HESSIAN.md.
    """
    return _second(td, state, min_gap, block_size, root_tol, max_memory)


def _second(td, state, min_gap, block_size, root_tol, max_memory, *, fields=None,
            field_derivative=None, bias_derivative=None, full=False):
    """Nuclei, linear fields, or both in a single CP-SCF and excitation response batch.

    With both present, field_derivative contracts the explicit operator
    derivatives with the total relaxed density. Only the electronic
    coupling is included in the field blocks returned here. At finite
    bias the core includes a fixed electric field. Supply its nuclear
    derivative for the mixed block. Only field blocks are valid then.
    """
    if bias_derivative is not None and field_derivative is None:
        raise ValueError('the bias derivative requires a mixed response')
    if (not isinstance(min_gap, Real) or isinstance(min_gap, bool)
            or not np.isfinite(min_gap) or min_gap <= 0):
        raise ValueError('use a positive finite min_gap')
    data = _prepare(td, state, block_size, root_tol, max_memory, second=True,
                    nfields=0 if fields is None else len(fields),
                    fixed=fields is not None and field_derivative is None, full=full, min_gap=min_gap)
    return _assemble(td, state, min_gap, block_size, root_tol, data, fields=fields,
                     field_derivative=field_derivative, bias_derivative=bias_derivative, full=full)


def _assemble(td, state, min_gap, block_size, root_tol, data, *, fields=None,
              field_derivative=None, bias_derivative=None, full=False, pressure=None):
    """Shared stationary Hessian and signed excitation response for prepared roots."""
    nfields = 0 if fields is None else len(fields)
    fixed = fields is not None and field_derivative is None
    g, mf, amps, r, work, solvent, charge, spectrum = data
    mol, energy, kind = mf.mol, r.excitation, r.kind
    xp, _, _, plus, minus, _ = amps
    if full:
        # Use a single AO transition P = V x O^T + O y^T V^T.  The
        # exchange term needs its antisymmetric part; scalar densities
        # depend only on the sum channel.
        x, y = (plus+minus)/np.sqrt(2.), (plus-minus)/np.sqrt(2.)
        p = (r.plus+r.plus.T+r.minus-r.minus.T)/np.sqrt(2.)
    else:
        x, p = np.sqrt(2.)*plus, np.sqrt(2.)*r.plus
    c, e, occ = mf.mo_coeff, xp.asarray(mf.mo_energy), xp.asarray(mf.mo_occ)
    o, v = c[:, occ > 0], c[:, occ == 0]
    eo, ev = e[occ > 0], e[occ == 0]
    s = mf.get_ovlp()
    if nfields:
        field_gradient = host(xp.einsum('xij,ij->x', fields, r.ground+r.difference))
        if not np.isfinite(field_gradient).all():
            raise RuntimeError('nonfinite TD field gradient')
    with _origin(mol):
        if kind:
            from . import _tda_grid
        if fixed:
            # The perturbation changes only the one-electron Hamiltonian.
            # Keep the supplied matrices separate from the induced Fock terms.
            explicit = None, fields, None, None
            s1, f1 = xp.zeros_like(fields), fields.copy()
            g = field_gradient
        else:
            explicit = _integrals(p).first(mf, r.ground, r.difference, p, r.exchange, td.singlet)
            s1, f1 = explicit[:2]
            if bias_derivative is not None:
                f1 += bias_derivative(mol)
            f1 = f1.copy()
            if kind:
                f1 += _tda_grid.first(mf, kind, r.ground, block_size)
            if solvent is not None:
                f1 += solvent.fock1()
            if nfields:
                explicit = (s1, xp.concatenate((explicit[1], fields)), *explicit[2:])
                s1 = xp.concatenate((s1, xp.zeros_like(fields)))
                f1 = xp.concatenate((f1, fields))
        operator = None
        reused = charge is not None
        environment = solvent
        if pressure is not None:
            environment, operator = pressure.field, pressure.operator
            f1 += pressure.fock1()
            if not fixed:
                g += pressure.gradient
        elif xp is np and not full:
            charge, operator = _rhf_matrices(td, o, v, ev[:, None]-eo)
        o1, v1, f1, cp = _orbitals(mf, o, v, eo, ev, s1, f1, environment, charge)
        del charge
        t = (o1 @ o.T+v1 @ v.T) @ s
        h, trans, trans1 = _stationary(mf, r, p, td.singlet, t, explicit,
                                        nuclear_second=bias_derivative is None)
        if kind:
            hxc, txc, txc1 = _tda_grid.second(mf, r, p, td.singlet, t, block_size, fixed=fixed)
            h += hxc
            trans += txc
            trans1 += txc1
        if solvent is not None:
            hpcm, tpcm, tpcm1 = solvent.second(t, fixed=fixed)
            h += hpcm
            trans += tpcm
            trans1 += tpcm1
        if pressure is not None:
            hp, vp, vp1 = pressure.second(t)
            h += hp
            trans += vp
            trans1 += vp1
        # Differentiate Fvv X - X Foo + V^T T(P) O at fixed X. Within
        # each orbital block only the metric changes the MO frame.
        foo = o.T @ f1 @ o - .5*(eo[:, None]+eo)*(o.T @ s1 @ o)
        fvv = v.T @ f1 @ v - .5*(ev[:, None]+ev)*(v.T @ s1 @ v)
        rhs = fvv @ x-x @ foo+v.T @ trans1 @ o+v.T @ trans @ o1+v1.transpose(0, 2, 1) @ trans @ o
        if full:
            # Y varies the transpose orientation of P. Both right hand
            # sides use the symmetric energy matrix, before the TD metric.
            ry = (fvv @ y-y @ foo+v.T @ trans1.swapaxes(1, 2) @ o
                  + v.T @ trans.T @ o1+v1.swapaxes(1, 2) @ trans.T @ o)
            dx, dy, _, cptd = spectrum.solve(rhs, ry)
            response = 2*(_product(rhs, dx)+_product(ry, dy))
            gap, rank = spectrum.gap, spectrum.rank
        else:
            response, gap, cptd, rank = _excitation(
                td, energy, x, rhs, min_gap, root_tol, operator, return_index=True)
    h += response
    if field_derivative is not None:
        cross = field_derivative(mol, r.ground+r.difference)
        h[:-nfields, -nfields:] += cross
        h[-nfields:, :-nfields] += cross.T
    asymmetry = float(abs(h-h.T).max())
    if (not np.isfinite(g).all() or not xp.isfinite(h).all() or not np.isfinite(cp+cptd)
            or max(cp, cptd, asymmetry) > 1e-7):
        raise RuntimeError(f'inconsistent TD Hessian or response residual {asymmetry=} {cp=} {cptd=}')
    hessian = .5*(h+h.T)
    coupling = {}
    if field_derivative is not None:
        coupling = dict(field_gradient=field_gradient, field_hessian=host(hessian[-nfields:, -nfields:]),
                        mixed_hessian=host(hessian[:-nfields, -nfields:]))
        if bias_derivative is not None:
            coupling['cptd_residual' if full else 'cptda_residual'] = cptd
            return dict(separation=gap, cpscf_residual=cp, workspace_mb=work, **coupling)
        hessian = hessian[:-nfields, :-nfields]
    if not fixed:
        hessian = hessian.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    result = dict(hessian=host(hessian), gradient=g, energy=float(mf.e_tot)+energy, excitation=energy,
                  backend='cpu' if xp is np else 'gpu',
                  state=int(state), root_number=rank+1,
                  spin='singlet' if td.singlet else 'triplet', separation=gap,
                  root_residual=r.root_residual, orbital_residual=r.orbital_residual,
                  cpscf_residual=cp, cptda_residual=cptd, asymmetry=asymmetry, workspace_mb=work,
                  **coupling)
    if full:
        result['cptd_residual'] = result.pop('cptda_residual')
        result['input_root_residual'] = spectrum.input_residual
    if fixed:
        ground_gradient = host(xp.einsum('xij,ij->x', fields, r.ground))
        ground_hessian = host(_product(fields, _change(t, r.ground)))
        result.update(ground_gradient=ground_gradient, ground_hessian=ground_hessian,
                      excitation_gradient=g-ground_gradient,
                      excitation_hessian=result['hessian']-ground_hessian)
    if xp is not np:
        terms = ['one_electron_integrals']
        if not fixed:
            terms.extend(['nuclear_repulsion', 'gradient_assembly'])
        if kind and not _tda_grid._slater(mf):
            terms.append('spin_xc_through_lxc')
        if solvent is not None:
            if not fixed and not solvent.point:
                terms.append('nucleus_surface_integrals')
            terms.append('surface_ao_integral_staging')
        result.update(device=int(c.device.id), host_terms=terms, reused_cpscf=reused)
    if solvent is not None:
        result['cpcm'] = solvent.details(td)
    return result


def kernel(td, state=1, **kwargs):
    """Return (atom, atom, xyz, xyz) total second derivatives in Hartree/bohr²."""
    return analyze(td, state, **kwargs)['hessian']
