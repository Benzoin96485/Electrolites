"""Static CIS and TDHF Raman derivatives from first- and second-order field response."""
import numpy as np

from . import _td_reference, _td_response, tda_hessian
from ._nuclear_response import _origin
from ._population import array_module, host
from .soc_td import _action_ab

# Each array holds the reference, three partials and six true second
# derivatives (xx, xy, xz, yy, yz, zz). No factorials in the storage.
_I, _J = np.triu_indices(3)


def _expand(a):
    out = array_module(a).zeros((10, *a.shape), dtype=a.dtype)
    out[0] = a
    return out


def _t(a):
    return a.swapaxes(-1, -2)


def _product(a, b, *rest):
    """Matrix product and its two orders of field derivatives."""
    out = a @ b[0]
    out[1:] += a[0] @ b[1:]
    out[4:] += a[1+_I] @ b[1+_J] + a[1+_J] @ b[1+_I]
    if rest:
        return _product(out, *rest)
    return out


def _solve(matrix, shape, xp):
    if xp is np:
        from scipy.linalg import lu_factor, lu_solve
    else:
        from cupyx.scipy.linalg import lu_factor, lu_solve
    lu = lu_factor(matrix.T)

    def apply(rhs):
        flat = rhs.reshape(len(rhs), -1)
        return lu_solve(lu, -flat.T).T.reshape(len(rhs), *shape)

    return apply


def _norm(a):
    return float(abs(a).max())


def _orbitals(o, v, eps, overlap, fields, charge, solve):
    """Parallel occupied/virtual frame, orthonormal through second order."""
    a, b = _expand(o), _expand(v)
    k = solve(v.T @ fields @ o)
    a[1:4] = v @ k
    b[1:4] = -o @ _t(k)
    a[4:] = -.5*o @ (_t(k[_I]) @ k[_J] + _t(k[_J]) @ k[_I])
    b[4:] = -.5*v @ (k[_I] @ _t(k[_J]) + k[_J] @ _t(k[_I]))

    # The unknown second-order rotations enter the same CP-SCF operator.
    d = 2*_product(a, _t(a))
    sc = overlap @ array_module(o).hstack((o, v))
    f = _expand((sc*eps) @ sc.T)
    f[1:] = charge(d[1:])
    f[1:4] += fields
    k2 = solve(_product(_t(b), f, a)[4:])
    a[4:] += v @ k2
    b[4:] -= o @ _t(k2)
    d = 2*_product(a, _t(a))
    f[4:] = charge(d[4:])
    return a, b, d, f, _norm(_product(_t(b), f, a))


def _excitation(energy, x0, rest, denominators, o, v, foo, fvv, transition):
    """Implicit derivatives of the unit-norm singlet or triplet eigenpair."""
    xp = array_module(o)
    x = _expand(x0)
    w = xp.zeros((10, 1, 1))
    w[0] = energy

    def evaluate():
        p = _product(v, x, _t(o))
        tp = transition(p)
        ax = _product(fvv, x)-_product(x, foo)+_product(_t(v), tp, o)
        return p, tp, ax-_scale(w, x)

    for sl in (slice(1, 4), slice(4, 10)):
        rhs = evaluate()[2][sl]
        w[sl, 0, 0] = xp.einsum('xai,ai->x', rhs, x0)
        row = _t(rhs).reshape(len(rhs), -1)
        dx = ((row @ rest)/denominators) @ rest.T
        x[sl] = _t(dx.reshape(len(rhs), *x0.T.shape))
    # Twice differentiating X.T X = 1 fixes the longitudinal part.
    x[4:] -= xp.einsum('xai,xai->x', x[1+_I], x[1+_J])[:, None, None]*x0
    p, tp, err = evaluate()
    return x, p, tp, _norm(err)


def _full_excitation(spectrum, o, v, foo, fvv, transition):
    """Differentiate H u = w eta u twice in the parallel orbital frame."""
    xp = array_module(o)
    k = spectrum.rank
    shape = v.shape[2], o.shape[2]
    x, y = [_expand(a[:, k].reshape(shape)) for a in (spectrum.x, spectrum.y)]
    w = xp.zeros((10, 1, 1))
    w[0] = spectrum.w[k]

    def evaluate():
        p = _product(v, x, _t(o))+_product(o, _t(y), _t(v))
        tp = transition(p)
        rx = _product(fvv, x)-_product(x, foo)+_product(_t(v), tp, o)-_scale(w, x)
        ry = _product(fvv, y)-_product(y, foo)+_product(_t(v), _t(tp), o)+_scale(w, y)
        return p, tp, rx, ry

    error = 0.
    for sl in (slice(1, 4), slice(4, 10)):
        # The second-order source already includes both products of
        # first energy and vector derivatives, with opposite Y sign.
        _, _, rx, ry = evaluate()
        dx, dy, dw, residual = spectrum.solve(rx[sl], ry[sl])
        error = max(error, residual)
        x[sl], y[sl], w[sl, 0, 0] = dx, dy, dw

    def metric(a, b):
        return xp.einsum('xai,xai->x', a, b)

    # u^T eta u_ij = -u_i^T eta u_j. The signed resolvent has
    # already supplied the transverse component for all six pairs.
    longitudinal = metric(y[1+_I], y[1+_J])-metric(x[1+_I], x[1+_J])
    x[4:] += longitudinal[:, None, None]*x[0]
    y[4:] += longitudinal[:, None, None]*y[0]
    p, tp, rx, ry = evaluate()
    gram = xp.einsum('xii->x', _product(_t(x), x)-_product(_t(y), y))
    gram[0] -= 1.
    return x, y, p, tp, max(error, _norm(rx), _norm(ry), _norm(gram))


def _scale(s, a):
    out = s*a[0]
    out[1:] += s[0]*a[1:]
    out[4:] += s[1+_I]*a[1+_J]+s[1+_J]*a[1+_I]
    return out


def _relax(o, v, d, f, foo, fvv, x, p, tp, s, r, charge, solve, y=None):
    """Differentiate the stationary orbital multiplier in the parallel frame."""
    z = _expand(2*v[0].T @ s @ r.difference @ s @ o[0])

    def channel(amplitude, op):
        vx, ox = _product(v, amplitude), _product(o, _t(amplitude))
        diff = _product(vx, _t(vx))-_product(ox, _t(ox))
        source = 2*(_product(_t(v), op, v, amplitude)-_product(amplitude, _t(o), op, o))
        return diff, source

    diff, source = channel(x, _t(tp))
    if y is not None:
        change, extra = channel(y, tp)
        diff += change
        source += extra

    def evaluate():
        relax = _product(v, z, _t(o))
        delta = diff + .5*(relax+_t(relax))
        gd = charge(delta)
        equation = source+_product(fvv, z)-_product(z, foo)+4*_product(_t(v), gd, o)
        return delta, gd, equation

    for sl in (slice(1, 4), slice(4, 10)):
        z[sl] = solve(evaluate()[2][sl])
    delta, gd, residual = evaluate()
    # Half the derivative of the stationary functional under a common
    # change of AO frame. The metric derivative multiplies its symmetric part.
    c = array_module(o).hstack((o[0], v[0]))
    w = (c @ c.T) @ (_product(f, d+delta)+_product(gd, d)
                     + _product(tp, _t(p))+_product(_t(tp), p))
    return delta, .5*(w+_t(w)), _norm(residual)


def _potentials(mf, d, delta, p, terms, singlet, solvent):
    """Explicit Cartesian derivatives of the four stationary AO operators."""
    xp = array_module(d)
    s1, f1, z1, p1 = tda_hessian._integrals(d).first(mf, d, delta, p, terms, singlet)
    if solvent is not None:
        if singlet is None:
            solvent.first(d.sum(axis=0), delta.sum(axis=0), p.sum(axis=0)/np.sqrt(2.))
        else:
            solvent.first(d, delta, p)
        b1 = solvent.dbq + xp.einsum('ijg,kug->kuij', solvent.b, solvent.solve(solvent.rhs))
        f1 -= solvent.static*b1[0]
        z1 -= solvent.static*b1[1]
        if singlet is None:
            p1 -= np.sqrt(2.)*solvent.transition*b1[2]
        elif singlet:
            p1 -= 2*solvent.transition*b1[2]
    return s1, f1, z1, p1


def _nuclear(mf, d, delta, p, w, terms, singlet, solvent, origin):
    """Extract the RF and RFF coefficients of the relaxed energy gradient."""
    from .tda_response import _electronic_derivative
    xp = array_module(d)
    def prod(op, dm):
        if singlet is None:
            # Spin-resolved derivative integrals have spin first. Field
            # derivatives use the same order as the restricted products,
            # with a second (spin) axis for each density.
            return sum(tda_hessian._product(op[s], dm[:, s]) for s in range(2))
        return tda_hessian._product(op, dm)

    def charge(dm):
        return dm.sum(axis=0) if singlet is None else dm

    s1, f1, z1, p1 = _potentials(mf, d[0], delta[0], p[0], terms, singlet, solvent)
    total = d+delta
    mixed = (prod(f1, total[1:])+prod(z1, d[1:])+2*prod(p1, p[1:])-tda_hessian._product(s1, w[1:]))
    first = mixed[:, :3] + _electronic_derivative(mf.mol, charge(total[0]), origin)
    second = mixed[:, 3:]
    # The kernel gradients are bilinear at fixed geometry. One derivative
    # potential per field suffices for all six cross contractions. Subtract
    # the reference derivative to cancel the field-independent core.
    for i in range(3):
        a = 1+i
        _, fi, zi, pi = _potentials(mf, d[0]+d[a], delta[a], p[a], terms, singlet, solvent)
        dr = _electronic_derivative(mf.mol, charge(total[a]), origin)
        cross = (prod(fi-f1, total[1:4])+prod(zi, d[1:4])+2*prod(pi, p[1:4]))
        second[:, _I == i] += (cross+dr)[:, i:]
        second[:, _J == i] += dr[:, :i+1]
    result = xp.empty((len(first), 3, 3))
    result[:, _I, _J] = result[:, _J, _I] = -second
    apt = mf.mol.atom_charges()[:, None, None]*np.eye(3)-host(first).reshape(-1, 3, 3)
    return host(result).reshape(-1, 3, 3, 3), apt


def response(td, state=1, *, origin=None, min_gap=1.e-6, block_size=512,
             root_tol=1.e-7, max_memory=None, nuclear=True, full=False):
    """CIS or TDHF static polarizability derivatives from two orders of field response."""
    from .tda_response import _field_free
    from .vibrations import _positive

    min_gap = _positive(min_gap, 'min_gap')
    if hasattr(td._scf, 'xc'):
        raise NotImplementedError('analytic Raman derivatives require RHF')
    origin = _field_free(td, origin)
    bare, amps, solvent, work = _td_reference.prepare(
        td, state, block_size, root_tol, max_memory, second=True, nfields=10, fixed=not nuclear,
        tda_only=not full)
    mf = bare._scf
    xp, _, energy, plus, _, tda = amps
    if full and tda:
        raise NotImplementedError('requires a full TD root with X and Y amplitudes')
    c, e, occ = mf.mo_coeff, xp.asarray(mf.mo_energy), xp.asarray(mf.mo_occ)
    o, v = c[:, occ > 0], c[:, occ == 0]
    eo, ev = e[occ > 0], e[occ == 0]
    gap = ev[:, None]-eo
    s = mf.get_ovlp()
    with mf.mol.with_common_orig(origin):
        fields = xp.asarray(mf.mol.intor_symmetric('int1e_r', comp=3))
    charge = tda_hessian._bounded_response(mf, _td_response._charge_response(mf, solvent))

    def transition(p):
        value = tda_hessian._potential(mf, p, r.exchange, td.singlet)
        if td.singlet and solvent is not None:
            value += 2*solvent.response(p, transition=True)
        return value

    a = operator = None
    if xp is np and not full:
        a, operator = tda_hessian._rhf_matrices(td, o, v, gap)
    if a is None:
        a = tda_hessian._charge_matrix(charge, o, v, gap)
    solve = _solve(a, gap.shape, xp)
    del a
    if full:
        from . import _td_resolvent
        spectrum, refined = _td_resolvent.refine(mf, td.singlet, amps, solvent, min_gap, root_tol)
        rank, separation = spectrum.rank, spectrum.gap
        residual = spectrum.input_residual
    else:
        if operator is None:
            action = tda_hessian._bounded_response(td._scf, td.gen_vind()[0])
            operator, _ = _action_ab(action, gap.size, True, xp)
        # A tiny Davidson error is amplified twice by small energy gaps. First
        # validate the supplied root, then use its exact, phase-aligned partner
        # for the adjoint and both response orders in the same finite space.
        supplied = plus.T.ravel()
        residual = _norm(operator @ supplied-energy*supplied)
        if not residual <= root_tol:
            raise RuntimeError(f'TD eigenvector residual {residual:.3g} exceeds {root_tol:.3g}')
        e, vectors, rank, keep, separation = tda_hessian._spectrum(
            operator, np.sqrt(2.)*supplied, energy, min_gap, root_tol)
        del operator
        x0 = vectors[:, rank] * xp.sign(supplied @ vectors[:, rank])
        x0 = x0.reshape(plus.T.shape).T
        plus = x0/np.sqrt(2.)
        refined = xp, amps[1], float(e[rank]), plus, plus, True

    def adjoint(response, o, v, gap, rhs):
        return solve(rhs[None])[0]

    r = _td_response.quadratic(bare, refined, block_size=block_size, root_tol=root_tol,
                               tol=1.e-12, solvent=solvent, orbital_solver=adjoint)
    g = tda_hessian._reference_gradient(bare, r, block_size, solvent, not nuclear)
    with _origin(mf.mol):
        o, v, d, f, cp = _orbitals(o, v, xp.hstack((eo, ev)), s, fields, charge, solve)
        foo = _product(_t(o), f, o)
        fvv = _product(_t(v), f, v)
        if full:
            x, y, p, tp, cptd = _full_excitation(spectrum, o, v, foo, fvv, transition)
            del spectrum
        else:
            x, p, tp, cptd = _excitation(
                r.excitation, x0, vectors[:, keep], e[rank]-e[keep], o, v, foo, fvv, transition)
            del vectors
            y = None
        delta, w, cpz = _relax(o, v, d, f, foo, fvv, x, p, tp, s, r, charge, solve, y)
        diff = _norm(delta[0]-r.difference)
        weighted = _norm(w[0]-r.weighted)
        if not np.isfinite([cp, cptd, cpz, diff, weighted]).all() or max(cp, cptd, cpz, diff, weighted) > 1.e-7:
            raise RuntimeError(f'inconsistent field response {cp=} {cptd=} {cpz=} {diff=} {weighted=}')
        meta = {} if solvent is None else dict(cpcm=solvent.details(td))
        if nuclear:
            derivative, apt = _nuclear(mf, d, delta, p, w, r.exchange, td.singlet, solvent, origin)
            meta.update(gradient=g, dipole_derivative=apt, derivative=derivative)
    if xp is not np:
        terms = ['one_electron_integrals']
        if nuclear:
            terms.extend(['nuclear_repulsion', 'gradient_assembly'])
        if solvent is not None:
            if nuclear and not solvent.point:
                terms.append('nucleus_surface_integrals')
            terms.append('surface_ao_integral_staging')
        meta.update(device=int(c.device.id), host_terms=terms)
    moments = -host(tda_hessian._product(fields, d+delta))
    dipole = moments[:, 0]+mf.mol.atom_charges() @ (mf.mol.atom_coords()-origin)
    alpha = moments[:, 1:4]
    beta = np.empty((3, 3, 3))
    beta[:, _I, _J] = beta[:, _J, _I] = moments[:, 4:]
    if full:
        meta.update(cptd_residual=cptd, _refined_x=(refined[3]+refined[4]).T*.5,
                    _refined_y=(refined[3]-refined[4]).T*.5)
    else:
        meta.update(cptda_residual=cptd, _refined_x=plus.T, _refined_y=0)
    return dict(dipole=dipole, dipole_dipole=alpha, hyperpolarizability=beta,
                origin=origin, method='analytic', field_solves=0,
                backend='cpu' if xp is np else 'gpu', state=int(state), energy=float(mf.e_tot)+r.excitation,
                spin='singlet' if td.singlet else 'triplet', excitation=r.excitation,
                root_number=rank+1, input_root_residual=residual,
                root_residual=r.root_residual, orbital_residual=r.orbital_residual,
                separation=separation, cpscf_residual=cp,
                adjoint_residual=cpz, workspace_mb=work, **meta)
