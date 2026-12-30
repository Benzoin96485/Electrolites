"""Two electric derivatives of the UHF excited-state stationary equations."""
import numpy as np

from . import tda_hessian, tda_response, utd_hessian
from ._cis_raman import _I, _J, _expand, _norm, _nuclear, _product, _scale, _t
from ._nuclear_response import _origin
from ._population import host


def _orbitals(space, fields):
    """Differentiate the two orthogonal frames with the coupled CP-UHF matrix."""
    xp, s = space.xp, space.s
    k = space.split(space.solve(space.pack([v.T @ fields @ o for o, v, _, _ in space.orbitals])))
    occupied, virtual, fock = [], [], []
    for (o, v, eo, ev), z in zip(space.orbitals, k):
        a, b = _expand(o), _expand(v)
        a[1:4] = v @ z
        b[1:4] = -o @ _t(z)
        a[4:] = -.5*o @ (_t(z[_I]) @ z[_J]+_t(z[_J]) @ z[_I])
        b[4:] = -.5*v @ (z[_I] @ _t(z[_J])+z[_J] @ _t(z[_I]))
        occupied.append(a)
        virtual.append(b)
        fock.append(s @ ((o*eo) @ o.T+(v*ev) @ v.T) @ s)
    f = _expand(xp.stack(fock))

    def refresh():
        d = xp.stack([_product(o, _t(o)) for o in occupied], axis=1)
        f[1:] = space.charge(d[1:].swapaxes(0, 1)).swapaxes(0, 1)
        f[1:4] += fields[:, None]
        vo = space.pack([_product(_t(v), f[:, spin], o)
                         for spin, (o, v) in enumerate(zip(occupied, virtual))])
        return d, vo

    second = space.split(space.solve(refresh()[1][4:]))
    for a, b, z, (o, v, _, _) in zip(occupied, virtual, second, space.orbitals):
        a[4:] += v @ z
        b[4:] -= o @ _t(z)
    d, vo = refresh()
    blocks = []
    for spin, (a, b) in enumerate(zip(occupied, virtual)):
        foo, fvv = (_product(_t(u), f[:, spin], u) for u in (a, b))
        blocks.append((a, b, foo, fvv))
    return blocks, d, f, _norm(vo)


def _excitation(root, blocks, transition):
    """Solve twice in the orthogonal or signed tangent space of the two-spin root."""
    space = root.space
    xp = space.xp
    x, y = _expand(space.pack(root.x)), _expand(space.pack(root.y))
    w = xp.zeros((10, 1))
    w[0] = root.energy

    def evaluate():
        p = xp.stack([_product(v, a, _t(o))+_product(o, _t(b), _t(v))
                      for (o, v, _, _), a, b in zip(blocks, space.split(x), space.split(y))], axis=1)
        tp = transition(p)
        rx, ry = [], []
        for spin, ((o, v, foo, fvv), a, b) in enumerate(zip(blocks, space.split(x), space.split(y))):
            t = tp[:, spin]
            rx.append(_product(fvv, a)-_product(a, foo)+_product(_t(v), t, o))
            if not root.tda:
                ry.append(_product(fvv, b)-_product(b, foo)+_product(_t(v), _t(t), o))
        return p, tp, space.pack(rx)-_scale(w, x), None if root.tda else space.pack(ry)+_scale(w, y)

    error = 0.
    for sl in (slice(1, 4), slice(4, 10)):
        _, _, rx, ry = evaluate()
        if root.tda:
            w[sl, 0] = rx[sl] @ x[0]
            x[sl] = ((rx[sl] @ root.rest)/root.denom) @ root.rest.T
        else:
            x[sl], y[sl], w[sl, 0], err = root.spectrum.solve(rx[sl], ry[sl])
            error = max(error, err)

    # The normalization constraint couples alpha and beta. Its second
    # derivative is one common longitudinal coefficient for each pair.
    parallel = (y[1+_I]*y[1+_J]-x[1+_I]*x[1+_J]).sum(axis=1)
    x[4:] += parallel[:, None]*x[0]
    y[4:] += parallel[:, None]*y[0]
    p, tp, rx, ry = evaluate()
    gram = _product(x[:, None, :], x[:, :, None])-_product(y[:, None, :], y[:, :, None])
    gram[0] -= 1.
    return (space.split(x), space.split(y), p, tp,
            max(error, _norm(rx), 0. if ry is None else _norm(ry), _norm(gram)))


def _relax(root, blocks, d, f, x, y, p, tp):
    """Two derivatives of the orbital adjoint and energy-weighted density."""
    space = root.space
    xp, s = space.xp, space.s
    diff, source, start = [], [], []

    def channel(o, v, u, op):
        vu, ou = _product(v, u), _product(o, _t(u))
        dm = _product(vu, _t(vu))-_product(ou, _t(ou))
        rhs = 2*(_product(_t(v), op, v, u)-_product(u, _t(o), op, o))
        return dm, rhs

    for spin, ((o, v, _, _), a, b) in enumerate(zip(blocks, x, y)):
        dm, rhs = channel(o, v, a, _t(tp[:, spin]))
        if not root.tda:
            change, more = channel(o, v, b, tp[:, spin])
            dm += change
            rhs += more
        diff.append(dm)
        source.append(rhs)
        start.append(2*v[0].T @ s @ root.delta[spin] @ s @ o[0])
    z = _expand(space.pack(start))

    def evaluate():
        delta, equation = [], []
        for (o, v, _, _), u, dm in zip(blocks, space.split(z), diff):
            relax = _product(v, u, _t(o))
            delta.append(dm+.5*(relax+_t(relax)))
        delta = xp.stack(delta, axis=1)
        gd = space.charge(delta.swapaxes(0, 1)).swapaxes(0, 1)
        for spin, ((o, v, foo, fvv), u, rhs) in enumerate(zip(blocks, space.split(z), source)):
            equation.append(rhs+_product(fvv, u)-_product(u, foo)
                            + 2*_product(_t(v), gd[:, spin], o))
        return delta, gd, space.pack(equation)

    for sl in (slice(1, 4), slice(4, 10)):
        z[sl] = space.solve(evaluate()[2][sl])
    delta, gd, residual = evaluate()
    inv = xp.stack([o @ o.T+v @ v.T for o, v, _, _ in space.orbitals])
    w = inv @ (_product(f, d+delta)+_product(gd, d)+_product(tp, _t(p))+_product(_t(tp), p))
    return delta, .5*(w+_t(w)), _norm(residual)


def response(td, state, *, origin, nuclear, min_gap, block_size, root_tol, max_memory):
    """Field derivatives of isolated spin-conserving UHF TDA and TDHF roots."""
    if hasattr(td._scf, 'xc'):
        raise NotImplementedError('analytic spin-resolved Raman requires UHF')
    origin = tda_response._field_free(td, origin)
    bare, root, kind, terms, solvent, work = utd_hessian._prepare(
        td, state, min_gap, block_size, root_tol, max_memory, not nuclear, 10)
    space, mf = root.space, bare._scf
    xp, mol = space.xp, mf.mol
    with mol.with_common_orig(origin):
        fields = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))

    def transition(p):
        value = utd_hessian._potential(mf, p.swapaxes(0, 1), terms).swapaxes(0, 1)
        if solvent is not None:
            value += solvent.response(p.sum(axis=1), transition=True)[:, None]
        return value

    meta = {}
    with _origin(mol):
        blocks, d, f, cp = _orbitals(space, fields)
        x, y, p, tp, cptd = _excitation(root, blocks, transition)
        delta, w, cpz = _relax(root, blocks, d, f, x, y, p, tp)
        diff, weighted = _norm(delta[0]-root.delta), _norm(w[0]-root.w)
        if not np.isfinite([cp, cptd, cpz, diff, weighted]).all() or max(cp, cptd, cpz, diff, weighted) > 1.e-7:
            raise RuntimeError(f'inconsistent UHF field response {cp=} {cptd=} {cpz=} {diff=} {weighted=}')
        if nuclear:
            g = utd_hessian._gradient(bare, root, kind, terms, solvent, block_size)
            derivative, apt = _nuclear(mf, d, delta, p, w.sum(axis=1), terms, None, solvent, origin)
            meta.update(gradient=g, dipole_derivative=apt, derivative=derivative)
    if solvent is not None:
        meta['cpcm'] = solvent.details(td, root.p.sum(axis=0))
    if xp is not np:
        staging = ['one_electron_integrals']
        if nuclear:
            staging.extend(['nuclear_repulsion', 'gradient_assembly'])
        if solvent is not None:
            if nuclear and not solvent.point:
                staging.append('nucleus_surface_integrals')
            staging.append('surface_ao_integral_staging')
        meta.update(device=int(mf.mo_coeff.device.id), host_terms=staging)
    moments = -host(tda_hessian._product(fields, (d+delta).sum(axis=1)))
    dipole = moments[:, 0]+mol.atom_charges() @ (mol.atom_coords()-origin)
    beta = np.empty((3, 3, 3))
    beta[:, _I, _J] = beta[:, _J, _I] = moments[:, 4:]
    xx = tuple(a[0].T for a in x)
    yy = 0 if root.tda else tuple(b[0].T for b in y)
    return dict(dipole=dipole, dipole_dipole=moments[:, 1:4], hyperpolarizability=beta,
                origin=origin, method='analytic', field_solves=0, _refined_x=xx, _refined_y=yy,
                backend='cpu' if xp is np else 'gpu', root_number=root.rank+1, state=int(state),
                excitation=root.energy, energy=float(mf.e_tot)+root.energy, tda=root.tda,
                input_root_residual=root.residual, orbital_residual=root.orbital_residual,
                root_residual=root.root_residual, separation=root.gap, cpscf_residual=cp,
                cptd_residual=cptd, adjoint_residual=cpz, workspace_mb=work, **meta)
