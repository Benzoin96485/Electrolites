"""Analytic second derivatives of isolated spin-conserving UHF or UKS states."""
from numbers import Integral, Real

import numpy as np

from . import (_td_grid, _td_response, _utd_response, excited_population, tda_hessian,
               tda_response, utd_cpcm)
from ._nuclear_response import _origin
from ._population import array_module, host
from ._utd_second import Root, Space, _t

__all__ = ['analyze', 'kernel', 'gradient']


def _product(left, right):
    """Sum paired Cartesian derivatives over both spin blocks."""
    return sum(tda_hessian._product(a, b) for a, b in zip(left, right, strict=True))


def _change(t, d):
    return t @ d[:, None]+d[:, None] @ _t(t)


def _potential(mf, dm, exchange, *, symmetric=False):
    """Same-spin exchange and the Coulomb field of the spin sum."""
    xp = array_module(dm)
    n = mf.mol.nao
    j = mf.get_j(mf.mol, dm.sum(axis=0), hermi=int(symmetric))
    f = xp.stack((j, j))
    for k, omega in exchange:
        v = mf.get_k(mf.mol, dm.reshape(-1, n, n), hermi=int(symmetric), omega=omega or None)
        f -= k*v.reshape(dm.shape)
    return f


def _stationary(mf, root, exchange, h1, explicit, *, nuclear_second=True):
    """Differentiate the stationary HF part in two parallel MO frames."""
    xp = array_module(root.p)
    d, z, p, w = root.d, root.delta, root.p, root.w
    space = root.space
    t = space.t
    d1, z1, p1 = (_change(t, dm) for dm in (d, z, p))
    mixed = _product(d1+z1, h1)
    if explicit is not None:
        ds, _, dz, dp = explicit
        mixed[:, :len(ds)] += (_product(d1, dz)+2*_product(p1, dp)
                              -tda_hessian._product(_change(t, w).sum(axis=0), ds))
    f, fz = _potential(mf, xp.stack((d, z), axis=1), exchange, symmetric=True).transpose(1, 0, 2, 3)
    f += mf.get_hcore()
    trans = _potential(mf, p, exchange)
    trans1 = _potential(mf, p1, exchange)
    for dm, op in ((d, f+fz), (z, f), (p, 2*trans)):
        mixed += _product(t @ dm[:, None], op[:, None] @ t)
    mixed -= _product(t @ w[:, None], space.s @ t)
    v1 = _potential(mf, d1, exchange, symmetric=True)
    h = _product(d1, v1)+2*_product(p1, trans1)
    mixed += _product(z1, v1)
    h += mixed+mixed.T
    if explicit is not None:
        if nuclear_second:
            h[:len(ds), :len(ds)] += tda_hessian._integrals(d).second(
                mf, d, z, p, w.sum(axis=0), exchange, None)
        trans1[:, :len(ds)] += dp
    return h, trans, trans1


def _reaction(root, solvent, fixed):
    xp = array_module(root.p)
    # The common reaction field uses the symmetric spin-summed P/sqrt(2)
    # convention. The frame bilinear term needs each spin separately.
    dm = xp.stack((root.d, root.delta, (root.p+_t(root.p))/np.sqrt(8.)), axis=1)
    if fixed:
        solvent.potentials(*dm.sum(axis=0))
    h, v, v1 = solvent.second(root.space.t, fixed=fixed, spin_dm=dm)
    return h, v/np.sqrt(2.), v1/np.sqrt(2.)


def _gradient(bare, root, kind, exchange, solvent, block_size):
    mf = bare._scf
    xp = array_module(root.p)
    d, z, p = root.d, root.delta, root.p
    plus, minus = p+_t(p), p-_t(p)
    w = root.w.sum(axis=0)
    if xp is np:
        g = utd_cpcm._cpu_integrals(mf, d, z, plus, minus, w, exchange)
    else:
        g = utd_cpcm._gpu_integrals(bare, d, z, plus, minus, w, exchange)
    if kind:
        xc, move = _td_grid.gradient(mf, kind, d, z, .5*plus, xp, block_size, True, None)
        g += host(xc)+host(move)
    if solvent is not None:
        g += host(solvent.first(d.sum(axis=0), z.sum(axis=0), p.sum(axis=0)/np.sqrt(2.)))
    return g


def _prepare(td, state, min_gap, block_size, root_tol, max_memory, fixed, nfields, *, second=True, biased=False):
    if max_memory is None:
        max_memory = td._scf.max_memory
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0
                   for v in (min_gap, root_tol, max_memory))):
        raise ValueError('use a positive min_gap, root_tol, max_memory and integer block_size')
    mf = td._scf
    if not mf.converged:
        raise ValueError('reference did not converge')
    if not fixed and not biased:
        tda_response._field_free(td, None)
    _, c, occ, keep, amps, tda = excited_population._fixed(td, state)
    if len(c) != 2 or not keep.all():
        raise NotImplementedError('requires unrestricted orbitals without frozen spaces')
    bare, solvent, work = _utd_response.prepare(
        td, c, occ, tda, block_size=block_size, derivatives=True, second=second, nfields=nfields,
        fixed=fixed, max_memory=max_memory, spectrum_only=not second)
    mf = bare._scf
    kind, exchange = _td_response._functional(mf)
    space = Space(mf, c, occ, solvent)
    root = Root(bare, state, space, amps, tda, min_gap, root_tol)
    root.relax(bare, solvent, block_size, root_tol)
    return bare, root, kind, exchange, solvent, work


def _second(td, state, min_gap, block_size, root_tol, max_memory, *, fields=None,
            field_derivative=None, bias_derivative=None):
    """Only the electric and mixed blocks are returned under a nuclear bias."""
    if bias_derivative is not None and field_derivative is None:
        raise ValueError('a bias derivative requires a mixed response')
    data = _prepare(td, state, min_gap, block_size, root_tol, max_memory,
                    fields is not None and field_derivative is None,
                    fields.shape[-3] if fields is not None else 0, biased=bias_derivative is not None)
    return _assemble(td, state, block_size, data, fields=fields, field_derivative=field_derivative,
                     bias_derivative=bias_derivative)


def _assemble(td, state, block_size, data, *, fields=None, field_derivative=None,
              bias_derivative=None, pressure=None):
    """Shared unrestricted curvature from an isolated root with a relaxed adjoint."""
    fixed = fields is not None and field_derivative is None
    nf = fields.shape[-3] if fields is not None else 0
    bare, root, kind, exchange, solvent, work = data
    mf, space = bare._scf, root.space
    mol, xp = mf.mol, space.xp
    if nf:
        field_ops = fields if fields.ndim == 4 else xp.stack((fields, fields))
        electric = host(xp.einsum('sxij,sij->x', field_ops, root.d+root.delta))
    with _origin(mol):
        if kind:
            from . import _utd_grid
        if fixed:
            explicit, g = None, electric
            s1, h1 = xp.zeros_like(field_ops[0]), field_ops
            f1 = h1
        else:
            g = _gradient(bare, root, kind, exchange, solvent, block_size)
            explicit = tda_hessian._integrals(root.d).first(
                mf, root.d, root.delta, root.p, exchange, None)
            s1, h1 = explicit[:2]
            if bias_derivative is not None:
                h1 += bias_derivative(mol)
            f1 = h1.copy()
            if kind:
                f1 += _utd_grid.first(mf, kind, root.d, block_size)
            if solvent is not None:
                f1 += solvent.fock1()
            if nf:
                s1 = xp.concatenate((s1, xp.zeros_like(fields)))
                h1 = xp.concatenate((h1, field_ops), axis=1)
                f1 = xp.concatenate((f1, field_ops), axis=1)
        if pressure is not None:
            f1 = f1+pressure.fock1()
            if not fixed:
                g += pressure.gradient
        cp = space.differentiate(s1, f1)
        h, trans, trans1 = _stationary(
            mf, root, exchange, h1, explicit, nuclear_second=bias_derivative is None)
        if kind:
            hxc, txc, txc1 = _utd_grid.second(mf, kind, root, block_size, fixed)
            h += hxc
            trans += txc
            trans1 += txc1
        if solvent is not None:
            env, v, v1 = _reaction(root, solvent, fixed)
            h += env
            trans += v
            trans1 += v1
        if pressure is not None:
            hp, vp, vp1 = pressure.second(space.t)
            h += hp
            trans += vp
            trans1 += vp1
        response, cptd = root.excitation(trans, trans1)
        h += response
        if field_derivative is not None:
            cross = field_derivative(mol, (root.d+root.delta).sum(axis=0))
            h[:-nf, -nf:] += cross
            h[-nf:, :-nf] += cross.T
    error = float(abs(h-h.T).max())
    if (not np.isfinite(g).all() or not np.isfinite(error+cp+cptd)
            or max(error, cp, cptd) > 1.e-7):
        raise RuntimeError(f'inconsistent unrestricted response {error=} {cp=} {cptd=}')
    h = .5*(h+h.T)
    result = dict(energy=float(mf.e_tot)+root.energy, excitation=root.energy, state=int(state),
                  root_number=root.rank+1, separation=root.gap, gradient=g, tda=root.tda,
                  input_root_residual=root.residual, root_residual=root.root_residual,
                  orbital_residual=root.orbital_residual, cpscf_residual=cp, cptd_residual=cptd,
                  asymmetry=error, backend='cpu' if xp is np else 'gpu', workspace_mb=work)
    if field_derivative is not None:
        result.update(field_gradient=electric, field_hessian=host(h[-nf:, -nf:]),
                      mixed_hessian=host(h[:-nf, -nf:]))
        if bias_derivative is not None:
            return {k: result[k] for k in ('field_gradient', 'field_hessian', 'mixed_hessian',
                                           'separation', 'cpscf_residual', 'cptd_residual', 'workspace_mb')}
        h = h[:-nf, :-nf]
    if fixed:
        d = root.d
        gs = host(xp.einsum('sxij,sij->x', field_ops, d))
        g2 = host(_product(field_ops, _change(space.t, d)))
        result.update(ground_gradient=gs, ground_hessian=g2, excitation_gradient=g-gs,
                      excitation_hessian=host(h)-g2)
    else:
        h = h.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    result['hessian'] = host(h)
    if solvent is not None:
        result['cpcm'] = solvent.details(td)
    if xp is not np:
        terms = ['one_electron_integrals']
        if not fixed:
            terms.extend(['nuclear_repulsion', 'gradient_assembly'])
        if kind:
            terms.append('spin_xc_through_lxc')
        if solvent is not None:
            if not fixed and not solvent.point:
                terms.append('nucleus_surface_integrals')
            terms.append('surface_ao_integral_staging')
        result.update(device=int(mf.mo_coeff.device.id), host_terms=terms)
    return result


def analyze(td, state=1, *, min_gap=1.e-6, block_size=256, root_tol=1.e-7, max_memory=None):
    """Total analytic Hessian for an isolated unrestricted TDA or full TD root.

    Select one converged, spin-conserving state starting from one.
    The gradient is in Eh/bohr and the Hessian in Eh/bohr² in
    (atom, atom, Cartesian, Cartesian) order. Both spin frames respond.
    The complete orbital and excitation spectra use dense matrices.
    """
    return _second(td, state, min_gap, block_size, root_tol, max_memory)


def kernel(td, state=1, **kwargs):
    """Return the total excited-state nuclear Hessian in Eh/bohr²."""
    return analyze(td, state, **kwargs)['hessian']


def gradient(td, state=1, *, min_gap=1.e-6, block_size=256, root_tol=1.e-7, max_memory=None):
    """Return the total state gradient with the same refined-root convention."""
    bare, root, kind, exchange, solvent, _ = _prepare(
        td, state, min_gap, block_size, root_tol, max_memory, False, 0, second=False)
    with _origin(bare.mol):
        return _gradient(bare, root, kind, exchange, solvent, block_size)
