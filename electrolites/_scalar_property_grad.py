"""Coupled nuclear response of scalar-relativistic electrostatic and spin probes.

Differentiate adjoint densities paired with electric and magnetic integrals.
The decoupling response is then shared by all sites and spin directions.
"""
from copy import copy
from numbers import Integral

import numpy as np

from ._efg_hfc_grad import _directions, _equilibrium_pcm, _response
from ._hf1e import core_only
from ._nuclear_response import _origin
from ._polar_response import _one_electron, _orbitals
from ._population import host
from .efg_hfc import _hyperfine_site
from .magnetic_pc import _picture_order, _zeta
from .multipole import _reference
from .scalar_rel import (ScalarHelper, _Dual, _X2CProjection, _dkh_factors,
                         _integral_derivatives, _momentum)


def _transpose(m):
    return m.swapaxes(-1, -2)


def _sylvester(left, right, rhs, solve):
    """Differentiate left @ x + x @ right = rhs with the same unperturbed solve."""
    x = solve(rhs.x)
    return _Dual(x, solve(rhs.d - left.d @ x - x @ right.d))


def _dkh_density(tr, order, tau, v, w, d, electric):
    """Adjoint of the fpFW transformation for a scalar or magnetic probe."""
    xp, c = tr.xp, tr.c
    e, _, energy, a, b = _dkh_factors(xp, tr.t, tau, c)
    if order == 2:
        p, pinv = _momentum(xp, tr.t, tau)
        gap = e[:, None] + e

        def rotate(rhs):
            return _sylvester(energy, energy, rhs, lambda x: x / gap)

        odd = b @ w @ pinv @ a - a @ v @ p @ b
        z = d @ rotate(odd) + rotate(d @ odd)
    if electric:
        # delta O = B delta W P^-1 A - A delta V P B.
        ll, ss = a @ d @ a, b @ d @ b
        if order == 2:
            dv, dw = a @ z @ b @ p, b @ z @ a @ pinv
            ll = ll - (dv + dv.T) * .5
            ss = ss + (dw + dw.T) * .5
        return ll, ss
    gamma = (a @ d @ b) * (4 * c)
    if order == 2:
        gamma = gamma + (a @ z @ a @ pinv - p @ b @ z.T @ b) * (2 * c)
    return gamma


class _X2CDensity:
    """Polar gauge for the positive subspace. Only interband gaps enter."""

    def __init__(self, tr):
        xp, c = tr.xp, tr.c
        p = xp.sqrt(2 * tr.t)
        n = p.size
        ss = tr.w / p[:, None] / p - xp.eye(n) * (2 * c**2)
        dec = _X2CProjection(xp, tr.v, xp.diag(c * p), ss)
        self.k = xp.concatenate((dec.r, dec.x @ dec.r))
        self.n = dec.neg
        self.u = self.k.T @ dec.pos
        self.h = (self.u * dec.e[n:]) @ self.u.T
        self.hn = xp.diag(dec.e[:n])
        self.r = dec.r
        self.q = dec.q
        self.sum_r = 1 / dec.s[:, None] + 1 / dec.s
        self.gap = dec.e[n:] - dec.e[:n, None]

    def _negative(self, rhs):
        # X H+ - H- X = rhs
        return ((rhs @ self.u) / self.gap) @ self.u.T

    def _large(self, rhs):
        # R X + X R = rhs
        return self.q @ ((self.q.T @ rhs @ self.q) / self.sum_r) @ self.q.T

    def density(self, tr, order, tau, v, w, d, electric):
        xp, c = tr.xp, tr.c
        p, pinv = _momentum(xp, tr.t, tau)
        n = tr.t.size
        ds = (pinv @ w @ pinv).d
        off = p.d * c
        dh = xp.concatenate((xp.concatenate((v.d, off), 2),
                             xp.concatenate((off, ds), 2)), 1)
        # dK = N Y + K Omega, with dK_large symmetric. Parallel transport N.
        y = self._negative(self.n.T @ dh @ self.k)
        t = self.n[:n] @ y
        omega = self._large(_transpose(t) - t)
        k = _Dual(self.k, self.n @ y + self.k @ omega)
        density = k @ d @ k.T
        if order == 2:
            # Move the rotation response onto the density by two adjoint
            # Sylvester solves. This also differentiates both inverses.
            neg = _Dual(self.n, -self.k @ _transpose(y))
            r = _Dual(self.r, k.d[:, :n])
            nl = _Dual(neg.x[:n], neg.d[:, :n])
            h = _Dual(self.h, self.k.T @ dh @ self.k + self.h @ omega - omega @ self.h)
            hn = _Dual(self.hn, self.n.T @ dh @ self.n)
            lam = _sylvester(r, r, h @ d - d @ h, self._large)
            z = _sylvester(hn * -1., h, (nl.T @ lam) * -2., self._negative)
            mixed = neg @ z @ k.T
            density = density + (mixed + mixed.T) * .5
        if electric:
            ll = _Dual(density.x[:n, :n], density.d[:, :n, :n])
            ss = _Dual(density.x[n:, n:], density.d[:, n:, n:])
            return ll, pinv @ ss @ pinv
        ls = _Dual(density.x[:n, n:], density.d[:, :n, n:])
        return (ls @ pinv) * (4 * c)


def _density(tr, order, d0, d1, integrals, dec, *, electric=False):
    """Effective uncontracted AO density, including both metric connections."""
    b, inv = tr.b, tr.binv
    s, t, v, w = (b.T @ tr.xp.asarray(m) @ b for m in integrals)

    def connection(a):
        return .5 * (s @ a + a @ s)

    d = inv @ d0 @ inv.T
    dm = _Dual(d, inv @ d1 @ inv.T + connection(d))
    tau = t - connection(tr.xp.diag(tr.t))
    v = _Dual(tr.v, v - connection(tr.v))
    w = _Dual(tr.w, w - connection(tr.w))
    project = _dkh_density if dec is None else dec.density

    def ao(g):
        return _Dual(b @ g.x @ b.T, b @ (g.d - connection(g.x)) @ b.T)

    g = project(tr, order, tau, v, w, dm, electric)
    if not electric:
        return ao(g)
    ll, ss = g
    # Match _Transformer.deriv: the full-rank V derivative contains an
    # exact identity contribution. Transform only the relativistic change.
    large = _Dual(d0, d1) + ao(ll - dm) if tr.full else ao(ll)
    return large, ao(ss)


def _replace_core(helper, mf, h1, solvent=None):
    """Replace dh_core and optionally add an external fixed-density field."""
    core = helper.hcore_deriv_generator()
    grad = mf.nuc_grad_method()
    if helper.xp is np:
        bare = grad.hcore_generator(mf.mol)
        for atom in range(mf.mol.natm):
            difference = core(atom) - bare(atom)
            if solvent is not None:
                difference += solvent[atom]
            for spin in h1:
                spin[atom] += difference
    else:
        # GPU4PySCF constructs the bare term in the MO/occupied basis.
        # Subtract the very same kernel, including for finite charge models.
        from gpu4pyscf.grad.rhf import get_grad_hcore
        coeff, occs = mf.mo_coeff, mf.mo_occ
        if coeff.ndim == 2:
            coeff, occs = coeff[None], occs[None]
        occupied = []
        for f, c, occ in zip(h1, coeff, occs):
            f -= get_grad_hcore(grad, c, occ)
            occupied.append(c[:, occ > 0])
        for atom in range(mf.mol.natm):
            rel = core(atom)
            if solvent is not None:
                rel = rel + solvent[atom]
            for f, c, o in zip(h1, coeff, occupied):
                f[atom] += c.T @ rel @ o


def _single_response(mf, helper, axes):
    """Solve the one-electron response in the full virtual subspace."""
    xp, mol = helper.xp, mf.mol
    co, cv, gaps, _, _ = _orbitals(mf, xp, one_electron=True)
    channel = next(i for i, occupied in enumerate(co) if occupied.shape[1])
    o, v, gap = co[channel], cv[channel], gaps[channel]
    h = helper.get_hcore()
    e = (o.T @ h @ o)[0, 0]
    if gap.size and float(xp.min(gap)) <= 1.e-10:
        raise ValueError('expected a nondegenerate one-electron ground state')
    if float(xp.linalg.norm(v.T @ h @ o)) > 1.e-7:
        raise ValueError('inconsistent one-electron orbitals, rerun SCF')
    dh = helper.hcore_deriv_generator()
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    out = xp.empty((mol.natm, 3, mol.nao, mol.nao))
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        so = _transpose(ds[:, p:q]) @ o[p:q]
        so[:, p:q] += ds[:, p:q] @ o
        rhs = v.T @ (dh(atom) @ o - e * so)
        do = -v @ (rhs / gap) - .5 * o @ (o.T @ so)
        out[atom] = do @ o.T + o @ _transpose(do)
    if axes is not None:
        out = xp.tensordot(xp.asarray(axes), out, axes=([1, 2], [0, 1]))
    return out.reshape(-1, mol.nao, mol.nao), 0.


def _density_response(mf, helper, dm, kind, moving, tol, max_cycle, axes, field=None):
    xp = helper.xp
    solvent = kernel = None
    if field is not None:
        # The Gaussian-solute PCM Hessian cannot supply either term.
        # Differentiate the point potential at fixed density and include
        # the induced charge from both spins in every CP-SCF iteration.
        solvent = field.fock1().reshape(mf.mol.natm, 3, mf.mol.nao, mf.mol.nao)
        vacuum = mf.gen_response(hermi=1)

        def kernel(ds):
            return vacuum(ds) + field.response(ds if len(dm) == 1 else ds.sum(axis=0))

    def replace_core(bare, h1):
        _replace_core(helper, bare, h1, solvent)

    orbitals, coeff, mo1, residual = _response(
        mf, xp, host(dm), kind, moving, tol, max_cycle, axes, replace_core=replace_core, kernel=kernel)
    count = mf.mol.natm * 3 if axes is None else len(axes)
    dd = xp.zeros((len(coeff), count, mf.mol.nao, mf.mol.nao))
    for out, c, co, dc in zip(dd, coeff, orbitals[0], mo1):
        if co.shape[1]:
            dc = dc.reshape(count, *dc.shape[-2:])
            if xp is not np:
                dc = c @ dc
            half = dc @ co.T
            out[:] = (half + _transpose(half)) * orbitals[4]
    return dd, residual


def _integral_blocks(mol, axes):
    """Project integral derivatives before applying the decoupling response."""
    integrals = _integral_derivatives(mol)
    if axes is None:
        for a in range(mol.natm):
            yield slice(3*a, 3*a+3), integrals(a)
    else:
        for start in range(0, len(axes), 6):
            sl = slice(start, start+6)
            block = np.zeros((4, len(axes[sl]), mol.nao, mol.nao))
            for a in range(mol.natm):
                if axes[sl, a].any():
                    for term, m in zip(block, integrals(a)):
                        term += np.tensordot(axes[sl, a], m, axes=1)
            yield sl, block


def _atomic(parts, d0, d1, method):
    """The one-center decoupling is constant for a translating atomic basis."""
    order = 1 if method == 'dkh1' else 2
    xp = parts[0][1].xp
    ll = _Dual(d0.copy(), d1.copy())
    ss = _Dual(xp.zeros_like(d0), xp.zeros_like(d1))
    for sl, tr, _ in parts:
        dec = _X2CDensity(tr) if tr.method == 'x2c' else None
        for offset in range(0, len(d1), 6):
            sub = slice(offset, offset+6)
            block = d1[sub, sl, sl]
            empty = (xp.zeros_like(block),) * 4
            a, b = _density(tr, order, d0[sl, sl], block, empty, dec, electric=True)
            ll.x[sl, sl], ss.x[sl, sl] = a.x, b.x
            ll.d[sub, sl, sl], ss.d[sub, sl, sl] = a.d, b.d
    return ll, ss


def _effective(helper, axes, *, charge=None, spin=None, order=None):
    """Transform requested density pairs in one pass over the nuclear integrals."""
    mol, contr, tr, _ = helper._build()
    xp = helper.xp
    electric = magnetic = None
    # Bare point probes (and local ZORA) use the original contracted spin
    # density. The electrostatic operators always use the scalar xmol.
    if spin is not None and (not order or helper.method == 'zora'):
        magnetic = helper.mol, _Dual(spin[0] * 2, spin[1] * 2), None
        spin = None
    if charge is not None:
        q, dq = (contr @ x @ contr.T for x in charge)
        if helper.method == 'nr':
            electric = _Dual(q, dq), None
            charge = None
        elif helper.one_centre:
            electric = _atomic(tr, q, dq, helper.method)
            charge = None
    if spin is None and charge is None:
        return electric, magnetic
    if not tr.full:
        raise ValueError('property derivatives require an independent uncontracted basis')
    if charge is not None:
        dl, ds = xp.empty_like(dq), xp.empty_like(dq)
        electric_order = 1 if tr.method == 'dkh1' else 2
    if spin is not None:
        m, dm = (contr @ x @ contr.T for x in spin)
        dg = xp.empty_like(dm)
    dec = _X2CDensity(tr) if tr.method == 'x2c' else None
    with _origin(mol):
        for sl, integrals in _integral_blocks(mol, axes):
            if charge is not None:
                a, b = _density(tr, electric_order, q, dq[sl], integrals, dec, electric=True)
                dl[sl], ds[sl] = a.d, b.d
            if spin is not None:
                gamma = _density(tr, order, m, dm[sl], integrals, dec)
                dg[sl] = gamma.d
    if charge is not None:
        electric = _Dual(a.x, dl), _Dual(b.x, ds)
    if spin is not None:
        magnetic = mol, _Dual(m*2, dm*2), _Dual(gamma.x, dg)
    return electric, magnetic


def _solvated_driver(mf, bare, xp):
    """Rebuild the equilibrium field on a private copy of the SCF state."""
    model = mf.with_solvent
    if getattr(model, 'lowmem_intermediate_storage', False):
        raise NotImplementedError('batched response requires stored PCM matrices')
    # In particular, IEF-PCM and SS(V)PE have equal dielectric factors
    # but different matrices. Cached factors alone cannot detect a change
    # of method, radii or probe size after SCF. Keep both freeze flags.
    original = mf.scf_summary.get('e_solvent', model.e)
    if original is not None and model.e is not None and not np.isclose(
            host(original), host(model.e), rtol=1.e-8, atol=1.e-10):
        raise ValueError('inconsistent PCM energy, rebuild and rerun SCF')
    private = copy(mf)
    private.with_solvent = copy(model)
    private.with_solvent._intermediates = None
    private.with_solvent.surface = None
    return _equilibrium_pcm(private, bare, xp)


def _single(mf):
    """Use the scalar core eigenproblem only when it gives the SCF density."""
    return (_one_electron(mf) and getattr(mf, 'with_solvent', None) is None
            and (not getattr(mf, 'only_dfj', False) or core_only(mf)))


def _validate(mf, helper, tol, max_cycle):
    if not isinstance(helper, ScalarHelper) or helper.mol is not mf.mol or not hasattr(mf, 'undo_x2c'):
        raise NotImplementedError('use scalar_rel.scalar_relativistic for scalar property derivatives')
    if not mf.converged:
        raise ValueError('converge the SCF reference first')
    if helper.external is not None or hasattr(mf, 'field_components'):
        raise NotImplementedError('requires no applied fields')
    if getattr(mf, 'only_dfj', False) and getattr(mf, 'with_df', None) is None:
        raise NotImplementedError('RI-J requires a fitted SCF reference')
    if helper._built_settings is not None and helper._built_settings != helper.settings():
        raise ValueError('scalar settings changed since building the Hamiltonian, reset and rerun')
    if helper.method == 'zora' and (mf._zora_reference is not helper._zora_settings
                                    or helper.settings() != mf._zora_reference):
        raise ValueError('ZORA settings changed since SCF, reset and rerun')
    # A converged nonrelativistic reference can pass even a tight residual
    # check for light elements. Also validate what was used in the SCF.
    if mf._scalar_reference != (helper.settings(), helper._nuclei()):
        raise ValueError('missing scalar solution or settings or nuclei changed, reset and rerun SCF')
    pcm = getattr(mf, 'with_solvent', None)
    field = None
    if pcm is not None and (type(pcm).__name__ != 'PCM' or not hasattr(mf, 'undo_solvent')):
        from .scalar_point_potential import _ScalarPoint
        from .td_point_potential import _ground_field
        if not isinstance(mf, _ScalarPoint):
            raise NotImplementedError('only equilibrium PCM solvent derivatives are supported')
        field = _ground_field(mf)
    bare = (mf if pcm is None else mf.undo_solvent()).undo_x2c()
    bare.converged = True  # undo_x2c clears this flag on a ZORA view
    bare.chkfile = None
    xp = _reference(bare, tol, max_cycle, allow_single=True)
    if xp is not helper.xp:
        raise ValueError('orbital and scalar helper backends differ')
    single = _single(mf)
    if getattr(bare, 'with_df', None) is not None:
        from ._rij_hessian import copy_fit
        copy_fit(bare, xp)
    c = xp.asarray(mf.mo_coeff)
    if c.ndim == 2 and mf.mol.spin and not single:
        raise NotImplementedError('use UHF or UKS for an open shell')
    if c.shape[-1] != mf.mol.nao:
        raise NotImplementedError('property derivatives require a complete orbital space')
    if c.ndim == 3 and tuple(host(mf.mo_occ).sum(axis=1)) != mf.mol.nelec:
        raise ValueError('spin occupations disagree with the molecular spin')
    metric = _transpose(c) @ xp.asarray(mf.get_ovlp()) @ c
    if not bool(xp.allclose(metric, xp.eye(mf.mol.nao), rtol=0., atol=1e-7)):
        raise ValueError('orbitals are not orthonormal for the current molecule, rerun SCF')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind not in ('HF', 'LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('unsupported exchange-correlation functional')
    dm = xp.asarray(mf.make_rdm1()).reshape(-1, mf.mol.nao, mf.mol.nao)
    driver = bare if pcm is None or field is not None else _solvated_driver(mf, bare, xp)
    if not single:
        # Decorating a previously converged mean field need not invalidate
        # its converged flag. The response requires matching canonical MOs.
        fock = helper.get_hcore() + bare.get_veff(mf.mol, dm=dm[0] if c.ndim == 2 else dm)
        if field is not None:
            d = dm.sum(axis=0)
            empty = xp.zeros_like(d)
            field.first(d, empty, empty)
            fock = fock + xp.einsum('ijg,g->ij', field.b, field.weighted[1])
        elif pcm is not None:
            # The reaction field acts outside the scalar core, in the
            # contracted density basis. Refresh only the private charges.
            energy, potential = driver.with_solvent.kernel(dm[0] if c.ndim == 2 else dm)
            if not np.isclose(host(energy), host(pcm.e), rtol=1.e-8, atol=1.e-10):
                raise ValueError('inconsistent PCM energy, rebuild and rerun SCF')
            fock = fock + potential
        energy = xp.asarray(mf.mo_energy)
        if energy.shape != c.shape[:-2] + (c.shape[-1],) or xp.iscomplexobj(energy):
            raise ValueError('expected a real energy for each orbital')
        error = _transpose(c) @ fock @ c - energy[..., None, :] * xp.eye(c.shape[-1])
        if not bool(xp.all(xp.isfinite(error))) or float(xp.max(abs(error))) > 5.e-5:
            raise ValueError('scalar Hamiltonian and orbitals disagree, rerun SCF')
    return driver, kind, dm, field


def _add_spin(result, helper, site, zeta, order, context, shape, axes, weights, g_factors):
    from ._magnetic_pc_grad import _site, _zora_response
    iso, g_n, prefactor = _hyperfine_site(helper.mol, site, g_factors)
    if context is None:
        a, rho = np.zeros((*shape, 3, 3)), np.zeros(shape)
    else:
        xmol, simple, effective = context
        a, rho = _site(xmol, site, zeta, simple, effective, axes, helper.xp)
        if order and helper.method == 'zora':
            a += _zora_response(helper, site, zeta, simple, axes)
        if weights is not None:
            a, rho = np.tensordot(weights, a, axes=1), weights @ rho
        a = prefactor * a.reshape(*shape, 3, 3)
        rho = rho.reshape(shape)
    trace = np.trace(a, axis1=-2, axis2=-1) / 3
    result.update(isotope=iso, g_N=g_n, prefactor=prefactor, picture_change=order,
                  magnetization_zeta=zeta, drho_spin=rho, dA=a, dA_iso=trace,
                  dA_antisym=.5*(a - _transpose(a)),
                  dA_dip=.5*(a + _transpose(a)) - np.eye(3)*trace[..., None, None])


def derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle, properties,
                directions, picture_change=None, magnetization='charge'):
    """One set of orbital responses for all sites and both operator families."""
    helper, mol = mf.with_x2c, mf.mol
    driver, kind, dm, field = _validate(mf, helper, tol, max_cycle)
    pcm = getattr(mf, 'with_solvent', None)
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    electric = properties != 'hfc'
    magnetic = properties != 'efg' and mol.spin > 0
    if properties == 'hfc' and not magnetic:
        raise ValueError('open-shell UHF or UKS required for hyperfine derivatives')
    if electric and helper.method == 'zora':
        raise NotImplementedError('ZORA electric picture change unavailable, use hfc_grad for spin')
    xp = helper.xp
    order = _picture_order(helper, picture_change) if magnetic else None
    axes, weights = _directions(directions, mol.natm)
    sites = list(range(mol.natm) if atoms is None else atoms)
    if any(isinstance(a, bool) or not isinstance(a, Integral) or not 0 <= a < mol.natm
           or mol.atom_charge(int(a)) <= 0 for a in sites):
        raise ValueError('expected zero-based real atom indices')
    if not sites:
        return []
    zetas = [_zeta(mol, int(k), magnetization) for k in sites]
    moving = bool(grid_response and kind != 'HF')
    residual = 0.
    spin = charge = None
    constant = mol.natm == 1 or (axes is not None and not len(axes))
    if not constant:
        with _origin(mol), _origin(helper._build()[0]):
            if _single(mf):
                single, residual = _single_response(mf, helper, axes)
                dd = single[None]
            else:
                dd, residual = _density_response(driver, helper, dm, kind, moving, tol, max_cycle,
                                                 axes, field)
        if magnetic:
            d = dm[0] - dm[1] if len(dm) == 2 else dm[0]
            delta = dd[0] - dd[1] if len(dd) == 2 else dd[0]
            spin = d, delta
        if electric:
            charge = dm.sum(axis=0), dd.sum(axis=0)
        charge, spin = _effective(helper, axes, charge=charge, spin=spin, order=order)
        if electric:
            from ._electric_pc_grad import Electric
            charge = Electric(helper, charge, axes)
    shape = (mol.natm, 3) if axes is None else (len(weights),)
    out = []
    for index, zeta in zip(sites, zetas):
        k = int(index)
        row = dict(atom=k, symbol=mol.atom_pure_symbol(k),
                   backend='cpu' if xp is np else 'gpu',
                   grid_response=moving, response_residual=residual)
        if pcm is not None:
            row['solvent'] = dict(method=pcm.method, eps=pcm.eps, equilibrium=True,
                                  surface=pcm.surface_discretization_method,
                                  lebedev_order=pcm.lebedev_order)
            if field is not None:
                row['solvent'].update(solute_potential='point', width_table=pcm.width_table,
                                      switch_cutoff=pcm.switch_cutoff)
        if electric:
            if constant:
                row.update({key: np.zeros((*shape, 3, 3)) for key in ('dV', 'dV_el', 'dV_nuc')})
                row['drho0'] = np.zeros(shape)
            else:
                row.update(charge.site(k, _zeta(mol, k, 'charge'), weights, shape))
        if magnetic:
            _add_spin(row, helper, k, zeta, order, spin, shape, axes, weights, g_factors)
        out.append(row)
    return out
