"""Nuclear response of the spin contribution to scalar-relativistic HFC.

Differentiate the density paired with the unsymmetrized magnetic integral.
The decoupling response is then shared by all sites and spin directions.
"""
from numbers import Integral

import numpy as np

from ._efg_hfc_grad import _directions, _response
from ._nuclear_response import _origin
from ._polar_response import _one_electron, _orbitals
from ._population import host
from .efg_hfc import _hyperfine_site
from .magnetic_pc import _field_derivative, _picture_order, _zeta
from .multipole import _reference
from .scalar_rel import (ScalarHelper, _Dual, _X2CProjection, _dkh_factors,
                         _integral_derivatives, _momentum)


def _transpose(m):
    return m.swapaxes(-1, -2)


def _sylvester(left, right, rhs, solve):
    """Differentiate left @ x + x @ right = rhs with the same unperturbed solve."""
    x = solve(rhs.x)
    return _Dual(x, solve(rhs.d - left.d @ x - x @ right.d))


def _dkh_density(tr, order, tau, v, w, d):
    """Adjoint of the fpFW magnetic transformation on a real spin density."""
    xp, c = tr.xp, tr.c
    e, _, energy, a, b = _dkh_factors(xp, tr.t, tau, c)
    gamma = (a @ d @ b) * (4 * c)
    if order == 2:
        p, pinv = _momentum(xp, tr.t, tau)
        gap = e[:, None] + e

        def rotate(rhs):
            return _sylvester(energy, energy, rhs, lambda x: x / gap)

        odd = b @ w @ pinv @ a - a @ v @ p @ b
        z = d @ rotate(odd) + rotate(d @ odd)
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

    def density(self, tr, order, tau, v, w, d):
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
        ls = _Dual(density.x[:n, n:], density.d[:, :n, n:])
        return (ls @ pinv) * (4 * c)


def _density(tr, order, d0, d1, integrals, dec):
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
    g = project(tr, order, tau, v, w, dm)
    return _Dual(b @ g.x @ b.T, b @ (g.d - connection(g.x)) @ b.T)


def _replace_core(helper, mf, h1):
    """Replace just dh_core in the HF/KS fixed-density Fock derivatives."""
    core = helper.hcore_deriv_generator()
    grad = mf.nuc_grad_method()
    if helper.xp is np:
        bare = grad.hcore_generator(mf.mol)
        for atom in range(mf.mol.natm):
            difference = core(atom) - bare(atom)
            for spin in h1:
                spin[atom] += difference
    else:
        # GPU4PySCF constructs the bare term in the MO/occupied basis.
        # Subtract the very same kernel, including for finite charge models.
        from gpu4pyscf.grad.rhf import get_grad_hcore
        coeff = mf.mo_coeff
        occupied = []
        for f, c, occ in zip(h1, coeff, mf.mo_occ):
            f -= get_grad_hcore(grad, c, occ)
            occupied.append(c[:, occ > 0])
        for atom in range(mf.mol.natm):
            rel = core(atom)
            for f, c, o in zip(h1, coeff, occupied):
                f[atom] += c.T @ rel @ o


def _single_response(mf, helper, axes):
    """Solve the one-electron response in the full virtual subspace."""
    xp, mol = helper.xp, mf.mol
    co, cv, gaps, _, _ = _orbitals(mf, xp, one_electron=True)
    o, v, gap = co[0], cv[0], gaps[0]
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


def _spin_response(mf, helper, dm, kind, moving, tol, max_cycle, axes):
    xp = helper.xp

    def replace_core(bare, h1):
        _replace_core(helper, bare, h1)

    orbitals, coeff, mo1, residual = _response(
        mf, xp, host(dm), kind, moving, tol, max_cycle, axes, replace_core=replace_core)
    count = mf.mol.natm * 3 if axes is None else len(axes)
    dd = 0.
    for sign, c, co, dc in zip((1., -1.), coeff, orbitals[0], mo1):
        if co.shape[1]:
            dc = dc.reshape(count, *dc.shape[-2:])
            if xp is not np:
                dc = c @ dc
            dd = dd + sign * (dc @ co.T)
    return dd + _transpose(dd), residual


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


def _effective(helper, order, dm, dd, axes):
    """Pair bare and transformed densities for the same derivative integrals."""
    xp = helper.xp
    if not order or helper.method == 'zora':
        return helper.mol, _Dual(dm * 2, dd * 2), None
    mol, contr, tr, _ = helper._build()
    if not tr.full:
        raise ValueError('magnetic derivatives require an independent uncontracted basis')
    dec = _X2CDensity(tr) if tr.method == 'x2c' else None
    d0 = contr @ dm @ contr.T
    d1 = contr @ dd @ contr.T
    derivatives = xp.empty_like(d1)
    with _origin(mol):
        for sl, integrals in _integral_blocks(mol, axes):
            gamma = _density(tr, order, d0, d1[sl], integrals, dec)
            derivatives[sl] = gamma.d
    return mol, _Dual(d0 * 2, d1 * 2), _Dual(gamma.x, derivatives)


def _site(mol, site, zeta, bare, effective, axes, xp):
    """Return dA divided by its prefactor and the untransformed drho_spin."""
    from ._efg_hfc_grad import _explicit

    densities = [bare] if effective is None else [bare, effective]
    gamma = np.stack([host(g.x) for g in densities])
    with mol.with_rinv_origin(mol.atom_coord(site)), mol.with_rinv_zeta(zeta):
        explicit = _explicit(mol, gamma, one_sided=True)
    explicit[:, site] = 0.
    explicit[:, site] = -explicit.sum(axis=1)
    if axes is not None:
        explicit = np.einsum('pax,saxij->spij', axes, explicit)
    explicit = explicit.reshape(len(densities), -1, 3, 3)
    b = xp.asarray(_field_derivative(mol, site, zeta).reshape(9, -1))
    for out, g in zip(explicit, densities):
        out += host(g.d.reshape(len(out), -1) @ b.T).reshape(out.shape)
    trace = np.trace(explicit, axis1=-2, axis2=-1)
    return explicit[-1] - trace[-1, :, None, None] * np.eye(3), -trace[0] / (4 * np.pi)


def _validate(mf, helper, tol, max_cycle):
    if not isinstance(helper, ScalarHelper) or helper.mol is not mf.mol or not hasattr(mf, 'undo_x2c'):
        raise NotImplementedError('use scalar_rel.scalar_relativistic for magnetic derivatives')
    if not mf.converged:
        raise ValueError('converge the SCF reference first')
    if (helper.external is not None or hasattr(mf, 'field_components')
            or getattr(mf, 'only_dfj', False)):
        raise NotImplementedError('requires vacuum without applied fields and consistent J/K')
    if helper._built_settings is not None and helper._built_settings != helper.settings():
        raise ValueError('scalar settings changed since building the Hamiltonian, reset and rerun')
    if helper.method == 'zora' and (mf._zora_reference is not helper._zora_settings
                                    or helper.settings() != mf._zora_reference):
        raise ValueError('ZORA settings changed since SCF, reset and rerun')
    # A converged nonrelativistic reference can pass even a tight residual
    # check for light elements. Also validate what was used in the SCF.
    if mf._scalar_reference != (helper.settings(), helper._nuclei()):
        raise ValueError('missing scalar solution or settings or nuclei changed, reset and rerun SCF')
    bare = mf.undo_x2c()
    bare.converged = True  # undo_x2c clears this flag on a ZORA view
    bare.chkfile = None
    xp = _reference(bare, tol, max_cycle, allow_single=True)
    if xp is not helper.xp:
        raise ValueError('orbital and scalar helper backends differ')
    single = _one_electron(mf)
    c = xp.asarray(mf.mo_coeff)
    if mf.mol.spin <= 0 or (c.ndim != 3 and not single):
        raise ValueError('open-shell UHF or UKS required for hyperfine derivatives')
    if c.shape[-1] != mf.mol.nao:
        raise NotImplementedError('magnetic derivatives require a complete orbital space')
    if c.ndim == 3 and tuple(host(mf.mo_occ).sum(axis=1)) != mf.mol.nelec:
        raise ValueError('spin occupations disagree with the molecular spin')
    metric = _transpose(c) @ xp.asarray(mf.get_ovlp()) @ c
    if not bool(xp.allclose(metric, xp.eye(mf.mol.nao), rtol=0., atol=1e-7)):
        raise ValueError('orbitals are not orthonormal for the current molecule, rerun SCF')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind not in ('HF', 'LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('unsupported exchange-correlation functional')
    dm = xp.asarray(mf.make_rdm1()).reshape(-1, mf.mol.nao, mf.mol.nao)
    if not single:
        # Decorating a previously converged mean field need not invalidate
        # its converged flag. The response requires matching canonical MOs.
        fock = helper.get_hcore() + bare.get_veff(dm=dm)
        energy = xp.asarray(mf.mo_energy)
        if energy.shape != (2, c.shape[2]) or xp.iscomplexobj(energy):
            raise ValueError('expected real orbital energies in both spin channels')
        error = _transpose(c) @ fock @ c - energy[:, None] * xp.eye(c.shape[2])
        if not bool(xp.all(xp.isfinite(error))) or float(xp.max(abs(error))) > 5.e-5:
            raise ValueError('scalar Hamiltonian and orbitals disagree, rerun SCF')
    return bare, kind, dm


def derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle, directions,
                picture_change, magnetization):
    helper, mol = mf.with_x2c, mf.mol
    bare, kind, dm = _validate(mf, helper, tol, max_cycle)
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    xp = helper.xp
    order = _picture_order(helper, picture_change)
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
    constant = mol.natm == 1 or (axes is not None and not len(axes))
    if not constant:
        with _origin(mol), _origin(helper._build()[0]):
            if _one_electron(mf):
                dd, residual = _single_response(mf, helper, axes)
            else:
                dd, residual = _spin_response(bare, helper, dm, kind, moving, tol, max_cycle, axes)
        spin = dm[0] - dm[1] if len(dm) == 2 else dm[0]
        xmol, simple, effective = _effective(helper, order, spin, dd, axes)
    shape = (mol.natm, 3) if axes is None else (len(weights),)
    out = []
    for index, zeta in zip(sites, zetas):
        k = int(index)
        iso, g_n, prefactor = _hyperfine_site(mol, k, g_factors)
        if constant:
            a, rho = np.zeros((*shape, 3, 3)), np.zeros(shape)
        else:
            a, rho = _site(xmol, k, zeta, simple, effective, axes, xp)
            if order and helper.method == 'zora':
                a += _zora_response(helper, k, zeta, simple, axes)
            if weights is not None:
                a, rho = np.tensordot(weights, a, axes=1), weights @ rho
            a = prefactor * a.reshape(*shape, 3, 3)
            rho = rho.reshape(shape)
        trace = np.trace(a, axis1=-2, axis2=-1) / 3
        out.append(dict(atom=k, symbol=mol.atom_pure_symbol(k), isotope=iso, g_N=g_n,
                        prefactor=prefactor, backend='cpu' if xp is np else 'gpu',
                        grid_response=moving, response_residual=residual,
                        picture_change=order, magnetization_zeta=zeta, drho_spin=rho,
                        dA=a, dA_iso=trace, dA_antisym=.5*(a - _transpose(a)),
                        dA_dip=.5*(a + _transpose(a)) - np.eye(3)*trace[..., None, None]))
    return out


def _zora_response(helper, site, zeta, gamma, axes):
    """Derivative of <i|(K-1) F_a d_b|j> contracted with 2 D_spin.

    The bare 1/r part was evaluated analytically. Each point moves with
    its parent. Differentiate the weights, K, F, both AOs and the density.
    """
    from pyscf.grad.rks import grids_response_cc
    from scipy.special import gammainc
    from .scalar_rel import _zora_factor, _zora_grids

    mol, xp = helper.mol, helper.xp
    n = mol.nao
    explicit = xp.zeros((mol.natm, 3, 3, 3))
    integral = xp.zeros((3, 3, n, n))
    slices = mol.aoslice_by_atom()[:, 2:]
    second = 4 + np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    name = 'GTOval_cart_deriv2' if mol.cart else 'GTOval_sph_deriv2'
    grids = _zora_grids(mol, helper.grid)
    block = min(16384, max(256, int(1.6e8 / (192 * n))))
    for parent, (points, w, dw) in enumerate(grids_response_cc(grids)):
        for start in range(0, len(w), block):
            sl = slice(start, start + block)
            xyz, weights = points[sl], w[sl]
            d = xyz - mol.atom_coord(site)
            r = np.linalg.norm(d, axis=1)
            if np.any((r == 0) & (weights != 0)):
                raise ValueError('a nonzero-weight ZORA grid point coincides with the nucleus')
            # Zero-weight points on a nucleus have zero partition response.
            r[r == 0] = np.inf
            inv3, inv5 = r**-3, 3 * r**-5
            if zeta:
                inv3 *= gammainc(1.5, zeta * r**2)
                inv5 *= gammainc(2.5, zeta * r**2)
            field = xp.asarray(d.T * inv3)
            k, dk = _zora_factor(mol, xyz, range(mol.natm), helper.potential,
                                 helper.light_speed, True)
            dk[parent] -= dk.sum(axis=0)
            df = xp.asarray(2 * (dk * weights + k * dw[..., sl]))
            fw = xp.asarray(2 * k * weights)
            ao = xp.asarray(mol.eval_gto(name, xyz))
            phi, grad = ao[0], ao[1:4]
            left, right = phi @ gamma.x, grad @ gamma.x.T
            q = xp.einsum('gi,bgi->bg', left, grad)
            # Vary the scalar potential and partition at fixed probe and AOs.
            explicit += xp.einsum('nxg,ag,bg->nxab', df, field, q)
            for a in range(3):
                integral[a] += (phi * (fw * field[a])[:, None]).T @ grad
            if site != parent:
                jac = np.eye(3)[:, :, None] * inv3 - d.T[:, None] * d.T * inv5
                probe = (xp.asarray(jac) * fw) @ q.T
                explicit[site] -= probe
                explicit[parent] += probe
            for atom, (p, stop) in enumerate(slices):
                if atom == parent:
                    continue
                own = slice(p, stop)
                change = xp.einsum('xgi,bgi->xbg', grad[:, :, own], right[:, :, own])
                change += xp.einsum('xbgi,gi->xbg', ao[second, :, own], left[:, own])
                motion = (field * fw) @ _transpose(change)
                explicit[atom] -= motion
                explicit[parent] += motion
    if axes is not None:
        explicit = xp.tensordot(xp.asarray(axes), explicit, axes=([1, 2], [0, 1]))
    total = explicit.reshape(-1, 3, 3)
    total += (gamma.d.reshape(len(total), -1) @ integral.reshape(9, -1).T).reshape(total.shape)
    b = host(total)
    return b - np.eye(3) * np.trace(b, axis1=-2, axis2=-1)[:, None, None]
