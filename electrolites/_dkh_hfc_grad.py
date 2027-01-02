"""Stationary nuclear derivative of the DKH SOC / nucleus-orbit response."""

import numpy as np

from . import _dkh_hfc_current, _td_grid, dkh_hfc
from ._efg_hfc_grad import _directions
from ._nuclear_response import _coupled, _origin
from ._polar_response import _bare_hf_response, _orbitals
from ._population import host
from ._tda_grid import _density1, _potential
from ._tda_integrals import _eri_first, _operators
from .efg_hfc import _hyperfine_site
from .magnetic_pc import _zeta


def _t(a):
    return a.swapaxes(-1, -2)


def _xc_first(mf, kind, dm, axes, moving, xp, odd, kspin):
    """Unrestricted fixed-density Fock derivative including the grid motion."""
    mol = mf.mol
    labels = np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:], axis=1).ravel())
    # Bound memory for the AO derivatives of all directions on one block.
    size = max(16, min(1024, 2000000//(len(axes)*mol.nao)))
    out = xp.zeros((2, len(axes), mol.nao, mol.nao))
    velocities = axes[:, labels]
    for coords, w, center, dw in _td_grid._blocks(mf, xp, size, moving):
        ao = _td_grid._ao(mf, coords, 1 if kind == 'LDA' else 2, xp)
        shift = -velocities[:, None]
        if moving:
            if xp is np:
                shift = shift + axes[:, center, None, None]
            else:
                shift = shift + axes[:, xp.maximum(center, 0), None]
            dw = xp.einsum('dax,axg->dg', axes, dw)
        a = ao[:1] if kind == 'LDA' else ao[:4]
        # Value and spatial gradient of each displaced basis function.
        da = 0.
        for i, index in enumerate(([1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9])):
            da = da + shift[:, None, :, :, i]*ao[index[:len(a)]]
        rho = xp.stack([_td_grid._density(a, d, kind, xp) for d in dm])
        dr = xp.stack([_density1(a, da, d, kind) for d in dm], axis=1)
        raw = rho[:, 0] if kind == 'LDA' else rho
        v, f = mf._numint.eval_xc_eff(mf.xc, raw, deriv=2, xctype=kind, spin=1)[1:3]
        v = v.reshape(rho.shape)
        if kind == 'MGGA':
            total = rho[:, 0].sum(axis=0)
            f = xp.where(xp.isfinite(f) | (total > 1.e-12), f, 0.)
        nvar = rho.shape[1]
        f = f.reshape(2*nvar, 2*nvar, -1)
        dv = xp.einsum('ijg,djg->dig', f, dr.reshape(len(axes), 2*nvar, -1))
        du = dv.reshape(dr.shape)*w
        if moving:
            du += v*dw[:, None, None]
        for s in range(2):
            out[s] += _potential(a, da, v[s]*w, du[:, s])[1]
            if kind == 'MGGA':
                kspin[s] += _dkh_hfc_current.explicit(
                    odd[s], a, da, rho[s, 0], dr[:, s, 0], v[s, 4]*w, du[:, s, 4], xp)
    return out


def _eri(mf, dm, odd, axes, xp):
    """Explicit dJ and dK. Odd SOC densities contribute exchange only."""
    mol = mf.mol
    if hasattr(mf, 'xc'):
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        terms = [(hyb, 0.)]
        if omega:
            terms.append((alpha-hyb, omega))
    else:
        terms = [(1., 0.)]
    operators = list(_operators(terms))
    if getattr(mf, 'with_df', None) is None:
        return _direct(mol, operators, dm, odd, axes, xp)
    from ._dkh_hfc_ri import derivatives
    if not getattr(mf, 'only_dfj', False):
        return derivatives(mf, operators, dm, odd, axes, xp)
    exchange = [(w, 0., k) for w, _, k in operators if k]
    j, spin = derivatives(mf, [(0., 1., 0.)], dm, odd, axes, xp)
    if exchange:
        k, spin = _direct(mol, exchange, dm, odd, axes, xp)
        j += k
    return j, spin


def _direct(mol, operators, dm, odd, axes, xp):
    shape = (3*mol.natm, mol.nao, mol.nao)
    j1 = xp.zeros(shape)
    k1 = xp.zeros((2, *shape))
    kspin = xp.zeros((2, 3, *shape))
    if xp is not np:
        from ._tda_gpu import _skew_k, hess
    with_j = dm.sum(axis=0)
    for omega, j, k in operators:
        channels = []
        if j:
            channels.append((with_j, j1, j, 0., 1))
        if k:
            for s in range(2):
                channels.append((dm[s], k1[s], 0., -k, 1))
                channels.extend((d, a, 0., -k, -1) for d, a in zip(odd[s], kspin[s]))
        if not channels:
            continue
        with mol.with_range_coulomb(omega):
            if xp is np:
                _eri_first(mol, channels)
            else:
                for d, target, cj, ck, parity in channels:
                    if parity == -1:
                        value = _skew_k(mol, d)
                    else:
                        vj, vk = hess._get_jk_ip1(mol, d, with_j=bool(cj), with_k=bool(ck))
                        value = vj if cj else vk
                    target += (cj or ck)*value.reshape(shape)
    project = axes.reshape(len(axes), -1)
    return (xp.einsum('dx,sxij->sdij', project, j1+k1),
            xp.einsum('dx,szxij->sdzij', project, kspin))


def _explicit(driver, helper, kind, dm, odd, axes, moving, single):
    """Metric, fixed-density Fock matrix and odd exchange kernel variations."""
    xp, mol = helper.xp, helper.mol
    axes = xp.asarray(axes)
    core = helper.hcore_deriv_generator()
    overlap = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    ds = xp.zeros((len(axes), mol.nao, mol.nao))
    df = xp.zeros_like(ds)
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        ds[:, p:q] = xp.tensordot(axes[:, atom], overlap[:, p:q], axes=1)
        df += xp.tensordot(axes[:, atom], core(atom), axes=1)
    ds = ds+_t(ds)
    if single:
        return ds, xp.stack((df, df)), None
    direct, exchange = _eri(driver, dm, odd, axes, xp)
    direct += df
    if kind != 'HF':
        direct += _xc_first(driver, kind, dm, axes, moving, xp, odd, exchange)
    return ds, direct, exchange


def _cavity(driver, field, dm, axes, xp):
    """Fixed-density derivative and induced field of the scalar reaction potential."""
    from ._tda_cpcm import Field

    n = driver.mol.nao
    if isinstance(field, Field):
        # The point-solute C-PCM route already built these in _validate.
        first, response = field.fock1(), field.response
    else:
        # Native Gaussian PCM differentiates the symmetrized charges
        # including both K and R, which need not be symmetric.
        charge = dm.sum(axis=0)
        if xp is np:
            from pyscf.solvent.hessian.pcm import analytical_grad_vmat
            first = analytical_grad_vmat(field, charge)
        else:
            from gpu4pyscf.solvent.hessian.pcm import analytical_grad_vmat
            # Request all AO columns. SOC also requires the virtual block.
            first = analytical_grad_vmat(field, charge, xp.eye(n), xp.ones(n))
        response = field._B_dot_x
    vacuum = driver.gen_response(hermi=1)

    def kernel(delta):
        return vacuum(delta) + response(delta.sum(axis=0))

    return xp.einsum('dx,xij->dij', xp.asarray(axes.reshape(len(axes), -1)),
                     first.reshape(-1, n, n)), kernel


def _relax(driver, helper, spaces, ds, df, single, tol, max_cycle, kernel):
    """Occupied and virtual frames in the symmetric intraband gauge."""
    xp = helper.xp
    co, cv = spaces[:2]
    energy, occ = xp.asarray(driver.mo_energy), host(driver.mo_occ)
    if single:
        core = helper.get_hcore()
        eo = [xp.diag(o.T @ core @ o) for o in co]
        ev = [xp.diag(v.T @ core @ v) for v in cv]
    else:
        eo = [e[w > 0] for e, w in zip(energy, occ)]
        ev = [e[w == 0] for e, w in zip(energy, occ)]
    oo = [-.5*(o.T @ ds @ o) for o in co]
    rhs = [v.T @ (f @ o - (ds @ o)*e) for o, v, f, e in zip(co, cv, df, eo)]
    if any(gap.size for gap in spaces[2]):
        u, induced, residual = _coupled(driver, spaces, rhs, xp, tol, max_cycle,
                                        oo=oo, kernel=kernel)
    else:
        u, induced, residual = rhs, xp.zeros_like(df), 0.
    frames = []
    for s, (o, v) in enumerate(zip(co, cv)):
        vv = -.5*(v.T @ ds @ v)
        do = o @ oo[s] + v @ u[s]
        dv = v @ vv - o @ (_t(u[s])+o.T @ ds @ v)
        f = df[s]+induced[s]
        foo = o.T @ f @ o + oo[s]*(eo[s][:, None]+eo[s])
        fvv = v.T @ f @ v + vv*(ev[s][:, None]+ev[s])
        frames.append((do, dv, foo, fvv))
    return frames, residual


def _source(o, v, do, dv, effective, explicit):
    """Derivative of the VO block, with the response held fixed in MO space."""
    return (_t(dv)[:, None] @ effective @ o
            + v.T @ (effective @ do[:, None] + explicit @ o))


def _orbital(spaces, frames, op, dop, kspin, soc, noc, xp):
    """2 (dZ.V + U.dJ + V.dL.U) for L U = -Z and L V = -J."""
    uz, kz = soc
    uj, kj = noc
    result = 0.
    for s, (o, v) in enumerate(zip(*spaces[:2])):
        if not o.shape[1] or not v.shape[1]:
            continue
        do, dv, foo, fvv = frames[s]
        sign = 1 if s == 0 else -1
        z = sign*op['soc'].imag + kz[s]
        j = op['noc'].imag + kj[s]
        dz = sign*dop['soc'].imag
        if kspin is not None:
            dz = dz + kspin[s]
        az = _source(o, v, do, dv, z, dz)
        aj = _source(o, v, do, dv, j, dop['noc'].imag)
        az += fvv[:, None] @ uz[s] - uz[s] @ foo[:, None]
        result += xp.einsum('davi,bvi->dab', az, uj[s])
        result += xp.einsum('avi,dbvi->dab', uz[s], aj)
    return 2*result


def _density(c, o):
    half = c @ o.T
    return half+_t(half)


def _evaluate(driver, model, sites, dm, kind, spaces, source, solve, axes,
              magnetization, moving, single, tol, max_cycle, field):
    from ._dkh_operator_grad import operator_derivatives

    xp, helper = model.xp, model.helper
    co, cv = spaces[:2]
    uz, residual, kz = solve(source(model.soc, True), induced=True)
    odd = xp.stack([v @ u @ o.T for o, v, u in zip(co, cv, uz)])
    odd = odd-_t(odd)
    ds, df, kspin = _explicit(driver, helper, kind, dm, odd, axes, moving, single)
    kernel = xp.zeros_like if single else None
    if field is not None:
        solvent, kernel = _cavity(driver, field, dm, axes, xp)
        df += solvent
    frames, error = _relax(driver, helper, spaces, ds, df, single, tol, max_cycle, kernel)
    first = [_density(frame[0], o) for frame, o in zip(frames, co)]
    dspin = first[0]-first[1]
    if kind == 'MGGA':
        # At fixed AO basis, vary the ratio v_tau/rho through the
        # relaxed ground-state density, including the overlap response.
        from ._london_tau import LondonTau
        current = LondonTau(driver, xp)
        for i in range(len(axes)):
            density = xp.stack([x[i] for x in first])
            kspin[:, i] += current.kernel(density, odd, london=False)
    del first
    spin = dm[0]-dm[1]
    result = np.empty((len(sites), 3, len(axes), 3, 3))
    for site, atom in enumerate(sites):
        op = model.terms(atom, magnetization)
        uj, err, kj = solve(source(op['noc'], False), induced=True)
        residual = max(residual, err)
        for start in range(0, len(axes), 3):
            sl = slice(start, start+3)
            dop = operator_derivatives(model, atom, magnetization, axes[sl])
            for index, key in enumerate(('spin', 'mixed')):
                value = (xp.einsum('dabij,ji->dab', dop[key], spin)
                         + xp.einsum('abij,dji->dab', op[key], dspin[sl]))
                result[site, index, sl] = host(value)
            part = [tuple(a[sl] for a in frame) for frame in frames]
            deriv = _orbital(spaces, part, op, dop, None if kspin is None else kspin[:, sl],
                             (uz, kz), (uj, kj), xp)
            result[site, 2, sl] = host(deriv)
    return result, residual, error


def derivatives(mf, atoms, picture_change, magnetization, g_factors, directions, grid_response,
                conv_tol, max_cycle):
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    model, sites, driver, kind, dm, field = dkh_hfc._prepare(
        mf, atoms, picture_change, conv_tol, max_cycle)
    xp, mol = model.xp, mf.mol
    axes, weights = _directions(directions, mol.natm)
    if axes is None:
        axes = np.eye(mol.natm*3).reshape(-1, mol.natm, 3)
    moving = bool(grid_response and kind != 'HF')
    iso, gn, factors = zip(*(_hyperfine_site(mol, k, g_factors) for k in sites))
    if not np.isfinite(factors).all():
        raise ValueError('expected finite nuclear g factors')
    zeta = [_zeta(mol, k, magnetization) for k in sites]
    single = _bare_hf_response(mf)
    spaces = _orbitals(mf, xp, one_electron=single)
    source, solve = dkh_hfc._response(mf, driver, xp, conv_tol, max_cycle, spaces=spaces)
    if not len(axes) or (mol.natm == 1 and (moving or kind == 'HF')):
        terms = np.zeros((len(sites), 3, len(axes), 3, 3))
        magnetic = nuclear = 0.
    else:
        with _origin(mol), _origin(model.mol):
            terms, magnetic, nuclear = _evaluate(
                driver, model, sites, dm, kind, spaces, source, solve, axes,
                magnetization, moving, single, conv_tol, max_cycle, field)
    if weights is None:
        terms = terms.reshape(len(sites), 3, mol.natm, 3, 3, 3)
    else:
        terms = np.einsum('dx,stxij->stdij', weights, terms)
    terms *= np.asarray(factors).reshape((-1,)+(1,)*(terms.ndim-1))
    total = terms.sum(axis=1)
    if not np.isfinite(total).all():
        raise RuntimeError('nonfinite hyperfine derivative')
    return dict(atoms=sites, isotopes=list(iso), g_N=np.array(gn), magnetization_zeta=np.array(zeta),
                dA_spin=terms[:, 0], dA_mixed=terms[:, 1], dA_orb=terms[:, 2], dA_model=total,
                dA_iso=np.trace(total, axis1=-2, axis2=-1)/3,
                method=model.helper.method, picture_change=model.order, grid_response=moving,
                response_residual=magnetic, nuclear_residual=nuclear,
                backend='cpu' if xp is np else 'gpu', **dkh_hfc._environment(mf))
