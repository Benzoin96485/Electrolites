"""Nuclear response of the neutral 24a conductor, in atomic units internally."""
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.data import nist
from pyscf.dft.gen_grid import MakeAngularGrid
from scipy.special import erf

from . import _cpcm_widths, _equilibrium_hessian as eq, cosmors, drop, moist
from ._population import host
from ._pressure_hessian import _with_fock
from ._pressure_response import checked_solver, gpu_response


def _anchor_areas(surface, widths):
    """Recover both sides of every angular mask, including per-element grids."""
    centers, radii = surface['atom_coords'], surface['R_J']
    counts = surface['ng']
    if isinstance(surface, drop.Surface):
        counts = [counts]*len(centers)
    areas = []
    for atom, count in enumerate(counts):
        grid = MakeAngularGrid(count)
        w = 4.*np.pi*grid[:, 3]*radii[atom]**2
        if w.min() <= 0.:
            raise ValueError('positive Lebedev weights required')
        xi = _cpcm_widths.scale(widths, count, None)/np.sqrt(w[:, None])
        x = centers[atom]+radii[atom]*grid[:, :3]
        r = np.linalg.norm(x[:, None]-centers, axis=2)
        factor = 1.-.5*(erf(xi*(radii-r))+erf(xi*(radii+r)))
        factor[:, atom] = 1.
        areas.append(w*np.maximum(factor, 0.).prod(axis=1))
    return np.concatenate(areas)


def _margin(area, threshold):
    gap = float(abs(area-threshold).min())
    if gap <= 1.e-6*threshold:
        raise ValueError('surface point at a hard area cutoff')
    return gap*nist.BOHR**2


def _branches(solvent):
    """Distances to the effective iSwiG cutoff or both DROP masks, in Å²."""
    s = solvent._host
    if not isinstance(s, drop.Surface):
        raw = _anchor_areas(s, solvent._rs_widths)
        cutoff = solvent._rs_cutoff/nist.BOHR**2
        gap = _margin(raw, max(cutoff, drop.CUTOFF))
        keep = (raw > drop.CUTOFF) & (raw >= cutoff)
        if not np.allclose(raw[keep], s['area'], rtol=1.e-10, atol=1.e-13):
            raise ValueError('inconsistent iSwiG screening mask')
        return dict(anchor=gap, projection=np.inf)
    raw = _anchor_areas(s, 'jcp2005')
    state = s._state
    br, scheme = state['branches'], state['scheme']
    geo = drop._evaluate(s._level, br['a'], br['u'], br['r'], br['lam'], scheme)
    weight = np.empty(len(br['r']))
    for idx, _, _ in state['shares']:
        weight[idx] = drop._softmax(geo['x'][idx], geo['gate'][idx], scheme['tau'])[0]
    areas = raw[br['anchor']]*abs(geo['cos'])/geo['jac']*weight
    return dict(anchor=_margin(raw, drop.CUTOFF), projection=_margin(areas, drop.CUTOFF))


def _surface(m, zero):
    """Coordinates, areas, switching factors, Gaussian widths and volume."""
    mf = m.scf['conductor']
    solvent = mf.with_solvent
    s = solvent._host
    margins = _branches(solvent)
    centers, coords, normal = s['atom_coords'], s['grid_coords'], s['norm_vec']
    area, xi, f = s['area'], s['charge_exp'], s['switch_fun']
    n, ng = len(centers), len(area)
    projected = isinstance(s, drop.Surface)
    if projected:
        anchor, width = s._state['a'], s._state['xi0']
    else:
        anchor, width = coords, xi
    # Switching is always evaluated at the original angular anchor.
    delta = anchor[:, None]-centers
    r = np.linalg.norm(delta, axis=2)
    if r.min() < 1.e-10:
        raise ValueError('surface anchor on a nucleus')
    own = np.arange(n) == m.atom[:, None]
    slope = drop._switch(width[:, None], s['R_J'], r, own)[1]
    log1 = -(slope/r)[..., None]*delta
    log1[np.arange(ng), m.atom] = -log1.sum(axis=1)
    log1 = log1.reshape(ng, 3*n)
    dc = np.zeros((ng, 3, 3*n))
    dn = np.zeros_like(dc)
    if projected:
        from ._pressure_drop import blocks
        da = np.empty_like(log1)
        for b in blocks(s, mf.max_memory):
            dc[b.points], dn[b.points], da[b.points] = b.c1, b.n1, b.a1
        # The softmax share belongs to the geometric area before switching.
        dx = -.5*xi[:, None]*(da/area[:, None]-log1)
    else:
        dc.reshape(ng, 3, n, 3)[np.arange(ng), :, m.atom] = np.eye(3)
        da = area[:, None]*log1
        dx = np.zeros_like(log1)
    rel = coords if zero else coords-centers.mean(axis=0)
    volume = np.einsum('gx,gx,gu->u', rel, normal, da)
    volume += np.einsum('g,gx,gxu->u', area, normal, dc)
    volume += np.einsum('g,gx,gxu->u', area, rel, dn)
    if not zero:
        volume -= np.tile(area @ normal/n, n)
    return margins, dc, da, f[:, None]*log1, dx, volume/3.


def _layer(s, dc, df, dx, charges, block):
    """Products (dS) q for several charge vectors, without storing (ng,ng,3N)."""
    xi, f = s['charge_exp'], s['switch_fun']
    diagonal = np.sqrt(2./np.pi)*(dx-(xi/f)[:, None]*df)/f[:, None]
    out = [v[:, None]*diagonal for v in charges]
    for i in range(0, len(f), block):
        rows = slice(i, min(i+block, len(f)))
        d, r, x, diag = moist._pairs(np, s, rows)
        _, radial, _, width, _ = moist._kernel(np, r, x, 0.)
        radial[diag] = width[diag] = 0.
        radial /= r
        for axis in range(3):
            pair, move = radial*d[:, :, axis], dc[:, axis]
            for v, result in zip(charges, out):
                result[rows] += (pair @ v)[:, None]*move[rows]-pair @ (v[:, None]*move)
        if dx.any():
            # x_ij = (xi_i^-2 + xi_j^-2)^(-1/2).
            pair, move = width*x**3, dx/xi[:, None]**3
            for v, result in zip(charges, out):
                result[rows] += (pair @ v)[:, None]*move[rows]+pair @ (v[:, None]*move)
    return out


def _solute(solvent, dm, q, dc, dx, step):
    """Explicit geometry derivatives of v and of the AO potential of fixed q."""
    s, mol = solvent._host, solvent.mol
    n, nao = mol.natm, mol.nao
    z = mol.atom_charges()
    slices = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
    dv = np.empty((len(q), 3*n))
    bra = np.zeros((3*n, nao, nao))
    # Use a full matrix for the width derivative, which acts only once.
    width = np.zeros_like(bra)
    for i in range(0, len(q), step):
        b = slice(i, i+step)
        delta = s['grid_coords'][b, None]-s['atom_coords']
        r = np.linalg.norm(delta, axis=2)
        if r.min() < 1.e-10:
            raise ValueError('surface point on a nucleus')
        xi = np.broadcast_to(np.sqrt(solvent._exponent[b, None]), r.shape)
        _, radial, _, scale, _ = moist._kernel(np, r, xi, 0.)
        # Differentiate in R_A - r_g before allowing r_g to follow the nuclei.
        relative = -(radial*z/r)[..., None]*delta
        ip = solvent._three_center(b, 'int3c2e_ip1', 's1')[0]
        for a, sa in enumerate(slices):
            relative[:, a] += 2.*np.einsum('xijg,ij->gx', ip[:, sa], dm[sa])
        dv[b] = relative.reshape(len(r), 3*n)
        dv[b] -= np.einsum('gx,gxu->gu', relative.sum(axis=1), dc[b])
        ip *= q[b]
        for a, sa in enumerate(slices):
            bra[3*a:3*a+3, sa] += ip[:, sa].sum(axis=-1)
        bra -= np.einsum('gxu,xijg->uij', dc[b], ip, optimize=True)
        if not solvent.point_potential and dx[b].any():
            overlap = solvent._three_center(b, 'int3c1e', 's1')[0]
            overlap *= -2.*np.pi/s['charge_exp'][b]**3
            dv[b] += (scale @ z+np.einsum('ijg,ij->g', overlap, dm))[:, None]*dx[b]
            width += np.einsum('gu,ijg->uij', q[b, None]*dx[b], overlap, optimize=True)
    return dv, bra+bra.swapaxes(1, 2)+width


def _orbitals(mf, fock1, response_tol, max_cycle, level_shift):
    """Equilibrium first-order density including motion of the basis and grid."""
    mol, solvent = mf.mol, mf.with_solvent
    xp = solvent._xp
    inner = mf.undo_solvent().Hessian()
    driver = SimpleNamespace(base=mf, mol=mol, inner=inner, response_tol=response_tol,
                             max_memory=mf.max_memory, max_cycle=max_cycle, level_shift=level_shift)
    solve = checked_solver(driver, label='COSMO-RS')
    settings, grids, grid1 = dict(base=mf, atmlst=None), {}, None
    if hasattr(inner, 'auxbasis_response'):
        settings['auxbasis_response'] = 2
    if hasattr(mf, 'xc'):
        if xp is np:
            from ._pressure_grid import motion
            grid1 = motion(mf)[1]
            settings['grid_response'] = False
        else:
            if not hasattr(inner, 'grid_response'):
                raise NotImplementedError('GPU COSMO-RS requires moving-grid response')
            settings['grid_response'] = True
            grids['cphf_grids'] = mf.grids
    if xp is not np:
        gpu_response(inner, mf, settings, solvent._B_dot_x)
    h1 = _with_fock(inner.make_h1, mf, fock1, grid1)
    with lib.temporary_env(inner, **settings), lib.temporary_env(mf, **grids):
        first = h1(mf.mo_coeff, mf.mo_occ)
        mo1 = solve(mf.mo_energy, mf.mo_coeff, mf.mo_occ, first)[0]
    restricted = getattr(mf.mo_occ, 'ndim', 2) == 1
    spins = [(mo1, mf.mo_coeff, mf.mo_occ)] if restricted else zip(mo1, mf.mo_coeff, mf.mo_occ)
    dm1 = xp.zeros((3*mol.natm, mol.nao, mol.nao))
    for dc, c, w in spins:
        dc = xp.asarray(dc)
        if xp is not np:
            dc = c @ dc
        dm1 += dc.reshape(len(dm1), mol.nao, -1) @ (c[:, w > 0]*w[w > 0]).T
    return dm1+dm1.swapaxes(1, 2), driver.response_residual


def _check(mf):
    if hasattr(mf, 'with_solvent'):
        raise ValueError('a gas-phase SCF object is needed')
    if mf.mol.charge:
        raise ValueError('COSMO-RS requires neutral molecules')
    if any(cls.__name__ in ('ROHF', 'ROKS') for cls in type(mf).__mro__):
        raise NotImplementedError('use RHF, UHF, RKS or UKS for COSMO-RS geometry response')
    if (mf.do_disp() or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'with_pressure', None) is not None
            or getattr(mf, 'mm_mol', None) is not None
            or 'get_hcore' in vars(mf) or hasattr(mf, 'field_components')):
        raise NotImplementedError('COSMO-RS geometry requires an unperturbed molecular SCF')
    if hasattr(mf, 'xc') and (mf.do_nlc() or mf.small_rho_cutoff > 1.e-20):
        raise NotImplementedError('COSMO-RS geometry excludes NLC and needs small_rho_cutoff=0')


def response(source, response_tol, max_cycle, level_shift, options):
    eq.validate('response', .001, 2, True, response_tol, max_cycle, level_shift)
    _check(source)
    mol = source.mol
    ring = np.inf
    if options.get('rings') is None:
        z = [cosmors.nuclear_charge(e) for e in mol.elements]
        ring = float(abs(cosmors._ring_distances(z, mol.atom_coords())).min())
        if ring <= 1.e-8:
            raise ValueError('automatic ring graph on a bond cutoff, specify rings explicitly')
    m = cosmors.segments(source, **options)
    mf, gas = m.scf['conductor'], m.scf['gas']
    for obj in (gas, mf):
        eq.canonical(obj, *eq.orbitals(obj))
    s = mf.with_solvent
    xp, matrix = s._xp, s._matrix
    dm = s._total(mf.make_rdm1())
    v = s._solute(dm)[0]
    q = host(matrix @ v)
    n, nao, k = mol.natm, mol.nao, len(q)
    # Estimate host motion tables and AO work in addition to the SCF itself.
    room = mf.max_memory*1.e6/8-3*n*(28*k+12*nao**2)
    block = min(512, int(room/(32.*k)))
    step = min(256, int(room/(16.*nao**2+32.*n)))
    if min(block, step) < 1:
        raise MemoryError('max_memory too small for COSMO-RS conductor derivatives')
    zero = options.get('volume_origin') == 'zero'
    margins, dc, da, df, dx, volume = _surface(m, zero)
    margins['ring'] = ring
    sq, sc = _layer(s._host, dc, df, dx, (q, m.charge), block)
    dv, fock = _solute(s, host(dm), q, dc, dx, step)
    # Unconstrained C-PCM is the SCF model. Its fixed-density charge change
    # enters H1, and the density-induced charge change enters CPHF exactly once.
    fixed_q = matrix @ xp.asarray(dv+sq)
    fock += host(s._fock(fixed_q.T))
    dm1, residual = _orbitals(mf, fock.reshape(n, 3, nao, nao),
                              response_tol, max_cycle, level_shift)
    dv += host(s._potential(dm1)[0]).T
    # Differentiate S q' + v = constant, 1^T q' = 0. This includes motion
    # of the neutralizing distribution S^-1 1 as well as orbital relaxation.
    dq = matrix @ xp.asarray(dv+sc)
    unit = matrix.sum(axis=1)
    dq -= (unit/unit.sum())[:, None]*dq.sum(axis=0)
    # Difference of two stationary surface energies at the same relaxed D.
    correction = (m.charge-q) @ dv+.5*(m.charge @ sc-q @ sq)
    correction = correction.reshape(n, 3)
    conductor = eq._gradient(mf)+correction
    dielectric = conductor-eq._gradient(gas)
    derivatives = dict(coords=dc.transpose(2, 0, 1).reshape(n, 3, k, 3)*nist.BOHR,
                       area=da.T.reshape(n, 3, k)*nist.BOHR**2,
                       charge=host(dq.T).reshape(n, 3, k),
                       volume=volume.reshape(n, 3)*nist.BOHR**3, e_diel=dielectric)
    if not all(np.isfinite(v).all() for v in derivatives.values()):
        raise FloatingPointError('nonfinite COSMO-RS segment response')
    return dict(segments=m, derivatives=derivatives, margins=margins,
                e_conductor_gradient=conductor, correction_gradient=correction,
                response_residual=residual)
