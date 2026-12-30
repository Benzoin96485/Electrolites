"""Fixed-density analytic derivatives for moving C-PCM and COSMO spheres."""
import numpy as np

from . import _draco_radii, _draco_surface
from ._population import host


def _electronic(solvent, dm, u, q, first, second, step):
    """Accumulate v_z and u^T v_zz. Return -sum_i q_i I_{i,z} in AO order.

    Each integral depends on the nuclear centers relative to a single
    grid point and, for Gaussian coupling, also on its inverse width.
    """
    mol, s = solvent.mol, solvent._host
    n, nao = mol.natm, mol.nao
    slices = [slice(lo, hi) for lo, hi in mol.aoslice_by_atom()[:, 2:]]
    fock = np.zeros((4*n, nao, nao))
    linear = np.zeros((3*n+1, 4*n))
    for a in range(n):
        linear[3*a:3*a+3, 4*a:4*a+3] = np.eye(3)
    for parent, (lo, hi) in enumerate(s['gslice_by_atom']):
        xyz = slice(4*parent, 4*parent+3)
        radial = 4*parent+3
        radius = s['R_J'][parent]
        for start in range(lo, hi, step):
            block = slice(start, min(start+step, hi))
            size = block.stop-start
            normal = s['norm_vec'][block]
            weight = q[block]
            t = np.broadcast_to(linear, (size,)+linear.shape).copy()
            t[:, :-1, xyz] -= np.tile(np.eye(3), (n, 1))
            t[:, :-1, radial] -= np.tile(normal, (1, n))
            dv = np.zeros((size, 3*n+1))
            h = np.zeros((size, 3*n+1, 3*n+1))

            def integrals(name):
                return solvent._three_center(block, name, 's1')[0]

            # Relative coordinates: moving an AO center cancels the
            # electronic charge sign. Include derivatives of both AOs.
            ip = integrals('int3c2e_ip1')
            change = np.einsum('xijg,g->xij', ip, weight)
            bra = np.zeros_like(fock)
            bra[xyz] -= change
            bra[radial] -= np.einsum('xijg,gx->ij', ip, weight[:, None]*normal)
            for a, sa in enumerate(slices):
                dv[:, 3*a:3*a+3] = 2.*np.einsum('xijg,ij->gx', ip[:, sa], dm[sa])
                bra[4*a:4*a+3, sa] += change[:, sa]
            fock += bra+bra.swapaxes(-2, -1)
            del ip, bra
            same = integrals('int3c2e_ipip1')
            for a, sa in enumerate(slices):
                h[:, 3*a:3*a+3, 3*a:3*a+3] = -2.*np.einsum(
                    'xijg,ij->gx', same[:, sa], dm[sa]).reshape(size, 3, 3)
            del same
            pair = integrals('int3c2e_ipvip1')
            for a, sa in enumerate(slices):
                for b, sb in enumerate(slices):
                    h[:, 3*a:3*a+3, 3*b:3*b+3] -= 2.*np.einsum(
                        'xijg,ij->gx', pair[:, sa, sb], dm[sa, sb]).reshape(size, 3, 3)
            del pair
            if not solvent.point_potential:
                # dI/dxi = (2 pi / xi^3) S for a unit-integral Gaussian.
                # The heat equation gives dS/dxi = p^2 S / (2 xi^3).
                xi = s['charge_exp'][block]
                t[:, -1, radial] = -xi/radius
                factor = 2.*np.pi/xi**3
                overlap = integrals('int3c1e')
                dv[:, -1] = -factor*np.einsum('ijg,ij->g', overlap, dm)
                fock[radial] += np.einsum('ijg,g->ij', overlap, factor*weight*xi/radius)
                lap = np.einsum('ijg,ij->g', integrals('int3c1e_p2'), dm)
                h[:, -1, -1] = -factor*lap/(2.*xi**3)-3.*dv[:, -1]/xi
                mixed = integrals('int3c1e_ip1')
                for a, sa in enumerate(slices):
                    h[:, -1, 3*a:3*a+3] = 2.*factor[:, None]*np.einsum(
                        'xijg,ij->gx', mixed[:, sa], dm[sa])
                h[:, :-1, -1] = h[:, -1, :-1]
                second[radial, radial] += u[block] @ (2.*xi*dv[:, -1]/radius**2)
            first[block] += np.einsum('gi,gij->gj', dv, t)
            second += np.einsum('g,gij->ij', u[block], t.transpose(0, 2, 1) @ h @ t)
    return fock


def fixed(solvent, dm, max_memory):
    """Total electrostatic derivatives at fixed AO density; the CDS term is separate."""
    n, nao = solvent.mol.natm, solvent.mol.nao
    ng = len(solvent._host['area'])
    limit = int(max_memory*1.e6/8)
    words = 12*nao**2+8*(4*n)**2
    work = 8*4*n*(ng+nao**2)+24*n*(3*n)**2
    step = min(256, (limit-work)//(2*words))
    pairs = min(16384, (limit-work)//256)
    if step < 1 or pairs < solvent._host['ng']:
        raise MemoryError('max_memory too small for a DRACO Hessian block')
    result = _draco_radii.derivatives(solvent.mol, solvent.radii)
    xp, model = solvent._xp, solvent.model
    total = solvent._total(dm)
    v = solvent._solute(total)[0]
    u = host(model.solve(v))
    q = -model.f*u
    # First use independent center and radius variables for every atom.
    su, suu = _draco_surface.matrix(solvent._host, u, pairs)
    dv, d2v = _draco_surface.nuclear(solvent, u)
    dbq = _electronic(solvent, host(total), u, q, dv, d2v, step)
    b = dv-su
    dq = -model.f*model.solve(xp.asarray(b))
    gradient = q @ (dv-.5*su)
    h = -model.f*(d2v-.5*suu)+b.T @ host(dq)
    # Then apply the nonlinear chain rule for all 3N nuclear coordinates.
    t = np.empty((n, 4, 3*n))
    t[:, :3] = np.eye(3*n).reshape(n, 3, 3*n)
    t[:, 3] = result['radius1']
    t = t.reshape(4*n, 3*n)
    radius_curvature = np.einsum('i,ixy->xy', gradient[3::4], result['radius2'])
    fixed_radii = np.delete(np.arange(4*n), np.s_[3::4])
    d_fock = solvent._fock((dq @ xp.asarray(t)).T)
    d_fock = host(d_fock)+(t.T @ dbq.reshape(4*n, -1)).reshape(3*n, nao, nao)
    result.update(gradient=(gradient @ t).reshape(n, 3), radius_gradient=gradient[3::4],
                  hessian=t.T @ h @ t+radius_curvature, radius_curvature=radius_curvature,
                  fixed_radii=h[np.ix_(fixed_radii, fixed_radii)],
                  fock1=d_fock.reshape(n, 3, nao, nao))
    return result
