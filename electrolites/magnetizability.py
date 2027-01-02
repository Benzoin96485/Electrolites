"""GIAO magnetizabilities, spin-rotation tensors and rotational g tensors (I04, I06).

Second derivatives of the HF or KS energy of one real determinant with
gauge-including atomic orbitals. See docs/M3_MAGNETIZABILITY.md for the
definitions, signs and units.
"""
from types import SimpleNamespace

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import COMMON_ISOTOPE_MASSES, charge
from pyscf.data.nucprop import ISOTOPE_GYRO
from pyscf.dft import numint

from ._nuclear_response import _coupled, _origin
from ._hf1e import core_only
from ._polar_response import _orbitals
from ._population import array_module, host, real_array

__all__ = ['magnetizability', 'spin_rotation', 'rotational_g']

#: 1 a.u. of magnetizability in 1e-30 J/T^2
AU2SI = nist.HARTREE2J/nist.AU2TESLA**2*1e30
#: hartree/hbar^2 to kHz
AU2KHZ = nist.HARTREE2J/nist.PLANCK*1e-3
PROTON_MASS = nist.PROTON_MASS/nist.E_MASS


def _reference(mf, tol, max_cycle, *, ecp_path=None, allow_df=False, scalar_ecp=False):
    """Validate the reference. Return the array module and (omega, alpha, hyb, XC type)."""
    from .multipole import _reference as check

    if ecp_path is not None:
        from . import _magnetic_ecp
        _magnetic_ecp.check(mf.mol, ecp_path)
    elif scalar_ecp:
        from . import _magnetic_ecp
        _magnetic_ecp.check_scalar(mf.mol)
    xp = check(mf, tol, max_cycle, allow_ecp=ecp_path is not None or scalar_ecp)
    if hasattr(mf, 'field_components'):
        raise NotImplementedError('requires an unperturbed reference')
    if getattr(mf, 'with_df', None) is not None and not allow_df:
        raise NotImplementedError('requires a reference without density fitting')
    if not hasattr(mf, 'xc'):
        return xp, (0., 1., 1., 'HF')
    ni = mf._numint
    kind = ni._xc_type(mf.xc)
    if kind not in ('HF', 'LDA', 'GGA', 'MGGA'):
        raise NotImplementedError(f'{kind} functionals')
    if kind == 'MGGA':
        from pyscf.dft import libxc
        if libxc.needs_laplacian(mf.xc):
            raise NotImplementedError('functionals of the density Laplacian')
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if omega < 0:
        raise NotImplementedError('short-range exact exchange')
    return xp, (omega, alpha if omega else hyb, hyb, kind)


def _centers(mol):
    slices = mol.aoslice_by_atom()[:, 2:]
    return np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0], axis=0)


# --- exchange-correlation on the grid ------------------------------------------------
#
# Expand each London orbital in the field: u = phi + i B_a p_a + B_a B_b p_ab/2, and
# its gauge-covariant gradient in the same way with q. For a ket on center R
#     p_a = -g_a phi,  q_a = A_a phi - g_a grad(phi),
#     g_a = (R x r)_a/2,  A_a = e_a x (r - R)/2.

def _blocks(mf, deriv, naux):
    mol = mf.mol
    ni = numint.NumInt()
    coords, weights = host(mf.grids.coords), host(mf.grids.weights)
    keep = weights != 0
    coords, weights = coords[keep], weights[keep]
    size = int(min(20000, max(500, .25*mf.max_memory*1e6/(8*naux*mol.nao))))
    for start in range(0, len(weights), size):
        r = coords[start:start+size]
        ao = ni.eval_ao(mol, r, deriv=deriv)
        yield r, weights[start:start+size], ao if deriv else ao[None]


def _london_factors(r, centers, xp=np):
    """g (3, grid, nao) and A (field, gradient, grid, nao) of the kets."""
    g = .5*xp.cross(centers, r[:, None]).transpose(2, 0, 1)
    d = r[:, None]-centers
    a = xp.zeros((3, 3, *d.shape[:2]))
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        # (e_i x d)_j = -d_k, (e_i x d)_k = d_j
        a[i, j], a[i, k] = -.5*d[..., k], .5*d[..., j]
    return g, a


def _potential(mf, phi, fac, kind):
    """XC potential in (spin, density variables, grid) order from occupied orbitals."""
    rho = []
    for f in phi:
        n = fac*np.einsum('pi,pi->p', f[0], f[0])[None]
        if len(f) > 1:
            n = np.vstack((n, 2*fac*np.einsum('pi,xpi->xp', f[0], f[1:])))
        if kind == 'MGGA':
            n = np.vstack((n, .5*fac*np.einsum('xpi,xpi->p', f[1:], f[1:])[None]))
        rho.append(n)
    restricted = len(rho) == 1
    v = numint.NumInt().eval_xc_eff(mf.xc, rho[0] if restricted else np.asarray(rho), deriv=1,
                       xctype=kind, spin=0 if restricted else 1)[1]
    return np.asarray(rho), np.asarray(v).reshape(len(rho), -1, phi[0].shape[1])


def _current_weight(rho, v):
    """de/dtau / rho for the Dobson term, zero in the density tail."""
    return np.divide(v[4], rho[0], out=np.zeros_like(rho[0]), where=rho[0] > 1e-11)


def _xc_first(mf, co, fac, kind, centers, *, tau='dobson'):
    """Imaginary GIAO derivative of the XC matrix at fixed density matrix."""
    nao = len(centers)
    out = np.zeros((len(co), 3, nao, nao))
    for r, w, ao in _blocks(mf, int(kind != 'LDA'), 24):
        g, a = _london_factors(r, centers)
        phi = [np.einsum('xpm,mi->xpi', ao, c, optimize=True) for c in co]
        rho, vxc = _potential(mf, phi, fac, kind)
        p = -g*ao[0]
        q = [a[i]*ao[0]-g[i]*ao[1:] for i in range(3)] if len(ao) > 1 else None
        for s, c in enumerate(co):
            v = vxc[s]*w
            for i in range(3):
                left = v[0, :, None]*ao[0]
                if q is not None:
                    left += np.einsum('xp,xpm->pm', v[1:4], ao[1:])
                mat = left.T @ p[i]
                if q is not None:
                    mat += ao[0].T @ np.einsum('xp,xpm->pm', v[1:4], q[i])
                if kind == 'MGGA':
                    # The phase-only approximation drops the derivative of
                    # the phase gradient in the tau product, never in grad rho.
                    dq = -g[i]*ao[1:] if tau == 'gi' else q[i]
                    for x in range(3):
                        mat += (.5*v[4, :, None]*ao[x+1]).T @ dq[x]
                    if tau == 'dobson':
                        j = _current(phi[s], p[i] @ c, q[i] @ c, fac)
                        mat += ao[0].T @ np.einsum(
                            'xp,xpm->pm', .5*_current_weight(rho[s], v)*j, ao[1:])
                out[s, i] += mat-mat.T
    return out


def _current(phi, p, q, fac, xp=np):
    """First-order physical current from the imaginary parts of the orbitals."""
    return fac*(xp.einsum('pi,xpi->xp', phi[0], q) - xp.einsum('pi,xpi->xp', p, phi[1:]))


def _xc_grid(mf, co, fac, kind, xp):
    """Weighted potentials and, for the Dobson term, v_tau/rho."""
    if xp is not np:
        from ._london_tau import LondonTau
        for r, ao, v, ratio in LondonTau(mf, xp)._blocks():
            yield r, ao, [ao @ c for c in co], v, ratio
        return
    for r, w, ao in _blocks(mf, int(kind != 'LDA'), 24):
        phi = [ao @ c for c in co]
        rho, vxc = _potential(mf, phi, fac, kind)
        v = vxc*w
        ratio = [_current_weight(n, u) for n, u in zip(rho, v)] if kind == 'MGGA' else None
        yield r, ao, phi, v, ratio


def _xc_second(mf, co, fac, kind, centers):
    """Second GIAO derivative of the XC energy at fixed density matrix."""
    xp = array_module(mf.mo_coeff) if kind == 'MGGA' else np
    centers = xp.asarray(centers)
    co = [xp.asarray(c) for c in co]
    out = xp.zeros((3, 3))
    for r, ao, phi, potentials, ratio in _xc_grid(mf, co, fac, kind, xp):
        g, a = _london_factors(r, centers, xp)
        for s, c in enumerate(co):
            v = potentials[s]
            f = phi[s]
            p = -(g*ao[0]) @ c
            if kind != 'LDA':
                q = xp.stack([(a[i]*ao[0]-g[i]*ao[1:]) @ c for i in range(3)])
            if kind == 'MGGA':
                j = [_current(f, p[i], q[i], fac, xp) for i in range(3)]
                jw = ratio[s]
            for i in range(3):
                for k in range(i+1):
                    gg = g[i]*g[k]
                    pp = -(gg*ao[0]) @ c
                    d = 2*(f[0]*pp+p[i]*p[k]).sum(axis=1)
                    val = v[0] @ d
                    if kind != 'LDA':
                        qq = (a[i]*(g[k]*ao[0])+a[k]*(g[i]*ao[0])-gg*ao[1:]) @ c
                        d = pp*f[1:]+f[0]*qq+p[i]*q[k]+p[k]*q[i]
                        val += 2*xp.einsum('xp,xpi->', v[1:4], d)
                    if kind == 'MGGA':
                        val += xp.einsum('p,xpi->', v[4], f[1:]*qq+q[i]*q[k])
                        val -= xp.einsum('p,xp,xp->', jw, j[i], j[k])/fac
                    out[i, k] += fac*val
    out = host(out)
    return np.tril(out)+np.tril(out, -1).T


def _dobson_response(mf, co, fac):
    """Magnetic response function including the current dependence of tau - j^2/(2 rho)."""
    nspin = len(co)
    base = mf.gen_response(hermi=2)
    # Keep the AOs between iterations if they use at most a quarter of the
    # memory. Otherwise evaluate them again.
    blocks = []
    keep = 32*mf.mol.nao*mf.grids.size < .25e6*mf.max_memory
    for _, w, ao in _blocks(mf, 1, 8):
        phi = [np.einsum('xpm,mi->xpi', ao, c, optimize=True) for c in co]
        rho, vxc = _potential(mf, phi, fac, 'MGGA')
        weight = [.5*_current_weight(n, v*w) for n, v in zip(rho, vxc)]
        blocks.append((weight, ao if keep else None))

    def grid():
        if keep:
            return blocks
        return ((b[0], ao) for b, (_, _, ao) in zip(blocks, _blocks(mf, 1, 8)))

    def response(dms):
        out = np.array(base(dms))
        shape = out.shape
        # restricted: (n, nao, nao). unrestricted: (2, n, nao, nao)
        dms = np.asarray(dms).reshape(nspin, -1, *shape[-2:])
        out = out.reshape(dms.shape)
        for weight, ao in grid():
            for s in range(nspin):
                for d, m in zip(dms[s], out[s]):
                    # D = i X gives j = sum X_nm phi_m grad(phi_n)
                    x = ao[0] @ d.T
                    j = np.einsum('pm,xpm->xp', x, ao[1:])
                    t = ao[0].T @ np.einsum('xp,xpm->pm', weight[s]*j, ao[1:])
                    m += t-t.T
        return out.reshape(shape)
    return response


def _exchange_response(mf, exchange, fac):
    """Magnetic response of a range-separated hybrid on the GPU.

    gen_response(hermi=2) of GPU4PySCF 1.8.1 omits the long-range exchange.
    """
    omega, alpha, hyb, _ = exchange

    def response(dms):
        flat = dms.reshape(-1, *dms.shape[-2:])
        k = (alpha-hyb)*mf.get_k(mf.mol, flat, hermi=2, omega=omega)
        if hyb:
            k += hyb*mf.get_k(mf.mol, flat, hermi=2)
        return (-k/fac).reshape(dms.shape)
    return response


# --- energy derivatives --------------------------------------------------------------

def _second_order(mf, co, energies, fac, exchange, centers):
    """Explicit second derivative of the energy, including the overlap term."""
    from pyscf.scf import jk

    mol = mf.mol
    omega, alpha, hyb, kind = exchange
    d = [c @ c.T for c in co]
    dm = fac*sum(d)
    dme = fac*sum((c*e) @ c.T for c, e in zip(co, energies))

    def trace(name, mat):
        return np.einsum('xpq,qp->x', mol.intor(name, comp=9), mat).reshape(3, 3)

    rr = trace('int1e_rr_origj', dm)
    out = .25*(np.eye(3)*rr.trace()-rr)
    gl = trace('int1e_grjxp', dm)
    out += .5*(gl+gl.T)
    out += trace('int1e_ggkin', dm)+trace('int1e_ggnuc', dm)-trace('int1e_ggovlp', dme)

    def exchange_energy(scale):
        """Both electrons' phases of one pair twice, plus the mixed term."""
        # The matrix from gg1 is not symmetric in i, l: only one pair carries phases.
        n = len(d)
        k1 = jk.get_jk(mol, d, ['ijkl,jk->s1il']*n, 'int2e_gg1', 's4', 9, hermi=0)
        k2 = jk.get_jk(mol, d, ['ijkl,jk->s1il']*n, 'int2e_g1g2', 'aa4', 9, hermi=0)
        e = sum(np.einsum('xpq,qp->x', a+b, c) for a, b, c in zip(k1, k2, d))
        return -scale*fac*e.reshape(3, 3)

    if not core_only(mf):
        fitted = getattr(mf, 'with_df', None) is not None
        if fitted:
            from ._london_df_curvature import curvature
            out += curvature(mf, co, fac, (omega, alpha, hyb))
        else:
            vj = jk.get_jk(mol, dm, 'ijkl,ji->s2kl', 'int2e_gg1', 's4', 9, hermi=1)
            out += np.einsum('xpq,qp->x', vj, dm).reshape(3, 3)
        if not fitted or getattr(mf, 'only_dfj', False):
            if hyb:
                out += exchange_energy(hyb)
            if omega and alpha != hyb:
                with mol.with_range_coulomb(omega):
                    out += exchange_energy(alpha-hyb)
    if kind != 'HF':
        out += _xc_second(mf, co, fac, kind, centers)
    return .5*(out+out.T)


def _first_order(mf, xp, exchange, tol, max_cycle, f1_extra=None, *, virtual_only=False,
                 tau='dobson'):
    """Solve the full occupied problem. VCD only needs the virtual amplitudes."""
    from ._vcd import _fock, _jk

    mol = mf.mol
    omega, alpha, hyb, kind = exchange
    orbitals = _orbitals(mf, xp)
    co, cv, _, restricted, fac = orbitals
    energy, occ = xp.asarray(mf.mo_energy), host(mf.mo_occ)
    if restricted:
        energy, occ = energy[None], occ[None]
    energies = [e[w > 0] for e, w in zip(energy, occ)]
    centers = _centers(mol)
    if getattr(mf, 'with_df', None) is not None or core_only(mf):
        from .nmr import _london_source, magnetic_kernel

        f1, sb, current = _london_source(mf, xp, kind, exchange[:3], 4096, f1_extra, tau=tau)
        kernel = magnetic_kernel(mf, current)
    else:
        f1 = _fock(mf, centers, hyb, xp, semilocal=kind != 'MGGA')
        if f1_extra is not None:
            f1 += xp.asarray(f1_extra)
        if omega and alpha != hyb:
            dm = host(mf.make_rdm1())
            with mol.with_range_coulomb(omega):
                k = _jk(mol, dm[None] if restricted else dm, True, np)[1]
            f1 = f1 - (alpha-hyb)/fac*xp.asarray(k)
        kernel = None
        if kind == 'MGGA' and xp is not np:
            from ._london_tau import LondonTau
            from .nmr import magnetic_kernel
            current = LondonTau(mf, xp)
            f1 += current.fock(tau=tau)
            kernel = magnetic_kernel(mf, current if tau == 'dobson' else None)
        elif kind == 'MGGA':
            f1 = f1 + _xc_first(mf, co, fac, kind, centers, tau=tau)
            if tau == 'dobson':
                kernel = _dobson_response(mf, co, fac)
        elif omega and xp is not np:
            kernel = _exchange_response(mf, exchange, fac)
        sb = xp.asarray(-mol.intor_asymmetric('int1e_igovlp', 3))
    soo = [o.T @ sb @ o for o in co]
    oo = [-.5*s for s in soo]
    h = [f @ o - (sb @ o)*e for o, e, f in zip(co, energies, f1)]
    rhs = [v.T @ a for v, a in zip(cv, h)]
    u, induced, residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, odd=True,
                                    kernel=kernel)
    if virtual_only:
        return u, residual
    curvature = np.zeros((3, 3))
    first = []
    for o, v, a, b, r, s, e, x, w in zip(co, cv, h, rhs, induced, soo, energies, u, oo):
        ha = o.T @ a
        eps = ha + o.T @ r @ o + w*(e[:, None]-e)
        curvature += host(2*(xp.einsum('avi,bvi->ab', x, b)+xp.einsum('aji,bji->ab', w, ha))
                          - xp.einsum('aji,bji->ab', s, eps))
        first.append(host(v @ x + o @ w))
    curvature *= fac
    return SimpleNamespace(
        co=[host(o) for o in co], energies=[host(e) for e in energies], c1=first, fac=fac,
        centers=centers, curvature=curvature, residual=residual)


def _langevin(mol, dm, origin):
    """-<r^2 - r r>/4 about the origin."""
    with mol.with_common_orig(origin):
        rr = np.einsum('xpq,qp->x', mol.intor('int1e_rr', comp=9), dm).reshape(3, 3)
    return -.25*(np.eye(3)*rr.trace()-rr)


def _solvent_reference(mf):
    """Keep solution orbitals for the odd response and the original PCM for its phases."""
    if getattr(mf, 'with_solvent', None) is None:
        return mf, None
    from ._magnetic_pcm import prepare
    bare, state = prepare(mf)
    return bare, (mf, state)


def _tensor(mf, xp, exchange, tol, max_cycle, pcm=None, ecp_path=None):
    with _origin(mf.mol):
        f1 = None
        e2 = np.zeros((3, 3))
        if pcm is not None:
            from ._magnetic_pcm import response
            f1, e2 = response(*pcm)
        if ecp_path is not None:
            from ._magnetic_ecp import derivatives
            dm = host(mf.make_rdm1())
            v1, v2 = derivatives(mf.mol, dm if dm.ndim == 2 else dm.sum(axis=0), ecp_path)
            f1 = v1 if f1 is None else f1+v1
            e2 += v2
        first = _first_order(mf, xp, exchange, tol, max_cycle, f1)
        explicit = _second_order(mf, first.co, first.energies, first.fac, exchange,
                                 first.centers)
        explicit += .5*(e2+e2.T)
    return first, -.5*(first.curvature+first.curvature.T), -explicit


def _density(first):
    return first.fac*sum(c @ c.T for c in first.co)


def _masses(mol, mass):
    if mass is None:
        return np.array([COMMON_ISOTOPE_MASSES[charge(mol.atom_symbol(i))]
                         for i in range(mol.natm)])
    mass = real_array(np, host(mass), 'mass')
    if mass.shape != (mol.natm,) or np.any(mass < 0) or not mass.sum() > 0:
        raise ValueError('expected one nonnegative mass per atom in amu')
    return mass


def _inertia(mol, mass):
    """Center of mass, inverse inertia tensor (a.u.) and rotational constants (MHz).

    Drop the axis of a linear molecule from the inverse. The corresponding
    rotational constant is infinite.
    """
    mass = _masses(mol, mass)
    x = mol.atom_coords()
    center = mass @ x/mass.sum()
    x = x-center
    inertia = np.einsum('i,ix,iy->xy', mass, x, x)*nist.AMU2AU
    inertia = np.eye(3)*inertia.trace()-inertia
    w, v = np.linalg.eigh(inertia)
    if w[-1] < 1e-3*nist.AMU2AU:
        raise ValueError('an atom has no rotational motion')
    rigid = w > 1e-8*w[-1]
    inverse = (v[:, rigid]/w[rigid]) @ v[:, rigid].T
    constants = np.full(3, np.inf)
    constants[rigid] = .5/w[rigid]*AU2KHZ*1e-3
    return mass, center, inverse, constants


def magnetizability(mf, *, origin=None, tol=1e-10, max_cycle=80, ecp_path=None):
    """Return the GIAO magnetizability -d2E/dB2 of a converged reference.

    The total does not depend on a gauge origin. The origin (bohr, by default
    the center of mass) only defines the diamagnetic part -<r^2 - r r>/4 and
    its complement, the paramagnetic part. The response and explicit parts
    are the terms with and without first-order orbitals in the London basis.
    Tensors are in atomic units. isotropic_si is in 1e-30 J/T^2.

    All-electron RI-J and RI-JK references use their own Coulomb
    and exchange derivatives in vacuum or with Gaussian C-PCM, COSMO,
    IEF-PCM and SS(V)PE. An equilibrium PCM reference includes the London phase of the
    solvent potential. The scalar surface charge has zero first magnetic
    derivative for the real references supported here.

    For a scalar ECP choose the path of the nonlocal magnetic phase
    explicitly. 'center' goes via the ECP center and 'straight' connects
    the two electron positions directly. Both give valence-only results.
    """
    mf, pcm = _solvent_reference(mf)
    xp, exchange = _reference(mf, tol, max_cycle, ecp_path=ecp_path, allow_df=ecp_path is None)
    mol = mf.mol
    if origin is None:
        mass = _masses(mol, None)
        x = mol.atom_coords()
        origin = mass @ x/mass.sum() if mass.sum() > 0 else x.mean(axis=0)
    origin = real_array(np, host(origin), 'origin')
    if origin.shape != (3,):
        raise ValueError('origin must be three coordinates in bohr')
    first, response, explicit = _tensor(mf, xp, exchange, tol, max_cycle, pcm, ecp_path)
    total = response+explicit
    dia = _langevin(mol, _density(first), origin)
    iso = total.trace()/3
    result = dict(total=total, diamagnetic=dia, paramagnetic=total-dia, response=response,
                  explicit=explicit, isotropic=iso, isotropic_si=iso*AU2SI,
                  principal=np.linalg.eigvalsh(total), origin=origin,
                  magnetic_residual=first.residual, backend='cpu' if xp is np else 'gpu')
    if ecp_path is not None:
        result['ecp_path'] = ecp_path
    return result


def _g_factors(mol, atoms, g_factors):
    from .nuclear_isotopes import Isotope, _check_site
    given = dict(g_factors or {})
    known = set(range(mol.natm)) | {mol.atom_symbol(i) for i in range(mol.natm)}
    if not set(given) <= known:
        raise ValueError('g_factors needs atom indices or symbols of this molecule')
    isotopes, g = [], []
    for i in atoms:
        symbol = mol.atom_symbol(i)
        a, _, value = ISOTOPE_GYRO[charge(symbol)][0]
        if i in given or symbol in given:
            item = given.get(i, given.get(symbol))
            if isinstance(item, Isotope):
                _check_site(mol, i, item)
                a, value = item.A, item.g_N
            else:
                a, value = None, float(item)
            if not np.isfinite(value):
                raise ValueError('nuclear g factors must be finite')
        isotopes.append(a)
        g.append(value)
    return isotopes, np.array(g)


def _shielding(mol, first, atoms):
    """GIAO shielding and the diamagnetic part about each nucleus, both (moment, field)."""
    dm = _density(first)
    dm1 = first.fac*sum(np.einsum('xpi,qi->xpq', a, o) for a, o in zip(first.c1, first.co))
    total, dia = [], []

    def langevin(name):
        m = np.einsum('xpq,qp->x', mol.intor(name, comp=9), dm).reshape(3, 3)
        return m-np.eye(3)*m.trace()
    for i in atoms:
        r = mol.atom_coord(i)
        with mol.with_rinv_origin(r):
            s = langevin('int1e_giao_a11part')
            s += np.einsum('xpq,qp->x', mol.intor('int1e_a01gp', comp=9), dm).reshape(3, 3)
            s += 2*np.einsum('xqp,ypq->xy', dm1, mol.intor_asymmetric('int1e_prinvxp', 3))
            with mol.with_common_orig(r):
                dia.append(langevin('int1e_cg_a11part').T)
        # libcint puts the field first
        total.append(s.T)
    return np.array(total)*nist.ALPHA**2, np.array(dia)*nist.ALPHA**2


def spin_rotation(mf, *, atoms=None, mass=None, g_factors=None, tol=1e-10, max_cycle=80):
    """Return nuclear spin-rotation tensors C in kHz for H = sum_K I_K C_K J.

    The first tensor index belongs to the nuclear spin, the second to the
    rotational angular momentum. mass (amu, by default the most abundant
    isotopes) sets the inertia tensor. The nuclear g factors are those of the
    default NMR isotopes or given in g_factors by atom index or symbol. The
    two choices are independent: supply mass for 13C, 17O and so on. shielding
    is the GIAO tensor (moment, field) in ppm. The sign is opposite to
    M = -d2E/dI dJ of Gauss, Ruud and Helgaker.

    The response follows the SCF choice of exact, RI-J or RI-JK integrals.
    With equilibrium PCM the electrostatic cavity follows the rigid
    molecule. Only the solute contributes inertia and magnetic currents.
    """
    mf, pcm = _solvent_reference(mf)
    xp, exchange = _reference(mf, tol, max_cycle, allow_df=True)
    mol = mf.mol
    atoms = range(mol.natm) if atoms is None else atoms
    atoms = [int(i) for i in atoms]
    if not atoms or min(atoms) < 0 or max(atoms) >= mol.natm:
        raise ValueError('atoms must be zero-based indices of this molecule')
    isotopes, g = _g_factors(mol, atoms, g_factors)
    mass, center, inverse, constants = _inertia(mol, mass)
    with _origin(mol):
        f1 = None
        if pcm is not None:
            # Rotation enters the London phase like a field -2 omega.
            # A nuclear moment has no explicit scalar-potential derivative.
            from ._magnetic_pcm import response
            f1, _ = response(*pcm, order=1)
        first = _first_order(mf, xp, exchange, tol, max_cycle, f1)
        shielding, dia = _shielding(mol, first, atoms)
    return _spin_rotation(mol, atoms, isotopes, g, mass, center, inverse, constants, shielding, dia,
                          first.residual, 'cpu' if xp is np else 'gpu')


def _spin_rotation(mol, atoms, isotopes, g, mass, center, inverse, constants, shielding, dia,
                   residual, backend):
    """Combine moment-first shieldings in atomic units with the rigid rotor."""
    x = mol.atom_coords()
    nuc = []
    for i in atoms:
        d = np.delete(x, i, axis=0)-x[i]
        z = np.delete(mol.atom_charges(), i)/np.linalg.norm(d, axis=1)**3
        t = np.einsum('k,kx,ky->xy', z, d, d)
        nuc.append(np.eye(3)*t.trace()-t)
    # g mu_N with mu_N = 1/(2 m_p). Rotation at omega acts on the electrons
    # as a field -2 omega about the moving nucleus.
    scale = g[:, None, None]/(2*PROTON_MASS)*AU2KHZ
    electronic = -2*scale*((shielding-dia) @ inverse)
    nuclear = -scale*nist.ALPHA**2*(np.array(nuc) @ inverse)
    total = electronic+nuclear
    return dict(atoms=atoms, isotopes=isotopes, g_factors=g, total=total, electronic=electronic,
                nuclear=nuclear, isotropic=np.einsum('ixx->i', total)/3, shielding=shielding*1e6,
                mass=mass, center=center, rotational_constants=constants,
                magnetic_residual=residual, backend=backend)


def rotational_g(mf, *, mass=None, tol=1e-10, max_cycle=80):
    """Return the rotational g tensor for H = -mu_N B g J (field, rotation).

    The electronic part follows from the paramagnetic magnetizability about
    the center of mass. With equilibrium PCM the electrostatic cavity
    follows the molecule. The inertia and nuclear term use the solute alone.
    """
    mol = mf.mol
    mass, center, inverse, constants = _inertia(mol, mass)
    m = magnetizability(mf, origin=center, tol=tol, max_cycle=max_cycle)
    return _rotational_g(mol, mass, center, inverse, constants, m)


def _rotational_g(mol, mass, center, inverse, constants, m):
    """Convert magnetizability about the center of mass to a rotor g tensor."""
    para = m['paramagnetic']
    x = mol.atom_coords()-center
    t = np.einsum('i,ix,iy->xy', mol.atom_charges(), x, x)
    nuclear = PROTON_MASS*(np.eye(3)*t.trace()-t) @ inverse
    electronic = -4*PROTON_MASS*para @ inverse
    g = nuclear+electronic
    return dict(total=g, electronic=electronic, nuclear=nuclear, isotropic=g.trace()/3,
                magnetizability=m['total'], paramagnetic=para, mass=mass, center=center,
                rotational_constants=constants, magnetic_residual=m['magnetic_residual'],
                backend=m['backend'])
