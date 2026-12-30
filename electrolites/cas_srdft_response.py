"""Individual-state derivatives after fixed-weight variational CAS-srDFT.

The nonlinear state-density functional and the eigenvalue of the
linearization are different observables of the same stationary reference.
Both require the response of its short-range potential. See
docs/M4_CAS_SRDFT_ROOTS.md.
"""
from dataclasses import dataclass, field
from math import comb
from numbers import Integral
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo
from pyscf.fci import direct_spin1, direct_uhf

from . import dcdcas_grad as casscf
from . import _srdft_df as density_fit
from ._population import array_module, host
from ._srdft_kernel import Kernel, interaction
from .cas_srdft import CASsrDFT, _spin_dm
from .cas_srdft_grad import _state
from .ct_mcpdft_grad import _project
from .dcdcas import _Active
from .dcdcas_grad import _eri_sym, _field, _jk, _maxabs, _pair, _sym

__all__ = ['Response', 'response', 'gradient']


def _spin_action(v, ci, na, ne):
    """Apply v_c * charge + v_s * magnetization in the determinant basis."""
    charge = v[0]
    spin = v[1] if len(v) == 2 else 0.
    return direct_uhf.contract_1e((charge+spin, charge-spin), ci, na, ne)


def _eigensystem(fc, g, v, a, ne, shape):
    """Project the physical spin field between highest-weight CSFs."""
    active = _Active(np.ascontiguousarray(host(fc[a, a])),
                     np.ascontiguousarray(host(g[a, a, a, a])))
    energies, roots = active.spin_states(ne)
    if len(v) == 2:
        op = host(v[:, a, a]).copy()
        op[0] = 0.
        sigma = np.array([_spin_action(op, np.ascontiguousarray(x.reshape(shape)),
                                       active.norb, ne).ravel() for x in roots.T])
        energies, mix = np.linalg.eigh(np.diag(energies)+_sym(roots.T @ sigma.T))
        roots = roots @ mix
    return SimpleNamespace(nelec=ne, e_cas=energies, ci_cas=roots)


def _channels(c, vc, vs):
    xp = array_module(c)
    return c.T @ xp.asarray([vc] if vs is None else [vc, vs]) @ c


def _spin_rdm(left, right, n, ne):
    a, b = direct_spin1.trans_rdm1s(left, right, n, ne)
    return _sym(a-b)


def _target(ref, block, ci, target, v, va, spin):
    """Target densities and the selected eigenvector multiplier.

    A nonlinear target sees a different potential from the common CI
    Hamiltonian. Its eigenvector derivative includes *all* other CSFs,
    also the other roots of the same weight.
    """
    xp, a, dc = ref.xp, ref.a, ref.dc
    n, ne = a.stop-a.start, block.nelec
    d, t = direct_spin1.make_rdm12(ci, n, ne)
    q = xp.zeros_like(va)
    q[0] = dc
    q[0, a, a] = xp.asarray(d)
    if spin:
        q[1, a, a] = xp.asarray(_spin_dm(d, t, ne))
    two = _pair(q[0]-.5*dc, dc)
    two[a, a, a, a] += .5*xp.asarray(t)
    two = _eri_sym(two)

    source = _spin_action(host((v-va)[:, a, a]), ci, n, ne).ravel()
    other = np.arange(len(block.e_cas)) != target
    b = block.ci_cas[:, other]
    gap = block.e_cas[target]-block.e_cas[other]
    z = (b @ ((b.T @ source)/gap)).reshape(ci.shape)
    d, t = direct_spin1.trans_rdm12(z, ci, n, ne)
    dz = xp.zeros_like(q)
    dz[0, a, a] = 2*xp.asarray(_sym(d))
    if spin:
        dz[1, a, a] = 2*xp.asarray(_spin_rdm(z, ci, n, ne))
    tz = _pair(dz[0], dc)
    tz[a, a, a, a] += xp.asarray(t)
    return q, two, dz, _eri_sym(tz), float(np.linalg.norm(z))


def _rotations(ref, z):
    k = ref.xp.zeros_like(ref.h)
    k[ref.p, ref.q] = z
    return k-k.T


def _variables(ref, block, weights, avg, v, shape):
    """Independent interspace orbital and unequal-weight CI rotations.

    H0 is the Hessian at fixed short-range potential before eliminating
    rotations between CI eigenvectors. Each row of B is a derivative of
    the weighted charge and spin densities in the reference MO frame.
    """
    a, xp = ref.a, ref.xp
    p, q = ref.p, ref.q
    no = len(p)
    i, j = np.where(np.triu(weights[:, None] != weights[None, :], 1))
    count = len(i)
    idx = xp.arange(no)
    change = xp.asarray(2*(weights[i]-weights[j]))
    states = block.ci_cas.T.copy().reshape(-1, *shape)
    b = xp.zeros((no+count, *avg.shape))
    for s, dm in enumerate(avg):
        b[idx, s, p, :] += dm[q]
        b[idx, s, q, :] -= dm[p]
    b[:no] += b[:no].swapaxes(2, 3).copy()
    b[no:, 0, a, a] = ref.t1
    if len(v) == 2:
        ref.field += 2*v[1] @ avg[1]
        for k, (left, right) in enumerate(zip(i, j)):
            b[no+k, 1, a, a] = xp.asarray(
                _spin_rdm(states[left], states[right], a.stop-a.start, block.nelec))
        ref.trans += ref.pack(2*v[1] @ b[no:, 1])
    b[no:] *= change[:, None, None, None]

    h = xp.zeros((no+count, no+count))
    h[:no, :no] = ref.hessian() - (ref.trans.T*ref.factor) @ ref.trans
    if len(v) == 2:
        # Second derivatives of Tr(v_s C m C^T). The transformation
        # of the orbital gradient itself is already in ref.field.
        def term(left, right, u, t):
            return 2*v[1][left[:, None], u]*avg[1][right[:, None], t]

        h[:no, :no] += (term(p, q, p, q) - term(p, q, q, p)
                         - term(q, p, p, q) + term(q, p, q, p))
    h[no:, :no] = change[:, None]*ref.trans
    h[:no, no:] = h[no:, :no].T
    h[no:, no:] = xp.diag(change*xp.asarray(block.e_cas[j]-block.e_cas[i]))
    return h, b, change


def _solve(ref, h, packed, b, kernel, rhs, change, curvature_tol, info):
    """Solve the coupled orbital and CI system and lift its LR densities."""
    xp, n = ref.xp, len(ref.h)
    m = len(ref.p)
    norm = _maxabs(rhs)
    if len(rhs):
        h += packed @ kernel.matrix @ packed.T
        e, u = xp.linalg.eigh(_sym(h))
        minimum = float(abs(e).min())
        if not minimum > curvature_tol:
            raise ValueError('singular CAS-srDFT orbital or CI response')
        z = -u @ ((u.T @ rhs)/e)
        residual = _maxabs(h @ z + rhs)
        if not residual < 1.e-9*(1.+norm):
            raise RuntimeError('inaccurate CAS-srDFT adjoint solution')
        negative = int((e < 0.).sum())
    else:
        z, minimum, residual, negative = xp.zeros(0), np.inf, 0., 0
    info.update(orbital_variables=m, ci_variables=len(change), min_abs_curvature=minimum,
                negative_curvatures=negative, response_rhs=norm, response_residual=residual,
                orbital_z_norm=float(xp.linalg.norm(z[:m])), ci_z_norm=float(xp.linalg.norm(z[m:])))
    delta = xp.einsum('k,ksij->sij', z, b) if len(z) else xp.zeros_like(kernel.avg)
    rotation = _rotations(ref, z[:m])
    dt = 4*_eri_sym((rotation @ ref.two.reshape(n, -1)).reshape(ref.g.shape))
    if len(change):
        a = ref.a
        coeff = z[m:]*change
        d = xp.zeros_like(ref.one)
        d[a, a] = xp.einsum('k,kij->ij', coeff, ref.t1)
        dt += _eri_sym(_pair(d, ref.dc))
        dt[a, a, a, a] += (coeff @ ref.t2.reshape(len(change), -1)).reshape((a.stop-a.start,)*4)
    return delta, dt


def _vfield(v, q):
    return 2*(v @ q).sum(axis=0)


@dataclass
class Response(casscf.Response):
    """One-body density and derivatives of full- and long-range MO ERIs.

    The full-range coefficient is two. The long-range coefficient two_lr
    includes the subtraction from the short-range Hartree and exchange.
    """
    mu: float
    two_lr: object = field(repr=False)
    grid_basis: object = field(repr=False)
    grid_motion: object = field(repr=False)
    grid_weight: object = field(repr=False)
    _fit_lr: object = field(default=None, repr=False, kw_only=True)

    def df_terms(self, atmlst=None):
        """Separate primary, auxiliary and metric terms for both operators."""
        if self._fit is None:
            raise ValueError('density fitting was not requested')
        atoms = casscf._atoms(self.mol, atmlst)
        full = density_fit.components(self._fit, self.mol, atoms)
        with self.mol.with_range_coulomb(self.mu):
            lr = density_fit.components(self._fit_lr, self.mol, atoms)
        return dict(full=full, long_range=lr)

    def gradient(self, atmlst=None):
        """Total nuclear derivative in Eh/bohr in the requested atom order."""
        atoms = casscf._atoms(self.mol, atmlst)
        grad = super().gradient(atoms)
        with self.mol.with_range_coulomb(self.mu):
            if self._fit_lr is None:
                grad += self._long_range(atoms)
            else:
                grad += host(sum(self._fit_lr.terms(self.mol, atoms).values()))
        grad += host(self.grid_basis+self.grid_motion+self.grid_weight)[list(atoms)]
        if not np.isfinite(grad).all():
            raise ValueError('nonfinite CAS-srDFT state gradient')
        return grad

    def _long_range(self, atoms):
        xp = array_module(self.one)
        c = xp.asarray(self.mo_coeff)
        two = casscf._transform(c, self.two_lr)
        slices = self.mol.aoslice_by_atom()
        grad = np.zeros((len(atoms), 3))
        for k, atom in enumerate(atoms):
            start, end, i, j = slices[atom]
            shell = (start, end, 0, self.mol.nbas, 0, self.mol.nbas, 0, self.mol.nbas)
            dg = xp.asarray(self.mol.intor('int2e_ip1', comp=3, aosym='s1', shls_slice=shell))
            grad[k] -= host(4*dg.reshape(3, -1) @ two[i:j].ravel())
        return grad


def _validate(sr, state, kind, device, max_det, size, gap_tol, curvature_tol):
    if not isinstance(sr, CASsrDFT):
        raise TypeError('expected a variational CASsrDFT object')
    if device is None:
        device = 'gpu' if sr.gpu else 'cpu'
    if device not in ('cpu', 'gpu') or sr.gpu and device != 'gpu':
        raise ValueError("device must be 'cpu' or 'gpu', with GPU quadrature for a GPU reference")
    if kind not in ('ss', 'linearized'):
        raise ValueError("kind must be 'ss' or 'linearized'")
    if isinstance(state, bool) or not isinstance(state, Integral) or not 0 <= state < len(sr.weights):
        raise ValueError('state must index a computed CAS-srDFT root')
    for value, label in [(max_det, 'max_det'), (size, 'block_size')]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{label} must be a positive integer')
    if not 0. < gap_tol < np.inf or not 0. < curvature_tol < np.inf:
        raise ValueError('positive finite gap and curvature tolerances required')
    mc, mol = sr.mc, sr.base.mol
    weights = np.asarray(getattr(mc.fcisolver, 'weights', [1.]))
    if (weights.shape != sr.weights.shape or not abs(weights.sum()-1.) < 1.e-11
            or np.any(weights < 0) or not np.allclose(weights, sr.weights, rtol=0., atol=1.e-12)):
        raise ValueError('invalid or changed state weights after optimization')
    fitted, extra_mb = density_fit.check_fits(sr)
    if (mc.nelecas[0] < mc.nelecas[1] or getattr(mc, 'internal_rotation', False)
            or getattr(mc, 'extrasym', None) is not None or mol.has_ecp()
            or getattr(mol, 'pseudo', None) or getattr(mc, 'with_x2c', None) is not None):
        raise NotImplementedError('use unconstrained all-electron CAS-srDFT with S=M_S')
    n, a = mol.nao, mc.ncas
    dim = comb(a, mc.nelecas[0])*comb(a, mc.nelecas[1])
    if dim > max_det:
        raise ValueError('CAS determinant space exceeds max_det')
    ns = 1+int(sr.spin_density)
    nci = len(sr.weights)*dim
    nv = nci+n*(n-1)//2
    estimate = 8.e-6*(20*n**4 + 8*dim**2 + nci*(2*a**4 + n*n)
                       + 8*nv**2 + 6*nv*ns*n*n + size*(16*n*n+40*n+256))
    estimate += extra_mb
    if estimate > mc.max_memory:
        raise MemoryError(f'CAS-srDFT response estimate {estimate:.1f} MB exceeds max_memory')
    if device == 'gpu':
        import cupy as xp
    else:
        xp = np
    return xp, dict(estimated_memory_mb=estimate, device=device, state=int(state), kind=kind,
                    density_fit=fitted)


def response(sr, state, *, kind, device=None, max_det=400, block_size=1024,
             gap_tol=1.e-6, stationarity_tol=2.e-5, curvature_tol=1.e-8):
    """Analytic derivative for one isolated root after CAS-srDFT optimization.

    Select kind='ss' for sr.e_states_ss or 'linearized' for sr.e_states.
    The index follows the input sr.ci order. Use sr.nuc_grad_method()
    for the original variational weighted functional sr.e_tot.
    """
    xp, info = _validate(sr, state, kind, device, max_det, block_size, gap_tol, curvature_tol)
    s = _state(sr, stationarity_tol)
    mc, mol = sr.mc, sr.base.mol
    n, nc, na, ne = mol.nao, mc.ncore, mc.ncas, tuple(mc.nelecas)
    a = slice(nc, nc+na)
    shape = tuple(comb(na, m) for m in ne)
    c = xp.asarray(sr.mo_coeff)
    h = c.T @ xp.asarray(mc.h_bare) @ c
    va = _channels(c, s.vc, s.vs)
    if info['density_fit']:
        fitted, long_range = density_fit.build(sr, xp, info)
        g_lr, g_full = long_range.g, fitted.g
    else:
        g_lr, g_full = [xp.asarray(ao2mo.kernel(m, sr.mo_coeff, compact=False,
                                                max_memory=mc.max_memory).reshape((n,)*4))
                        for m in (mc.mol, mol)]
    g_sr = g_full-g_lr
    dc = xp.zeros_like(h)
    dc[:nc, :nc] = 2*xp.eye(nc)
    fc = h+va[0]+_jk(g_lr, dc)
    block = _eigensystem(fc, g_lr, va, a, ne, shape)
    vectors = [host(x) for x in sr._list(sr.ci)]
    proxy = SimpleNamespace(ci=vectors, fcisolver=mc.fcisolver)
    target, weights, gap, ci_err = _project(proxy, state, block, stationarity_tol, gap_tol)
    ci = np.ascontiguousarray(block.ci_cas[:, target].reshape(shape))
    ref = casscf._Stationary(xp, h+va[0], g_lr, fc, dc, block, weights, nc, na, gap_tol)
    avg = xp.zeros_like(va)
    avg[0] = ref.one
    if sr.spin_density:
        roots = block.ci_cas.T.copy().reshape(-1, *shape)
        for i in np.flatnonzero(weights):
            avg[1, a, a] += xp.asarray(weights[i]*_spin_rdm(roots[i], roots[i], na, ne))

    hess, b, change = _variables(ref, block, weights, avg, va, shape)
    orbital_error = _maxabs(ref.pack(ref.field))
    if not orbital_error <= stationarity_tol:
        raise ValueError('the reconstructed reference orbitals are not stationary')
    kernel = Kernel(sr, c, avg, g_sr, block_size)
    err = _maxabs(kernel.fields-va)
    if not (err <= stationarity_tol and abs(kernel.exc+s.exx-sr.e_srxc) < 1.e-7):
        raise ValueError('short-range field or energy does not match the converged reference')
    expected = sr.e_states if kind == 'linearized' else sr.e_states_ss
    if kind == 'linearized':
        short, vx = sr.e_srh+sr.e_srxc, va
    else:
        dms = sr._state_dms(sr.mo_coeff, sr.ci)
        eh, exc, vc, vs = sr._short_range(*dms[:, state])
        short, vx = eh+exc, _channels(c, vc, vs)
    q, t, dz, tz, znorm = _target(ref, block, ci, target, vx, va, sr.spin_density)
    density = avg if kind == 'linearized' else q
    lr = mol.energy_nuc()+float((h*q[0]).sum() + (g_lr*t).sum())
    energy = lr + short + float((va*(q-density)).sum())
    check = abs(energy-expected[state])
    if not check < 1.e-7:
        raise ValueError('target energy and reconstructed state disagree')
    info.update(root=target, gap=gap, ci_residual=ci_err, orbital_residual=orbital_error,
                potential_error=err, energy_error=float(check), target_ci_norm=znorm)

    # Direct target field after the CI eigenvector multiplier, plus
    # the change in V[avg] from rotating the averaged charge and spin.
    delta = q-density+dz
    packed = kernel.pack(b)
    rhs = packed @ (kernel.matrix @ kernel.pack(delta))
    field0 = _field(h, g_lr, q[0]+dz[0], t+tz) + _vfield(vx, q) + _vfield(va, dz)
    rhs[:len(ref.p)] += ref.pack(field0)
    dq, dt = _solve(ref, hess, packed, b, kernel, rhs, change, curvature_tol, info)
    delta += dq
    one = q[0]+dz[0]+dq[0]
    pair = t+tz+dt
    two = (.5*interaction(density, density, kernel.hyb, kernel.kspin)
           + interaction(delta, avg, kernel.hyb, kernel.kspin))
    field0 = (_field(h, g_lr, one, pair) + _vfield(vx, density)
              + _vfield(va, delta) + _vfield(kernel.apply(delta), avg))
    info['rotation_residual'] = _maxabs(field0-field0.T)
    if not info['rotation_residual'] < 10*stationarity_tol*(1+info['orbital_z_norm']):
        raise RuntimeError('inaccurate orbital stationarity after CAS-srDFT response')
    if not abs(float(one.trace())-mol.nelectron) < 1.e-8:
        raise RuntimeError('CAS-srDFT response violates electron conservation')
    total, basis, motion, weight = kernel.geometry(density, delta)
    integrated = float((g_sr*two).sum()) + total
    if not abs(integrated-short-float((va*delta).sum())) < 5.e-7:
        raise ValueError('inconsistent short-range grid response')
    lr = pair-two
    full_grad = lr_grad = None
    if info['density_fit']:
        full_grad = fitted.derivative(two, info['full'])
        lr_grad = long_range.derivative(lr, info['long_range'])
    return Response(mol.copy(), sr.mo_coeff.copy(), float(energy), one, two, -.5*_sym(field0),
                    info, sr.mu, lr, basis, motion, weight, _fit=full_grad, _fit_lr=lr_grad)


def gradient(sr, state, *, kind, atmlst=None, **options):
    """Analytic nuclear gradient in Eh/bohr for one selected CAS-srDFT root."""
    atoms = casscf._atoms(sr.base.mol, atmlst)
    return response(sr, state, kind=kind, **options).gradient(atoms)
