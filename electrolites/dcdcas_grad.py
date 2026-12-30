"""Analytic derivatives of isolated DCD-CAS(2) roots after CASSCF.

Exact or consistently fitted integrals, fixed spin, isolated lowest CAS
and selected dressed state.
See docs/M5_DCDCAS_GRADIENTS.md for the resolvent and orbital adjoints.
"""
from dataclasses import dataclass, field
from math import comb
from numbers import Integral

import numpy as np
from pyscf import ao2mo, gto, scf
from pyscf.fci import cistring, direct_spin1
from pyscf.grad import rhf
from pyscf.mcscf import mc1step

from ._dcdcas_poles import Adjoints
from ._population import array_module, host
from .dcdcas import _Active, dcdcas2

__all__ = ['Response', 'RootAnchor', 'response', 'gradient']


def _sym(x):
    return .5 * (x + x.T)


def _eri_sym(x):
    x = .5 * (x + x.swapaxes(0, 1))
    x = .5 * (x + x.swapaxes(2, 3))
    return .5 * (x + x.transpose(2, 3, 0, 1))


def _maxabs(x):
    return float(abs(x).max()) if x.size else 0.


def _jk(g, d):
    """Coulomb minus half the exchange, in chemists' notation."""
    n = len(d)
    return ((g.reshape(n*n, -1) @ d.ravel()).reshape(n, n)
            - .5 * (g.transpose(0, 2, 1, 3).reshape(n*n, -1) @ d.ravel()).reshape(n, n))


def _pair(x, y):
    """Adjoint of _jk with respect to the unsymmetrized ERIs."""
    t = x[:, :, None, None] * y
    return t - .5 * t.swapaxes(1, 2)


def _field(h, g, one, two):
    """Coefficient of dK for C -> C(I + dK), before antisymmetrization."""
    n = len(h)
    return 2 * h @ one.T + 4 * g.reshape(n, -1) @ two.reshape(n, -1).T


def _sector_density(act, sector, matrix):
    """Derivative of tr(matrix H_act), retaining the 1/2 on the ERIs."""
    xp = array_module(matrix)
    n = act.norb
    dim = len(matrix)
    lad = act.ladder
    shape = [lad.dim((m, 0)) for m in sector]
    eye = np.eye(dim).reshape(*shape, dim)
    e = np.zeros((n, n, dim, dim))
    for spin in (0, 1):
        if not sector[spin]:
            continue
        low = list(sector)
        low[spin] -= 1
        for q in range(n):
            a = lad.apply(-1, spin, q, eye, sector)
            for p in range(n):
                e[p, q] += lad.apply(1, spin, p, a, low).reshape(dim, dim)
    e = xp.asarray(e).reshape(n*n, dim, dim)
    left = _sym(matrix) @ e
    one = left.trace(axis1=1, axis2=2).reshape(n, n)
    # E_pq E_rs = e_pqrs + delta_qr E_ps.
    two = left.reshape(n*n, -1) @ e.swapaxes(1, 2).reshape(n*n, -1).T
    two = two.reshape((n,) * 4)
    two -= xp.eye(n)[None, :, :, None] * one[:, None, None, :]
    return one, .5 * two


def _weights(mc, block, tol):
    """Recover and verify the stationary CAS projector in this spin sector."""
    states = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    weights = np.asarray(getattr(mc.fcisolver, 'weights', [1.]), float)
    nr = len(states)
    ns = len(block.e_cas)
    roots = block.ci_cas.reshape(-1, ns)
    if (weights.shape != (nr,) or nr > ns or (weights < 0.).any()
            or not abs(weights.sum() - 1.) < 1.e-11):
        raise ValueError('invalid CASSCF weights for a single spin block')
    weights = np.pad(weights, (0, ns - nr))
    cols = np.column_stack([np.ravel(v) for v in states])
    if cols.shape[0] != len(roots) or np.iscomplexobj(cols):
        raise ValueError('expected real, common-spin CASSCF vectors')
    d = (cols * weights[:nr]) @ cols.T
    target = (roots * weights) @ roots.T
    if not _maxabs(d - target) <= tol:
        raise ValueError('reference is not the lowest CAS root(s) of the requested spin '
                         'with these weights, or CI convergence is insufficient')
    return weights


class _Stationary:
    """CASSCF orbital equation after analytic elimination of the CI response."""

    def __init__(self, xp, h, g, fc, dc, block, weights, ncore, ncas, gap_tol):
        self.xp = xp
        self.h, self.g, self.dc = h, g, dc
        n = len(h)
        self.m = m = ncore + ncas
        self.a = a = slice(ncore, m)
        lab = np.repeat([0, 1, 2], [ncore, ncas, n - m])
        p, q = np.where(lab[:, None] > lab[None, :])
        self.p, self.q = xp.asarray(p), xp.asarray(q)
        roots = block.ci_cas.reshape(-1, len(block.e_cas)).T.copy()
        self.dm = xp.zeros_like(h)
        cas2 = np.zeros((ncas,) * 4)
        for i in np.flatnonzero(weights):
            d, t = direct_spin1.make_rdm12(roots[i], ncas, block.nelec)
            self.dm[a, a] += xp.asarray(weights[i] * d)
            cas2 += .5 * weights[i] * t
        self.one = dc + self.dm
        self.two = _pair(.5 * dc + self.dm, dc)
        self.two[a, a, a, a] += xp.asarray(cas2)
        self.two = _eri_sym(self.two)
        self.field = _field(h, g, self.one, self.two)
        self.residual = _maxabs(self.pack(self.field))

        # Transitions within an equally weighted group drop out. Between
        # groups the derivative of the spectral projector is unique.
        i, j = np.where(np.triu(weights[:, None] != weights[None, :], 1))
        diff = block.e_cas[i] - block.e_cas[j]
        if (abs(diff) <= gap_tol).any():
            raise ValueError('non-isolated CAS roots with different state weights')
        self.factor = xp.asarray(2 * (weights[i] - weights[j]) / diff)
        self.t1 = xp.zeros((len(i), ncas, ncas))
        self.t2 = xp.zeros((len(i),) + (ncas,) * 4)
        for k, (left, right) in enumerate(zip(i, j)):
            d, t = direct_spin1.trans_rdm12(roots[left], roots[right], ncas, block.nelec)
            self.t1[k] = xp.asarray(_sym(d))
            self.t2[k] = xp.asarray(.5 * _eri_sym(t))
        # T_KL = d<K|H|L>/dkappa. Evaluate only the core and active
        # columns of this transition field, without full transition ERIs.
        self.trans = xp.zeros((len(i), len(p)))
        if len(i):
            field = xp.zeros((len(i), n, n))
            if ncore:
                ci = slice(0, ncore)
                coul = g[:, ci, a, a] - .5 * g[:, a, ci, a].swapaxes(1, 2)
                field[:, :, ci] = (4 * self.t1.reshape(len(i), -1)
                                   @ coul.reshape(n*ncore, -1).T).reshape(len(i), n, ncore)
            field[:, :, a] = 2 * fc[:, a] @ self.t1
            field[:, :, a] += 4 * (self.t2.reshape(-1, ncas**3)
                                   @ g[:, a, a, a].reshape(n, -1).T
                                   ).reshape(len(i), ncas, n).swapaxes(1, 2)
            self.trans = self.pack(field)

    def pack(self, field):
        p, q = self.p, self.q
        return field[..., p, q] - field[..., q, p]

    def hessian(self):
        """Exact orbital Hessian, including the CI Schur complement."""
        f, h, g, m = self.field, self.h, self.g, self.m
        n = len(h)
        o = self.two[:m, :m, :m, :m]
        # dF_pq / dK_rs, direct part. Only occupied q,s contribute.
        c = 4 * g[:, :, :m, :m].reshape(n*n, -1) @ o.reshape(m*m, -1).T
        c += (8 * g[:, :m, :, :m].swapaxes(1, 2).reshape(n*n, -1)
              @ o.swapaxes(1, 2).reshape(m*m, -1).T)
        c = c.reshape(n, n, m, m)
        c += 2 * h[:, :, None, None] * self.one[:m, :m]

        def part(p, q, r, s):
            t = c[p, r, q.clip(max=m-1), s.clip(max=m-1)]
            return (p == s) * f[r, q] + t * (q < m) * (s < m)

        p, q = self.p[:, None], self.q[:, None]
        r, s = p.T, q.T
        a = part(p, q, r, s) - part(q, p, r, s) - part(p, q, s, r) + part(q, p, s, r)
        return _sym(a) + (self.trans.T * self.factor) @ self.trans

    def add_ci(self, one, two, perturbation):
        """Add the CAS projector response to a transition perturbation."""
        if not len(self.factor):
            return
        a = self.a
        w = self.factor * perturbation
        d = (w @ self.t1.reshape(len(w), -1)).reshape(self.t1.shape[1:])
        one[a, a] += d
        two[a, a, a, a] += (w @ self.t2.reshape(len(w), -1)).reshape(self.t2.shape[1:])
        x = self.xp.zeros_like(one)
        x[a, a] = d
        two += _eri_sym(_pair(x, self.dc))

    def relax(self, one, two, fock_source, curvature_tol, info):
        """Include the CI dependence of F, solve one orbital adjoint and
        accumulate its mixed derivatives with respect to all integrals.
        """
        x = _jk(self.g, fock_source)[self.a, self.a]
        self.add_ci(one, two, (self.t1 * x).sum(axis=(1, 2)))
        f = _field(self.h, self.g, one, two)
        self.solve_orbitals(one, two, f, curvature_tol, info)

    def solve_orbitals(self, one, two, field, curvature_tol, info):
        """Relax a target orbital field, including any explicit grid terms."""
        xp, h, g = self.xp, self.h, self.g
        rhs = -self.pack(field)
        info['orbital_rhs'] = _maxabs(rhs)
        if not len(rhs):
            info.update(min_abs_curvature=np.inf, negative_curvatures=0,
                        response_residual=0., orbital_z_norm=0.)
            return
        a = self.hessian()
        e, u = xp.linalg.eigh(a)
        info['min_abs_curvature'] = float(abs(e).min())
        info['negative_curvatures'] = int((e < 0.).sum())
        if not info['min_abs_curvature'] > curvature_tol:
            raise ValueError('singular CASSCF orbital response')
        z = u @ ((u.T @ rhs) / e)
        info['orbital_z_norm'] = float(xp.linalg.norm(z))
        info['response_residual'] = _maxabs(a @ z - rhs)
        if not info['response_residual'] < 1.e-9 * (1. + info['orbital_rhs']):
            raise RuntimeError('inaccurate CASSCF response solution')
        k = xp.zeros_like(h)
        k[self.p, self.q] = z
        k -= k.T.copy()
        one += 2 * _sym(k @ self.one)
        two += 4 * _eri_sym((k @ self.two.reshape(len(h), -1)).reshape(g.shape))
        self.add_ci(one, two, self.trans @ z)


def _integral_derivatives(adj, ref, fock, nfrozen, gap_tol, stationarity_tol, info):
    """Differentiate all dressed-state terms and restore the core contributions."""
    xp, h, g = ref.xp, ref.h, ref.g
    one, two = adj.one, adj.two
    for ne, matrix in adj.hact.items():
        d, t = _sector_density(adj.act, ne, matrix)
        one[ref.a, ref.a] += d
        two[ref.a, ref.a, ref.a, ref.a] += t
    one = _sym(one)
    # Ecore and heff = h + G(Dcore). The common active density also
    # enters F = heff + G(Dactive), with an additional CI response below.
    two += _pair(one + .5 * ref.dc, ref.dc)
    x = _sym(adj.fock)
    two += _pair(x, ref.one)
    two = _eri_sym(two)
    one += ref.dc + x
    core = ref.a.start
    if 0 < nfrozen < core:
        # The inactive subspace splits at the *canonical* frozen boundary.
        # Only the mixed frozen/correlated block requires an eigenvector
        # derivative. Both diagonal blocks may be internally degenerate.
        fr, co = slice(0, nfrozen), slice(nfrozen, core)
        if not _maxabs(fock[co, fr]) < stationarity_tol:
            raise ValueError('frozen and correlated core must be canonical subspaces')
        levels = fock.diagonal()
        gaps = levels[fr][None, :] - levels[co][:, None]
        if not float(gaps.max()) < -gap_tol:
            raise ValueError('frozen core is not an isolated lowest orbital group')
        f = _field(h, g, one, two)
        split = xp.zeros_like(one)
        split[co, fr] = (f[co, fr] - f[fr, co].T) / gaps
        split = _sym(split)
        info['frozen_source'] = _maxabs(split)
        x += split
        one += split
        two += _eri_sym(_pair(split, ref.one))
    return one, two, x


def _transform(c, eri):
    """Back-transform an ERI adjoint from MOs to AOs."""
    n = len(c)
    out = eri
    for _ in range(4):
        out = (c @ out.reshape(n, -1)).reshape(eri.shape).transpose(1, 2, 3, 0)
    return out


def _atoms(mol, atmlst):
    atoms = tuple(range(mol.natm) if atmlst is None else atmlst)
    if (not atoms or any(not isinstance(i, Integral) or isinstance(i, bool)
                         or not 0 <= i < mol.natm for i in atoms)
            or len(set(atoms)) != len(atoms)):
        raise ValueError('atmlst must contain distinct valid atom indices')
    return atoms


def _determinant_metric(s, ncore, ncas, ne):
    """Occupied-minor overlaps including all inactive orbitals of one spin."""
    active = cistring.gen_occslst(range(ncas), ne)
    occupied = np.column_stack((np.broadcast_to(np.arange(ncore), (len(active), ncore)),
                                ncore + active))
    # Process one bra at a time so a core-rich calculation does not need
    # the full pair of determinant axes times two occupied axes in memory.
    return np.asarray([np.linalg.det(s[row][:, occupied].transpose(1, 0, 2))
                       for row in occupied])


@dataclass(frozen=True)
class RootAnchor:
    """A dressed CAS vector and occupied MO frame for geometry tracking.

    The vector includes all inactive occupations, without a perturbative
    outer-space wavefunction. Use aligned molecular coordinate frames.
    """
    mol: object = field(repr=False)
    occupied: np.ndarray = field(repr=False)
    ci: np.ndarray = field(repr=False)
    ncore: int
    ncas: int
    nelec: tuple
    root: int

    def overlaps(self, result):
        """Signed overlaps with each dressed root of the matching spin block."""
        spin = .5 * (self.nelec[0] - self.nelec[1])
        block = result.blocks.get(spin)
        if (block is None or block.nelec != self.nelec or self.ncore != result.ncore
                or self.ncas != result.ncas or not np.array_equal(
                    self.mol.atom_charges(), result.mol.atom_charges())):
            raise ValueError('anchor and target have incompatible atoms, spin or active spaces')
        cross = gto.intor_cross('int1e_ovlp', self.mol, result.mol)
        s = self.occupied.T @ cross @ result.mo_coeff[:, :self.ncore + self.ncas]
        alpha, beta = (_determinant_metric(s, self.ncore, self.ncas, n) for n in self.nelec)
        projected = alpha.T @ self.ci @ beta
        values = np.einsum('ab,abr->r', projected, block.ci)
        if not np.linalg.norm(values) <= 1 + 1.e-7:
            raise ValueError('invalid dressed-state overlaps')
        return values

    def check(self, result, root, *, min_overlap=.7, min_margin=.05):
        """Require a strong, unique match without reordering the new roots."""
        if not (0. < min_overlap <= 1. and 0. < min_margin <= 1.):
            raise ValueError('min_overlap and min_margin must be in (0,1]')
        values = abs(self.overlaps(result))
        if not isinstance(root, Integral) or isinstance(root, bool) or not 0 <= root < len(values):
            raise ValueError('invalid root index')
        target = values[root]
        other = np.delete(values, root).max(initial=0.)
        if target < min_overlap or (len(values) > 1 and target-other < min_margin):
            raise ValueError(f'weak or ambiguous match to anchor for dressed root {root} '
                             f'(overlap {target:.5g}, closest competitor {other:.5g})')
        return float(target), float(other)


@dataclass
class Response:
    """Relaxed integral derivatives in the DCD canonical MO basis.

    one, two and overlap are the coefficients of dh, d(pq|rs) and dS.
    They are backend arrays and include all prefactors and signs. The
    one-particle density and nuclear gradient methods return NumPy arrays.
    """
    mol: object = field(repr=False)
    mo_coeff: np.ndarray = field(repr=False)
    e_tot: float
    one: object = field(repr=False)
    two: object = field(repr=False)
    overlap: object = field(repr=False)
    diagnostics: dict
    # ct_mcpdft_grad.Response adds required grid fields positionally.
    anchor: RootAnchor | None = field(default=None, repr=False, kw_only=True)
    _fit: object = field(default=None, repr=False, kw_only=True)

    def make_rdm1(self, ao_repr=False):
        """Relaxed spin-summed one-electron derivative, including CASSCF response."""
        d = host(self.one)
        if ao_repr:
            return self.mo_coeff @ d @ self.mo_coeff.T
        return d.copy()

    def dipole(self, origin=(0., 0., 0.)):
        """Total relaxed dipole in e bohr. The origin is in bohr."""
        origin = np.asarray(origin)
        if origin.shape != (3,) or origin.dtype.kind not in 'iuf' or not np.isfinite(origin).all():
            raise ValueError('origin must contain three finite real numbers')
        with self.mol.with_common_orig(origin):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        return (self.mol.atom_charges() @ (self.mol.atom_coords() - origin)
                - np.einsum('xij,ij->x', r, self.make_rdm1(ao_repr=True)))

    def df_terms(self, atmlst=None):
        """Primary, auxiliary and metric parts of the fitted ERI gradient."""
        if self._fit is None:
            raise ValueError('density fitting was not requested')
        rows = self._fit.terms(self.mol, _atoms(self.mol, atmlst))
        return {key: host(value) for key, value in rows.items()}

    def gradient(self, atmlst=None):
        """Nuclear gradient in Eh/bohr, in the requested atom order."""
        xp, mol = array_module(self.one), self.mol
        atoms = _atoms(mol, atmlst)
        c = xp.asarray(self.mo_coeff)
        one = c @ self.one @ c.T
        overlap = c @ self.overlap @ c.T
        grad = rhf.Gradients(scf.RHF(mol))
        hcore = grad.hcore_generator(mol)
        ds = xp.asarray(grad.get_ovlp(mol))
        out = xp.asarray(grad.grad_nuc(mol, atmlst=list(atoms)))
        if self._fit is None:
            two = _transform(c, self.two)
        else:
            out += sum(self._fit.terms(mol, atoms).values())
        slices = mol.aoslice_by_atom()
        for k, atom in enumerate(atoms):
            start, end, i, j = slices[atom]
            out[k] += xp.asarray(hcore(atom)).reshape(3, -1) @ one.ravel()
            out[k] += 2 * ds[:, i:j].reshape(3, -1) @ overlap[i:j].ravel()
            if self._fit is None:
                shell = (start, end, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas)
                dg = xp.asarray(mol.intor('int2e_ip1', comp=3, aosym='s1', shls_slice=shell))
                out[k] -= 4 * dg.reshape(3, -1) @ two[i:j].ravel()
        if not bool(xp.isfinite(out).all()):
            raise RuntimeError('nonfinite analytic nuclear gradient')
        return host(out)


def _estimate_mb(mc, nfrozen, order, dedicated):
    """Conservative in-core estimate for ERIs, ladders and pole adjoints."""
    n, a, e = mc.mol.nao, mc.ncas, sum(mc.nelecas)
    nc, nv = mc.ncore - nfrozen, n - mc.ncore - a
    d = max(comb(a, k//2) * comb(a, (k+1)//2)
            for k in range(max(0, e-2), min(e+2, 2*a) + 1))
    # Widest upper bound for one explicit channel, D times its external
    # index product. The special MP2 shift carries no active index.
    live = max(d * max(nc, nv, nc*nc, nv*nv, nv*nc*nc, nv*nv*nc),
               (1 if dedicated else d) * nc**2 * nv**2)
    nr = len(mc.ci) if isinstance(mc.ci, (tuple, list)) else 1
    return 8.e-6 * (12*n**4 + 16*live + (8*a*a + 12*(order+1))*d*d
                     + nr*d*(2*a**4 + 2*n*n))


def _check(mc, device, nfrozen, order, max_det, gap_tol, stationarity_tol, curvature_tol,
           density_fit=None):
    if device not in ('cpu', 'gpu'):
        raise ValueError("device must be 'cpu' or 'gpu'")
    for value, name in ((gap_tol, 'gap_tol'), (stationarity_tol, 'stationarity_tol'),
                        (curvature_tol, 'curvature_tol')):
        if not 0. < value < np.inf:
            raise ValueError(f'{name} must be positive and finite')
    if not isinstance(mc, mc1step.CASSCF):
        raise TypeError('the gradient requires a restricted CASSCF reference')
    if not mc.converged or mc.ci is None:
        raise ValueError('converge CASSCF before requesting derivatives')
    for value, name in ((nfrozen, 'nfrozen'), (order, 'order'), (max_det, 'max_det')):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError(f'invalid {name}')
    if nfrozen > mc.ncore:
        raise ValueError('nfrozen exceeds the number of inactive orbitals')
    mol = mc.mol
    if density_fit is not None:
        from ._dcdcas_df import check_fit
        check_fit(mc, density_fit)
    elif any(getattr(obj, 'with_df', None) is not None for obj in (mc, mc._scf)):
        raise NotImplementedError('a fitted CASSCF requires explicit density_fit=mc.with_df')
    frozen = getattr(mc, 'frozen', None)
    if (not (frozen is None or isinstance(frozen, Integral) and frozen == 0)
            or getattr(mc, 'internal_rotation', False) or getattr(mc, 'extrasym', None) is not None
            or any(getattr(obj, k, None) is not None for obj in (mc, mc._scf)
                   for k in ('with_x2c', 'with_solvent'))
            or mol.has_ecp() or getattr(mol, 'pseudo', None) or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires ordinary molecular all-electron CASSCF, '
                                  'no constrained orbital rotations')
    if mc.nelecas[0] < mc.nelecas[1]:
        raise ValueError('expected a highest-weight spin reference')
    c = mc.mo_coeff
    if (not isinstance(c, np.ndarray) or np.iscomplexobj(c)
            or c.shape != (mol.nao, mol.nao)
            or not _maxabs(c.T @ mol.intor_symmetric('int1e_ovlp') @ c - np.eye(mol.nao)) < 1.e-8):
        raise ValueError('a full real orthonormal MO basis is required')
    if (not _maxabs(mc.get_hcore() - scf.hf.get_hcore(mol)) < 1.e-10
            or not abs(mc.energy_nuc() - mol.energy_nuc()) < 1.e-10):
        raise NotImplementedError('modified one-electron Hamiltonian or nuclear energy')
    if device == 'gpu':
        import cupy as cp
        return cp
    return np


def response(mc, *, root=0, order=1, difference_dedicated=True, nfrozen=0,
             device='cpu', max_det=400, gap_tol=1.e-6, stationarity_tol=1.e-6,
             curvature_tol=1.e-8, anchor=None, min_overlap=.7, min_margin=.05,
             require_bias_bound=False, density_fit=None):
    """Analytic derivative of one dressed root including its finite-order bias.

    root is zero-based in the uncorrected dressed ordering. The lowest
    bare CAS root remains the pole reference. Set anchor to a previous
    response's anchor to reject weak or ambiguous changes of character.
    require_bias_bound enforces a sufficient condition for convergence
    of the infinite bias series when a nonzero order is requested.
    With a PySCF DF-CASSCF, supply density_fit=mc.with_df explicitly
    to use the same integrals throughout and differentiate the fit.
    The converged PySCF CASSCF must optimize either the lowest root of
    spin S = M_S or a fixed-weight average of the lowest roots of that
    same spin. Freeze only the lowest separated canonical inactive group
    at the DCD step. Invertible stationary points are permitted.
    """
    xp = _check(mc, device, nfrozen, order, max_det, gap_tol, stationarity_tol, curvature_tol,
                density_fit)
    if not isinstance(difference_dedicated, (bool, np.bool_)):
        raise ValueError('difference_dedicated must be boolean')
    if not isinstance(require_bias_bound, (bool, np.bool_)):
        raise ValueError('require_bias_bound must be boolean')
    if anchor is not None and not isinstance(anchor, RootAnchor):
        raise TypeError('anchor must be a RootAnchor')
    estimated = _estimate_mb(mc, nfrozen, order, difference_dedicated)
    if density_fit is not None:
        from ._dcdcas_df import Fit, extra_mb
        estimated += extra_mb(mc)
    if estimated > mc.max_memory:
        raise MemoryError(f'DCD-CAS(2) gradient estimate {estimated:.1f} MB exceeds max_memory')
    res = dcdcas2(mc, order=order, difference_dedicated=difference_dedicated,
                  nfrozen=nfrozen, max_det=max_det, response_root=root, density_fit=density_fit)
    block = next(iter(res.blocks.values()))
    root = block._moment_root
    others = np.arange(len(block.e_cas)) != root
    cas_gap = np.diff(block.e_cas[:2]).min(initial=np.inf)
    dressed_gap = abs(block.e_dressed[others] - block.e_dressed[root]).min(initial=np.inf)
    if min(cas_gap, dressed_gap) <= gap_tol:
        raise ValueError('non-isolated lowest CAS or selected DCD root')
    match = {}
    if anchor is not None:
        overlap, next_best = anchor.check(res, root, min_overlap=min_overlap, min_margin=min_margin)
        match.update(anchor_overlap=overlap, anchor_competitor=next_best)
    weights = _weights(mc, block, stationarity_tol)
    mol, c = res.mol, res.mo_coeff
    ncore, ncas = res.ncore, res.ncas
    a = slice(ncore, ncore + ncas)
    n = len(c)
    h = xp.asarray(c.T @ mc.get_hcore() @ c)
    if density_fit is None:
        fit = None
        g = xp.asarray(ao2mo.kernel(mol, c, compact=False, max_memory=mc.max_memory)
                       .reshape((n,) * 4))
    else:
        fit = Fit(xp, density_fit, c, match)
        g = fit.g
    dc = xp.zeros_like(h)
    dc[:ncore, :ncore] = 2 * xp.eye(ncore)
    fc = h + _jk(g, dc)
    ref = _Stationary(xp, h, g, fc, dc, block, weights, ncore, ncas, gap_tol)
    if not ref.residual <= stationarity_tol:
        raise ValueError(f'CASSCF reference is not stationary (residual {ref.residual:.3g})')
    act = _Active(np.ascontiguousarray(host(fc[a, a])),
                  np.ascontiguousarray(host(g[a, a, a, a])))
    adj = Adjoints(xp, act, fc, g, res, block, nfrozen).run(block, difference_dedicated)
    ecore = mol.energy_nuc() + .5 * float((dc * (h + fc)).sum())
    if not abs(ecore + adj.e0 - block.e_cas[0]) < 1.e-9:
        raise ValueError('inconsistent core and active energies for the integral response')
    ratio = float(abs(adj.delta) / adj.min_expanded_gap)
    if order and require_bias_bound and not ratio < 1.:
        raise ValueError('bias series convergence is not certified for the requested root')
    info = dict(device=device, estimated_memory_mb=estimated, stationarity=ref.residual,
                root=root, cas_gap=float(cas_gap), dressed_gap=float(dressed_gap),
                corrected_gap=float(abs(block.e_tot[others] - block.e_tot[root]).min(initial=np.inf)),
                bias=float(block.bias[root]), bias_shift=float(adj.delta), bias_ratio_bound=ratio,
                dressing_residual=adj.reconstruction, dressed_z_norm=adj.z_norm,
                frozen_source=0., **match)
    one, two, x = _integral_derivatives(adj, ref, fc + _jk(g, ref.dm), nfrozen,
                                        gap_tol, stationarity_tol, info)
    ref.relax(one, two, x, curvature_tol, info)
    f = _field(h, g, one, two)
    info['rotation_residual'] = _maxabs(f - f.T)
    if not info['rotation_residual'] < 1.e-8 + 10 * stationarity_tol * (1 + info['orbital_z_norm']):
        raise RuntimeError('inaccurate relaxed orbital stationarity')
    if not abs(float(one.trace()) - mol.nelectron) < 1.e-8:
        raise RuntimeError('DCD-CAS(2) derivative violates electron conservation')
    state = RootAnchor(mol.copy(), c[:, :ncore+ncas].copy(), block.ci[..., root].copy(),
                       ncore, ncas, block.nelec, root)
    fitted = fit.derivative(two, info) if fit is not None else None
    return Response(mol.copy(), c, float(block.e_tot[root]), one, two, -.5 * _sym(f),
                    info, anchor=state, _fit=fitted)


def gradient(mc, *, atmlst=None, **options):
    """Total selected-root DCD-CAS(2) nuclear gradient in Eh/bohr. See response."""
    atoms = _atoms(mc.mol, atmlst)
    return response(mc, **options).gradient(atoms)
