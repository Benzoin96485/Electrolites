"""CASPT2-K one-electron response for a fixed CAS reference.

The derivative includes the active Koopmans fits, interclass blocks and
level-shift corrections to the energy. The normalized expectation in the
first-order state is provided separately. See docs/M5_CASPT2K_RESPONSE.md.
"""
import copy

import numpy as np
from pyscf.lib import logger

from electrolites import caspt2_gpu as C
from electrolites import caspt2k as K
from electrolites import nevpt2_density as N
from electrolites._caspt2k_metric import MetricResponse
from electrolites._population import host, real_array

__all__ = ['FixedReferenceProperties']


def _sym(a):
    return .5 * (a + a.T)


def _inverse_derivative(w, treg):
    """Loewner matrix of the regularized inverse, including repeated roots."""
    if treg:
        d = w*w + treg*treg
        return (treg*treg - np.outer(w, w)) / np.outer(d, d)
    inv = K._inverse(w, treg)
    both = (inv != 0.)[:, None] == (inv != 0.)
    # A divided difference across the retained and discarded spaces.
    diff = w[:, None] - w
    return np.divide(inv[:, None]-inv, diff, out=-np.outer(inv, inv), where=~both)


def _fit_pairs(pt, d, u):
    """Pairs of fit axes selected by diagonalizing the active Fock block."""
    if pt.active_basis == 'reference':
        return
    n = len(d)
    natural = pt.active_basis == 'natural'
    # Mirror _ipea_orbitals/_orient. For the fixed CI, a natural orbital
    # is independent of h except in groups oriented by the Fock matrix.
    occ = np.linalg.eigvalsh(d)[::-1] if natural else np.zeros(n)
    ea = np.diag(u.T @ np.diag(pt._eps[1]) @ u)
    i = 0
    while i < n:
        end = i+1
        while end < n and occ[i]-occ[end] < 1.e-4:
            end += 1
        for j in range(i, end):
            for k in range(j+1, end):
                if abs(ea[k]-ea[j]) < (1.e-4 if natural else 1.e-5):
                    raise ValueError("degenerate Fock fit axes, rerun with active_basis='reference'")
                yield j, k, 1./(ea[k]-ea[j])
        i = end


def _fit_response(pt, sectors, *, relax=False):
    """Reverse the two packed solves and, when needed, their fit rotations.

    sectors holds the two symmetric energy derivatives w.r.t. F+ and F-.
    Return the active one-electron derivative and fit adjoints for CI response.
    """
    u = pt.fit_rotation
    d = u.T @ host(pt._data.strings['E',]) @ u
    ee = np.einsum('pqrs,pi,qj,rk,sl->ijkl', host(pt._data.strings['E', 'E']),
                   u, u, u, u, optimize=True)
    n = len(d)
    t, v = np.tril_indices(n)
    pairs = list(_fit_pairs(pt, d, u))
    out = np.zeros_like(d)
    axis = np.zeros((len(t), len(t)))
    gradients = {}
    for sign, k, g in zip((1, -1), (pt.koopmans_plus, pt.koopmans_minus), sectors):
        # y = r(X) k,   F_ij = (1 + delta_ij) y_ij. The adjoint of
        # unpacking is 2*g_ij for *all* entries, including diagonal ones.
        x = K._system(d, ee, sign)
        w, c = np.linalg.eigh(x)
        gy = 2. * (u.T @ g @ u)[t, v]
        inv = K._inverse(w, pt.treg)
        z = c @ (inv * (c.T @ gy))
        gk = np.zeros_like(d)
        gk[t, v] = z
        # dK- = -D dh, dK+ = (2 I-D) dh, symmetrized before packing.
        out += _sym((2.*np.eye(n) - d if sign > 0 else -d) @ _sym(gk))
        if pairs or relax:
            k = (u.T @ _sym(k) @ u)[t, v]
            y = c @ (inv * (c.T @ k))
            gx = c @ (_sym(np.outer(c.T @ gy, c.T @ k)) *
                      _inverse_derivative(w, pt.treg)) @ c.T
            gradients[sign] = (u @ _sym(gk) @ u.T, gx)
            # If k rotates by L k, then X rotates by L X + X L.T.
            # Pulling y back to the original frame contributes L.T y.
            axis += np.outer(z, k) + 2.*gx @ x + np.outer(y, gy)
    torque = np.zeros_like(d)
    axes = np.zeros_like(d)
    if pairs or (relax and pt.active_basis == 'natural'):
        # Unit symmetric lower-triangle coordinates (basis for k).
        a = np.arange(len(t))
        basis = np.zeros((len(t), n, n))
        basis[a, t, v] = basis[a, v, t] = 1.
        for i, j in zip(*np.triu_indices(n, 1)):
            omega = np.zeros((n, n))
            omega[i, j], omega[j, i] = 1., -1.
            rotation = (basis @ omega - omega @ basis)[:, t, v].T
            torque[i, j] = np.sum(axis * rotation)
        for i, j, factor in pairs:
            axes[i, j] = factor * torque[i, j]
    return u @ _sym(out+axes) @ u.T, (gradients, torque, _sym(axes))


def _amplitudes(pt, *, adjoint=True):
    """Return refined first-order amplitudes and optionally the level-shift adjoint."""
    work = copy.copy(pt)
    work.conv_tol = 1.e-11
    subs = pt._subs
    gaps = [s.D + pt.shift for s in subs]
    den = [d + pt.imag_shift**2 / d for d in gaps] if pt.imag_shift else gaps

    def solve(rhs, start):
        if not pt.coupled:
            return start
        result = work._pcg(subs, rhs, den, start, logger.new_logger(work))
        if not work.converged:
            raise ArithmeticError('first-order equations did not converge at the requested precision')
        return result

    x = pt.amplitudes
    if pt.coupled and pt.pcg_tol() > work.conv_tol:
        x = solve(pt._vt, [v.copy() for v in x])
    adj = None
    if adjoint and (pt.shift or pt.imag_shift):
        rhs = [-(d-s.D)*a for d, s, a in zip(den, subs, x)]
        adj = solve(rhs, [-r/d for r, d in zip(rhs, den)])
    return x, adj, gaps


def _state(pt, amplitudes, metric=None, weight=1., coupled=False, linear=False):
    """Expand on the solver backend, then factor by external spin patterns."""
    raw = pt._raw_zero(skip_h=False)
    for s, a in zip(pt._subs, amplitudes):
        pt._scatter(raw, s, s.W @ a)
    if metric is not None:
        metric.add(raw, weight, coupled, linear)
    coeff = {p: host(v).reshape(C._shape(p, pt._data.dims)) for p, v in raw.items()}
    return N.first_order(pt.ci, pt.mc.ncas, pt.nelecas, coeff)


def _densities(pt, fixed_space, relaxation=None):
    """Differentiate the shifted Hylleraas energy and build the expectation."""
    dims = pt._data.dims
    nc, n, nv = (dims[s] for s in 'cav')
    act = slice(nc, nc+n)
    ref = N._reference(pt.ci, pt.nelecas)

    def dm(psi):
        return N.rdm1s(psi, nc, n, nv).sum(axis=0)

    d0 = dm(ref)
    x, adj, gaps = _amplitudes(pt)
    metric = MetricResponse(pt, fixed_space) if relaxation is None else relaxation
    psi = _state(pt, x, metric if adj is None else None, coupled=pt.coupled, linear=True)
    norm = N.norm(psi)
    total = dm({**ref, **psi})
    expectation = total / (1.+norm)
    derivative = d0.copy()
    sectors = np.zeros((2, n, n))

    def add(psi, weight, coupled, full=None):
        # The centered density contracts with dA. When full is supplied
        # it also contains the linear term 2 <0|dH|1>.
        part = dm(psi) if full is None else full - d0
        if not coupled:
            between = part.copy() if full is None else dm(psi)
            for block in (slice(0, nc), act, slice(nc+n, None)):
                between[block, block] = 0.
            part -= between
        derivative[:] += weight * (part - N.norm(psi)*d0)
        # Classes A,B,E add active electrons and C,F,G remove them.
        for j, sign in enumerate((1, -1)):
            sub = {(h, p): a for (h, p), a in psi.items() if sign*(len(h)-len(p)) > 0}
            sectors[j] += weight * (dm(sub)[act, act] - N.norm(sub)*d0[act, act])

    if adj is None:
        add(psi, 1., pt.coupled, total)
    else:
        del psi
        # Polarize x.T dA x + 2 adj.T dA x as Q(x+adj)-Q(adj).
        both = [a+b for a, b in zip(x, adj)]
        for vec, weight in ((both, 1.), (adj, -1.)):
            psi = _state(pt, vec, metric, weight, pt.coupled, weight > 0)
            add(psi, weight, pt.coupled, dm({**ref, **psi}) if weight > 0 else None)
            del psi
        if pt.imag_shift:
            # d(B+shift)^-1 = -G dB G. Only the mixed term contributes,
            # from 2 adj.T dS x. Polarize it using G(x+adj) and G(x-adj).
            for s in (1., -1.):
                scaled = [(a+s*b)/d for a, b, d in zip(x, adj, gaps)]
                factor = -.5*s*pt.imag_shift**2
                add(_state(pt, scaled, metric, factor, False, False), factor, False)
    # The two fitted operator derivatives replace the ordinary active
    # Fock response in their respective diagonal blocks.
    fit, adjoints = _fit_response(pt, sectors, relax=relaxation is not None)
    derivative[act, act] += fit - sectors.sum(axis=0)
    metric.apply(derivative)
    if relaxation is not None:
        derivative[act, act] += relaxation.correction(derivative-d0, fit, adjoints)
    return d0, _sym(derivative), _sym(expectation), norm


class FixedReferenceProperties:
    """Analytic CASPT2-K one-body derivatives and normalized expectations.

    Use pt.fixed_reference_properties() after a successful kernel(). All
    operators are real and spin-free. The regularization can make the
    derivative trace differ from the electron count by trace_defect.
    """

    def __init__(self, pt, *, fixed_space=False):
        if not isinstance(fixed_space, bool):
            raise TypeError('fixed_space must be a boolean')
        self.fixed_space = fixed_space
        if not getattr(pt, 'converged', False) or pt._response_settings() != pt._solved_settings:
            raise ValueError('run and converge kernel() with the current settings first')
        if pt._h_ranges is not None:
            raise ValueError("set h_class='store' and run kernel() again for properties")
        if not pt.canonical_active:
            raise ValueError('the response requires canonical_active=True')
        self.mol = pt.mol
        self.mo_coeff = pt.mo_coeff.copy()
        d0, derivative, expectation, self.norm = self._densities(pt)
        nf = pt.nfrozen
        self._matrices = {}
        for name, block in (('reference', d0), ('derivative', derivative),
                            ('expectation', expectation)):
            if not np.isfinite(block).all():
                raise ArithmeticError('nonfinite CASPT2-K one-body density')
            m = np.zeros((self.mo_coeff.shape[1],)*2)
            m[:nf, :nf] = 2.*np.eye(nf)
            m[nf:, nf:] = block
            self._matrices[name] = m
        self.trace_defect = float(np.trace(derivative-d0))

    def _densities(self, pt):
        return _densities(pt, self.fixed_space)

    def make_rdm1(self, ao_repr=False, *, kind='derivative'):
        """Spin-summed matrix in the solver MO order (default) or AO basis.

        kind='derivative' differentiates the total energy. 'expectation'
        uses normalized |0>+|1> and 'reference' uses |0> alone.
        """
        if kind not in self._matrices:
            raise ValueError("kind must be 'derivative', 'reference' or 'expectation'")
        m = self._matrices[kind]
        c = self.mo_coeff
        return c @ m @ c.T if ao_repr else m.copy()

    def one_body(self, integrals, *, ao_repr=False, kind='derivative'):
        """Electronic contribution for a symmetric operator or batch (...,n,n)."""
        op = real_array(np, host(integrals), 'operator')
        d = self.make_rdm1(ao_repr, kind=kind)
        if op.shape[-2:] != d.shape or not np.allclose(
                op, op.swapaxes(-1, -2), atol=1.e-11, rtol=1.e-12):
            raise ValueError(f'expected symmetric operator(s) with final shape {d.shape}')
        return np.einsum('...pq,qp->...', op, d)

    def dipole(self, origin=(0., 0., 0.), *, kind='derivative'):
        """Dipole in e bohr including nuclei, for an origin in bohr."""
        origin = real_array(np, host(origin), 'origin')
        if origin.shape != (3,):
            raise ValueError('origin must be a three-vector in bohr')
        with self.mol.with_common_origin(origin):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        nuclei = self.mol.atom_charges() @ (self.mol.atom_coords()-origin)
        return nuclei - self.one_body(r, ao_repr=True, kind=kind)
