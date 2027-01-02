"""CASPT2-K: FIC-CASPT2 with a zeroth-order Hamiltonian from Koopmans matrices.

Kollmar, Sivalingam, Neese, J. Chem. Phys. 152, 214110 (2020). Classes that add
an electron to the active space (A, B, E) use a Fock matrix F+ and those that
remove one (C, F, G) use F-, chosen to reproduce the Koopmans matrices K+ and
K-. All other parts are those of ``caspt2_gpu``. No empirical shift. See
docs/M5_CASPT2K.md.
"""
import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites._population import host

cp = C.cp  # optional on the host

__all__ = ['CASPT2K', 'koopmans_matrices', 'koopmans_fock']

SECTOR = {'A': '+', 'B': '+', 'E': '+', 'C': '-', 'F': '-', 'G': '-'}


def koopmans_matrices(h, g, fock, dm1, ee):
    """K+_tu = sum_s <a_t [H, a_u^+]> and K-_tu = sum_s <a_t^+ [H, a_u]>.

    Active orbitals only: h core-dressed one-electron integrals, g = (tu|vw),
    fock the CASPT2 Fock matrix, dm1 = <E_tu> and ee = <E_tu E_vw>.
    """
    d2 = ee - np.einsum('uv,tw->tuvw', np.eye(len(h)), dm1)
    km = -np.einsum('uv,tv->tu', h, dm1) - np.einsum('uvwx,tvwx->tu', g, d2)
    return 2 * fock + km, km


def _system(dm1, ee, sign):
    """Packed coefficient matrix from Eq. 19, v >= w and t >= u.

    The unknown is F_vw / (1 + delta_vw). Symmetrize the two index
    pairs separately before projecting onto the triangular basis.
    """
    n = len(dm1)
    one = np.eye(n)
    dens = 2 * one - dm1 if sign > 0 else dm1
    cov = ee - np.einsum('tu,vw->tuvw', dm1, dm1)
    m = sign * (np.einsum('uw,tv->tuvw', one, dens) - cov)
    m = .5 * (m + m.transpose(1, 0, 2, 3))
    t, u = np.tril_indices(n)
    x = (m + m.transpose(0, 1, 3, 2))[t, u][:, t, u]
    return .5 * (x + x.T)


def _inverse(w, treg):
    """Regularized inverse on the packed spectrum, also used in response."""
    if treg:
        return w / (w * w + treg * treg)
    return np.divide(1., w, out=np.zeros_like(w), where=abs(w) > 1e-10)


def koopmans_fock(kplus, kminus, dm1, ee, treg=1e-2):
    """(F+, F-, smallest |x|): the solutions of the article's Eq. 19.

    The unknowns are F_vw / (1 + delta_vw) with v >= w and the eigenvalues x of
    the symmetric matrices X are inverted as x / (x^2 + treg^2) (Eqs. 21, 23).
    treg = 0 gives the pseudo-inverse. For treg > 0 the result depends on the
    active orbitals in which the matrices are given.
    """
    if (not isinstance(treg, (float, int, np.integer, np.floating))
            or isinstance(treg, bool) or not np.isfinite(treg) or treg < 0):
        raise ValueError('treg must be finite and non-negative')
    kplus, kminus, dm1, ee = map(np.asarray, (kplus, kminus, dm1, ee))
    n = len(dm1) if dm1.ndim == 2 else 0
    if (not n or any(np.shape(a) != (n, n) for a in (dm1, kplus, kminus))
            or np.shape(ee) != (n,) * 4):
        raise ValueError('expected square K and D matrices and an n**4 string tensor')
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (dm1, kplus, kminus, ee)):
        raise ValueError('finite real Koopmans matrices, density and strings are required')
    t, u = np.tril_indices(n)
    out, smallest = [], np.inf
    for k, sign in ((kplus, 1.), (kminus, -1.)):
        w, c = np.linalg.eigh(_system(dm1, ee, sign))
        inv = _inverse(w, treg)
        y = c @ (inv * (c.T @ (.5 * (k + k.T))[t, u])) * (1 + (t == u))
        f = np.zeros((n, n))
        f[t, u] = f[u, t] = y
        out.append(f)
        smallest = min(smallest, abs(w).min())
    return out[0], out[1], smallest


def _rotate(x, u):
    """x[p', q', ..] with every index of the new orbitals u back to the old."""
    for _ in range(x.ndim):
        x = cp.tensordot(x, u, axes=([0], [1]))
    return x


def _device_strings(ci, f, norb, nelec, base):
    """``active_strings`` of F = sum_tu f_tu E_tu with a full matrix f, from
    the orbitals that diagonalize it. ``base`` holds the strings without F."""
    e, u = np.linalg.eigh(f)
    c = fci.addons.transform_ci_for_orbital_rotation(ci, norb, nelec, u)
    st = C.active_strings(c, e, norb, nelec)
    u = cp.asarray(u)
    return {k: _rotate(st[k], u) if 'F' in k else base[k] for k in list(st)}


class CASPT2K(C.CASPT2):
    """CASPT2-K on a CASSCF/CASCI reference.

    Options as ``caspt2_gpu.CASPT2`` (backend, nfrozen, root, density_fit,
    shift, imag_shift, coupled, metric, ...) except ipea and fock_dm_ao, and

        treg : regularization of F+ and F- (default 1e-2, as published).
        active_basis : orbitals in which it is applied, 'natural' (default),
            'canonical' (active Fock), or 'reference' (as supplied).
            The article does not name them.

    After ``kernel`` also fock_plus, fock_minus, koopmans_plus,
    koopmans_minus (canonical active orbitals), min_x (smallest absolute eigenvalue of
    the linear equations) and min_denominator per class (of the unshifted
    diagonal blocks, without the H class if that is not stored).
    class_a_lower_bound is the minimum ITUV denominator allowed by the
    full electron-attachment space for this F+ (None without class A).
    It does not include a real or imaginary level shift.
    """

    def __init__(self, mc, nfrozen=0, root=0, density_fit=None, auxbasis=None):
        C.CASPT2.__init__(self, mc, nfrozen, root, density_fit, auxbasis)
        self.treg = 1e-2
        self.active_basis = 'natural'
        self.min_denominator = None
        self.class_a_lower_bound = None

    @property
    def nelecas(self):
        """Select the correct determinant sector for state_average_mix_."""
        from pyscf.mcscf.addons import StateAverageMixFCISolver

        if isinstance(getattr(self.mc, 'fcisolver', None), StateAverageMixFCISolver):
            from electrolites._nevpt2_states import root_vector
            if not isinstance(self.root, (int, np.integer)) or isinstance(self.root, bool):
                raise ValueError('root is outside the supplied CI vectors')
            return root_vector(self.mc, self.root)[1]
        return super().nelecas

    def _strings(self, ci, n, nelec):
        if self.active_basis not in ('natural', 'canonical', 'reference'):
            raise ValueError("active_basis must be 'natural', 'canonical' or 'reference'")
        base = C.CASPT2._strings(self, ci, n, nelec)
        h, g, _ = self._active_hamiltonian(ci)
        a = slice(self._data.off['a'], self._data.off['a'] + n)
        fock = host(self._data.tensors['f'][a, a])
        dm1, ee = host(base['E',]), host(base['E', 'E'])
        kp, km = koopmans_matrices(h, g, fock, dm1, ee)
        err = abs(km - km.T).max()
        if err > 1e-5:
            C.logger.warn(self, 'CASPT2-K: Koopmans matrices not symmetric (%.1e), '
                          'the CI vector is not an eigenstate for these integrals', err)
        u = self._uact.T if self.active_basis == 'reference' else np.eye(n)
        if self.active_basis == 'natural':
            self.ipea_basis = 'natural'
            cact = self.mo_coeff[:, self.mc.ncore:self.mc.ncore + n]
            u = self._ipea_orbitals(dm1, self._eps[1], cact)
        self.fit_rotation = u.copy()
        fp, fm, self.min_x = koopmans_fock(
            u.T @ kp @ u, u.T @ km @ u, u.T @ dm1 @ u,
            np.einsum('pqrs,pt,qu,rv,sw->tuvw', ee, u, u, u, u, optimize=True), self.treg)
        self.koopmans_plus, self.koopmans_minus = kp, km
        self.fock_plus, self.fock_minus = u @ fp @ u.T, u @ fm @ u.T
        self._sector = {}
        for key, f in (('+', self.fock_plus), ('-', self.fock_minus)):
            st = C.host_active_strings(ci, f, n, nelec) if self.backend == 'cpu' \
                else _device_strings(ci, f, n, nelec, base)
            self._sector[key] = f, st
        return base

    def _model_blocks(self, cls):
        if cls not in SECTOR:
            return C.CASPT2._model_blocks(self, cls)
        f, st = self._sector[SECTOR[cls]]
        data = C._model_data(cls, self.mc.ncas, st, f_act=f, xp=self.xp)
        return C._model_blocks(cls, data, C._fock_terms, float(st['F',]))

    def _response_settings(self):
        return (self.nfrozen, self.root, tuple(self.nelecas), self.backend, self.coupled, self.shift,
                self.imag_shift, self.treg, self.active_basis, self.canonical_active,
                self._lindep(), self.pcg_tol())

    def transition(self, other, *, max_memory=2000.):
        """Raw transition from the normalized reference plus first-order vector.

        Use after converging both kernels with the H class stored.
        The current state supplies the bra. See docs/M5_CASPT2K_TRANSITIONS.md.
        """
        from electrolites.caspt2k_transitions import transition
        return transition(self, other, max_memory=max_memory)

    def fixed_reference_properties(self, *, fixed_space=False):
        """Analytic one-electron response at fixed input orbitals and CAS vector.
        fixed_space=True also freezes the retained contracted span under
        canonicalization. Also provides the normalized expectation
        in the reference plus first-order state. See M5_CASPT2K_RESPONSE.md.
        """
        from electrolites.caspt2k_response import FixedReferenceProperties
        return FixedReferenceProperties(self, fixed_space=fixed_space)

    def casci_properties(self, *, gap_tol=1.e-7, metric_tol=1.e-10, max_memory=2000.):
        """Analytic fixed-orbital one-electron response with CASCI relaxation.

        Requires a converged isolated CASCI eigenstate. Intended for small
        correlated determinant spaces. The memory budget is in MB.
        """
        from electrolites.caspt2k_casci import CASCIProperties
        return CASCIProperties(self, gap_tol=gap_tol, metric_tol=metric_tol,
                               max_memory=max_memory)

    def integral_derivatives(self, reference='casci', *, gap_tol=1.e-7, metric_tol=1.e-10,
                             max_memory=2000.):
        """One- and two-electron energy derivatives with reference response.

        'casci' keeps the input MOs fixed. 'rhf' follows RHF orbital spaces
        and 'casscf' follows a stationary single-state CASSCF. 'sa-casscf'
        follows a stationary state average with fixed weights, differentiating
        the energy of the selected state. All orbital-relaxed modes provide
        nuclear gradients. Use exact integrals or the same Coulomb fit
        throughout. See M5_CASPT2K_ORBITALS.md, M5_CASPT2K_RI.md and
        M5_CASPT2K_STATE_AVERAGE.md.
        """
        from electrolites.caspt2k_orbitals import IntegralDerivatives
        return IntegralDerivatives(self, reference, gap_tol=gap_tol, metric_tol=metric_tol,
                                   max_memory=max_memory)

    def kernel(self, mo_coeff=None, ci=None):
        """The correlation energy; also sets e_corr, e_tot and e_class."""
        self.converged = False
        self.min_denominator = None
        self.class_a_lower_bound = None
        if self.ipea:
            raise ValueError('CASPT2-K has no IPEA shift')
        if self.fock_dm_ao is not None:
            raise ValueError('CASPT2-K uses the density of the state itself')
        C.CASPT2.kernel(self, mo_coeff, ci)
        gaps = {}
        for s in self._subs:
            if s.D.size:
                gaps[s.cls] = min(gaps.get(s.cls, np.inf), float(s.D.min()))
        self.min_denominator = gaps
        if 'A' in gaps:
            # A removes one core electron and puts N+1 electrons in the
            # active space. Contracting that space cannot lower the minimum
            # Rayleigh quotient. Count each spatial eigenvalue twice.
            energies = np.repeat(np.linalg.eigvalsh(self.fock_plus), 2)
            offset = float(self._sector['+'][1]['F',])
            n = sum(self.nelecas) + 1
            self.class_a_lower_bound = float(energies[:n].sum() - offset - max(self._eps[0]))
            if gaps['A'] < self.class_a_lower_bound - 1.e-6:
                C.logger.warn(self, 'CASPT2-K: class A minimum %.9g Eh below the F+ bound '
                              '%.9g Eh. Inspect the active-space metric.',
                              gaps['A'], self.class_a_lower_bound)
        if gaps and min(gaps.values()) < .1:
            cls = min(gaps, key=gaps.get)
            C.logger.warn(self, 'CASPT2-K: denominator %.3f Eh in class %s, possible intruder '
                          'state', gaps[cls], cls)
        self._solved_settings = self._response_settings()
        return self.e_corr
