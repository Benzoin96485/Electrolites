"""Variational long-range CASSCF with short-range DFT (docs/M4_CAS_SRDFT.md).

    E = sum_I w_I <I| T + V_ne + W_lr |I> + E_H^sr[rho] + E_xc^sr[rho, m],
    W_lr = sum erf(mu r12)/r12

Orbitals and CI coefficients are stationary for this one functional.  ``rho``
and ``m`` belong to the state or to the state average.

    sr = cas_srdft.CASsrDFT(mcscf.CASSCF(mf, 6, 6), mu=.4, xc='srPBE').run()
    sr.e_tot, sr.e_states, sr.e_states_ss
    sr.translated()         # sr-ctPBE and CI-sr-ctPBE energies of these states
"""
import warnings

import numpy as np

from pyscf import ao2mo, lib
from pyscf.dft import libxc, numint
from pyscf.mcscf import addons, casci, mc1step, newton_casscf

from electrolites import ct_mcpdft
from electrolites._population import host

# libxc exchange and correlation with all parameters but mu: Toulouse, Savin and
# Flad (erfc LDA exchange), Paziani et al. (LDA correlation), Goll, Werner and
# Stoll (PBE).  PySCF's ``omega`` does not reach LDA_C_PW_ERF, and GPU4PySCF
# ignores it for all of them, so mu is set explicitly.
_FUNCTIONALS = {
    'SRLDA': ('LDA', 0., ('LDA_X_ERF', ()), ('LDA_C_PW_ERF', ())),
    'SRPBE': ('GGA', 0., ('GGA_X_PBE_ERF_GWS', (.804, .2195149727645171, 19.)),
              ('GGA_C_PBE_ERF_GWS', (.06672455060314922, .031090690869654894, 2.78))),
}
_FUNCTIONALS['SRPBE0'] = ('GGA', .25, *_FUNCTIONALS['SRPBE'][2:])


class ShortRangeXC:
    """E_xc^sr of the interaction erfc(mu r12)/r12, evaluated on the host.

    ``eval(rho, spin)`` takes PySCF's density arrays and returns the energy per
    electron and the derivatives with respect to them, without the exact
    short-range exchange (fraction ``hyb``) of srPBE0.  ``correlation`` is the
    uniform-gas energy inside srLDA: 'PW92' (Paziani et al.) or 'VWN5' (ORCA).
    """

    def __init__(self, xc, mu, correlation='PW92'):
        name = str(xc).upper()
        if name not in _FUNCTIONALS:
            raise ValueError(f'short-range functional {xc}: use srLDA, srPBE or srPBE0')
        if not 0 < mu < np.inf:
            raise ValueError('mu must be positive and finite')
        if correlation not in ('PW92', 'VWN5'):
            raise ValueError("correlation is 'PW92' or 'VWN5'")
        if correlation != 'PW92' and name != 'SRLDA':
            raise ValueError('srPBE is defined with PW92')
        self.correlation = correlation
        self.mu = float(mu)
        self.xctype, self.hyb, *parts = _FUNCTIONALS[name]
        self.codes = []
        for part, pars in parts:
            code = f'{part}_MU_{self.mu!r}'
            if code not in libxc._CUSTOM_FUNC_R:
                libxc.register_custom_functional_(
                    code, part, ext_params={libxc.XC_CODES[part]: (*pars, self.mu)})
            self.codes.append(code)
        self._ni = numint.NumInt()

    def _libxc(self, code, rho, spin):
        def run(r):
            e, v = self._ni.eval_xc_eff(code, r, 1, xctype=self.xctype, spin=spin)[:2]
            e, v = np.array(e), np.array(v)
            return e, v, ~(np.isfinite(e) & np.isfinite(v).reshape(-1, e.size).all(axis=0))

        e, v, bad = run(rho)
        if bad.any():
            # libxc exchange is 0/0 at isolated densities for mu >= 100, removed
            # by a relative shift of the density
            e[bad], v[..., bad], still = run(rho[..., bad] * (1 + 1e-10))
            bad[bad] = still
        if bad.any():
            # libxc correlation is 0/0 for mu >= 1000 at low density or full
            # polarization, where |e| < 2 n/mu^2 is negligible
            n = rho.reshape(spin + 1, -1, e.size)[:, 0].sum(axis=0)
            if not n[bad].max() / self.mu ** 2 < 1e-7:
                raise ValueError('short-range functional not finite for this mu')
            e[bad], v[..., bad] = 0, 0
        return e, v

    def _vwn5_shift(self, rho, spin):
        """Replace PW92 by VWN5 in Eq. (26) of Paziani et al., where the Coulomb
        energy enters the short-range part with (1 + 4u)/(1 + u)^4, u = (b0 mu)^2."""
        (e1, v1), (e2, v2) = (self._ni.eval_xc_eff(x, rho, 1, xctype='LDA', spin=spin)[:2]
                              for x in ('LDA_C_VWN', 'LDA_C_PW'))
        n = np.maximum(rho.reshape(spin + 1, -1).sum(axis=0), 1e-30)
        u = (ct_mcpdft.B0 * self.mu) ** 2 * (3 / (4 * np.pi * n)) ** (2 / 3)
        g = (1 + 4 * u) / (1 + u) ** 4
        # n dg/dn = -2/3 u dg/du
        return (e1 - e2) * g, (v1 - v2) * g + (e1 - e2) * 8 * u ** 2 / (1 + u) ** 5

    def eval(self, rho, spin):
        rho = np.asarray(rho)
        x, c = self.codes
        ec, vc = self._libxc(c, rho, spin)
        if self.correlation == 'VWN5':
            de, dv = self._vwn5_shift(rho, spin)
            ec, vc = ec + de, vc + dv.reshape(vc.shape)
        if spin == 0:
            ex, vx = self._libxc(x, rho, 0)
        else:
            # exact spin scaling; the polarized libxc exchange fails for large mu/k_F
            na, nb = rho.reshape(2, -1, ec.size)[:, 0]
            (ea, va), (eb, vb) = (self._libxc(x, 2 * r, 0) for r in rho)
            n = na + nb
            ex = np.divide(na * ea + nb * eb, n, out=np.zeros_like(n), where=n > 0)
            vx = np.array([va, vb]).reshape(vc.shape)
        return (1 - self.hyb) * ex + ec, (1 - self.hyb) * vx + vc


def _numint(func, gpu):
    """NumInt object of PySCF or GPU4PySCF with the functional ``func``."""
    if gpu:
        import cupy as cp
        from gpu4pyscf.dft import numint as module
        put = cp.asarray
    else:
        module, put = numint, np.asarray

    class NumInt(module.NumInt):
        def _xc_type(self, xc_code):
            return func.xctype

        def eval_xc_eff(self, xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None,
                        spin=None, **kwargs):
            if deriv != 1:
                raise NotImplementedError('first derivatives only')
            if spin is None:
                spin = int(rho.ndim >= 2 and rho.shape[0] == 2)
            exc, vxc = func.eval(host(rho), spin)
            return [put(exc), put(vxc), None, None]

    return NumInt()


# ------------------------------------------------------- spin density, S = Ms
def _spin_dm(dm1, dm2, nelec):
    """Active spin density of a pure spin state with S = Ms from the
    spin-free density matrices (Wigner-Eckart)."""
    s = (nelec[0] - nelec[1]) / 2
    return ((2 - sum(nelec) / 2) * dm1 - np.einsum('prrq->pq', dm2)) / (s + 1)


class _SpinSolver:
    """FCI solver whose Hamiltonian contains Tr(v m) for the active spin
    potential ``v_act``.  ``m`` of :func:`_spin_dm` belongs to the spin-free
    operator

        sum_pq v_pq [(2 - N/2 + n) E_pq - sum_r E_pr E_rq] / (S + 1)

    for N electrons in n orbitals, so that S^2 stays a good quantum number and
    all states are optimized within their spin.  It lacks the permutation
    symmetry of (pq|rs) and is applied by PySCF's ``direct_nosym``.
    """
    __name_mixin__ = 'SpinField'
    _keys = {'v_act'}
    v_act = None

    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None, **kwargs):
        out = super().contract_2e(eri, fcivec, norb, nelec, link_index, **kwargs)
        if self.v_act is None:
            return out
        from pyscf.fci import direct_nosym, direct_spin1
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        v, one, n = self.v_act, np.eye(norb), sum(nelec)
        # direct_nosym applies E_pq E_rs with the coefficient g[r, s, p, q]
        g = (np.einsum('pq,rs->rspq', v, one) * ((2 - n / 2 + norb) / n)
             - np.einsum('ps,qr->rspq', v, one)) / ((nelec[0] - nelec[1]) / 2 + 1)
        c = host(fcivec)
        return out + np.asarray(direct_nosym.contract_2e(g, c, norb, nelec)).reshape(out.shape)


class _LongRange:
    """CAS object with long-range integrals in the potentials v_c (coupled to
    rho) and v_s (coupled to the active spin density m, or None)."""
    __name_mixin__ = 'LongRange'
    _keys = {'h_bare', 'e_nuc', 'v_c', 'v_s'}

    def get_hcore(self, mol=None):
        return self.h_bare + self.v_c

    def energy_nuc(self):
        return self.e_nuc

    def _act(self, mo):
        c = host(mo)[:, self.ncore:self.ncore + self.ncas]
        return c.T @ self.v_s @ c

    def _with_spin(self, mo, fn, *args, **kwargs):
        if self.v_s is None:
            return fn(*args, **kwargs)
        self.fcisolver.v_act = self._act(mo)
        try:
            return fn(*args, **kwargs)
        finally:
            self.fcisolver.v_act = None

    # CASSCF macro iteration, and CASCI below
    def casci(self, mo_coeff, *args, **kwargs):
        return self._with_spin(mo_coeff, super().casci, mo_coeff, *args, **kwargs)

    def update_casdm(self, mo, u, *args, **kwargs):
        self._mo_u = host(mo) @ host(u)
        return super().update_casdm(mo, u, *args, **kwargs)

    def solve_approx_ci(self, *args, **kwargs):
        return self._with_spin(self._mo_u, super().solve_approx_ci, *args, **kwargs)

    def gen_g_hop(self, mo, u, casdm1, casdm2, eris):
        out = super().gen_g_hop(mo, u, casdm1, casdm2, eris)
        if self.v_s is None:
            return out
        g_orb, g_update, h_op, h_diag = out
        mo, a = host(mo), slice(self.ncore, self.ncore + self.ncas)
        v = mo.T @ self.v_s @ mo
        dm = np.zeros_like(v)
        dm[a, a] = _spin_dm(host(casdm1), host(casdm2), self.nelecas)
        g = v @ dm
        sym, d = g + g.T, np.diag(g)
        diag = np.outer(np.diag(v), np.diag(dm)) - v * dm
        diag = diag + diag.T - d - d[:, None]

        def update(u, ci):
            d1, d2 = self.fcisolver.make_rdm12(ci, self.ncas, self.nelecas)
            m, u1 = _spin_dm(host(d1), host(d2), self.nelecas), host(u)
            g1 = np.zeros_like(v)
            g1[:, a] = u1.T @ v @ u1[:, a] @ m
            return g_update(u, ci) + self.pack_uniq_var(g1 - g1.T)

        def hop(x):
            r = self.unpack_uniq_var(x)
            x2 = v @ r @ dm - .5 * sym @ r
            return h_op(x) + self.pack_uniq_var(x2 - x2.T)

        return (g_orb + self.pack_uniq_var(g - g.T), update, hop,
                h_diag + self.pack_uniq_var(diag))


class _LongRangeCI(_LongRange):
    def kernel(self, mo_coeff=None, ci0=None, *args, **kwargs):
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        return self._with_spin(mo, super().kernel, mo, ci0, *args, **kwargs)


def _is_gpu(mc):
    return any(c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)


def _long_range(mc, mu, is_scf, spin):
    """Copy of ``mc`` with erf(mu r12)/r12 integrals and the original core
    Hamiltonian.  Density fitting uses the long-range metric."""
    from pyscf import df, scf
    new = mc.copy()
    new.mol = mol = mc.mol.copy()
    mol.omega = mu
    new.h_bare, new.e_nuc = host(mc.get_hcore()), float(mc.energy_nuc())
    new.v_c, new.v_s = np.zeros_like(new.h_bare), None
    mf = new._scf = (scf.ROHF if mol.spin else scf.RHF)(mol)
    mf.max_memory = mc.max_memory
    mf.mo_coeff, mf.mo_occ = host(mc._scf.mo_coeff), mc._scf.mo_occ
    mf.mo_energy, mf.converged = mc._scf.mo_energy, True
    if _is_gpu(mc):
        from electrolites.casscf_gpu import GPUDF
        new.with_df = GPUDF(mol, mc.with_df.auxbasis)
        new.__dict__.pop('_jkmf', None)
    elif getattr(mc, 'with_df', None) is not None:
        new.with_df = df.DF(mol, auxbasis=mc.with_df.auxbasis)
        new.with_df.max_memory = mc.max_memory
        new.with_df.build()         # J and K from the same fitted integrals
    fs = new.fcisolver = mc.fcisolver.copy()
    fs.conv_tol = min(fs.conv_tol, 1e-12)       # densities are linear in the residual
    fs.conv_tol_residual = 1e-8
    fs.lindep = min(fs.lindep, 1e-20)
    if spin:
        fs.davidson_only = True                 # no explicit Hamiltonian matrix
        new.fcisolver = lib.set_class(fs, (_SpinSolver, fs.__class__))
    mixin = _LongRange if is_scf else _LongRangeCI
    return lib.set_class(new, (mixin, new.__class__))


class _PotentialDIIS(lib.diis.DIIS):
    """Solve the same small constrained problem if LAPACK's eigensolver fails."""

    def extrapolate(self, nd=None):
        try:
            return super().extrapolate(nd)
        except np.linalg.LinAlgError:
            # The error Gram matrix becomes nearly rank deficient as the
            # potential converges. Use a different factorization of the
            # augmented system, retaining PySCF's absolute 1e-14 cutoff.
            n = self.get_num_vec() if nd is None else nd
            h = self._H[:n+1, :n+1]
            if not np.isfinite(h).all():
                raise
            u, values, vt = np.linalg.svd(h)
            keep = values > 1.e-14
            # The first equation imposes sum(c)=1. Skip its multiplier
            # when forming the linear combination of real potentials.
            coeff = vt[keep, 1:].T @ (u[0, keep] / values[keep])
            out = np.zeros_like(self.get_vec(0))
            for i, c in enumerate(coeff):
                out += c * np.asarray(self.get_vec(i))
            return out


class CASsrDFT:
    """Long-range CASCI/CASSCF plus short-range DFT.

    ``mc``: PySCF or ``casscf_gpu`` CASCI/CASSCF object, exact or density
    fitted, for one state, ``state_specific_(k)`` or ``state_average_(w)``.
    ``mu``: range parameter in 1/Bohr.  ``xc``: 'srLDA', 'srPBE' or 'srPBE0'.
    ``spin_density``: use E_xc[rho, m]; default for nelecas alpha != beta.  All
    states must then have S = Ms.  With False the functional depends on rho.
    ``grids``: a grid object of PySCF (GPU4PySCF for a GPU ``mc``).
    ``correlation``: 'PW92' or 'VWN5' (srLDA only), see ``ShortRangeXC``.
    ``exchange``: exact exchange of srPBE0 from the alpha and beta density
    matrices ('spin', as in ROKS) or -1/4 Tr D K[D] of the total one
    ('spinfree', Helmich-Paris et al. and ORCA).  Equal for closed shells.

    After ``run()``: ``e_tot`` (the functional), ``e_states`` (eigenvalues of
    the common linearized Hamiltonian, average ``e_tot``), ``e_states_ss``
    (functional at each state density, not variational), ``e_lr``, ``e_srh``,
    ``e_srxc``, ``dm``, ``spin_dm``, ``mo_coeff``, ``ci``, ``converged``.
    ``mc`` is the long-range CAS object in the final potentials; its raw
    ``e_tot`` is not the energy.
    """

    def __init__(self, mc, mu=.4, xc='srPBE', spin_density=None, grids=None,
                 correlation='PW92', exchange='spin'):
        if not isinstance(mc, (casci.CASCI, mc1step.CASSCF)) or isinstance(
                mc, newton_casscf.CASSCF):
            raise ValueError('a restricted CASCI or one-step CASSCF object is expected')
        if mc.mol.symmetry:
            raise ValueError('point-group symmetry is not supported')
        if hasattr(mc.mol, 'lattice_vectors'):
            raise ValueError('molecules only')
        for obj in (mc, mc._scf):
            if getattr(obj, 'with_solvent', None) is not None:
                raise ValueError('solvent models are not supported')
        if mc.mol.omega:
            raise ValueError('the CAS object must have full-range integrals')
        self.mu, self.xc = float(mu), xc
        self.functional = ShortRangeXC(xc, self.mu, correlation)
        if exchange not in ('spin', 'spinfree'):
            raise ValueError("exchange is 'spin' or 'spinfree'")
        self.exchange = exchange
        fs = mc.fcisolver
        self.is_scf = isinstance(mc, mc1step.CASSCF)
        self.averaged = isinstance(fs, addons.StateAverageFCISolver)
        if isinstance(fs, addons.StateAverageMixFCISolver):
            raise ValueError('averages over different spins are not supported')
        single = isinstance(fs, addons.StateSpecificFCISolver)
        if not self.averaged and not single and fs.nroots != 1:
            raise ValueError('several roots need state_average_ or state_specific_')
        self.weights = np.asarray(fs.weights if self.averaged else [1.], dtype=float)
        if abs(self.weights.sum() - 1) > 1e-10 or self.weights.min() < 0:
            raise ValueError('nonnegative weights with unit sum expected')
        na, nb = mc.nelecas
        if spin_density is None:
            spin_density = na != nb
        if spin_density and na < nb:
            raise ValueError('nelecas must have alpha >= beta')
        # a singlet has no spin density
        self.spin_density = bool(spin_density) and na != nb
        self.base, self.gpu = mc, _is_gpu(mc)
        self.mc = _long_range(mc, self.mu, self.is_scf, self.spin_density)
        if grids is None:
            if self.gpu:
                from gpu4pyscf.dft import gen_grid
            else:
                from pyscf.dft import gen_grid
            grids = gen_grid.Grids(mc.mol)
            grids.level = 4
            grids.verbose = 0
        self.grids = grids
        self._ni = _numint(self.functional, self.gpu)
        self.conv_tol = 1e-10           # inner energy
        self.conv_tol_grad = 1e-6       # inner orbital gradient
        self.conv_tol_v = 1e-5          # norm of the change of the potentials
        self.max_cycle = 50
        self.converged = False

    # ------------------------------------------------------ short-range part
    def _hartree_exchange(self, dm, m):
        """(E_H^sr, fraction of the exact exchange, v_c, v_s)."""
        def difference(d, i, **which):
            return (host(self.base.get_jk(self.base.mol, d, **which)[i])
                    - host(self.mc.get_jk(self.mc.mol, d, **which)[i]))

        v_c, v_s, e_x = difference(dm, 0, with_k=False), 0., 0.
        e_h = .5 * float(np.sum(v_c * dm))
        hyb = self.functional.hyb
        if hyb:
            spins = np.array([dm + m, dm - m]) / 2
            k = difference(spins, 1, with_j=False)
            e_x = -.5 * hyb * float(np.sum(k * spins))
            v_c, v_s = v_c - .5 * hyb * (k[0] + k[1]), -.5 * hyb * (k[0] - k[1])
        return e_h, e_x, v_c, v_s

    def _short_range(self, dm, m, *, split_exchange=False):
        """(E_H^sr, E_xc^sr, v_c, v_s) for total and spin AO densities."""
        e_h, e_x, v_c, v_s = self._hartree_exchange(
            dm, m if self.exchange == 'spin' else 0 * m)
        spins = np.array([dm + m, dm - m]) / 2
        if self.grids.coords is None:
            self.grids.build()
        conv = lambda x: x                                          # noqa: E731
        if self.gpu:
            import cupy as cp
            conv = cp.asarray
        args = self.base.mol, self.grids, self.xc
        if self.spin_density:
            _, e, v = self._ni.nr_uks(*args, conv(spins))
            va, vb = host(v)
            fields = e_h, e_x + float(e), v_c + .5 * (va + vb), v_s + .5 * (va - vb)
        else:
            _, e, v = self._ni.nr_rks(*args, conv(dm))
            fields = e_h, e_x + float(e), v_c + host(v), None
        return (*fields, e_x) if split_exchange else fields

    # ------------------------------------------------------------- densities
    def _list(self, ci):
        return list(ci) if self.averaged else [ci]

    def _state_dms(self, mo, ci):
        """AO total and spin densities of all states, (2, nstate, nao, nao)."""
        mc = self.mc
        fs = mc.fcisolver
        core = mo[:, :mc.ncore]
        act = mo[:, mc.ncore:mc.ncore + mc.ncas]
        if self.averaged:
            d1, d2 = fs.states_make_rdm12(ci, mc.ncas, mc.nelecas)
        else:
            d1, d2 = [[x] for x in fs.make_rdm12(ci, mc.ncas, mc.nelecas)]
        dms, ms = [], []
        for a, b in zip(d1, d2):
            dms.append(2 * core @ core.T + act @ host(a) @ act.T)
            m = _spin_dm(host(a), host(b), mc.nelecas) if self.spin_density else 0 * host(a)
            ms.append(act @ m @ act.T)
        return np.array([dms, ms])

    def _check_spin(self, ci):
        """The spin density must be that of the wave function itself, and a
        ``fix_spin_`` penalty must not have entered the energy."""
        from pyscf.fci import direct_spin1
        mc = self.mc
        cis = [host(c) for c in self._list(ci)]
        ct_mcpdft.check_spin(mc.fcisolver, cis, mc.ncas, mc.nelecas)
        for c in cis:
            if self.spin_density:
                a, b = direct_spin1.make_rdm1s(c, mc.ncas, mc.nelecas)
                m = _spin_dm(*direct_spin1.make_rdm12(c, mc.ncas, mc.nelecas), mc.nelecas)
                if abs(a - b - m).max() > 1e-5:
                    s = .5 * (mc.nelecas[0] - mc.nelecas[1])
                    raise ValueError(f'a state does not have S = Ms = {s}: use fix_spin_ or '
                                     'spin_density=False')

    def _energies(self, e_lr, dms, potential=None):
        """Functional, linearized state energies and parts from the long-range
        energies and densities of the states."""
        dm, m = np.einsum('i,sipq->spq', self.weights, dms)
        e_h, e_xc, v_c, v_s = self._short_range(dm, m)
        lin = np.einsum('ipq,pq->i', dms[0] - dm, v_c)
        if v_s is not None:
            lin += np.einsum('ipq,pq->i', dms[1] - m, v_s)
        e_lr = np.asarray(e_lr)
        return float(self.weights @ e_lr) + e_h + e_xc, e_lr + e_h + e_xc + lin, \
            (e_h, e_xc, v_c, v_s, dm, m)

    def _bare_active(self, mo):
        """Long-range active Hamiltonian without the short-range potentials."""
        mc = self.mc
        v = mc.v_c, mc.v_s
        mc.v_c, mc.v_s = np.zeros_like(mc.v_c), None
        try:
            h1, ecore = mc.h1e_for_cas(mo)
            return host(h1), float(ecore), host(mc.get_h2cas(mo))
        finally:
            mc.v_c, mc.v_s = v

    def energy(self, mo_coeff, ci):
        """The functional for given orbitals and normalized CI vectors."""
        mo, mc = host(mo_coeff), self.mc
        h1, ecore, eri = self._bare_active(mo)
        fs = mc.fcisolver
        if self.averaged:
            fs = fs.undo_state_average()
        e_lr = [ecore + float(fs.energy(h1, eri, c, mc.ncas, mc.nelecas))
                for c in self._list(ci)]
        return self._energies(e_lr, self._state_dms(mo, ci))[0]

    # ------------------------------------------------------------- iteration
    def run(self, mo_coeff=None, ci0=None):
        """Iterate the short-range potentials to self-consistency."""
        mc = self.mc
        mo = mo_coeff if mo_coeff is not None else self.base.mo_coeff
        if mo is None:
            raise ValueError('converge the mean field or supply orbitals')
        mo, ci = host(mo), ci0
        if ci0 is not None:
            dm, m = np.einsum('i,sipq->spq', self.weights, self._state_dms(mo, ci0))
        elif self.base._scf.mo_occ is None:
            raise ValueError('converge the mean field or supply orbitals and CI vectors')
        else:
            dm = host(self.base._scf.make_rdm1())
            dm, m = (dm, 0 * dm) if dm.ndim == 2 else (dm[0] + dm[1], dm[0] - dm[1])
            m = m * self.spin_density
        v_c, v_s = self._short_range(dm, m)[2:]
        diis = _PotentialDIIS()
        diis.space, diis.verbose = 8, 0
        self.history, self.converged, err = [], False, 1.
        for cycle in range(self.max_cycle):
            mc.v_c, mc.v_s = v_c, v_s
            if self.is_scf:
                mc.conv_tol = max(self.conv_tol, min(1e-6, 1e-2 * err ** 2))
                mc.conv_tol_grad = max(self.conv_tol_grad, min(1e-3, .03 * err))
            mc.kernel(mo, ci)
            if self.is_scf:
                mo = host(mc.mo_coeff)
            ci = mc.ci
            self._check_spin(ci)
            inner = bool(mc.converged) and (not self.is_scf
                                            or mc.conv_tol_grad <= self.conv_tol_grad
                                            or err < self.conv_tol_v)
            e_lin = np.atleast_1d(np.asarray(mc.e_states if self.averaged else mc.e_tot,
                                             dtype=float))
            dms = self._state_dms(mo, ci)
            e_lr = e_lin - np.einsum('ipq,pq->i', dms[0], v_c)
            if v_s is not None:
                e_lr -= np.einsum('ipq,pq->i', dms[1], v_s)
            e_tot, e_states, parts = self._energies(e_lr, dms)
            old = np.array([v_c] if v_s is None else [v_c, v_s])
            new = np.array([parts[2]] if v_s is None else parts[2:4])
            err = float(np.linalg.norm(new - old))
            self.history.append((e_tot, err))
            if err < self.conv_tol_v and inner:
                self.converged = True
                break
            v = diis.update(new, xerr=new - old)
            v_c, v_s = v[0], (None if v_s is None else v[1])
        else:
            warnings.warn('short-range potentials not converged')
        self.e_tot, self.e_states, self.e_lr_states = e_tot, e_states, e_lr
        self.e_lr = float(self.weights @ e_lr)
        self.e_srh, self.e_srxc, mc.v_c, mc.v_s, self.dm, self.spin_dm = parts
        self.mo_coeff, self.ci = mo, ci
        self.e_states_ss = np.array([
            e + sum(self._short_range(d, s)[:2]) for e, d, s in zip(e_lr, *dms)])
        return self

    # --------------------------------------------- on-top functionals (sr-ct)
    def translated(self, complex_translation=True, linearized=True):
        """Energies with E_xc^sr[rho, Pi], the (complex-)translated form of
        ``xc`` with the on-top pair density Pi, for the converged orbitals and
        states (sr-ctLDA, sr-ctPBE, sr-ctPBE0; not variational).

        ``e_states_ss``: from the density matrices of every state.
        ``e_states``, ``ci``: eigenstates of the functional linearized about the
        averaged densities (CI-sr-ctPBE), None without ``linearized`` and for a
        state-specific solver.  The exact exchange is the spin-free one.
        """
        if not self.converged:
            raise ValueError('converge the calculation first')
        mc, mo, f = self.mc, self.mo_coeff, self.functional
        fs = mc.fcisolver
        if self.averaged:
            d1, d2 = fs.states_make_rdm12(self.ci, mc.ncas, mc.nelecas)
        else:
            d1, d2 = [[x] for x in fs.make_rdm12(self.ci, mc.ncas, mc.nelecas)]
        d1, d2 = (np.array([host(x) for x in d]) for d in (d1, d2))
        core, act = mo[:, :mc.ncore], mo[:, mc.ncore:mc.ncore + mc.ncas]
        args = (self.grids, 'LDA' if f.xctype == 'LDA' else 'PBE', complex_translation,
                self.mu, f.correlation, 1 - f.hyb)
        ct_mcpdft._grids(self.base, self.grids)

        def parts(a, b, potential=False):
            dm = 2 * core @ core.T + act @ a @ act.T
            e_h, e_x, v, _ = self._hartree_exchange(dm, 0 * dm)
            out = ct_mcpdft.on_top_xc(self.base, mo, a, b, *args, potential=potential)
            total = out[0] if potential else out
            e = e_h + e_x + (1 - f.hyb) * total[0] + total[1]
            return (e, act.T @ v @ act + out[1], out[2]) if potential else e

        result = {'e_states_ss': np.array([e + parts(a, b) for e, a, b in zip(
            self.e_lr_states, d1, d2)]), 'e_states': None, 'ci': None}
        if linearized and not isinstance(fs, addons.StateSpecificFCISolver):
            a, b = (np.einsum('i,i...->...', self.weights, d) for d in (d1, d2))
            e, u, w = parts(a, b, True)
            h1, ecore, eri = self._bare_active(mo)
            result['e_states'], result['ci'] = ct_mcpdft.solve_linearized(
                self.base, h1 + u, ao2mo.restore(1, eri, mc.ncas) + w,
                ecore + e - np.sum(u * a) - .5 * np.sum(w * b), len(d1))
        return result

    # ----------------------------------------------------------- diagnostics
    def gradient(self, mo_coeff=None, ci=None):
        """Gradient of the functional at (mo, ci) with the potentials of that
        point: ``orbital`` dE/dkappa for the nonredundant rotations
        mo.exp(kappa) of PySCF (None for CASCI), ``ci`` the projected
        2 w_I (H - E_I) c_I of every state."""
        mo = self.mo_coeff if mo_coeff is None else host(mo_coeff)
        ci = self.ci if ci is None else ci
        return self._gradient_data(mo, ci)[0]

    def _gradient_data(self, mo, ci):
        """Stationarity residuals, potentials and CI Rayleigh quotients at one point."""
        mc, fs = self.mc, self.mc.fcisolver
        saved = mc.v_c, mc.v_s
        dm, m = np.einsum('i,sipq->spq', self.weights, self._state_dms(mo, ci))
        fields = self._short_range(dm, m, split_exchange=True)
        mc.v_c, mc.v_s = fields[2:4]
        try:
            g_orb = None
            if self.is_scf:
                d1, d2 = fs.make_rdm12(ci, mc.ncas, mc.nelecas)
                g_orb = 2 * host(mc.gen_g_hop(mo, 1, d1, d2, mc.ao2mo(mo))[0])
            h1, ecore = mc.h1e_for_cas(mo)
            h1, eri = host(h1), host(mc.get_h2cas(mo))
            h2 = fs.absorb_h1e(h1, eri, mc.ncas, mc.nelecas, .5)
            hci = [mc._with_spin(mo, fs.contract_2e, h2, c, mc.ncas, mc.nelecas)
                   for c in self._list(ci)]
        finally:
            mc.v_c, mc.v_s = saved
        g_ci, linear = [], []
        for w, c, hc in zip(self.weights, self._list(ci), hci):
            hc = host(hc).reshape(c.shape)
            eig = np.vdot(c, hc)
            g_ci.append(2 * w * (hc - eig * c))
            linear.append(ecore + eig)
        return {'orbital': g_orb, 'ci': g_ci}, fields, np.asarray(linear)

    def nuc_grad_method(self):
        """Analytic nuclear gradients of the variational CASSCF functional."""
        from .cas_srdft_grad import Gradients
        return Gradients(self)

    def dip_moment(self):
        """Dipole (a.u.) of the averaged density: -dE/dF."""
        mol = self.base.mol
        with mol.with_common_orig((0, 0, 0)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        return mol.atom_charges() @ mol.atom_coords() - np.einsum('xpq,qp->x', r, self.dm)
