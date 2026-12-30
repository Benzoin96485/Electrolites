"""Variational continuum solvation for CASCI and CASSCF (docs/M3_CAS_CPCM.md).

The free energy is ``E = E_vac[C, c] + G[D]`` with the polarization energy
``G = 1/2 phi.q`` counted once.  ``D`` is the density of the selected state
or the state average.  Orbitals and CI coefficients are stationary for this
same functional.  The cavity and the PCM matrices are those of PySCF or, for
the drivers of ``casscf_gpu``, of GPU4PySCF.

    sol = cas_pcm.SolvatedCAS(mcscf.CASSCF(mf, 4, 4), mf.with_solvent).run()
    sol.e_tot, sol.nevpt2()['e_tot'], sol.vertical(1)['excitation']
"""
import warnings

import numpy as np

from pyscf import lib
from pyscf.mcscf import addons, mc1step

from electrolites._population import host

_METHODS = ('C-PCM', 'CPCM', 'COSMO', 'IEF-PCM', 'IEFPCM', 'SS(V)PE')


def _is_gpu(obj):
    return type(obj).__module__.startswith('gpu4pyscf')


def _build_pcm(mol, source, gpu, eps):
    """A new PCM object with the settings of ``source`` and dielectric eps."""
    from pyscf.data import radii
    from pyscf.solvent import pcm as cpu_pcm
    if gpu:
        from gpu4pyscf.solvent import pcm
    else:
        pcm = cpu_pcm
    new = pcm.PCM(mol)
    if source is not None:
        for key in ('method', 'lebedev_order', 'surface_discretization_method'):
            setattr(new, key, getattr(source, key))
        table = source.radii_table
        if table is None:
            # GPU4PySCF adds r_probe in bohr, PySCF in Angstrom
            unit = 1. if _is_gpu(source) else radii.BOHR
            table = source.vdw_scale * cpu_pcm.modified_Bondi + source.r_probe / unit
        new.radii_table = host(table)
    new.eps = eps
    new.verbose = 0
    new.build()
    return new


class ReactionField:
    """Quadratic free energy ``G = 1/2 phi.Q.phi + slow.phi + const`` of the
    solute potential ``phi`` (nuclei plus electrons) on the cavity surface.

    Equilibrium: Q of the static dielectric, no slow charges.  With
    ``slow_phi``, the potential of a reference state, the orientational
    charges ``(Q_static - Q_optical).slow_phi`` stay fixed and only the
    electronic part (``eps_optical``) follows the solute.  ``eps_optical = 1``
    is a completely frozen reaction field.
    """

    def __init__(self, mol, solvent=None, gpu=False, eps_optical=None, slow_phi=None,
                 static=None):
        if solvent is not None:
            name = type(solvent).__name__
            if name != 'PCM' or solvent.method.upper() not in _METHODS:
                raise ValueError(f'PCM solvent ({", ".join(_METHODS)}) expected, not {name} '
                                 f'{getattr(solvent, "method", "")}')
        eps = 78.3553 if solvent is None else solvent.eps
        if not eps >= 1:
            raise ValueError('the dielectric constant must be at least 1')
        if (eps_optical is None) != (slow_phi is None):
            raise ValueError('nonequilibrium solvation needs eps_optical and a reference state')
        self.mol, self.solvent, self.gpu, self.eps = mol, solvent, gpu, eps
        self.eps_optical = eps_optical
        self.static = static or _build_pcm(mol, solvent, gpu, eps)
        self.dynamic, self.slow, self.const = self.static, 0., 0.
        if slow_phi is not None:
            if not 1 <= eps_optical <= eps:
                raise ValueError('eps_optical must lie between 1 and the static dielectric')
            self.dynamic = _build_pcm(mol, solvent, gpu, eps_optical)
            self.slow = (self._apply(self.static, slow_phi)
                         - self._apply(self.dynamic, slow_phi))
            self.const = -.5 * float(self.slow @ slow_phi)
        self.phi_nuc = host(self.static.v_grids_n)

    def _apply(self, pcm, phi):
        """Symmetrized apparent surface charges, as PySCF."""
        if self.gpu:
            import cupy as cp
            phi = cp.asarray(phi)
            q = pcm.left_solve_K(pcm.left_multiply_R(phi))
            qt = pcm.left_multiply_R(pcm.left_solve_K(phi, K_transpose=True),
                                     R_transpose=True)
            return host(q + qt) * .5
        k, r = pcm._intermediates['K'], pcm._intermediates['R']
        q = np.linalg.solve(k, r @ phi)
        return .5 * (q + r.T @ np.linalg.solve(k.T, phi))

    def nonequilibrium(self, phi, eps_optical):
        """The same cavity with the slow charges of the potential ``phi``."""
        return ReactionField(self.mol, self.solvent, self.gpu, eps_optical, phi, self.static)

    def potential(self, dms):
        """Total solute potential on the surface for a stack of densities."""
        dms = np.asarray(dms)
        single = dms.ndim == 2
        dms = dms.reshape(-1, *dms.shape[-2:])
        if self.gpu:
            import cupy as cp
            dms = cp.asarray(dms)
        phi = self.phi_nuc - host(self.static._get_v(dms)).reshape(len(dms), -1)
        return phi[0] if single else phi

    def charges(self, phi):
        """dG/dphi."""
        return self._apply(self.dynamic, phi) + self.slow

    def energy(self, phi):
        """G(phi)."""
        fast = self._apply(self.dynamic, phi)
        return float(.5 * fast @ phi + np.sum(self.slow * phi) + self.const)

    def operator(self, charges):
        """AO matrix of the electron interaction with the surface charges."""
        q = np.asarray(charges)[None]
        if self.gpu:
            import cupy as cp
            q = cp.asarray(q)
        v = host(self.static._get_vmat(q))[0]
        return .5 * (v + v.T)


class _InField:
    """PySCF CAS object whose core Hamiltonian contains the reaction field."""
    __name_mixin__ = 'InField'
    _keys = {'v_field'}

    def get_hcore(self, mol=None):
        return host(super().get_hcore(mol)) + self.v_field


def _in_field(mc, v):
    new = mc.copy()
    new.v_field = v
    return lib.set_class(new, (_InField, mc.__class__))


def _strip(obj):
    """(object without its solvent model, that model or None)"""
    solvent = getattr(obj, 'with_solvent', None)
    if solvent is None:
        return obj, None
    obj = obj.undo_solvent()
    if getattr(obj, 'with_solvent', None) is not None:
        raise ValueError('attach the solvent through SolvatedCAS, not before state averaging')
    return obj, solvent


def _accurate(solver):
    """A copy with a tight Davidson residual: densities are linear in it."""
    solver = solver.copy()
    if isinstance(solver, addons.StateAverageMixFCISolver):
        if getattr(getattr(solver, 'mol', None), 'symmetry', False):
            solver.fcisolvers = [_accurate(s) for s in solver.fcisolvers]
        return solver
    solver.conv_tol = min(solver.conv_tol, 1e-12)
    solver.conv_tol_residual = 1e-8
    solver.lindep = min(solver.lindep, 1e-20)
    return solver


class SolvatedCAS:
    """CASCI or CASSCF in a polarizable continuum.

    ``mc`` is a PySCF or ``casscf_gpu`` CASCI/CASSCF object.  ``solvent`` is
    a PCM object that supplies the settings (default: that of ``mc`` or of its
    mean field, else C-PCM water).  The reaction field belongs to

    * the state average, for ``mc.state_average_()``;
    * the only state, for one root or CASSCF ``state_specific_(k)``;
    * root ``state``, or the average with ``weights``, for a CASCI with
      several roots.

    ``slow_dm`` and ``eps_optical`` select nonequilibrium solvation with the
    slow charges of the AO density ``slow_dm``.

    Finite D2h subgroups support equilibrium C-PCM with symmetry-adapted
    orbitals and CI roots. The cavity is built in the symmetry frame. See
    docs/M3_CAS_CPCM_SYMMETRY.md for the domain and the diagnostics.

    After ``run()``: ``e_tot`` (the functional), ``e_states``, ``e_pol``,
    ``charges``, ``dm``, ``converged`` and ``mc``, a CAS object that carries the
    converged reaction field in its core Hamiltonian.  ``mc.e_tot`` has the
    interaction counted twice; use the energies of this object.
    """

    def __init__(self, mc, solvent=None, state=0, weights=None, slow_dm=None, eps_optical=None):
        mc, own = _strip(mc)
        mc = mc.copy()
        mc.fcisolver = mc.fcisolver.copy()
        mc._scf, scf_solvent = _strip(mc._scf)
        if solvent is None:
            solvent = own if own is not None else scf_solvent
        self.symmetry = bool(mc.mol.symmetry and mc.mol.groupname != 'C1')
        self.is_scf = isinstance(mc, mc1step.CASSCF)
        self.averaged = isinstance(mc.fcisolver, addons.StateAverageFCISolver)
        self.mixed = isinstance(mc.fcisolver, addons.StateAverageMixFCISolver)
        # a state-specific solver computes several roots but returns one
        single = isinstance(mc.fcisolver, addons.StateSpecificFCISolver)
        nroots = 1 if single else mc.fcisolver.nroots
        if self.averaged or self.mixed:
            if state or weights is not None:
                raise ValueError('a state average uses its own weights for the reaction field; '
                                 'a single-state field would not be variational')
            weights = mc.fcisolver.weights
        elif nroots == 1:
            if state or weights is not None:
                raise ValueError('state and weights need a CASCI with several roots')
            weights = [1.]
        elif self.is_scf:
            raise ValueError('CASSCF with several roots needs state_average_ or state_specific_')
        elif weights is None:
            if not 0 <= state < nroots:
                raise ValueError('state outside the computed roots')
            weights = np.eye(nroots)[state]
        elif state:
            raise ValueError('give state or weights, not both')
        self.weights = np.asarray(weights, dtype=float)
        if (self.weights.shape != (nroots,) or not np.isfinite(self.weights).all()
                or abs(self.weights.sum() - 1) > 1e-10 or self.weights.min() < 0):
            raise ValueError('one nonnegative weight per root with unit sum expected')
        self.base = mc
        self.gpu = any(c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)
        if self.symmetry:
            from ._cas_pcm_symmetry import SymmetricField
            if slow_dm is not None or eps_optical is not None:
                raise ValueError('point-group symmetry supports equilibrium C-PCM only')
            self.field = SymmetricField(mc, solvent, self.gpu)
        else:
            self.field = ReactionField(mc.mol, solvent, self.gpu)
        if slow_dm is not None:
            self.field = self.field.nonequilibrium(
                self.field.potential(host(slow_dm)),
                1.78 if eps_optical is None else eps_optical)
        elif eps_optical is not None:
            raise ValueError('eps_optical needs slow_dm')
        self.conv_tol = 1e-9            # inner energy
        self.conv_tol_grad = 1e-5       # inner orbital gradient
        self.conv_tol_charge = 1e-5     # sum |q_out - q_in|
        self.max_cycle = 50
        self.converged = False
        self.mc = None

    # ------------------------------------------------------------ densities
    def _core_dm(self, mo):
        c = mo[:, :self.base.ncore]
        return 2 * c @ c.T

    def _state_dms(self, mo, cis):
        """AO densities of all states."""
        mc = self.base
        act = mo[:, mc.ncore:mc.ncore + mc.ncas]
        fs = mc.fcisolver
        if self.averaged or self.mixed:
            dm1 = fs.states_make_rdm1(cis, mc.ncas, mc.nelecas)
        else:
            dm1 = [fs.make_rdm1(c, mc.ncas, mc.nelecas) for c in cis]
        core = self._core_dm(mo)
        return np.array([core + act @ host(d) @ act.T for d in dm1])

    def _wrap(self, ci):
        """CI vectors in the form the FCI solver uses, and as a list."""
        several = self.averaged or self.mixed or len(self.weights) > 1
        if several:
            return list(ci), list(ci)
        c = ci[0] if isinstance(ci, (list, tuple)) else ci
        return c, [c]

    # --------------------------------------------------------- active space
    def _active_hamiltonian(self, mo):
        """Vacuum active-space Hamiltonian (h1, eri, core energy)."""
        h1, ecore = self.base.h1e_for_cas(mo)
        return host(h1), host(self.base.get_h2cas(mo)), float(ecore)

    def _ci(self, ham, mo, field, q, ci0, solver):
        """Energies in the external field of q and CI vectors, fixed orbitals."""
        mc = self.base
        h1, eri, ecore = ham
        v = field.operator(q)
        act = mo[:, mc.ncore:mc.ncore + mc.ncas]
        ecore = ecore + np.sum(v * self._core_dm(mo))
        vectors = ci0 if isinstance(ci0, (list, tuple)) else [ci0]
        if ci0 is not None and max(np.size(c) for c in vectors) <= getattr(
                solver, 'pspace_size', 0):
            ci0 = None      # exact diagonalization
        h1 = h1 + act.T @ v @ act
        e, ci = solver.kernel(h1, eri, mc.ncas, mc.nelecas, ci0=ci0,
                              ecore=ecore)
        if isinstance(solver, (addons.StateAverageFCISolver,
                               addons.StateAverageMixFCISolver)):
            e = solver.e_states
        e = np.atleast_1d(np.asarray(e, dtype=float))
        if self.symmetry and not all(np.all(s.converged) for s in
                                     getattr(solver, 'fcisolvers', [solver])):
            self.field.check_ci_residual(h1, eri, e-ecore, self._wrap(ci)[1])
        return e, ci

    def energy(self, mo, ci):
        """The functional and the state energies for given orbitals and CI."""
        _, cis = self._wrap(ci)
        if self.symmetry:
            mo = self.field.diagnostic_point(self.base, mo, cis)
        h1, eri, ecore = self._active_hamiltonian(mo)
        fs, mc = self.base.fcisolver, self.base
        if self.mixed:
            raise NotImplementedError('energy() with mixed-spin averaging')
        if self.averaged:
            fs = fs.undo_state_average()
        e_vac = np.array([ecore + float(fs.energy(h1, eri, c, mc.ncas, mc.nelecas))
                          for c in cis])
        return self._free_energy(e_vac, self.field.potential(self._state_dms(mo, cis)))[:2]

    def _free_energy(self, e_vac, phi):
        """(functional, state energies, G, charges) from vacuum energies and
        potentials of the states.  E_I = E_vac,I + G[D] + q.(phi_I - phi)."""
        ref = self.weights @ phi
        q, g = self.field.charges(ref), self.field.energy(ref)
        e = e_vac + g + (phi - ref) @ q
        return float(self.weights @ e), e, g, q

    # ------------------------------------------------------------- iteration
    def _guess(self, mo, ci0):
        if ci0 is not None:
            return self.weights @ self.field.potential(self._state_dms(mo, self._wrap(ci0)[1]))
        occ = self.base._scf.mo_occ
        if occ is None:
            return self.field.phi_nuc
        dm = host(self.base._scf.make_rdm1())
        return self.field.potential(dm if dm.ndim == 2 else dm[0] + dm[1])

    def run(self, mo_coeff=None, ci0=None):
        """Iterate the reaction field to self-consistency."""
        base = self.base
        mo = mo_coeff if mo_coeff is not None else base.mo_coeff
        if mo is None:
            raise ValueError('converge the mean field or supply orbitals')
        mo, ci = host(mo), ci0
        if self.symmetry:
            self.converged = False
            self.mc = None
            self.labels = None
            mo = self.field.prepare(base, mo, None if ci0 is None else self._wrap(ci0)[1])
        q = self.field.charges(self._guess(mo, ci0))
        diis = lib.diis.DIIS()
        diis.verbose = 0
        ham = None if self.is_scf else self._active_hamiltonian(mo)
        solver = _accurate(base.fcisolver)
        self.history, self.converged, inner = [], False, True
        for cycle in range(self.max_cycle):
            if self.is_scf:
                mc = _in_field(base, self.field.operator(q))
                mc.conv_tol = min(mc.conv_tol, self.conv_tol)
                mc.conv_tol_grad = min(mc.conv_tol_grad or 1., self.conv_tol_grad)
                mc.kernel(mo, ci)
                mo, ci, inner = host(mc.mo_coeff), mc.ci, bool(mc.converged)
                if self.symmetry:
                    mo = self.field.check_orbitals(mc, mo)
                e_lin = mc.e_states if self.averaged or self.mixed else mc.e_tot
                e_lin = np.atleast_1d(np.asarray(e_lin, dtype=float))
            else:
                old = ci
                e_lin, ci = self._ci(ham, mo, self.field, q, ci, solver)
                if old is not None:
                    e_lin, ci = self._follow(old, e_lin, ci)
            if self.symmetry:
                self.labels = self.field.labels(base, self._wrap(ci)[1])
            phi = self.field.potential(self._state_dms(mo, self._wrap(ci)[1]))
            if len(phi) != len(self.weights):
                raise ValueError('fewer CI roots than requested')
            e_vac = e_lin - (phi - self.field.phi_nuc) @ q
            e_tot, e_states, g, q_out = self._free_energy(e_vac, phi)
            err = float(abs(q_out - q).sum())
            self.history.append((e_tot, err))
            if err < self.conv_tol_charge and inner:
                self.converged = True
                break
            # the plain iteration contracts; near the end extrapolation only
            # amplifies the residual of the inner optimization
            q = diis.update(q_out, xerr=q_out - q) if err > 1e-3 else q_out
        else:
            warnings.warn('CAS reaction field not converged')
        self.e_tot, self.e_states, self.e_vac_states, self.e_pol = e_tot, e_states, e_vac, g
        self.charges, self.phi_states, self.phi = q_out, phi, self.weights @ phi
        self.mo_coeff, self.ci = mo, ci
        self.dm = np.einsum('i,ipq->pq', self.weights,
                            self._state_dms(mo, self._wrap(ci)[1]))
        self.mc = _in_field(base, self.field.operator(q_out))
        self.mc.mo_coeff, self.mc.ci, self.mc.converged = mo, ci, self.converged
        self.mc.mo_energy = mc.mo_energy if self.is_scf else None
        if self.symmetry:
            for label, energy in zip(self.labels, e_states):
                label['energy'] = float(energy)
            linear = e_vac + (phi-self.field.phi_nuc) @ q_out
            if self.averaged or self.mixed:
                self.mc.fcisolver.e_states = linear.tolist()
                self.mc.e_tot = float(self.weights @ linear)
            else:
                self.mc.e_tot = float(linear[0]) if len(linear) == 1 else linear
        return self

    def _follow(self, old, e, ci):
        """Keep the order of the CASCI roots of the previous cycle."""
        if self.averaged or self.mixed or len(self.weights) == 1:
            return e, ci
        s = np.array([[abs(np.vdot(a, b)) for b in ci] for a in old])
        from scipy.optimize import linear_sum_assignment
        order = linear_sum_assignment(-s)[1]
        if self.symmetry:
            norm = np.array([np.linalg.norm(c) for c in old])
            selected = s[np.arange(len(order)), order] / norm
            if np.any(selected[self.weights > 0.] <= np.sqrt(.5)+1.e-10):
                raise ValueError('ambiguous CASCI root tracking in this symmetry block')
        return e[order], [ci[i] for i in order]

    # ---------------------------------------------------------- diagnostics
    def gradient(self, mo=None, ci=None):
        """Gradient of the functional at (mo, ci), in the field of that point.

        ``orbital``: dE/dkappa for the nonredundant rotations mo.exp(kappa)
        of PySCF (CASSCF only, else None).  ``ci``: 2 w_I (H - E_I) c_I for
        every state, for normalized vectors.
        """
        if self.mixed:
            raise NotImplementedError('gradient() with mixed-spin averaging')
        mo = self.mo_coeff if mo is None else mo
        wrapped, cis = self._wrap(self.ci if ci is None else ci)
        mc, fs = self.base, self.base.fcisolver
        if self.symmetry:
            mo = self.field.diagnostic_point(mc, mo, cis)
        phi = self.weights @ self.field.potential(self._state_dms(mo, cis))
        mc = _in_field(mc, self.field.operator(self.field.charges(phi)))
        g_orb = None
        if self.is_scf:
            if self.symmetry:
                mc.mo_coeff = mo
            d1, d2 = fs.make_rdm12(wrapped, mc.ncas, mc.nelecas)
            g_orb = 2 * host(mc.gen_g_hop(mo, 1, d1, d2, mc.ao2mo(mo))[0])
        h1, _ = mc.h1e_for_cas(mo)
        h2 = fs.absorb_h1e(host(h1), host(mc.get_h2cas(mo)), mc.ncas, mc.nelecas, .5)
        g_ci = []
        for w, c in zip(self.weights, cis):
            hc = host(fs.contract_2e(h2, c, mc.ncas, mc.nelecas)).reshape(c.shape)
            g_ci.append(2 * w * (hc - np.vdot(c, hc) * c))
        return {'orbital': g_orb, 'ci': g_ci}

    def dip_moment(self):
        """Dipole (a.u.) of the reaction-field density: -dE/dF."""
        mol = self.base.mol
        nuc = mol.atom_charges() @ mol.atom_coords()
        with mol.with_common_orig((0, 0, 0)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        return nuc - np.einsum('xpq,qp->x', r, self.dm)

    # --------------------------------------------------------------- NEVPT2
    def _single_reference(self, ci, q):
        """One CAS state in the fixed field of the charges q."""
        if self.mixed:
            raise NotImplementedError('NEVPT2 with mixed-spin averaging')
        mc = self.base
        if self.averaged:
            mc = mc.undo_state_average()
        fs = mc.fcisolver
        if isinstance(fs, addons.StateSpecificFCISolver):
            fs = fs.undo_state_specific()
        mc = _in_field(mc, self.field.operator(q))
        mc.fcisolver = fs.copy()
        mc.fcisolver.nroots = 1
        mc.mo_coeff, mc.ci = self.mo_coeff.copy(), np.array(ci)
        return mc

    def _nevpt2(self, ci, q):
        mc = self._single_reference(ci, q)
        if self.gpu:
            from electrolites.nevpt2_gpu import NEVPT
        else:
            from pyscf.mrpt.nevpt2 import NEVPT
        # Canonical core and virtual orbitals only.  The default natural
        # active orbitals of PySCF mix an active orbital with occupation 2 or 0
        # into the core or virtual space, which changes the partition.
        mc.mo_coeff, _, mc.mo_energy = mc.canonicalize(mc.mo_coeff, ci=mc.ci,
                                                       cas_natorb=False)
        pt = NEVPT(mc)
        pt.canonicalized = True
        return float(pt.kernel())

    def nevpt2(self, root=0):
        """SC-NEVPT2 of a state in the frozen reaction field of the CAS
        density (perturbation to energy, PTE)."""
        self._check()
        cis = self._wrap(self.ci)[1]
        if not 0 <= root < len(cis):
            raise ValueError('root outside the computed states')
        e2 = self._nevpt2(cis[root], self.charges)
        return {'e_ref': float(self.e_states[root]), 'e_corr': e2,
                'e_tot': float(self.e_states[root]) + e2,
                'scheme': 'PTE: SC-NEVPT2 in the frozen CAS reaction field'}

    def _check(self):
        if not self.converged:
            raise ValueError('converge run() first')

    # -------------------------------------------------- vertical excitation
    def vertical(self, root, eps_optical=1.78, equilibrium=False, nevpt2=False):
        """State-specific vertical excitation to CI root ``root`` on the
        orbitals of this calculation.

        The reference is the state that owns the reaction field.  Roots are
        numbered in the frozen field of the reference and followed by overlap.
        Energies: ``frozen`` keeps all charges, ``corrected`` adds the fast
        response to the frozen-field density, ``excitation`` iterates field and
        CI vector to self-consistency.  With ``equilibrium`` the whole solvent
        relaxes.
        """
        self._check()
        if self.symmetry:
            raise NotImplementedError('vertical() requires a calculation without point-group symmetry')
        if np.count_nonzero(self.weights) != 1:
            raise ValueError('vertical() needs a reaction field of one reference state')
        if self.field.eps_optical is not None:
            raise ValueError('vertical() needs a reference in equilibrium with the solvent')
        if root < 1:
            raise ValueError('root counts from 1 above the lowest state in the reference field')
        k0 = int(np.argmax(self.weights))
        e0, ci_ref = float(self.e_states[k0]), self._wrap(self.ci)[1][k0]
        fs = self.base.fcisolver
        if self.averaged:
            fs = fs.undo_state_average()
        if isinstance(fs, addons.StateSpecificFCISolver):
            fs = fs.undo_state_specific()
        fs = _accurate(fs)
        fs.nroots = nroots = root + 1
        optical = self.field.eps if equilibrium else eps_optical
        final = self.field.nonequilibrium(self.phi, optical)
        ham, mo = self._active_hamiltonian(self.mo_coeff), self.mo_coeff

        mc, act = self.base, mo[:, self.base.ncore:self.base.ncore + self.base.ncas]
        core = self._core_dm(mo)

        def potential(c):
            d = host(fs.make_rdm1(c, mc.ncas, mc.nelecas))
            return final.potential(core + act @ d @ act.T)

        def solve(q, ci0):
            e, cis = self._ci(ham, mo, final, q, ci0, fs)
            if len(e) < nroots:
                raise ValueError('fewer CI roots than requested')
            return e, cis

        q = self.charges
        e, cis = solve(q, None)
        c = cis[root]
        if abs(np.vdot(c, ci_ref)) > .5:
            raise ValueError('the selected root is the reference state')
        start, diis, done = c, lib.diis.DIIS(), False
        diis.verbose = 0
        e_lin, frozen, corrected = e[root], None, None
        for cycle in range(self.max_cycle):
            phi = potential(c)
            e_vac = e_lin - (phi - final.phi_nuc) @ q
            e_state = e_vac + final.energy(phi)
            if cycle == 0:
                frozen = e_vac + self.field.energy(self.phi) + self.charges @ (phi - self.phi)
                corrected = e_state
            q_out = final.charges(phi)
            if abs(q_out - q).sum() < self.conv_tol_charge:
                done = True
                break
            err = abs(q_out - q).sum()
            q = diis.update(q_out, xerr=q_out - q) if err > 1e-3 else q_out
            e, cis = solve(q, cis)
            s = [abs(np.vdot(c, x)) for x in cis]
            i = int(np.argmax(s))
            c, e_lin = cis[i], e[i]
        else:
            warnings.warn('state-specific reaction field not converged')
        r = {'scheme': 'equilibrium' if equilibrium else 'nonequilibrium',
             'eps_optical': None if equilibrium else eps_optical, 'converged': done,
             'e_ref': e0, 'e_tot': float(e_state), 'frozen': float(frozen - e0),
             'corrected': float(corrected - e0), 'excitation': float(e_state - e0),
             'overlap_start': float(abs(np.vdot(start, c))),
             'overlap_reference': float(abs(np.vdot(ci_ref, c))),
             'ci': c, 'charges': q_out, 'phi': phi, 'field': final}
        if nevpt2:
            r['e_corr'] = self._nevpt2(c, q_out)
            r['e_corr_ref'] = self._nevpt2(ci_ref, self.charges)
            r['excitation_nevpt2'] = r['excitation'] + r['e_corr'] - r['e_corr_ref']
        return r


def mp2_pte(mf, frozen=None):
    """MP2 on a converged RHF or UHF with PCM, reaction field frozen (PTE)."""
    from pyscf import mp
    if getattr(mf, 'with_solvent', None) is None or type(mf.with_solvent).__name__ != 'PCM':
        raise ValueError('an SCF with a PCM solvent is needed')
    if hasattr(mf, 'xc') or not (mf.istype('RHF') or mf.istype('UHF')) or mf.istype('ROHF'):
        raise ValueError('RHF or UHF reference expected')
    if _is_gpu(mf):
        raise ValueError('CPU mean field expected')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    e2 = float(mp.MP2(mf, frozen=frozen).kernel()[0])
    return {'e_ref': float(mf.e_tot), 'e_corr': e2, 'e_tot': float(mf.e_tot) + e2,
            'scheme': 'PTE: MP2 with the frozen SCF reaction field'}
