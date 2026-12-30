"""SC and FIC NEVPT2 on a spin-adapted matrix product state.

The active one- through four-particle densities and the transition from a
fitted Hamiltonian action replace the determinant-vector contractions.
Keep the active basis fixed, including for a state-average reference.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from electrolites import dmrg
from electrolites._population import host
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2

__all__ = ['DMRGNEVPT2', 'DMRGQDNEVPT2']


@dataclass(frozen=True)
class ActionCheck:
    """Squared norms are in hartree squared. The last digits can be roundoff."""
    dimension: int
    variance: float
    fit_error_squared: float
    roundoff: float
    projection_error: float


def _contract(spec, *terms):
    return np.einsum(spec, *terms, optimize=True)


def _left_products(h, g, products):
    """H = f_pq E_pq + g_pqrs E_pq E_rs / 2, in chemists' notation."""
    d1, d2, d3, d4 = products
    f = h - .5*np.einsum('pjjq->pq', g)
    eh = float(np.sum(f*d1) + .5*np.sum(g*d2))
    he = _contract('pq,pqab->ab', f, d2) + .5*_contract('pqrs,pqrsab->ab', g, d3)
    hee = _contract('pq,pqabcd->abcd', f, d3) + .5*_contract('pqrs,pqrsabcd->abcd', g, d4)
    variance = float(np.sum(f*he) + .5*np.sum(g*hee) - eh**2)
    return f, eh, he, hee, variance


def _fit(solver, ci, h, g, products, left, dim, tol):
    """Obtain <(H-E+1)psi|E E E|psi> with an independent norm check.

    A unit shift keeps the fitted vector well conditioned at an exact root.
    Block2 optimizes a *separate* MPS. Its left action has to agree with
    the known projections through two generators and the 4-RDM variance.
    """
    f, eh, he, hee, variance = left
    d1, d2 = products[:2]
    # Loss of precision when evaluating <H^2> - <H>^2.
    scale = 1 + eh**2 + np.sum(abs(f*he)) + .5*np.sum(abs(g*hee))
    floor = float(64 * np.finfo(float).eps * scale)
    if variance < -floor:
        raise ArithmeticError('negative active Hamiltonian variance')
    n = ci.norb
    orders = list(range(1, min(3, sum(ci.nelec))+1))
    settings = dict(action='hamiltonian', left=[ci.tag], right=[ci.tag], orders=orders,
                    dim=dim, seed=int(solver.seed), iprint=0)
    batch = ci._batch
    fit = dmrg._operate(solver, batch.space, solver.max_memory, settings, [(batch, ci.tag)],
                        (h, g, 1.-eh))
    loss = float(fit['norm'] + (1.+variance) - 2.*fit['action'])
    dm = [fit[f'd{k}'] if k in orders else np.zeros((n,)*(2*k)) for k in range(1, 4)]
    dmrg._products(dm)
    error = float(max(abs(fit['overlap']-1),
                      np.max(abs(dm[0].T - d1 - (he - eh*d1))),
                      np.max(abs(dm[1] - d2 - (hee - eh*d2)))))
    if loss < -floor or loss > tol**2 + floor or error > tol:
        raise ArithmeticError(f'inaccurate DMRG Hamiltonian action, squared error {loss:.3g}, '
                              f'projection error {error:.3g}. Increase action_bond_dim')
    return dm[2], ActionCheck(dim, variance, loss, floor, error)


def _strings(g, products, left, action):
    """Return the spin-free strings consumed by FICNEVPT2.

    action is <(H-E+1)psi|E E E|psi>. Commute E_ab past H once,
    using [E_ab,E_pq] = delta_bp E_aq - delta_aq E_pb. This preserves
    the nonstationary contribution without storing a five-body density.
    """
    d1, d2, d3, d4 = products
    f, eh, he, hee, _ = left
    ehe = _contract('pq,abpqcd->abcd', f, d3)
    ehe += .5*_contract('pqrs,abpqrscd->abcd', g, d4)
    ehee = action + (eh-1.)*d3
    ehee += _contract('bq,aqcdef->abcdef', f, d3)
    ehee -= _contract('pa,pbcdef->abcdef', f, d3)
    ehee += .5*_contract('bqrs,aqrscdef->abcdef', g, d4)
    ehee -= .5*_contract('pars,pbrscdef->abcdef', g, d4)
    ehee += .5*_contract('pqbs,pqascdef->abcdef', g, d4)
    ehee -= .5*_contract('pqra,pqrbcdef->abcdef', g, d4)
    eey = _contract('wzfy,abcdxywz->abcdfx', g, d4)
    return {('E',): d1, ('E', 'E'): d2, ('E', 'E', 'E'): d3,
            ('H',): eh, ('H', 'E'): he, ('H', 'E', 'E'): hee,
            ('E', 'H', 'E'): ehe, ('E', 'H', 'E', 'E'): ehee, ('E', 'E', 'Y'): eey}


class DMRGNEVPT2(FICNEVPT2):
    """State-specific SC and FIC NEVPT2 on a converged DMRGCI root.

    The MPS, fitted action and dense RDMs are evaluated on the host. With
    backend='gpu', external integrals, large metric blocks and energy
    contractions use the GPU. Set action_bond_dim to enlarge the Hamiltonian fit without
    changing the reference MPS. Inspect action_check after kernel().
    keep_rdm4 retains the ordered fourth density on the host for unrelaxed
    properties. It is otherwise discarded after the energy calculation.
    """

    def __init__(self, mc, nfrozen=0, root=0, *, backend='cpu', action_bond_dim=None,
                 action_tol=1.e-7, keep_rdm4=False):
        super().__init__(mc, nfrozen=nfrozen, root=root, backend=backend)
        self.spin_project = self.canonical_active = False
        self.action_bond_dim = action_bond_dim
        self.action_tol = action_tol
        self.keep_rdm4 = keep_rdm4
        self._rdm4 = None
        self.action_check = None

    def _reference(self, mo_coeff=None, ci=None):
        mc = self.mc
        self._rdm4 = None
        self.action_check = None
        if not isinstance(mc.fcisolver, dmrg.DMRGCI):
            raise TypeError('DMRGNEVPT2 requires a DMRGCI solver')
        if self.spin_project or self.canonical_active:
            raise ValueError('keep the spin-adapted MPS and its active basis fixed')
        if self.density_fit is not None or self.auxbasis is not None:
            raise ValueError('use the integrals of the DMRG reference')
        if mo_coeff is not None or ci is not None:
            raise ValueError('supply the orbitals and state together in the DMRG reference')
        if not np.all(getattr(mc, 'converged', False)):
            raise ValueError('a converged DMRG reference is required')
        dim = self.action_bond_dim
        if dim is not None and (isinstance(dim, bool) or not isinstance(dim, Integral)
                                or not 2 <= dim < 65536):
            raise ValueError('action_bond_dim must be an integer from 2 to 65535')
        if not np.isfinite(self.action_tol) or self.action_tol <= 0:
            raise ValueError('action_tol must be finite and positive')
        roots = mc.ci if isinstance(mc.ci, (tuple, list)) else [mc.ci]
        if (isinstance(self.root, bool) or not isinstance(self.root, Integral)
                or not 0 <= self.root < len(roots)):
            raise ValueError('root is outside the DMRG manifold')
        state = roots[self.root]
        dmrg.DMRGCI._check_state(state, mc.ncas, mc.nelecas)
        if not state.converged:
            raise ValueError('DMRG root did not converge')
        energies = getattr(mc, 'e_states', None)
        energies = np.atleast_1d(host(mc.e_tot if energies is None else energies))
        if energies.shape != (len(roots),) or not np.all(np.isfinite(energies)):
            raise ValueError('expected one energy per DMRG root')
        mo = np.asarray(host(mc.mo_coeff))
        if (np.iscomplexobj(mo) or mo.ndim != 2 or mo.shape[0] != self.mol.nao_nr()
                or mo.shape[1] < mc.ncore + mc.ncas or not np.isfinite(mo).all()):
            raise ValueError('real spin-restricted orbitals are required')
        return np.asarray(mo, dtype=float), state, float(energies[self.root])

    def _fock_dm1(self, mo, ci):
        if self.fock_dm_ao is not None:
            return super()._fock_dm1(mo, ci)
        # Always use the selected root, even for a state-average SCF solver.
        return self.mc.fcisolver._rdms(ci, ci, self.mc.ncas, self.mc.nelecas, 1, True)[0]

    def _strings(self, ci, n, nelec):
        solver = self.mc.fcisolver
        h, g, _ = self._active_hamiltonian(ci)
        # Test the full tensors before allocating a four-particle density.
        # A small orbital change can cancel to first order in the energy.
        if not all(np.allclose(a, b, atol=1.e-8, rtol=1.e-10)
                   for a, b in zip(ci._batch.integrals, (h, g))):
            raise ValueError('MPS and current active orbitals or integrals disagree')
        d1, d2, d3, d4 = solver._rdms(ci, ci, n, nelec, 4, False)
        d = d1.T, d2, d3, d4
        left = _left_products(h, g, d)
        self._hact, self._gact, self._eh = h, g, left[1]
        cc = self.mo_coeff[:, :self.mc.ncore]
        core = float(self.mc.energy_nuc())
        if cc.size:
            dm = 2 * cc @ cc.T
            j, k = self._jk(dm[None])
            h0 = host(self.mc.get_hcore()) + .5*host(j)[0] - .25*host(k)[0]
            core += np.einsum('pq,qp->', dm, h0)
        if abs(core+self._eh-self.e_ref) > 1.e-7:
            raise ValueError('MPS energy and current orbital basis or integrals disagree')
        dim = self.action_bond_dim
        if dim is None:
            dim = min(65535, max(64, 2*int(np.max(solver.bond_dim))))
        action, check = _fit(solver, ci, h, g, d, left, int(dim), self.action_tol)
        self.action_check = check
        if self.keep_rdm4:
            self._rdm4 = d4
        strings = _strings(g, d, left, action)
        return {k: self.xp.asarray(v) if k != ('H',) else v for k, v in strings.items()}

    def transition_strings(self, ci_ket):
        """Ordered products through rank three in the unrotated active basis."""
        mc = self.mc
        dmrg.DMRGCI._check_state(ci_ket, mc.ncas, mc.nelecas)
        if self.ci._batch is not ci_ket._batch:
            raise ValueError('transition densities require roots of one DMRG solve')
        overlap = float(self.ci.phase*ci_ket.phase if self.ci.root == ci_ket.root else 0.)
        d1, d2, d3 = mc.fcisolver._rdms(self.ci, ci_ket, mc.ncas, mc.nelecas, 3, False)
        return {(): overlap, ('E',): self.xp.asarray(d1.T), ('E', 'E'): self.xp.asarray(d2),
                ('E', 'E', 'E'): self.xp.asarray(d3)}


class DMRGQDNEVPT2(QDNEVPT2):
    """Van Vleck QD-NEVPT2 on roots of a single spin-adapted DMRG solve.

    contraction selects 'sc' or 'fic'. The MPS phases are carried through
    both orders of each transition. All options of DMRGNEVPT2 apply.
    """

    _single_state = DMRGNEVPT2

    def _project(self, cis):
        if not isinstance(self.mc.fcisolver, dmrg.DMRGCI):
            raise TypeError('DMRGQDNEVPT2 requires a DMRGCI solver')
        for c in cis:
            dmrg.DMRGCI._check_state(c, self.mc.ncas, self.mc.nelecas)
        if (any(c._batch is not cis[0]._batch for c in cis)
                or len({c.root for c in cis}) != len(cis)):
            raise ValueError('use distinct roots from one DMRG solve')
        # The solver checked the entire overlap matrix at this solve.
        return cis
