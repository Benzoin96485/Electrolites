"""Analytic integral derivatives of stationary FIC-MRCI and pair functionals.

The energy uses contracted strings. For small systems the response maps
the converged amplitudes to determinants, including derivatives of the
moving metric projector when the CAS reference is relaxed.
"""
import numpy as np

from electrolites import _fic_nevpt_orbitals as orbitals
from electrolites import fic_nevpt_relax as det
from electrolites._fic_nevpt_nuclear import _transform
from electrolites._population import host, real_array

__all__ = ['IntegralDerivatives']


def _restore(r, one, pair):
    """Include the frozen-core energy and its potential on the correlated orbitals."""
    n, f = r.mo_coeff.shape[1], r.nfrozen
    dc = np.zeros((n, n))
    dc[:f, :f] = 2.*np.eye(f)
    dm = np.zeros_like(dc)
    dm[f:, f:] = host(one)
    gamma = np.zeros((n,)*4)
    gamma[(slice(f, None),)*4] = host(pair)
    if f:
        gamma += orbitals._mean_field(np, dc+2.*dm, dc)
    return dm+dc, orbitals._sym8(gamma)


def _derivatives(r, relax, gap_tol, metric_tol):
    """Differentiate E0 + (<Psi|H|Psi> - E0 <Psi|Psi>) / (1 + lambda x.x)."""
    data = r._space.data
    xp, n = data.xp, len(r._dm0)
    amplitudes = xp.stack((xp.zeros_like(r._x), r._x))
    psi, q, links, embed, blocks, margin = det._state_vectors(
        r, amplitudes, metric_tol if relax else None)
    norm = float(psi[1] @ psi[1])
    det._check_close(norm, 1./r.c0-1., 'external norm')
    hp = det._action(xp, links, q, data.tensors['h1'], data.eri)
    det._check_close(psi[0] @ hp[0], r._projected_ref, 'reference Hamiltonian')
    det._check_close(psi[1] @ hp[0], r.e_corr, 'stationary correlation energy')
    one0 = q[0] @ psi[0]
    det._check_close(one0, r._dm0, 'reference density')
    pair0 = orbitals._pair(xp, q[0], q[0], one0)

    # Stationarity eliminates the response of the external amplitudes.
    # Only lambda=1 gives the normalized wavefunction expectation.
    den = 1.+r._factor*norm
    weight = (1.-r._factor)*norm
    qfull = q.sum(0)
    full = qfull @ psi.sum(0)
    one = (full-weight*one0)/den
    pair = (orbitals._pair(xp, qfull, qfull, full)-weight*pair0)/den

    gap = z = inverse = None
    if relax:
        inverse, gap = det._resolvent(data, gap_tol)
        embed = xp.asarray(embed)
        # On the normalized-CI tangent the H|0> contribution vanishes.
        # Each external block sees only the residual on its support.
        residual = hp.sum(0) - (r._projected_ref+r._factor*r.e_corr)*psi[1]
        grad = 2.*hp[1, embed]
        for block in blocks:
            grad += block.stationary_gradient(residual)
        z = -(xp.asarray(inverse) @ grad)/den
        det._check_close(z @ psi[0, embed], 0., 'tangent CASCI multiplier')
        embedded = xp.zeros_like(psi[0])
        embedded[embed] = z
        qz = (links @ embedded).reshape(n, n, -1)
        transition = q[0] @ embedded
        one += transition
        pair += orbitals._pair(xp, qz, q[0], transition)
        z = host(z).reshape(data.string._half[()].shape)

    dm, gamma = _restore(r, det._sym(one), pair)
    det._check_close(dm.trace(), r._mol.nelectron, 'density trace')
    if not np.isfinite(gamma).all():
        raise ArithmeticError('nonfinite FIC two-electron derivative')
    return dm, gamma, gap, margin, z


class IntegralDerivatives:
    """Derivatives of e_tot, including frozen orbitals and excluding +Q."""

    def __init__(self, result, reference, *, gap_tol, metric_tol, max_memory):
        if reference not in ('fixed', 'casci'):
            raise ValueError("reference must be 'fixed' or 'casci'")
        if not result.converged or not result.residual <= 1.e-6:
            raise ValueError('converge the FIC amplitudes to a residual of 1.e-6 or smaller')
        for name, value in (('gap_tol', gap_tol), ('metric_tol', metric_tol),
                            ('max_memory', max_memory)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        det._check_size(result, max_memory, pairs=True, nstates=2)
        self.reference = reference
        self._mol = result._mol
        self._mo = result.mo_coeff.copy()
        self._memory = max_memory
        (self._dm, self._gamma, self.casci_gap, self.metric_margin,
         self.ci_multiplier) = _derivatives(result, reference != 'fixed', gap_tol, metric_tol)
        self._ri = self.df_info = None
        if result._density_fit is not None:
            from electrolites._dcdcas_df import Fit
            data = result._space.data
            self.df_info = {}
            fit = Fit(data.xp, result._density_fit, self._mo, self.df_info)
            det._check_close(fit.g[(slice(result.nfrozen, None),)*4], data.eri, 'stored fitted ERIs')
            self._ri = fit.derivative(data.xp.asarray(.5*self._gamma), self.df_info)

    def make_rdm1(self, ao_repr=False):
        """Spin-free dE/dh in result MO order or the AO basis."""
        return self._mo @ self._dm @ self._mo.T if ao_repr else self._dm.copy()

    def one_body(self, integrals, *, ao_repr=False):
        """Contract real symmetric integrals of one or more one-body operators."""
        op = real_array(np, host(integrals), 'one-electron operator')
        n = self._mo.shape[0 if ao_repr else 1]
        if op.shape[-2:] != (n, n) or not np.allclose(
                op, op.swapaxes(-1, -2), atol=1.e-11, rtol=1.e-12):
            raise ValueError('expected symmetric one-electron integrals')
        return np.einsum('...ij,ij->...', op, self.make_rdm1(ao_repr))

    def dipole(self, origin=(0., 0., 0.)):
        """Total dipole in e bohr, including nuclei. Origin in bohr."""
        origin = real_array(np, host(origin), 'origin')
        if origin.shape != (3,):
            raise ValueError('origin must be a three-vector in bohr')
        mol = self._mol
        with mol.with_common_origin(origin):
            position = mol.intor_symmetric('int1e_r', comp=3)
        return mol.atom_charges() @ (mol.atom_coords()-origin) - self.one_body(position, ao_repr=True)

    def eri_density(self, ao_repr=False):
        """Eightfold-symmetric Gamma for dE = Gamma:dg/2 in chemists' notation."""
        if not ao_repr:
            return self._gamma.copy()
        if 3*max(self._mo.shape)**4*8.e-6 > self._memory:
            raise MemoryError('AO pair density transformation exceeds max_memory')
        return _transform(np, self._mo, self._gamma[None])[0]

    def two_body(self, integrals, *, ao_repr=False):
        """Contract one real eightfold-symmetric ERI perturbation or a batch."""
        op = real_array(np, host(integrals), 'two-electron operator')
        n = self._mo.shape[0 if ao_repr else 1]
        if op.shape[-4:] != (n,)*4 or not all(
                np.allclose(op, other, atol=1.e-11, rtol=1.e-12) for other in (
                    op.swapaxes(-4, -3), op.swapaxes(-2, -1),
                    op.swapaxes(-4, -2).swapaxes(-3, -1))):
            raise ValueError('expected eightfold-symmetric chemists integrals')
        return .5*np.einsum('...ijkl,ijkl->...', op, self.eri_density(ao_repr))

    def fitting_derivatives(self):
        """AO dE/dB and dE/dV for raw (P|ij) and (P|Q), auxiliary index first."""
        if self._ri is None:
            raise ValueError('fitting derivatives require a density-fitted energy')
        return host(self._ri.gamma).copy(), -.5*host(self._ri.lam)
