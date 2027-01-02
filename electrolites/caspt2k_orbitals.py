"""Two-electron and orbital response for CASPT2-K on small molecules.

The differentiable reference is a fixed-orbital CASCI, a CASCI in canonical
RHF subspaces or a stationary CASSCF state. See M5_CASPT2K_ORBITALS.md
for exact integrals and M5_CASPT2K_RI.md for the common-fit derivative.
"""
from types import SimpleNamespace

import numpy as np
from pyscf.mcscf.df import _DFCAS

from electrolites import _dcdcas_df as fitting
from electrolites import _fic_nevpt_nuclear as nuclear
from electrolites import _fic_nevpt_orbitals as orbitals
from electrolites import caspt2k_response as response
from electrolites._population import host, real_array
from electrolites.caspt2k_casci import CASCIProperties, _Relaxation
from electrolites.fic_mrci import _Strings

__all__ = ['IntegralDerivatives']


def _check_fit(mc, reference):
    """Require one co-moving Coulomb fit throughout the differentiated state."""
    obj = getattr(mc, 'with_df', None)
    if not isinstance(mc, _DFCAS) or obj is None or obj.mol is not mc.mol:
        raise NotImplementedError('use a fitted CAS reference or use exact integrals throughout')
    if reference == 'rhf' and getattr(mc._scf, 'with_df', None) is not obj:
        raise ValueError('RHF and CASCI must share the same density fit')
    if getattr(mc, 'only_dfj', False) or getattr(mc._scf, 'only_dfj', False):
        raise NotImplementedError('both Coulomb and exchange must use the common fit')
    mol, aux = mc.mol, obj.auxmol
    if (aux is None or mol.omega or aux.omega or mol.cart != aux.cart
            or not np.array_equal(mol.atom_charges(), aux.atom_charges())
            or not np.allclose(mol.atom_coords(), aux.atom_coords(), rtol=0., atol=1.e-12)):
        raise NotImplementedError('a full-range atom-centred co-moving auxiliary basis is required')
    return obj


def _fit(pt, obj, info):
    """Check the full PT integral tensor against the response fit, including frozen MOs."""
    c = pt.mo_coeff
    fit = fitting.Fit(pt.xp, obj, c, info)
    n = c.shape[1]
    lmo = pt._data.L.gdf.lmo(c, c).reshape(n*n, -1)
    residual = float(abs(lmo @ lmo.T - fit.g.reshape(n*n, n*n)).max())
    if not residual < 1.e-8:
        raise ValueError('CASPT2-K and CAS reference use different fitted integrals')
    info['pt_integral_residual'] = residual
    return fit


class _PairRelaxation(_Relaxation):
    """Collect the explicit ERI terms during the CASCI pullback."""

    def add(self, raw, weight, coupled, linear):
        q = super().add(raw, weight, coupled, linear)
        if linear:
            # The reference-to-first-order transition occurs just once,
            # with amplitudes x+z from the corrected level-shift energy.
            self.q0 = self._images(self.c0)
            transition = (q @ self.c0).T
            self.cross = 2.*weight*orbitals._pair(self.pt.xp, q, self.q0, transition)

    def pair(self, ref, derivative):
        """Reference and total Gamma for dE = d:dh + Gamma:dg/2."""
        pt, a = self.pt, self.active
        xp = pt.xp
        mean_field, pair = orbitals._mean_field, orbitals._pair
        d0 = xp.asarray(ref)
        g0 = pair(xp, self.q0, self.q0, d0)
        gamma = g0 + self.cross

        # F = h + G_g(D0).  The core-dressed active h integrates out
        # only the correlated core in the working integrals.
        gamma += 2.*mean_field(xp, xp.asarray(self.fock_adjoint), d0)
        dc = d0.copy()
        dc[a, a] = 0.
        z = xp.asarray(self.kminus_adjoint)
        gh = xp.zeros_like(d0)
        gh[a, a] = -z.T @ d0[a, a]
        gamma += 2.*mean_field(xp, gh, dc)
        # K-_{tu} contains -g_{uvwx} D2_{tvwx}. K+ adds 2 F.
        gamma[(a,)*4] -= 2.*xp.einsum('tu,tvwx->uvwx', z, g0[(a,)*4])

        # The embedded CASCI multiplier includes all core-active terms
        # arising from the response of the Hamiltonian in the CI equations.
        cz = xp.zeros_like(self.c0)
        cz[self.embed] = xp.asarray(self.z)
        gamma += pair(xp, self._images(cz), self.q0, self.q0 @ cz)

        # Restore the frozen-core energy and dressed one-body integrals.
        f = pt.nfrozen
        n = f + len(ref)
        out = np.zeros((2,) + (n,)*4)
        out[(slice(None),) + (slice(f, None),)*4] = host(xp.stack([g0, gamma]))
        if f:
            df = np.zeros((n, n))
            df[:f, :f] = 2.*np.eye(f)
            correlated = np.zeros((2, n, n))
            correlated[:, f:, f:] = [ref, derivative]
            out += mean_field(np, df, df) + 2.*mean_field(np, correlated, df)
        return orbitals._sym8(out)

    def orbital_changes(self, name, gap_tol, density, gamma, fitted_eri):
        """Use the shared RHF or CASSCF orbital Hessian and its adjoint."""
        pt = self.pt
        # The shared FIC routines operate on energy increments. Supply
        # the CAS reference, a zero first order and the complete K increment.
        string = _Strings(pt.ci, self.ha, self.ga, pt.mc.ncas, pt.mc.nelecas, np)
        data = SimpleNamespace(dims=pt._data.dims, tensors=pt._data.tensors,
                               eri=self.eri, string=string)
        state = SimpleNamespace(nfrozen=pt.nfrozen, mo_coeff=pt.mo_coeff, order=2,
                                e_ref=pt.e_ref, _projected_ref=float(self.c0 @ self.h0),
                                _space=SimpleNamespace(data=data))

        def increments(array):
            return np.stack([array[0], np.zeros_like(array[0]), array[1]-array[0]])

        return orbitals.orbital_response(state, pt.mc, name, self.inverse, gap_tol,
                                         increments(density), increments(gamma),
                                         fitted_eri=fitted_eri)


class IntegralDerivatives(CASCIProperties):
    """Total one- and two-body derivatives, optionally with orbital response.

    The expectation and reference properties retain the definitions of
    FixedReferenceProperties. Orbital response changes only the energy
    derivative. Atom derivatives require the field-free Coulomb Hamiltonian.
    """

    def __init__(self, pt, reference, *, gap_tol, metric_tol, max_memory):
        if reference not in ('casci', 'rhf', 'casscf'):
            raise ValueError("reference must be 'casci', 'rhf' or 'casscf'")
        self.reference = reference
        self.orbital_gap = None
        super().__init__(pt, gap_tol=gap_tol, metric_tol=metric_tol, max_memory=max_memory)
        self._mc, self._xp = pt.mc, pt.xp
        # Rotating a frozen boundary also changes the occupied rows outside
        # the correlated block assembled by FixedReferenceProperties.
        if self._change is not None:
            self._matrices['derivative'] += self._change
            self.trace_defect += float(np.trace(self._change))
        del self._change
        if not np.isfinite(self._gamma).all() or not np.isfinite(self._matrices['derivative']).all():
            raise ArithmeticError('nonfinite CASPT2-K integral derivative')
        self.mol = pt.mol.copy()

    def _densities(self, pt):
        self._ri = self._df = self._ri_parts = self.df_info = None
        if pt._data.L is not None:
            self._df = _check_fit(pt.mc, self.reference)
            self.df_info = {}
        if self.reference != 'casci' and pt.active_basis == 'reference' and pt.mc.ncas > 1:
            raise ValueError("choose active_basis='natural' or 'canonical' for orbital relaxation")
        gap_tol, _, max_memory = self._params
        m = max(pt.mo_coeff.shape)
        # Order-batched ERIs, increments and optional orbital-Hessian work.
        pair_mb = (12 if self.reference == 'casci' else 40)*m**4*8.e-6
        if self._df is not None:
            pair_mb += fitting.extra_mb(pt.mc)
        if pair_mb >= max_memory:
            raise MemoryError(f'pair response needs about {pair_mb:.1f} MB before CASCI work')
        fit = None if self._df is None else _fit(pt, self._df, self.df_info)
        motion = _PairRelaxation(pt, gap_tol, self._params[1], max_memory-pair_mb)
        d0, derivative, expectation, norm = response._densities(pt, False, motion)
        self.casci_gap, self.metric_margin = motion.gap, motion.margin
        self.ci_multiplier = motion.z.reshape(pt.ci.shape)
        gamma = motion.pair(d0, derivative)
        self._gamma = gamma[1].copy()
        self._change = None
        if self.reference != 'casci':
            f = pt.nfrozen
            m = pt.mo_coeff.shape[1]
            density = np.zeros((2, m, m))
            density[:, :f, :f] = 2.*np.eye(f)
            density[:, f:, f:] = [d0, derivative]
            delta, self.orbital_gap, pair, weighted = motion.orbital_changes(
                self.reference, gap_tol, density, gamma, None if fit is None else fit.g)
            self._change = delta.sum(0)
            self._gamma += pair.sum(0)
            self._weighted = weighted.sum(0)
        if fit is not None:
            self._ri = fit.derivative(pt.xp.asarray(.5*self._gamma), self.df_info)
        return d0, derivative, expectation, norm

    def eri_density(self, ao_repr=False):
        """Eightfold-symmetric Gamma for dE = Gamma:dg/2, chemists' notation."""
        if not ao_repr:
            return self._gamma.copy()
        return nuclear._transform(np, self.mo_coeff, self._gamma[None])[0]

    def two_body(self, integrals, *, ao_repr=False):
        """Energy derivative for a real symmetric ERI tensor or a batch."""
        op = real_array(np, host(integrals), 'two-electron operator')
        n = self.mo_coeff.shape[0 if ao_repr else 1]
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

    def _check_reference(self):
        if self._df is not None and _check_fit(self._mc, self.reference) is not self._df:
            raise ValueError('the density fit changed after the response solve')
        nuclear._reference(self.mol, self.reference, self._mc, fit=self._df)

    def _fitting_terms(self):
        if self._ri_parts is None:
            self._ri_parts = self._ri.terms(self.mol, range(self.mol.natm))
        return self._ri_parts

    def fitting_gradient_components(self):
        """The primary, auxiliary and Coulomb metric parts of the RI gradient."""
        if self._ri is None:
            raise ValueError('fitting derivatives require a density-fitted energy')
        self._check_reference()
        return {k: host(a).copy() for k, a in self._fitting_terms().items()}

    def nuclear_gradient(self, *, components=False):
        """Total gradient in Eh/bohr. Requires orbital response and vacuum integrals."""
        self._check_reference()
        if not np.allclose(self._weighted, self._weighted.T, rtol=0., atol=1.e-7):
            raise ArithmeticError('orbital stationarity failed in the CASPT2-K gradient')
        xp = self._xp
        c = xp.asarray(self.mo_coeff)
        d = c @ xp.asarray(self.make_rdm1()) @ c.T
        w = c @ xp.asarray(response._sym(self._weighted)) @ c.T
        pair = fitted = None
        if self._ri is None:
            pair = nuclear._transform(xp, c, xp.asarray(self._gamma[None]))
        else:
            fitted = sum(self._fitting_terms().values())[None]
        terms = nuclear._contract(xp, self.mol, d[None], pair, w[None], fitted_two=fitted)
        parts = {k: value[0] for k, value in terms.items()}
        total = sum(parts.values())
        if not np.isfinite(total).all():
            raise ArithmeticError('nonfinite CASPT2-K nuclear gradient')
        return dict(parts, total=total) if components else total
