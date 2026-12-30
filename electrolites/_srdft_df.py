"""Full- and long-range density fits for the state-specific CAS-srDFT response."""
from dataclasses import dataclass

import numpy as np
from pyscf import df
from pyscf.mcscf.df import _DFCAS

from ._dcdcas_df import Fit, FittedDerivative, extra_mb
from ._population import array_module, host
from .cas_srdft_grad import _device_df_derivative, _device_df_inputs, _fit_response


def check_fits(sr):
    """Validate each fit in the operator and frame in which it was optimized."""
    if isinstance(sr.mc, _DFCAS) != isinstance(sr.base, _DFCAS):
        raise ValueError('inconsistent full and long-range fitting models')
    if not isinstance(sr.mc, _DFCAS):
        return False, 0.
    if sr.gpu:
        from .casscf_gpu import GPUDF as expected
    else:
        expected = df.DF
    estimate = 0.
    for mc in (sr.base, sr.mc):
        fit, mol = mc.with_df, mc.mol
        if not isinstance(fit, expected) or fit.mol is not mol:
            raise ValueError('use the fitting objects of the CAS-srDFT calculation')
        aux = fit.auxmol
        if (aux is None or aux.omega != mol.omega or mol.cart != aux.cart
                or mol.natm != aux.natm or not np.array_equal(mol.atom_charges(), aux.atom_charges())
                or not np.allclose(mol.atom_coords(), aux.atom_coords(), rtol=0., atol=1.e-12)):
            raise ValueError('a co-moving auxiliary basis with matching range is required')
        if getattr(mc, 'only_dfj', False) or getattr(mc._scf, 'only_dfj', False):
            raise NotImplementedError('both Coulomb and exchange must use density fitting')
        estimate += extra_mb(mc)
    return True, estimate


@dataclass
class _DeviceDerivative:
    """Production 3c/2c CUDA contraction. Optional AO-resolved diagnostic."""
    aux: object
    c: object
    gamma: object
    lam: object

    def terms(self, mol, atoms):
        xp = array_module(self.c)
        values = _device_df_derivative(mol, self.aux, self.c, self.gamma, self.lam)[0]
        return dict(total=xp.asarray(values[list(atoms)]))

    def components(self, mol, atoms):
        ao = FittedDerivative(self.aux, self.c @ self.gamma[0] @ self.c.T, self.lam[0])
        return ao.terms(mol, atoms)


class _DeviceFit:
    """Use the actual GPUDF decomposition and differentiate its retained subspace."""

    def __init__(self, xp, fit, mo, info):
        self.xp = xp
        self.c = c = xp.asarray(mo)
        self.aux = fit.auxmol.copy()
        self.raw, self.v, self.rank = _device_df_inputs(fit, c, xp)
        n, p, r = len(c), self.aux.nao, self.rank
        if not 0 < r <= p:
            raise ValueError('invalid retained auxiliary rank')
        w, u = xp.linalg.eigh(self.v)
        gap = float(w[-r] - (w[-r-1] if r < p else 0.))
        if min(float(w[-r]), gap) <= 1.e-14*max(1., float(w[-1])):
            raise ValueError('unresolved gap at the auxiliary rank cutoff')
        left = (u[:, -r:].T @ self.raw.reshape(p, -1))/xp.sqrt(w[-r:, None])
        factors = fit.lmo(c, c).reshape(n*n, -1)
        g = factors @ factors.T
        err = float(abs(left.T @ left-g).max())
        if not err < 1.e-8:
            raise ValueError('GPUDF integrals disagree with metric and auxiliary basis')
        self.g = g.reshape((n,)*4)
        info.update(auxiliary_size=p, auxiliary_rank=r, auxiliary_gap=gap,
                    df_integral_residual=err)

    def derivative(self, two, info):
        def pair_map(z):
            # _fit_response defines E = 1/2 Tr(B.T V+ B R).
            return (2*z.reshape(len(z), -1) @ two.reshape(len(two)**2, -1)).reshape(1, *z.shape)

        gamma, lam = _fit_response(self.v, self.raw, self.rank, pair_map, self.xp)
        expected = float((two*self.g).sum())
        err = abs(float(.5*(gamma[0]*self.raw).sum())-expected)
        if not err < 1.e-8*(1.+abs(expected)):
            raise RuntimeError('inconsistent fitted ERI adjoint')
        info['df_contraction_residual'] = err
        return _DeviceDerivative(self.aux, self.c, gamma, lam)


def build(sr, xp, info):
    cls = _DeviceFit if sr.gpu else Fit
    info['full'], info['long_range'] = {}, {}
    return (cls(xp, sr.base.with_df, sr.mo_coeff, info['full']),
            cls(xp, sr.mc.with_df, sr.mo_coeff, info['long_range']))


def components(derivative, mol, atoms):
    terms = getattr(derivative, 'components', derivative.terms)
    return {k: host(v) for k, v in terms(mol, atoms).items()}
