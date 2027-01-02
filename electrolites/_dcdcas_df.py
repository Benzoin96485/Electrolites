"""Coulomb-density-fitting integral derivatives for multireference models.

The stationary and target energies share one Coulomb fit. DCD-CAS(2)
uses one adjoint, and FIC-NEVPT can supply a batch by perturbation order.
Dense AO/MO transformations are intended for small systems.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import df
from pyscf.mcscf.df import _DFCASSCF

from ._population import array_module


def check_fit(mc, fit):
    """Require the same fitting model throughout reference and response."""
    if (not isinstance(mc, _DFCASSCF) or getattr(mc, 'with_df', None) is not fit
            or not isinstance(fit, df.DF) or fit.mol is not mc.mol):
        raise ValueError('use a fitted CASSCF and supply density_fit=mc.with_df')
    aux = fit.auxmol
    if (aux is None or mc.mol.omega != 0. or aux.omega != 0.
            or mc.mol.cart != aux.cart or mc.mol.natm != aux.natm
            or not np.array_equal(mc.mol.atom_charges(), aux.atom_charges())
            or not np.allclose(mc.mol.atom_coords(), aux.atom_coords(), rtol=0., atol=1.e-12)):
        raise NotImplementedError('a full-range fit with atom-centred co-moving auxiliary basis is required')
    if getattr(mc, 'only_dfj', False) or getattr(mc._scf, 'only_dfj', False):
        raise NotImplementedError('both Coulomb and exchange must use the common fit')


def extra_mb(mc):
    n, p = mc.mol.nao, mc.with_df.auxmol.nao
    return 8.e-6 * (14*p*n*n + 10*p*p + 3*n**4)


@dataclass
class FittedDerivative:
    """Derivatives in the AO frame. lam includes a factor of minus two."""
    aux: object
    gamma: object
    lam: object

    def terms(self, mol, atoms):
        xp = array_module(self.gamma)
        aux = self.aux
        psl = mol.aoslice_by_atom()
        asl = aux.aoslice_by_atom()
        primary, auxiliary, metric = xp.zeros((3, *self.gamma.shape[:-3], len(atoms), 3))
        for k, atom in enumerate(atoms):
            a, b, i, j = psl[atom]
            a0, b0, p, q = asl[atom]
            # ip integrals differentiate an electronic coordinate. The
            # derivative on a moving basis centre has the opposite sign.
            ip = xp.asarray(df.incore.aux_e2(mol, aux, 'int3c2e_ip1', comp=3,
                                             shls_slice=(a, b, 0, mol.nbas, 0, aux.nbas)))
            primary[..., k, :] = -2*xp.einsum('xijp,...pij->...x', ip, self.gamma[..., :, i:j, :])
            del ip
            if p == q:
                continue
            ip = xp.asarray(df.incore.aux_e2(mol, aux, 'int3c2e_ip2', comp=3,
                                             shls_slice=(0, mol.nbas, 0, mol.nbas, a0, b0)))
            auxiliary[..., k, :] = -xp.einsum('xijp,...pij->...x', ip, self.gamma[..., p:q, :, :])
            del ip
            ip = xp.asarray(aux.intor('int2c2e_ip1', comp=3, shls_slice=(a0, b0, 0, aux.nbas)))
            metric[..., k, :] = xp.einsum('xpq,...pq->...x', ip, self.lam[..., p:q, :])
        return dict(primary=primary, auxiliary=auxiliary, metric=metric)


class Fit:
    """Verify the energy factors and form the full derivative of Bᵀ V⁺ B."""

    def __init__(self, xp, obj, mo, info):
        self.xp = xp
        self.aux = obj.auxmol.copy()
        self.c = xp.asarray(mo)
        self.rank = rank = obj.get_naoaux()
        p, n = self.aux.nao, mo.shape[1]
        if not 0 < rank <= p:
            raise ValueError('invalid retained Coulomb metric rank')
        self.v = xp.asarray(self.aux.intor('int2c2e', hermi=1))
        values, vectors = xp.linalg.eigh(self.v)
        gap = float(values[-rank] - (values[-rank-1] if rank < p else 0.))
        if min(float(values[-rank]), gap) <= 1.e-14*max(1., float(values[-1])):
            raise ValueError('unresolved gap at the auxiliary rank cutoff')
        raw = xp.asarray(df.incore.aux_e2(obj.mol, self.aux)).transpose(2, 0, 1)
        self.raw = self.c.T @ raw @ self.c
        # The energy may have used stored factors, a Cholesky factor or
        # an eigenspace truncation. Check the entire reconstructed ERI,
        # so a different fit or projector cannot enter silently.
        left = (vectors[:, -rank:].T @ self.raw.reshape(p, -1)) / xp.sqrt(values[-rank:, None])
        self.g = xp.asarray(obj.ao2mo(mo, compact=False)).reshape((n,)*4)
        err = float(abs(left.T @ left - self.g.reshape(n*n, n*n)).max())
        if not err < 1.e-8:
            raise ValueError('stored DF integrals disagree with the auxiliary metric and basis')
        info.update(auxiliary_size=p, auxiliary_rank=rank, auxiliary_gap=gap,
                    df_integral_residual=err)

    def derivative(self, two, info):
        from .cas_srdft_grad import _fit_response

        n = self.c.shape[1]
        if two.ndim not in (4, 5) or two.shape[-4:] != (n,)*4:
            raise ValueError('expected an ERI derivative or a batch of derivatives')

        def pair_map(z):
            # two includes all energy prefactors. _fit_response uses
            # E = 1/2 Tr(B.T V+ B R), so R = 2 * two.
            return (2*z.reshape(len(z), -1) @ two.reshape(-1, n*n, n*n)).reshape(-1, len(z), n, n)

        gamma, lam = _fit_response(self.v, self.raw, self.rank, pair_map, self.xp)
        value = (two*self.g).reshape(-1, n**4).sum(1)
        err = abs(.5*(gamma*self.raw).sum(axis=(1, 2, 3)) - value)
        if not bool(self.xp.all(err < 1.e-8*(1. + abs(value)))):
            raise RuntimeError('inconsistent fitted ERI adjoint')
        info['df_contraction_residual'] = float(err.max())
        if two.ndim == 4:
            gamma, lam = gamma[0], lam[0]
        return FittedDerivative(self.aux, self.c @ gamma @ self.c.T, lam)
