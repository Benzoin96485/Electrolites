"""STEOM-CCSD and IH-FSMR-CCSD excitation energies in a polarizable continuum.

The reaction field of the SCF density enters through the orbitals and the
Fock matrix (solvent_corr.py). The response of the solvent to the excitation
is a perturbative correction per state. See docs/M3_STEOM_PCM.md.
"""
import copy

import numpy as np

from pyscf import lib
from pyscf.lib import logger

from . import steom
from ._population import host
from .solvent_corr import in_field

__all__ = ['CCSD', 'prepare', 'shifts']
SCHEMES = {'pte': 0., 'ptes-half': .5, 'ptes': 1.}


class CCSD(lib.StreamObject):
    """Closed-shell CCSD amplitudes in the field of the SCF density.

    'pte' keeps that field. 'ptes' adds the field of the singles density to
    the amplitude equations, 'ptes-half' (the choice of ORCA) half of it. The
    conventions and energies are those of cc_pcm.py. The closed-shell solvers
    used here give the objects steom.py needs, also with fitted integrals
    (auxbasis). A GPU4PySCF reference requires these.
    """

    conv_tol = 1e-10
    conv_tol_normt = 1e-8
    max_cycle = 100
    conv_tol_field = 1e-9       # change of the energy and of the field
    max_cycle_field = 40

    def __init__(self, mf, scheme='ptes-half', frozen=None, auxbasis=None):
        self.scheme = str(scheme).lower()
        if self.scheme not in SCHEMES:
            raise ValueError(f'unknown scheme {scheme!r}: {", ".join(SCHEMES)}')
        if hasattr(mf, 'xc') or not mf.istype('RHF') or mf.istype('ROHF'):
            raise NotImplementedError('STEOM-CCSD requires a closed-shell RHF reference')
        self._scf = in_field(mf)
        self.mol, self.field, self.xp = mf.mol, self._scf.field, self._scf.field.xp
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.gpu = self.xp is not np
        if self.gpu:
            # built from the plain SCF; the Fock matrix comes from self._scf
            from .dfccsd import DFCCSD
            cc = DFCCSD(mf.undo_solvent(), frozen=frozen, auxbasis=auxbasis)
            cc._gscf = self._scf
        elif auxbasis is None:
            from pyscf import cc as module
            cc = module.CCSD(self._scf, frozen=frozen)
        else:
            from pyscf import df
            from pyscf.cc import dfccsd
            cc = dfccsd.RCCSD(self._scf, frozen=frozen)
            cc.with_df = df.DF(self.mol, auxbasis)
        cc.verbose = max(0, self.verbose-1)
        self.cc, self.eris, self.e_ref = cc, None, float(mf.e_tot)
        self.e_corr = self.e_solvent = None
        self.converged, self.cycles = False, 0

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr

    def _set_field(self, v):
        """Add the AO operator v (None: nothing) to the canonical Fock matrix."""
        if self.gpu:
            self._scf.v_field = self._v0 if v is None else self._v0+v
            return
        f = self._f0 if v is None else self._f0 + self._c.T @ v @ self._c
        self.eris.fock, self.eris.mo_energy = f, f.diagonal().copy()

    def _solve(self, v, start=(None, None)):
        cc = self.cc
        cc.conv_tol, cc.conv_tol_normt = self.conv_tol, self.conv_tol_normt
        cc.max_cycle = self.max_cycle
        self._set_field(v)
        cc.ccsd(*start, eris=self.eris)
        return bool(cc.converged), float(cc.e_corr)

    def _singles(self):
        """AO density of the singles amplitudes."""
        no = self.cc.t1.shape[0]
        d = 2*self._c[:, :no] @ self.xp.asarray(self.cc.t1) @ self._c[:, no:].T
        return .5*(d+d.T)

    def kernel(self):
        """Correlation energy, including the explicit solvent term."""
        cc, xp = self.cc, self.xp
        self._c = xp.asarray(cc.mo_coeff)[:, xp.asarray(host(cc.get_frozen_mask()))]
        if self.gpu:
            self._v0 = self._scf.v_field
        else:
            self.eris = cc.ao2mo(cc.mo_coeff)
            self._f0 = self.eris.fock.copy()
        self.converged, e = self._solve(None)
        self.e_solvent, self.cycles, scale = 0., 0, SCHEMES[self.scheme]
        if scale:
            try:
                self.converged, e = self._couple(scale, e)
            finally:
                self._set_field(None)
        self.e_corr = e
        logger.note(self, 'E(CCSD, %s) = %.12f  E_corr = %.12f  solvent term = %.3e',
                    self.scheme.upper(), self.e_tot, self.e_corr, self.e_solvent)
        return e

    def _couple(self, scale, last):
        diis, v = lib.diis.DIIS(), None
        diis.verbose = 0
        new = scale*self.field.linear(self._singles())
        for self.cycles in range(1, self.max_cycle_field+1):
            v = new if v is None else self.xp.asarray(
                diis.update(host(new), xerr=host(new-v)))
            ok, e = self._solve(v, (self.cc.t1, self.cc.t2))
            d = self._singles()
            full = self.field.linear(d)
            new = scale*full
            self.e_solvent = .5*float((full*d).sum())
            # replace the interaction with the input field by the energy of the output
            e += self.e_solvent - float((v*d).sum())
            change = float(abs(new-v).max())
            logger.info(self, 'field cycle %d  E_corr = %.12f  |dv| = %.2e', self.cycles, e,
                        change)
            if max(abs(e-last), change) < self.conv_tol_field:
                return ok, e
            last = e
        logger.warn(self, 'CCSD in solution (%s) not converged', self.scheme.upper())
        return False, last


def _prepare(build, solvated, nroots, options):
    """build(cc, nroots, **options) with the Fock matrix in the field of the SCF density."""
    if not isinstance(solvated, CCSD):
        raise TypeError('give a CCSD object of steom_pcm')
    if not solvated.converged:
        raise RuntimeError('converge CCSD in solution before STEOM-CCSD')
    solvated._set_field(None)
    if solvated.eris is not None:
        options['eris'] = solvated.eris
    # the device intermediates build their Fock matrix from cc._scf
    reference = solvated._scf if solvated.gpu else solvated.cc._scf
    with lib.temporary_env(solvated.cc, _scf=reference):
        return build(solvated.cc, nroots, **options)


def prepare(solvated, nroots=5, **options):
    """steom.prepare for a converged CCSD object of this module.

    The amplitudes are those of its coupling scheme. The transformed
    Hamiltonian contains the field of the SCF density only. The options are
    those of steom.prepare.
    """
    model = _prepare(steom.prepare, solvated, nroots, options)
    model.field = solvated.field
    return model


def _with_eps(field, eps):
    """The same cavity with another dielectric constant.

    SMD takes its radii from the solvent, not from eps. The CDS energy does
    not depend on the density and is not part of the linear field.
    """
    if not eps >= 1:
        raise ValueError('the dielectric constant must be at least 1')
    new = copy.copy(field)
    new.pcm = field.pcm.copy()
    new.pcm.eps, new.pcm._intermediates, new.pcm.surface = eps, {}, {}
    new.pcm.build()
    return new


def shifts(model, result, eps=None):
    """Corrections 1/2 Tr P_k B[P_k] in Eh to the energies of result.

    P_k is the difference density of the normalized right vector: minus C C^T
    for the holes, C^T C for the particles. eps is the optical dielectric
    constant (refractive index squared) for a vertical transition in a slow
    solvent. None keeps the static one, for a solvent in equilibrium with the
    excited state. Members of a degenerate level depend on the vectors chosen.
    """
    if getattr(model, 'field', None) is None:
        raise ValueError('prepare the model with steom_pcm.prepare')
    field = model.field if eps is None else _with_eps(model.field, eps)
    cc, xp = model._cc, field.xp
    c = xp.asarray(cc.mo_coeff)[:, xp.asarray(host(cc.get_frozen_mask()))]
    return _response(field, _differences(c, result.vectors, xp))


def _differences(c, vectors, xp):
    """AO difference density of each normalized matrix of singles."""
    no = vectors.shape[1]
    for v in vectors:
        v = xp.asarray(v)
        hole, part = c[:, :no] @ v, c[:, no:] @ v.T
        yield part @ part.T - hole @ hole.T


def _response(field, densities):
    """1/2 Tr P B[P] in Eh for AO densities P."""
    return np.array([.5 * float((field.linear(p) * p).sum()) for p in densities])
