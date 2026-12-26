"""STEOM-CCSD and IH-FSMR-CCSD excitation energies in a polarizable continuum.

The reaction field of the SCF density enters through the orbitals and the
Fock matrix (solvent_corr.py). The response of the solvent to the excitation
is a perturbative correction per state. See docs/M3_STEOM_PCM.md.
"""
import copy

import numpy as np

from . import steom
from ._population import array_module, host
from .solvent_corr import CCSD

__all__ = ['prepare', 'shifts']


def prepare(solvated, nroots=5, **options):
    """steom.prepare for a converged solvent_corr.CCSD object on RHF.

    The amplitudes are those of its coupling scheme. The transformed
    Hamiltonian contains the field of the SCF density only. The options are
    those of steom.prepare.
    """
    if not isinstance(solvated, CCSD):
        raise TypeError('give a CCSD object of solvent_corr')
    if solvated.uhf:
        raise NotImplementedError('STEOM-CCSD requires a closed-shell RHF reference')
    if not solvated.converged:
        raise RuntimeError('converge CCSD in solution before STEOM-CCSD')
    solvated._set_field(None)
    if solvated.eris is not None:
        options['eris'] = solvated.eris
    model = steom.prepare(solvated.cc, nroots, **options)
    model.field = solvated.field
    return model


def _with_eps(field, eps):
    """The same cavity with another dielectric constant."""
    if type(field.pcm).__name__ != 'PCM':
        raise NotImplementedError('a second dielectric constant needs a PCM model, not SMD')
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
    cc = model._cc
    xp = array_module(cc.mo_coeff)
    c = xp.asarray(cc.mo_coeff)[:, xp.asarray(host(cc.get_frozen_mask()))]
    no, out = cc.t1.shape[0], []
    occ, vir = c[:, :no], c[:, no:]
    for v in result.vectors:
        v = xp.asarray(v)
        hole, part = occ @ v, vir @ v.T
        p = part @ part.T - hole @ hole.T
        out.append(.5 * float((field.linear(p) * p).sum()))
    return np.array(out)
