"""Local STEOM-CCSD, IH-FSMR-CCSD and EE-EOM-CCSD in a polarizable continuum.

    r = dlpno_pcm.kernel(mf, 'ptes-half', pno='tight')
    m = local_excited_pcm.prepare(r, 5)
    s = m.solve(5)
    w = s.energies + m.shifts(s, eps=1.3328**2)

The reaction field of the SCF density enters through the orbitals and the Fock
matrix. The response of the solvent to the excitation is a perturbative
correction per state, as in steom_pcm.py. See docs/M3_LOCAL_EXCITED_PCM.md.
"""
from dataclasses import dataclass

import numpy as np

from . import dlpno_pcm, local_ee_pair, local_eom, local_eom_pair
from . import local_steom, local_steom_pair, steom_pcm
from ._local_eom_pno import _reference_ov
from ._population import host
from .solvent_corr import Field

__all__ = ['Solvated', 'prepare', 'excitations']


@dataclass(frozen=True)
class Solvated:
    """A local excited-state model in the field of the SCF density.

    model is the object of local_steom, local_steom_pair or local_ee_pair.
    """
    model: object
    field: Field

    def solve(self, *args, **kwargs):
        """model.solve. The energies contain the ground-state field, no shift."""
        return self.model.solve(*args, **kwargs)

    def _cc(self):
        m = self.model
        if isinstance(m, local_steom.Model):
            return m.singles._cc
        return (m.reference if isinstance(m, local_ee_pair.Problem) else m._h.reference).cc

    def differences(self, result, density='singles'):
        """AO difference densities of the roots.

        'singles': -C C^T for the holes and C^T C for the particles, with the
        right singles C normalized to one. 'unrelaxed': the CCSD density of EE
        singlets solved with properties='fixed_t_bra' or 'fixed_t'.
        """
        if density not in ('singles', 'unrelaxed'):
            raise ValueError("density must be 'singles' or 'unrelaxed'")
        ee = isinstance(self.model, local_ee_pair.Problem)
        cc, xp = self._cc(), self.field.xp
        c = xp.asarray(host(cc.mo_coeff)[:, host(cc.get_frozen_mask())])
        if density == 'unrelaxed':
            if not ee:
                raise NotImplementedError('unrelaxed difference densities are for EE only')
            from ._local_ee_pair_density import differences
            return [c @ xp.asarray(.5*(p+p.T)) @ c.T for p in differences(self.model, result)]
        vectors = result.vectors if not ee else np.stack(
            [self.model._h.u @ result.space._split(x[None])[0][0] for x in result.right])
        norm = np.linalg.norm(vectors, axis=(1, 2))
        if np.any(norm < 1e-6):
            raise ValueError('a root without singles has no difference density of this kind')
        return list(steom_pcm._differences(c, vectors/norm[:, None, None], xp))

    def shifts(self, result, eps=None, density='singles'):
        """Corrections 1/2 Tr P_k B[P_k] in Eh, to be added to result.energies.

        eps is the optical dielectric constant (refractive index squared) for a
        vertical transition. None keeps the static one. P_k is that of
        differences. Members of a degenerate level depend on the vectors chosen.
        """
        field = self.field if eps is None else steom_pcm._with_eps(self.field, eps)
        return steom_pcm._response(field, self.differences(result, density))


def _source(solvated):
    """(DLPNO solver, Field) of a dlpno_pcm.Result or of a solver on a solvated SCF."""
    if isinstance(solvated, dlpno_pcm.Result):
        solver = solvated.solver
        return solver, solver._solvent[0]
    solver = getattr(solvated, 'solver', solvated)
    mf = getattr(solver, 'mf', None)
    if getattr(mf, 'with_solvent', None) is None:
        raise TypeError('give a result of dlpno_pcm.kernel or a DLPNO solver of a solvated RHF')
    return solver, Field(mf)


def _fock(reference):
    """Diagonal of the active Fock matrix that the excited-state equations use."""
    if isinstance(reference, local_eom_pair.PairReference):
        return reference._fock.diagonal()
    cc = reference.cc
    if hasattr(cc, '_gscf'):
        from .ccsd_t import _fock_mo
        mo = cc._gscf.mo_coeff[:, host(cc.get_frozen_mask())]
        return host(_fock_mo(cc, mo).diagonal())
    return _reference_ov(cc)[0].fock.diagonal()


def _reference(solvated, form, missing, backend):
    """(reference of the local equations, Field), with a check of the Fock matrix."""
    if form not in ('pair', 'expanded'):
        raise ValueError("form must be 'pair' or 'expanded'")
    solver, field = _source(solvated)
    if form == 'pair':
        reference = local_eom_pair.from_dlpno(solver, missing=missing)
    else:
        reference = local_eom.back_transform(solver, missing=missing, backend=backend)
    cc = reference.cc
    error = np.max(abs(_fock(reference)-host(cc._scf.mo_energy)[host(cc.get_frozen_mask())]))
    if not error < 1e-4:
        raise RuntimeError(f'the Fock matrix and the orbital energies of the SCF differ by '
                           f'{error:.1e} Eh: converge the SCF or check its reaction field')
    return reference, field


def _mode(backend, options):
    """Device actions need the projected pair operators."""
    return dict(dict(mode='projected') if backend == 'gpu' else {}, **options)


def prepare(solvated, nroots=5, *, form='pair', missing='mp2', backend='cpu', **options):
    """Local STEOM-CCSD and IH-FSMR-CCSD in the field of the SCF density.

    solvated: a dlpno_pcm.Result, a DLPNO-CCSD solver of a solvated RHF, or a
    converged steom_pcm.CCSD (local charged spaces on canonical amplitudes).
    form='pair' uses local_steom_pair, 'expanded' local_steom. The other
    options are those of their prepare functions, for example bt=True with
    'expanded'. missing and backend are those of the DLPNO conversion.
    """
    if isinstance(solvated, steom_pcm.CCSD):
        if form != 'expanded':
            raise ValueError("canonical amplitudes need form='expanded'")
        if backend != 'cpu' or missing != 'mp2':
            raise ValueError('backend and missing apply to DLPNO amplitudes')
        return Solvated(steom_pcm._prepare(local_steom.prepare, solvated, nroots, options),
                        solvated.field)
    reference, field = _reference(solvated, form, missing, backend)
    if form == 'pair':
        model = local_steom_pair.prepare(reference, nroots, backend=backend,
                                         **_mode(backend, options))
    else:
        model = local_steom.prepare(reference, nroots, **options)
    return Solvated(model, field)


def excitations(solvated, *, triplet=False, missing='mp2', backend='cpu', **options):
    """Pair EE-EOM-CCSD in the field of the SCF density.

    model of the result is a local_ee_pair.Problem with these options, for
    example m.solve(m.model.local_space(), 5, properties='fixed_t_bra').
    """
    reference, field = _reference(solvated, 'pair', missing, backend)
    problem = local_ee_pair.Problem(reference, triplet=triplet, backend=backend,
                                    **_mode(backend, options))
    return Solvated(problem, field)
