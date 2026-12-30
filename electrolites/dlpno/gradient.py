"""Closed-shell DLPNO analytic nuclear-gradient reference driver.

This first implementation prioritizes the derivative of the actual local
energy (including subspace and screening corrections) over scaling.  It
uses analytic AO derivatives and direct coupled responses for each nuclear
coordinate, rather than a production Z-vector/density contraction.  The
energy may come from the GPU driver.  ``backend='cupy'`` evaluates tensor
responses on one GPU; AO derivatives, SCF response, primal amplitude
iterations and Krylov control remain on the CPU.
"""
import numpy as np

from .orbital_response import RHFResponse
from .response import ResponseDLPNO


class Gradients:
    """Analytic dE/dR in Eh/bohr for RHF DLPNO-MP2, CCSD, CCSD(T0/T1).

    ``level='mp2'`` differentiates the preparatory corrected LMP2 energy;
    ``level='ccsd'`` omits triples.  ``level='auto'`` follows the energy
    object's triples setting.  Hard domain/rank decisions are locally
    constant; a finite-difference validation must check their stability.
    """

    def __init__(self, base, level='auto', energy_tolerance=2e-7, backend='numpy'):
        if level not in ('auto', 'mp2', 'ccsd'):
            raise ValueError("level must be 'auto', 'mp2', or 'ccsd'")
        self.base, self.level = base, level
        self.energy_tolerance = energy_tolerance
        if backend not in ('numpy', 'cupy'):
            raise ValueError("backend must be 'numpy' or 'cupy'")
        self.backend = backend
        self.de = None
        self.fragment_gradients = None
        self.components = {}
        self.diagnostics = []

    def kernel(self, atmlst=None):
        self.de = self.fragment_gradients = None
        self.components, self.diagnostics = {}, []
        base = self.base
        if hasattr(base, 'build_solver'):
            if base.solver is None:
                base.kernel()
            base = base.solver
        if not base.e:
            base.kernel()
        if self.level == 'auto':
            level = 'ccsd_t' if base.triples else 'ccsd'
        else:
            level = self.level
        atoms = list(range(base.mol.natm)) if atmlst is None else list(atmlst)
        if len(set(atoms)) != len(atoms) or any(a < 0 or a >= base.mol.natm for a in atoms):
            raise ValueError('atmlst must contain distinct valid atom indices')
        row = {a: k for k, a in enumerate(atoms)}
        reference = RHFResponse(base)
        result = reference.hf_gradient[atoms].copy()
        self.components = {'hf': result.copy()}
        plan = getattr(base, 'fragment_plan', None)
        fragments = None
        if plan is not None:
            from .fragment_response import FragmentGradients, check_terms
            fragments = FragmentGradients.empty(plan, atoms, result)
        target = 'lmp2' if level == 'mp2' else ('corr' if level == 'ccsd_t' else 'ccsd')
        for direction in reference.directions():
            atom, xyz = direction.atom, direction.xyz
            if atom not in row:
                continue
            response = ResponseDLPNO(base, reference, direction, level, backend=self.backend)
            corr = response.kernel()
            energy_error = float(corr.v - base.e[target])
            if not np.isfinite(energy_error) or abs(energy_error) > self.energy_tolerance:
                raise RuntimeError(f'Response energy does not match {target}: difference={energy_error:.3e} Eh')
            result[row[atom], xyz] += float(corr.d)
            if fragments is not None:
                check_terms(response, self.energy_tolerance)
                for key, matrix in response.fragment_derivatives.items():
                    fragments.pair_terms[key][:, :, row[atom], xyz] = matrix
                for name, terms in getattr(response, 'triple_derivatives', {}).items():
                    for key, value in terms.items():
                        fragments.triple_terms[name][key][row[atom], xyz] = value
            for key, value in response.e.items():
                if key not in self.components:
                    self.components[key] = np.zeros_like(result)
                self.components[key][row[atom], xyz] = float(getattr(value, 'd', 0.))
            self.diagnostics.append(dict(atom=atom, xyz=xyz, energy_error=energy_error,
                                         orbital=reference.diagnostics[-1], amplitudes=response.diagnostics))
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite DLPNO gradient')
        if fragments is not None:
            if not np.allclose(fragments.total, result, atol=1e-10, rtol=1e-12):
                raise RuntimeError('Fragment terms do not reconstruct the total gradient')
            self.fragment_gradients = fragments
        self.de = result
        return self.de

    run = kernel
