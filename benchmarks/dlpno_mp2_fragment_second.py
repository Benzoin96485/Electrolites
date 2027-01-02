"""Directional checks of fragment MP2 force constants and electric curvatures."""
import argparse
import json

import numpy as np
from pyscf import scf

from benchmarks import dlpno_fragment_field as fld, dlpno_fragment_gradient as grad
from benchmarks.dlpno_fragment_triples import direction
from benchmarks.triplet_grad import _polish
from electrolites import dlpno_field


def check(case, *, backend='numpy', step=1.e-4):
    """Differentiate fresh first derivatives with a four-point stencil.

    The perturbed MP2 energies, gradients and densities use the CPU driver
    even for GPU analytic second derivatives.
    """
    if not 0 < step < np.inf:
        raise ValueError('Expected positive finite step')
    mol, options = grad.problem(case)
    options.update(E_CONVERGENCE=1.e-13, R_CONVERGENCE=1.e-12, MAXITER=250, T_CUT_ITER=0.)
    def solve(m, potential=None, previous=None):
        mf = scf.RHF(m)
        if potential is not None:
            h = mf.get_hcore()+potential
            mf.get_hcore = lambda *args: h
        mf.set(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
        mf.kernel(dm0=None if previous is None else previous.mf.make_rdm1())
        _polish(mf)
        return grad.from_scf(mf, options, reference=previous)

    parent = solve(mol)
    branch = grad.topology(parent)
    pair = (0, 1)
    dr = direction(mol)
    v, _, axis = fld.perturbation(mol, 'electric')
    mixed = dlpno_field.nuclear_hessian(parent, [dr, np.zeros_like(dr)],
                                        fields=[np.zeros(3), axis],
                                        resolve_pairs=True, backend=backend)
    static = dlpno_field.hessian(parent, v, backend=backend)
    rows = [mixed, mixed.pair(*pair)]

    def evaluate(t):
        displaced = mol.copy().set_geom_(mol.atom_coords()+t*dr, unit='Bohr')
        evals = []
        for m, potential in [(displaced, None), (mol, t*v)]:
            obj = solve(m, potential, previous=parent)
            changed = [k for k, x in grad.topology(obj).items() if branch[k] != x]
            if changed:
                raise RuntimeError(f'Step {t} changed {changed}')
            if potential is None:
                g = obj.nuc_grad_method(method='direct')
                total = g.kernel(atmlst=[2])
                f = g.fragment_gradients.pairs[pair]
                evals.append([total[0] @ dr[2], f[0] @ dr[2]])
            evals.append([-dlpno_field.kernel(obj, pair=p).dipole() @ axis
                          for p in (None, pair)])
        return np.array(evals).T

    def central(h):
        return (evaluate(h)-evaluate(-h))/(2*h)

    first = central(step)
    second = central(step/2)
    control = (4*second-first)/3
    analytic = np.stack([x.total[np.triu_indices(2)] for x in rows])
    return dict(case=case, step=step, backend=backend,
                analytic=analytic.tolist(), reference=control.tolist(),
                delta=abs(analytic-control).tolist(), change=abs(first-second).tolist(),
                stationary_error=abs(float(static.total[0, 0]-mixed.total[1, 1])),
                second_residual=max(info.get('mp2', {}).get('second_residual', 0.)
                                    for info in mixed.diagnostics))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=('trimer', 'gross', 'helium', 'water_h2', 'dimer'))
    p.add_argument('--step', type=float, default=1.e-4)
    p.add_argument('--backend', choices=('numpy', 'cupy'), default='numpy')
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
