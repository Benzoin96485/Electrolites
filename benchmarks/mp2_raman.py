"""Check analytic MP2 static response with independent finite-field PySCF runs."""
import argparse
import json
from math import factorial
from types import SimpleNamespace

import numpy as np
from pyscf import lib, mp
from pyscf.grad import mp2 as grad_mp2
from pyscf.scf import cphf

from benchmarks.mp2_raman_orca import CASES
from benchmarks.mp2_vcd import reference, solve
from electrolites import mp2_raman


def field_reference(mf, field):
    """Include the external scalar potential in both energy and AO gradient."""
    m = mf.mol
    h = mf.get_hcore()+np.einsum('x,xij->ij', field, m.intor('int1e_r', 3))
    finite = solve(m, h, mf.make_rdm1())
    # Use PySCF's own MP2 gradient. Supply the derivative of the external
    # scalar potential with respect to its two Gaussian centers.
    grad = finite.nuc_grad_method()
    generator = grad.hcore_generator(m)
    dr = -m.intor('int1e_irp', 9).reshape(3, 3, m.nao, m.nao)
    dr = np.einsum('x,xaji->aij', field, dr)

    def with_field(atom):
        p, q = m.aoslice_by_atom()[atom, 2:]
        h1 = generator(atom)
        h1[:, p:q] += dr[:, p:q]
        h1[:, :, p:q] += dr[:, p:q].transpose(0, 2, 1)
        return h1

    grad.hcore_generator = lambda *args: with_field
    finite.nuc_grad_method = lambda: grad
    return finite


def _precise(fvind, energies, occupations, rhs, **kwargs):
    # A gradient accurate for ordinary geometry optimization can lose
    # many digits after two further field differences. Avoid premature
    # Krylov termination by rescaling the RHS of the linear system.
    scale = 1.e7
    z = cphf.solve(fvind, energies, occupations, rhs*scale,
                   max_cycle=100, tol=1.e-10)[0]/scale
    gap = energies[occupations == 0, None]-energies[occupations > 0]
    # A small Krylov space may terminate before it spans the last
    # weak direction. Re-solve for the actual defect before taking
    # further differences of the gradient.
    for _ in range(2):
        defect = z*gap+rhs+fvind(z)
        remaining = np.max(abs(defect))
        if not np.isfinite(remaining) or remaining < 1.e-14:
            break
        scale = 1.e4/remaining
        z += cphf.solve(fvind, energies, occupations, defect*scale,
                        max_cycle=100, tol=1.e-10)[0]/scale
    residual = np.max(abs(z*gap+rhs+fvind(z)))
    if not np.isfinite(residual) or residual > 1.e-10:
        raise RuntimeError(f'insufficiently converged MP2 adjoint ({residual:.3g})')
    return z, None


def finite(mf, frozen, direction, h, radius=4, precise=True, *, order=3):
    """Directional derivatives of total energy through order, gradient through order-1."""
    nodes = np.arange(-radius, radius+1, dtype=float)
    m, e, g = mf.mol, [], []
    for k in nodes:
        field = k*h*direction
        state = field_reference(mf, field)
        model = mp.MP2(state, frozen=frozen).run()
        e.append(model.e_tot-m.atom_charges() @ m.atom_coords() @ field)
        # This test harness is serial. Limit the override to grad.mp2's
        # reference to the solver, leaving the public CPHF solver intact.
        solver = SimpleNamespace(solve=_precise) if precise else cphf
        with lib.temporary_env(grad_mp2, cphf=solver):
            force = model.nuc_grad_method().kernel()
        g.append(force-np.outer(m.atom_charges(), field))
    e = np.array(e)-e[radius]
    g = np.array(g)-g[radius]
    # Exact monomial stencils, with the constant part removed before summing.
    a = np.vander(nodes, increasing=True).T

    def weights(order):
        w = np.linalg.solve(a, np.eye(len(nodes))[order])
        return (w+(-1)**order*w[::-1])*(.5*factorial(order)/h**order)

    return ([-weights(j) @ e for j in range(1, order+1)],
            -np.einsum('k,kai->ai', weights(order-1), g))


def check(mf, frozen, h, gpu=False, *, precise=True):
    d = np.array([.43, -.73, .51])
    d /= np.linalg.norm(d)
    a = mp2_raman.tensors(mf.to_gpu() if gpu else mf, frozen=frozen)
    energy, gradient = finite(mf, frozen, d, h, precise=precise)
    return dict(step=h, gpu=gpu, mu=float(abs(energy[0]-a['dipole'] @ d)),
                alpha=float(abs(energy[1]-d @ a['alpha'] @ d)),
                beta=float(abs(energy[2]-np.einsum('ijk,i,j,k', a['beta'], d, d, d))),
                raman=float(np.max(abs(gradient-np.einsum('aixy,x,y->ai', a['derivative'], d, d)))),
                translation=float(abs(a['derivative'].sum(axis=0)).max()),
                permutation=a['beta_asymmetry'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float, nargs='+', default=[.003])
    parser.add_argument('--default-adjoint', action='store_true')
    parser.add_argument('--case', choices=list(CASES), nargs='+', default=list(CASES))
    args = parser.parse_args()
    for name in args.case:
        xyz, basis, frozen = CASES[name]
        mf = reference(xyz, basis)
        for step in args.step:
            result = check(mf, frozen, step, args.gpu, precise=not args.default_adjoint)
            print(json.dumps(dict(name=name, **result)), flush=True)


if __name__ == '__main__':
    main()
