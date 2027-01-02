"""Re-solve CASCI and CASPT2-K at fixed input orbitals in finite fields.

    python -m benchmarks.caspt2k_casci [--gpu]

Positive and negative field points use fresh CAS vectors. The optional
GPU run uses the GPU for the analytic PT2 response and independent host
energy calculations for the finite differences.
"""
import argparse
import copy

import numpy as np
from pyscf import ao2mo
from pyscf.fci import direct_spin1, spin_op

from benchmarks.caspt2k_response import checkpoint, solve


def state(mc, root):
    return mc.ci[root] if isinstance(mc.ci, (list, tuple)) else mc.ci


def reference(mc, root, op=None, strength=0.):
    """Recompute a fixed-orbital root and check the actual eigenvector residual."""
    mol = mc.mol
    r = copy.copy(mc)
    r.canonicalization = False
    r.fcisolver = copy.copy(mc.fcisolver)
    r.fcisolver.nroots = root+1
    r.fcisolver.conv_tol = 1.e-14
    r.fcisolver.conv_tol_residual = 1.e-13
    r.ci = None
    if op is not None:
        field_h = mc.get_hcore()+strength*op
        r.get_hcore = lambda *args: field_h
    r.kernel(mc.mo_coeff.copy())
    if not r.converged:
        raise ArithmeticError('unconverged field CASCI')
    c = state(r, root)
    n, ne = r.ncas, r.nelecas
    h, core = r.get_h1eff()
    g = ao2mo.restore(1, r.get_h2eff(), n)
    mat = direct_spin1.absorb_h1e(h, g, n, ne, .5)
    e = np.atleast_1d(r.e_tot)[root]-core
    residual = direct_spin1.contract_2e(mat, c, n, ne) - e*c
    if np.linalg.norm(residual) > 1.e-10:
        raise ArithmeticError('inaccurate CASCI eigenvector at a field point')
    s = mol.spin*.5
    if np.linalg.norm(spin_op.contract_ss(c, n, ne) - s*(s+1)*c) > 1.e-9:
        raise ArithmeticError('wrong spin at a field point')
    if op is not None and abs(np.vdot(c, state(mc, root))) < .98:
        raise ArithmeticError('the root changed in the finite field')
    return r


def finite_field(mc, op, *, root=0, step=4.e-5, **options):
    """Central differences and extrapolation of the recomputed total energy."""
    def energy(x):
        m = reference(mc, root, op, x)
        return solve(m, root=root, **options).e_tot

    def diff(h):
        return (energy(h)-energy(-h))/(2.*h)

    coarse, fine = diff(step), diff(.5*step)
    return np.array([coarse, fine, (4.*fine-coarse)/3.])


def random_op(mc):
    a = np.random.default_rng(17).normal(size=mc.get_hcore().shape)
    return .5*(a+a.T)


CASES = (
    ('ch2', {}),
    ('ch2', dict(nfrozen=1, coupled=False, active_basis='natural')),
    ('ch4', dict(active_basis='canonical')),
    ('ch4', dict(root=1, shift=.2, imag_shift=.15)),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for name, opts in CASES:
        mc = reference(checkpoint(name), opts.get('root', 0))
        pt = solve(mc, backend='gpu' if args.gpu else 'cpu', **opts)
        p = pt.casci_properties()
        fixed = pt.fixed_reference_properties()
        r = mc.mol.intor_symmetric('int1e_r', comp=3)
        ops = [*r, random_op(mc), mc.mol.intor_symmetric('int1e_ovlp')]
        fd = np.array([finite_field(mc, op, **opts) for op in ops])
        actual = p.one_body(ops, ao_repr=True)
        err = abs(actual[:, None]-fd)
        print(name, opts, 'gap', p.casci_gap, 'metric margin', p.metric_margin)
        print('dipoles fixed', fixed.dipole(), 'CASCI', p.dipole(), 'norm z',
              np.linalg.norm(p.ci_multiplier))
        print('errors xyz, random, overlap at h, h/2 and extrapolated',
              np.stack([err[:3].max(axis=0), *err[3:]]), flush=True)
        if not np.all(err[:, -1] < 1.e-8):
            raise ArithmeticError('CASCI field check failed')


if __name__ == '__main__':
    main()
