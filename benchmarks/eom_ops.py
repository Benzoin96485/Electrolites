"""Small chiral EOM-CCSD controls with two to four electrons in four orbitals."""
import argparse

import numpy as np
from pyscf import cc, fci, gto, scf

from pyscf.cc import eom_uccsd, uccsd_rdm
from scipy.linalg import eig

from electrolites.ueom_dyson import _pair
from electrolites.ueom_properties import _densities
from electrolites import eom_ops

# An asymmetric tetrahedron, without an inversion or mirror plane.
GEOM = 'H 0 0 0; H 0 0 .70; H .9 .23 .15; H 1.04 .76 .71'


def reference(charge, *, restricted):
    mol = gto.M(atom=GEOM, charge=charge, spin=charge % 2, basis='sto-3g',
                verbose=0, parse_arg=False)
    mf = (scf.RHF if restricted else scf.UHF)(mol).run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def dense(mc, n):
    """Explicit spin-conserving UCCSD Jacobian for the small controls."""
    mc.solve_lambda()
    assert mc.converged_lambda
    obj = eom_uccsd.EOMEESpinKeep(mc)
    h = obj.make_imds()
    matrix = np.column_stack([obj.matvec(v, h) for v in np.eye(obj.vector_size())])
    energy, left, right = eig(matrix, left=True, right=True)
    ix = np.argsort(energy.real)[:n]
    if max(abs(energy[ix].imag)) > 1.e-10:
        raise RuntimeError('complex root in this example')
    e = energy[ix].real
    right = right[:, ix].T.real
    left = _pair(e, right, e, left[:, ix].T.real)
    lam = mc.amplitudes_to_vector(mc.l1, mc.l2)

    def gamma(*args):
        blocks = uccsd_rdm._gamma1_intermediates(mc, *args)
        return [np.block([[oo, ov], [vo, vv]]) for oo, ov, vo, vv in zip(*blocks)]

    forward, reverse = [], []
    for r, lv in zip(right, left):
        g, k = _densities(mc.t1, mc.t2, mc.l1, mc.l2, *mc.vector_to_amplitudes(r),
                          *mc.vector_to_amplitudes(lv), -lam @ r, gamma, np.einsum)
        forward.append(g)
        reverse.append(k)
    return dict(e=e, right=right, left=left, r0=-right @ lam, dm_0k=tuple(map(np.stack, zip(*forward))),
                dm_k0=tuple(map(np.stack, zip(*reverse))))


def solve(mf, *, gpu=False, n=3, core=None, frozen=None):
    if gpu:
        if mf.mo_coeff.ndim == 2:
            from gpu4pyscf.cc.ccsd_incore import CCSD
            from electrolites import eom_gpu
            mc = CCSD(mf.to_gpu(), frozen=frozen)
        else:
            from electrolites.dfuccsd import DFUCCSD
            mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    else:
        mc = cc.UCCSD(mf, frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1.e-12, 1.e-10, 160
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('CCSD did not converge')
    if not gpu:
        p = dense(mc, n)
    elif mf.mo_coeff.ndim == 2:
        _, p = eom_gpu.eomee_singlet_properties(mc, n, conv_tol=1.e-12, with_density=True)
    else:
        p = mc.eomee_properties(n, core=core, with_density=True)
    return mc, p


def exact(mf, n=3, *, singlet=True):
    """Two-electron reference from the full-CI problem."""
    c, mol = mf.mo_coeff, mf.mol
    solver = fci.FCI(mf, singlet=singlet)
    energy, vectors = solver.kernel(nroots=n+1)
    if not np.all(solver.converged):
        raise RuntimeError('FCI did not converge')
    density = []
    for state in vectors[1:]:
        dm = fci.direct_spin1.trans_rdm1(vectors[0], state, c.shape[1], mol.nelec)
        density.append(c @ dm @ c.T)
    return energy[1:]-energy[0], np.asarray(density)


def run(gpu):
    for charge in (2, 1, 0):
        mf = reference(charge, restricted=gpu and charge != 1)
        n = 6 if charge == 2 and not gpu else 3
        mc, p = solve(mf, gpu=gpu, n=n)
        lines = eom_ops.analyze(mc, p, gpu=gpu, semiclassical=True)
        print(charge, lines['energy'], lines['R_velocity_cgs'], lines['R_semiclassical_cgs'], flush=True)
        if charge == 2:
            e, a = exact(reference(2, restricted=True), n, singlet=gpu)
            ref = eom_ops.from_ao(mf.mol, e, a, a.transpose(0, 2, 1), semiclassical=True)
            print('exact', e, ref['R_semiclassical_cgs'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    run(parser.parse_args().gpu)
