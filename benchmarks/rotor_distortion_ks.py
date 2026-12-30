"""KS distortion from independent displacements in three internal directions.

python -m benchmarks.rotor_distortion_ks
python -m benchmarks.rotor_distortion_ks --gpu --grid-check
"""
import argparse
from itertools import combinations

import numpy as np
from pyscf import dft, gto

from electrolites import anharmonic as an
from electrolites import rotor_distortion as rd


def reference(name, level=3, gpu=False):
    """RKS water and UKS amidogen at stationary structures in bohr."""
    if name == 'nh2':
        sym, spin, xc = 'N', 1, 'pbe0'
        a, y, z = -.030242093163420, 1.537010233048326, 1.32692526386186
    elif name == 'h2o':
        sym, spin, xc = 'O', 0, 'lda,vwn'
        a, y, z = -.019844110543712, 1.4559889591938158, 1.2742983657967
    else:
        raise ValueError(name)
    mol = gto.M(atom=f'{sym} 0 0 {a}; H 0 {y} {z}; H 0 {-y} {z}', unit='Bohr',
                spin=spin, basis='sto3g', verbose=0)
    mf = dft.UKS(mol) if spin else dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = level
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf_tol = 1.e-15
        # GPU4PySCF can use a different grid for response equations.
        mf.cphf_grids = mf.grids
    return mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)


def numerical(mf, moving=False):
    """Independent internal Hessian via gradients at two displacement steps."""
    x = mf.mol.atom_coords()
    m = an._mass(mf.mol, None)
    # Inverse-mass weighted gradients of half the three squared
    # interatomic distances span the vibration subspace of a bent triatomic.
    q = np.zeros((3, 3, 3))
    for i, (a, b) in enumerate(combinations(range(3), 2)):
        q[i, a] = (x[a]-x[b])/m[a]
        q[i, b] = (x[b]-x[a])/m[b]
    p = np.linalg.qr(q.reshape(3, -1).T)[0]

    def gradient(pos):
        trial = an._displaced(mf, pos)
        if not moving:
            trial.grids.coords = mf.grids.coords.copy()
            trial.grids.weights = mf.grids.weights.copy()
        trial.kernel(dm0=mf.make_rdm1())
        if not trial.converged:
            raise RuntimeError('unconverged displaced KS reference')
        if not moving:
            np.testing.assert_equal(trial.grids.coords, mf.grids.coords)
            np.testing.assert_equal(trial.grids.weights, mf.grids.weights)
        return trial.nuc_grad_method().set(grid_response=moving).kernel().ravel()

    def hessian(step):
        v = (p.T*step).reshape(3, 3, 3)
        k = np.array([(gradient(x+d)-gradient(x-d)) @ p/(2*step) for d in v])
        return p @ ((k+k.T)/2) @ p.T

    big, small = hessian(.004), hessian(.002)
    return [rd.from_hessian(x, m, h) for h in (big, small, (4*small-big)/3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-check', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', choices=('h2o', 'nh2'))
    args = parser.parse_args()
    for name in ([args.case] if args.case else ['h2o', 'nh2']):
        for level in ((3, 5) if args.grid_check else (3,)):
            mf = reference(name, level)
            exact = rd.from_scf(mf)
            print(name, level, 'response residual', exact['response_residual'], flush=True)
            if args.gpu:
                import cupy as cp

                obj = reference(name, level, gpu=True)
                assert isinstance(obj.mo_coeff, cp.ndarray)
                device = rd.from_scf(obj)
                print(name, level, 'GPU residual', device['response_residual'],
                      'CPU/GPU difference (cm^-1)',
                      abs(device['tau']-exact['tau']).max()*an.CM, flush=True)
            for moving in ([False, True] if args.grid_check else [False]):
                if level == 5 and not moving:
                    continue
                for step, approx in zip(('.004', '.002', 'extrapolated'), numerical(mf, moving)):
                    print(name, level, 'moving' if moving else 'fixed', step,
                          'errors tau and omega (cm^-1)',
                          abs(exact['tau']-approx['tau']).max()*an.CM,
                          abs(exact['omega']-approx['omega']).max()*an.CM, flush=True)


if __name__ == '__main__':
    main()
