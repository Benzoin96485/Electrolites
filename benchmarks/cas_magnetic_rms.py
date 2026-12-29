"""RMS-CASPT2 root rotations in carbon. Set BLAS/OpenMP threads before launch.

    python -m benchmarks.cas_magnetic_rms
    python -m benchmarks.cas_magnetic_rms --controls
"""
import argparse
import copy
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from pyscf import gto, lib, mcscf, scf

from electrolites import mrpt2_multistate as ms
from electrolites.cas_magnetic import CASReference
from electrolites.isc.soc import SpinState


def carbon():
    mf = scf.addons.frac_occ(scf.RHF(gto.M(atom='C', basis='6-31g', verbose=0)))
    mf.run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 3, (2, 0)).state_average_([1/3]*3)
    mc.conv_tol, mc.conv_tol_grad = 1e-12, 1e-7
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('carbon CASSCF did not converge')
    return CASReference(mf, 3, 2, {1: 3, 0: 6}, mo_coeff=mc.mo_coeff)


def rotate(reference, seed):
    """Independent real orthogonal transformations within 3P and 1D."""
    new = copy.copy(reference)
    new.sectors = {}
    rng = np.random.default_rng(seed)
    for key, states in reference.sectors.items():
        n = 3 if states[0].s == 1 else 5
        u = np.linalg.qr(rng.normal(size=(n, n)))[0]
        e = np.mean([x.energy for x in states[:n]])
        new.sectors[key] = [
            SpinState(states[0].s, sum(c[i]*s.highest for i, s in enumerate(states[:n])),
                      key, new.ncas, e) for c in u.T] + states[n:]
    return new


def main(controls=False):
    ref = carbon()
    systems = [ref] + [rotate(ref, seed) for seed in (4, 923)]
    for mode in (['strict', 'weights', 'rms'] if controls else ['rms']):
        with ExitStack() as stack:
            if mode != 'rms':
                # Diagnostic only. Retain arbitrary numerical Fock eigenvectors.
                stack.enter_context(patch.object(ms, '_rms_gauge', lambda w, u, e, ci: u))
            if mode == 'strict':
                def strict(h, zeta):
                    w = np.equal.outer(h, h)
                    return w / w.sum(axis=1, keepdims=True)
                stack.enter_context(patch.object(ms, 'xdw_weights', strict))
            for case, system in enumerate(systems):
                x = system.interaction('rms-caspt2', backend='gpu')
                if case == 0:
                    baseline = x.levels_cm
                j = np.split(x.levels_cm, [1, 4, 9, 14])
                spread = max(np.ptp(v) for v in j[:3])
                delta = max(abs(x.levels_cm - baseline))
                print(f'{lib.num_threads()} {mode} case {case} 3P {spread:.9g} '
                      f'1D {np.ptp(j[3]):.9g} max_delta {delta:.9g} cm^-1', flush=True)
                if mode == 'rms' and (spread >= .05 or delta >= 1e-3):
                    raise RuntimeError('RMS-CASPT2 spectrum depends on the input basis')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', action='store_true')
    main(parser.parse_args().controls)
