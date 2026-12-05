"""Fresh closed-shell GPU DLPNO energy and analytic gradient.

Run from an allocated GPU node; see docs/DLPNO_MULTIGPU_VALIDATED.md.
The default is a small water molecule, not a capacity benchmark.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('1', '4'), default='1')
    parser.add_argument('--xyz', type=Path, help='XYZ geometry in Angstrom')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--charge', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new path')

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    profiles = json.loads((root/'benchmarks/dlpno_multigpu_profiles.json').read_text())
    os.environ.update(profiles['profiles'][args.profile])
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible:
        os.environ['DLPNO_RESIDENT_DEVICE_SELECTORS'] = visible

    # Set before GPU4PySCF imports; the correlation workers bind separately.
    import pyscf.__config__ as config
    config.num_devices = 1
    import numpy as np
    import cupy as cp
    from pyscf import gto
    from gpu4pyscf import scf
    from electrolites.dlpno.local_gpu import LocalGPUDLPNO

    expected = int(args.profile)
    if cp.cuda.runtime.getDeviceCount() != expected:
        parser.error(f'Profile {args.profile} requires exactly {expected} visible GPU(s)')
    atom = (str(args.xyz.resolve()) if args.xyz else
            'O 0 0 0; H 0 .76 .59; H .07 -.75 .57')
    mol = gto.M(atom=atom, basis=args.basis, charge=args.charge, spin=0, verbose=0)
    begin = time.perf_counter()
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 150
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('DF-RHF did not converge')
    scf_seconds = time.perf_counter()-begin
    local = LocalGPUDLPNO(
        mf, pno='normal', triples='t1', frozen_core=True, localizer='boys',
        ri_backend='gpu', lmo_cut=1e-6, pao_cut=1e-6, cache_bytes=8 << 30,
        E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150,
        T_CUT_ITER=0., LOCAL_CONVERGENCE=1e-12, verbose=0)
    gradient = local.nuc_grad_method(
        backend='numpy', response_backend='gpu', ri_backend='gpu',
        triples_backend='cupy', ccsd_primal_backend='gpu',
        ccsd_adjoint_backend='cupy', triples_primal_backend='gpu',
        checkpoint_ccsd=True, checkpoint_pnos=True, krylov_memory_mib=8192)
    cp.cuda.Device(0).synchronize()
    begin = time.perf_counter()
    energy, de = gradient.energy_and_gradient()
    cp.cuda.Device(0).synchronize()
    seconds = time.perf_counter()-begin
    if not np.isfinite(energy) or de.shape != (mol.natm, 3) or not np.isfinite(de).all():
        raise FloatingPointError('Invalid energy or gradient')
    report = dict(
        energy_eh=energy, gradient_eh_per_bohr=de.tolist(),
        natm=mol.natm, nao=mol.nao, basis=args.basis, profile=args.profile,
        scf_seconds=scf_seconds, energy_and_gradient_seconds=seconds,
        timing_scope='Fresh local setup including Boys; shared correlation forward, all responses and cleanup. SCF timed separately.',
        gradient_timings=gradient.timings, energy_components=gradient.energy_components,
        shared_forward=gradient.diagnostics['shared_forward'],
        independent_energy_check=gradient.diagnostics['independent_energy_check'],
        translation_residual=float(np.max(abs(de.sum(axis=0)))),
        rotation_residual=float(np.max(abs(np.cross(mol.atom_coords(), de).sum(axis=0)))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    print(f'Energy {energy:.12f} Eh; gradient {de.shape}; result: {args.output}')


if __name__ == '__main__':
    main()
