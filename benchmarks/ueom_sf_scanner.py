"""Check tracked SF gradients against independent PySCF energies and geomeTRIC.

    python -m benchmarks.ueom_sf_scanner --cpu-only
    python -m benchmarks.ueom_sf_scanner
"""
import argparse
import json

import numpy as np
from pyscf import df, gto, scf
from pyscf.cc import dfuccsd, eom_uccsd

from electrolites.ueom_sf_scanner import Scanner


# lower or raise the spin of a high-spin CH2 or NH2 reference in the yz plane
CASES = {'C': (94, 3, -1, 6), 'N': (92, 0, 1, 5)}


def molecule(center, degrees, radius=None):
    spin, distance = {'C': (2, 1.10), 'N': (1, 1.03)}[center]
    angle = np.deg2rad(degrees/2)
    y, z = (distance if radius is None else radius)*np.array([np.sin(angle), np.cos(angle)])
    atom = [(center, (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]
    return gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)


def _mf(mol, method):
    mf = getattr(scf, method)(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-9, 200
    return mf


def host_energy(mol, method, delta_ms, index):
    """Fresh PySCF CCSD and full right Jacobian for the target polarization."""
    mf = _mf(mol, method).run(conv_tol=1.e-14, conv_tol_grad=1.e-11)
    if not mf.converged:
        raise RuntimeError('host HF did not converge')
    cc = dfuccsd.UCCSD(mf.to_uhf(), frozen=1)
    cc.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1.e-12, 1.e-10, 160
    eris = cc.ao2mo()
    cc.kernel(eris=eris)
    if not cc.converged:
        raise RuntimeError('host CCSD did not converge')
    obj = eom_uccsd.EOMEESpinFlip(cc)
    imds = obj.make_imds(eris)
    # Label all columns with PySCF's own spin-block packing.
    singles, doubles = obj.vector_to_amplitudes(np.ones(obj.vector_size()))
    ab, ba = singles
    baaa, aaba, abbb, bbab = doubles
    labels = obj.amplitudes_to_vector((-ab, ba), (baaa, -aaba, -abbb, bbab))
    select = labels == delta_ms
    jac = np.column_stack([obj.matvec(v, imds)[select]
                           for v in np.eye(obj.vector_size())[select]])
    roots = np.linalg.eigvals(jac)
    roots = roots[np.argsort(roots.real)]
    if abs(roots[index].imag) > 1.e-8 or np.min(abs(np.delete(roots, index)-roots[index])) < 1.e-5:
        raise RuntimeError('complex or unresolved PySCF root')
    return float(cc.e_tot + roots[index].real)


def host_reference(method, center, step=5.e-5):
    """Fixed indices on each side. Differentiate the final energy in Bohr."""
    angle, index, delta, _ = CASES[center]
    first = host_energy(molecule(center, angle), method, delta, index)
    mol = molecule(center, 102)
    last = host_energy(mol, method, delta, index+1)

    def displaced(axis, dx):
        coords = mol.atom_coords()
        coords[1, axis] += dx
        other = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return host_energy(other, method, delta, index+1)

    # The molecular plane and H exchange fix all but two components.
    dy, dz = [(displaced(i, step)-displaced(i, -step))/(2*step) for i in (1, 2)]
    g = np.array([[0., 0., -2*dz], [0., dy, dz], [0., -dy, dz]])
    return [first, last], g


def crossing(method, center, cpu_only=False):
    """Different host and device HF inputs exercise both scanner routes."""
    energies, reference = host_reference(method, center)
    if cpu_only:
        return dict(method=method, center=center, host_Eh=energies,
                    host_gradient=reference.tolist())
    angle, index, delta, nroots = CASES[center]
    mf = _mf(molecule(center, angle), method)
    if (center == 'C') == (method == 'ROHF'):
        mf = mf.to_gpu()
    scan = Scanner(mf, index, nroots=nroots, delta_ms=delta, frozen=1)
    first, _ = scan(mf.mol)
    initial = scan.result.index
    last, g = scan(molecule(center, 102))
    if (initial, scan.result.index) != (index, index+1) or scan.result.delta_ms != delta:
        raise RuntimeError('the tracked polarization or final assignment changed')
    de = float(np.max(abs(np.array([first, last])-energies)))
    dg = float(np.max(abs(g-reference)))
    score = float(scan.selection.scores[index+1])
    if not (de < 2.e-8 and dg < 2.e-6 and score > .98):
        raise RuntimeError(f'inconsistent scan de={de} dg={dg} score={score}')
    return dict(method=method, center=center, hf=getattr(mf, 'device', 'cpu'),
                delta_ms=delta, indices=[index, index+1],
                score=score, energies_Eh=[first, last], dE_Eh=de, dG_Eh_Bohr=dg)


def optimize():
    """Optimize the second lowering root of CH2 in a three-root window."""
    from pyscf.geomopt import geometric_solver
    mf = _mf(molecule('C', 116, 1.08), 'UHF')
    scan = Scanner(mf, 1, nroots=3, frozen=1)
    history = []

    def record(env):
        k, scores = scan.selection.index, scan.selection.scores
        history.append(dict(index=k, energy=scan.e_tot,
                            max_gradient=float(abs(scan.result.gradient).max()),
                            score=None if scores is None else float(scores[k])))

    ok, final = geometric_solver.kernel(scan, maxsteps=16, callback=record)
    if not (ok and scan.converged and len(history) > 1
            and scan.e_tot < history[0]['energy'] and history[-1]['max_gradient'] < 4.5e-4
            and np.allclose(scan.mol.atom_coords(), final.atom_coords(), atol=1.e-7, rtol=0.)):
        raise RuntimeError('geomeTRIC convergence or final geometry check failed')
    xyz = final.atom_coords(unit='Angstrom')
    bonds = xyz[1:] - xyz[0]
    lengths = np.linalg.norm(bonds, axis=1)
    angle = np.rad2deg(np.arccos(bonds[0] @ bonds[1]/np.prod(lengths)))
    return dict(history=history, lengths_A=lengths.tolist(), angle_deg=angle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cpu-only', action='store_true')
    mode.add_argument('--scan-only', action='store_true')
    mode.add_argument('--opt-only', action='store_true')
    args = parser.parse_args()
    if not args.opt_only:
        for method in ('UHF', 'ROHF'):
            for center in ('C', 'N'):
                print(json.dumps(crossing(method, center, args.cpu_only)), flush=True)
    if not (args.cpu_only or args.scan_only):
        print(json.dumps(optimize()), flush=True)


if __name__ == '__main__':
    main()
