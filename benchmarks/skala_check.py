"""Compare Electrolites Skala with Microsoft's PySCF implementation.

Use separate environments for --reference and --device. See docs/M6_SKALA.md.
This script intentionally records numerical results only.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

MOLECULES = [
    ('water', 'O 0 0 0; H .961 0 .015; H -.251 .927 -.06', 0),
    ('amidogen', 'N 0 0 0; H 1.021 .03 0; H -.285 .996 .055', 1)]
ECP_MOLECULES = [
    ('HI', 'I 0 0 0; H 1.68 .06 .13', 0),
    ('CdH', 'Cd 0 0 0; H 1.85 .12 -.07', 1)]
DIGEST = '0c8432ac3f03c8f1276372df9aca5b7ee7f8939d47a8789eb158976e89aa0606'


def reference_model(checkpoint):
    from skala.functional.load import TracedFunctional
    import torch
    return TracedFunctional.load(checkpoint, device=torch.device('cpu'), expected_hash=DIGEST)


def calculation(mol, level, options, model):
    if options.reference:
        from skala.pyscf.dft import SkalaRKS, SkalaUKS
        obj = (SkalaUKS if mol.spin else SkalaRKS)(mol, model)
        obj.grids.level = level
        d3 = obj.with_dftd3.get_energy()
    else:
        from electrolites import skala
        obj = skala.ks(mol, options.checkpoint, device=options.device, level=level)
        d3 = obj.get_dispersion()
    obj.conv_tol = 1.e-8
    obj.conv_tol_grad = 1.e-6
    dm = obj.get_init_guess(key='atom' if options.def2_ecp else obj.init_guess)
    v = obj.get_veff(mol, dm)
    energy = obj.kernel(dm0=dm)
    if not obj.converged:
        raise RuntimeError(f'{mol.atom}, level {level}: SCF did not converge')
    grad = obj.nuc_grad_method().kernel()
    result = dict(atom=mol.atom, spin=mol.spin, level=level, ngrid=int(obj.grids.size),
                  e_d3=d3, initial_exc=float(v.exc), initial_v_norm=float(np.linalg.norm(v)),
                  energy=float(energy), gradient=grad.tolist(), cycles=int(obj.cycles))
    if options.fd:
        direction = np.random.default_rng(mol.spin + 731).normal(size=(mol.natm, 3))
        direction /= np.linalg.norm(direction)
        result['direction'] = direction.tolist()
        result['analytic'] = float((direction * grad).sum())
        result['central'] = []
        dm = obj.make_rdm1()
        for step in (.004, .002, .001):
            energies = []
            for h in (-step, step):
                moved = mol.set_geom_(mol.atom_coords()+h*direction, unit='Bohr', inplace=False)
                obj.reset(moved)
                energies.append(float(obj.kernel(dm0=dm)))
                if not obj.converged:
                    raise RuntimeError(f'failed displacement {h} for {mol.atom}')
                if obj.grids.size != result['ngrid']:
                    raise RuntimeError('a displacement changed the number of grid points')
            result['central'].append([step, *energies])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', action='store_true', help='use the official Microsoft package')
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--levels', nargs='+', type=int, default=(0, 1, 2, 3))
    p.add_argument('--fd', action='store_true', help='also check reoptimized SCF at three step sizes')
    p.add_argument('--def2-ecp', action='store_true', help='check HI and doublet CdH')
    p.add_argument('--basis', choices=('def2-svp', 'def2-tzvp'), default='def2-svp')
    options = p.parse_args()
    if options.reference and options.device != 'cpu':
        p.error('the independent reference uses the CPU checkpoint')
    model = reference_model(options.checkpoint) if options.reference else None
    packages = ['torch', 'pyscf'] + (['skala', 'dftd3'] if options.reference else ['pyscf-dispersion'])
    results = {}
    for level in options.levels:
        for name, atom, spin in (ECP_MOLECULES if options.def2_ecp else MOLECULES):
            ecp = {atom.split()[0]: options.basis} if options.def2_ecp else {}
            mol = gto.M(atom=atom, spin=spin, basis=options.basis, ecp=ecp, verbose=0)
            case = calculation(mol, level, options, model)
            if options.def2_ecp:
                case.update(charges=mol.atom_charges().tolist(), electrons=mol.nelectron,
                            core=mol.atom_nelec_core(0))
            results[f'{name}-{level}'] = case
            print(name, level, case['energy'], case['cycles'], flush=True)
    data = dict(versions={p: version(p) for p in packages}, device=options.device,
                reference=options.reference, basis=options.basis, cases=results)
    if options.def2_ecp:
        data.update(guess='atom')
    options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
