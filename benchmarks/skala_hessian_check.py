"""Analytic Skala curvatures and independent Microsoft gradient/dipole differences.

Run with --reference in the Microsoft CPU environment.  The other modes
use Electrolites.  The grid, geometries, basis and tolerances are common.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import ECP_MOLECULES, MOLECULES, reference_model


def _scf(mol, opts, level, model, dm=None):
    if opts.reference:
        from skala.pyscf.dft import SkalaRKS, SkalaUKS
        obj = (SkalaUKS if mol.spin else SkalaRKS)(mol, model)
        obj.grids.level = level
    else:
        from electrolites import skala
        obj = skala.ks(mol, opts.checkpoint, level=level, device=opts.device)
    obj.conv_tol, obj.conv_tol_grad = 1.e-8, 1.e-7
    obj.kernel(dm0=dm)
    if not obj.converged:
        raise RuntimeError(f'Skala did not converge for {mol.atom}')
    return obj


def _occ(mf):
    coeff, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if occ.ndim == 1:
        coeff, occ = coeff[None], occ[None]
    return [c[:, o > 0] for c, o in zip(coeff, occ)]


def _differences(mf, opts, level, model):
    """Store signed first derivatives for replay without either checkpoint."""
    mol = mf.mol
    coords = mol.atom_coords()
    dm = mf.make_rdm1()
    if level == 0:
        directions = np.eye(coords.size).reshape(-1, *coords.shape)
    else:
        directions = np.random.default_rng(238+mol.spin).normal(size=(1, *coords.shape))
        directions /= np.linalg.norm(directions)
    rows = []
    for step in (.004, .002, .001):
        records = []
        smallest = 1.
        for direction in directions:
            for sign in (-1., 1.):
                xyz = coords + sign*step*direction
                displaced = mol.set_geom_(xyz, unit='Bohr', inplace=False)
                obj = _scf(displaced, opts, level, model, dm)
                ovlp = gto.intor_cross('int1e_ovlp', mol, displaced)
                for left, right in zip(_occ(mf), _occ(obj)):
                    singular = np.linalg.svd(left.T @ ovlp @ right, compute_uv=False)
                    smallest = min(smallest, float(singular.min()))
                grad = obj.nuc_grad_method().kernel()
                mu = obj.dip_moment(unit='AU', verbose=0)
                records.append([*grad.ravel(), *mu])
        print('    step', step, 'n SCFs', len(records), 'min overlap', smallest, flush=True)
        rows.append(dict(step=step, samples=records, min_overlap=smallest))
    return dict(directions=directions.tolist(), differences=rows)


def _analytic(mf):
    obj = mf.Hessian()
    h = obj.kernel()
    out = dict(hessian=h.tolist(), dipole_derivative=obj.dipole_derivative.tolist(),
               response_residual=obj.response_residual, reciprocity_error=obj.reciprocity_error,
               translation_error=obj.translation_error, charge_error=obj.charge_error,
               xc_skew=float(abs(obj.hess_xc-obj.hess_xc.transpose(1, 0, 3, 2)).max()),
               d3_max=float(abs(obj.hess_disp).max()))
    if mf.mol.natm > 1:
        ir = obj.ir()
        out.update(frequency=ir['frequency'].tolist(), ir_intensity=ir['ir_intensity'].tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--levels', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--def2-ecp', action='store_true',
                        help='check HI and doublet CdH against reoptimized gradients and dipoles')
    opts = parser.parse_args()
    if opts.reference and opts.device != 'cpu':
        parser.error('use the Microsoft CPU environment for --reference')
    if opts.def2_ecp and opts.reference:
        parser.error('use native ECP gradients for this check, see M6_SKALA_ECP.md')
    model = reference_model(opts.checkpoint) if opts.reference else None
    dependencies = (['skala', 'dftd3'] if opts.reference else
                    ['pyscf-dispersion', 'tad-dftd3', 'tad-mctc'])
    data = dict(versions={p: version(p) for p in ['pyscf', 'torch', *dependencies]},
                reference=opts.reference, device=opts.device, basis='def2-svp', cases={})
    for level in opts.levels:
        cases = MOLECULES + ([('carbon', 'C 0 0 0', 2)] if level == 0 else [])
        for name, atom, spin in (ECP_MOLECULES if opts.def2_ecp else cases):
            ecp = {atom.split()[0]: data['basis']} if opts.def2_ecp else {}
            mol = gto.M(atom=atom, basis=data['basis'], spin=spin, ecp=ecp, verbose=0)
            mf = _scf(mol, opts, level, model)
            print(name, level, mf.e_tot, flush=True)
            row = dict(atom=atom, spin=spin, level=level, ngrid=int(mf.grids.size),
                       energy=float(mf.e_tot), gradient=mf.nuc_grad_method().kernel().tolist())
            if opts.reference or opts.def2_ecp:
                row.update(_differences(mf, opts, level, model))
            if not opts.reference:
                row.update(_analytic(mf))
                print('    residual', row['response_residual'], row.get('frequency'), flush=True)
            data['cases'][f'{name}-{level}'] = row
            opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
