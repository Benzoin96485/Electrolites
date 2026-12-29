"""Static Skala cubic tensors and independent field or geometry checks.

Use the CPU Microsoft adapter for --reference.  This run only needs
SCF gradients and dipoles. Neither Electrolites response code nor the
Skala density kernel is used by the reference.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES, reference_model
from benchmarks.skala_hessian_check import _occ, _scf


def _field_run(mf, field):
    """Relax in a fixed electric field. e_tot omits the explicit nuclear-field energy."""
    mol = mf.mol
    r = mol.intor_symmetric('int1e_r', comp=3)
    trial = mf.copy()
    trial.chkfile = None
    h = mf.get_hcore()+np.einsum('x,xmn->mn', field, r)
    trial.get_hcore = lambda *args: h
    trial.kernel(dm0=mf.make_rdm1())
    if not trial.converged:
        raise RuntimeError(f'field SCF failed at {field}')
    return trial


def _minimum(mf, trial):
    ovlp = gto.intor_cross('int1e_ovlp', mf.mol, trial.mol)
    return min(float(np.linalg.svd(a.T @ ovlp @ b, compute_uv=False).min())
               for a, b in zip(_occ(mf), _occ(trial)))


def _property(mf, field):
    """Gradient including the explicit derivative of the applied field energy."""
    mol = mf.mol
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm.sum(0)
    grad = mf.nuc_grad_method().kernel()
    ip = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    for a, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        grad[a] -= 2*np.einsum('i,ixmn,mn->x', field, ip[:, :, :, lo:hi], dm[:, lo:hi])
        grad[a] -= mol.atom_charge(a)*field
    if abs(grad.sum(0)).max() > 1.e-6:
        raise ValueError('neutral finite-field gradient violates translation invariance')
    mu = mf.dip_moment(unit='AU', verbose=0)
    return [*mu, *grad.ravel()]


def _reference(mf, level):
    eye = np.eye(3)
    mixed = [(eye[i]+eye[j])/np.sqrt(2) for i, j in ((0, 1), (0, 2), (1, 2))]
    dirs = np.vstack((eye, mixed)) if level == 0 else np.array([[2., -2., 1.]])/3.
    zero = _property(mf, np.zeros(3))
    rows = []
    for step in (.004, .002, .001):
        samples = []
        smallest = 1.
        for axis in dirs:
            for sign in (-1, 1):
                field = sign*step*axis
                trial = _field_run(mf, field)
                smallest = min(smallest, _minimum(mf, trial))
                samples.append(_property(trial, field))
        print('    field', step, 'SCFs', len(samples), 'minimum overlap', smallest, flush=True)
        rows.append(dict(step=step, samples=samples, min_overlap=smallest))
    return dict(directions=dirs.tolist(), zero=zero, fields=rows)


def _geometry(mf, xyz, rotation=None):
    """Keep angular grids lab-fixed or rotate each one together with its atom."""
    mol = mf.mol.set_geom_(xyz, unit='Bohr', inplace=False)
    trial = mf.copy()
    trial.chkfile = None
    trial.grids = mf.grids.copy()
    trial.reset(mol)
    if rotation is not None:
        generate = trial.grids.gen_atomic_grids

        def rotated(*args, **kwargs):
            return {key: (coords @ rotation.T, weights)
                    for key, (coords, weights) in generate(*args, **kwargs).items()}

        trial.grids.gen_atomic_grids = rotated
    trial.kernel(dm0=mf.make_rdm1())
    if not trial.converged:
        raise RuntimeError('displaced SCF failed')
    return trial


def _dense_alpha(mf):
    """Column-by-column static orbital Hessian for the sensitive NH₂ checks."""
    from benchmarks.skala_response_check import _orbital_basis
    gaps, pairs = _orbital_basis(mf)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    rhs = np.einsum('asmn,imn->ai', pairs, r)
    delta = pairs + pairs.swapaxes(-2, -1)
    kernel = mf.gen_response(hermi=1)
    if mf.mol.spin:
        potentials = kernel(delta.swapaxes(0, 1)).swapaxes(0, 1)
        fac = 1
    else:
        potentials = kernel(2*delta[:, 0])[:, None]
        fac = 2
    h = np.diag(gaps)+np.einsum('asmn,bsmn->ab', pairs, potentials)
    skew = float(abs(h-h.T).max())
    lowest = float(np.linalg.eigvalsh(.5*(h+h.T))[0])
    if not (lowest > 1.e-6 and skew < 2.e-5):
        raise RuntimeError(f'ill-conditioned static response, curvature {lowest}, skew {skew}')
    solution = np.linalg.solve(h, rhs)
    residual = float(abs(h @ solution-rhs).max())
    if not residual < 1.e-11:
        raise RuntimeError(f'failed dense response, residual {residual}')
    alpha = 2*fac*rhs.T @ solution
    return dict(alpha=alpha.tolist(), residual=residual, lowest=lowest, skew=skew)


def _alpha_samples(mf):
    """Differentiate the coupled polarizability without a cubic derivative."""
    from scipy.linalg import expm

    xyz = mf.mol.atom_coords()
    direction = np.random.default_rng(671+mf.mol.spin).normal(size=xyz.shape)
    direction /= np.linalg.norm(direction)
    axis = np.array([2., -2., 1.])/3
    generator = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 0.]])
    rows = []

    dense = bool(mf.mol.spin and mf.grids.level == 1)

    def sample(trial):
        if dense:
            data = _dense_alpha(trial)
            print('        curvature', data['lowest'], 'skew', data['skew'], flush=True)
        else:
            result = trial.polarizability(tol=1.e-8)
            data = dict(alpha=result['dipole_dipole'].tolist(), residual=result['residual'])
        return dict(**data, energy=float(trial.e_tot), min_overlap=_minimum(mf, trial))

    def rotate(h, moving):
        mat = expm(h*generator)
        centre = xyz.mean(0)
        coords = centre+(xyz-centre) @ mat.T
        return _geometry(mf, coords, mat if moving else None)

    steps = (.001, .0005)
    if dense:
        # This case has a narrow feature in the XC curvature. Retain the
        # wide steps as well as those that probe the local Taylor series.
        steps += (.000125, .00003125, .0000078125)
    for step in steps:
        def pair(apply):
            return [sample(apply(sign*step)) for sign in (-1., 1.)]

        row = dict(step=step, electric=pair(lambda h: _field_run(mf, axis*h)),
                   displacement=pair(lambda h: _geometry(mf, xyz+h*direction)),
                   rotation_fixed=pair(lambda h: rotate(h, False)),
                   rotation_moving=pair(lambda h: rotate(h, True)))
        rows.append(row)
        print('    alpha step', step, flush=True)
    return dict(direction=direction.tolist(), axis=axis.tolist(), generator=generator.tolist(),
                reference=sample(mf), differences=rows)


def _analytic(mf):
    data = mf.raman(laser_nm=532.)
    keys = ('polarizability', 'hyperpolarizability', 'derivative', 'field_residual',
            'nuclear_residual', 'alpha_skew', 'beta_skew', 'derivative_skew',
            'rotation_residual', 'translation_residual', 'frequency', 'activity',
            'depolarization', 'stokes')
    return {key: np.asarray(data[key]).tolist() for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--reference', action='store_true')
    method.add_argument('--differentiate', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--levels', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--names', nargs='+', choices=[m[0] for m in MOLECULES])
    opts = parser.parse_args()
    if opts.reference and opts.device != 'cpu':
        parser.error('the Microsoft reference requires the CPU environment')
    model = reference_model(opts.checkpoint) if opts.reference else None
    dependencies = ['skala', 'dftd3'] if opts.reference else ['pyscf-dispersion', 'tad-dftd3']
    data = dict(versions={p: version(p) for p in ['pyscf', 'torch', *dependencies]},
                reference=opts.reference, device=opts.device, basis='def2-svp', cases={})
    for level in opts.levels:
        for name, atom, spin in MOLECULES:
            if opts.names and name not in opts.names:
                continue
            mol = gto.M(atom=atom, spin=spin, basis=data['basis'], verbose=0)
            if opts.device == 'cuda':
                import torch
                torch.cuda.reset_peak_memory_stats()
            mf = _scf(mol, opts, level, model)
            print(name, level, mf.e_tot, flush=True)
            row = dict(atom=atom, spin=spin, level=level, ngrid=int(mf.grids.size),
                       energy=float(mf.e_tot))
            if opts.reference:
                row.update(_reference(mf, level))
            elif opts.differentiate:
                row.update(_alpha_samples(mf))
            else:
                row.update(_analytic(mf))
                print('    activities', row['activity'], 'rotation residual', row['rotation_residual'],
                      flush=True)
            if opts.device == 'cuda':
                print('    peak CUDA tensor memory (MiB)', torch.cuda.max_memory_allocated()/2**20,
                      flush=True)
            data['cases'][f'{name}-{level}'] = row
            opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
