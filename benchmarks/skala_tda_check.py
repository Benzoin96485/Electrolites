"""Skala TDA nuclear and electric derivatives against independent displaced roots.

With --reference use the Microsoft CPU package for the complete static
kernel, solve a dense spin-resolved matrix at every displaced point and
evaluate overlaps by explicit Slater determinants. No Electrolites
response, state-matching or gradient code enters that reference.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES, reference_model
from benchmarks.skala_cubic_check import _field_run, _minimum
from benchmarks.skala_hessian_check import _scf
from benchmarks.skala_response_check import dense


def _spectrum(gaps, h, matrix, spin, triplet):
    """Original X normalization, one for all spins combined."""
    a = np.diag(gaps)+.5*matrix
    skew = float(abs(a-a.T).max())
    a = .5*(a+a.T)
    w, x = np.linalg.eigh(a)
    lowest = float(np.linalg.eigvalsh(2*a-np.diag(gaps))[0])
    if not (skew < 1.e-5 and lowest > 1.e-6):
        raise RuntimeError(f'inconsistent TDA reference, skew {skew}, curvature {lowest}')
    vectors = x[:, :3].T
    if not spin:
        vectors = np.hstack((vectors, (-1 if triplet else 1)*vectors))/np.sqrt(2.)
    return dict(energies=w[:3].tolist(), lowest=lowest, skew=skew, vectors=vectors)


def _determinants(mf):
    """Explicit lists of occupied MO indices after every single replacement."""
    occ = np.asarray(mf.mo_occ)
    if occ.ndim == 1:
        occ = np.stack([occ, occ])*.5
    occupied = [np.flatnonzero(o) for o in occ]
    indices = []
    for spin, o in enumerate(occ):
        for pos in range(len(occupied[spin])):
            for a in np.flatnonzero(o == 0):
                pair = [v.copy() for v in occupied]
                pair[spin][pos] = a
                indices.append(pair)
    return [np.stack(blocks) for blocks in zip(*indices)]


def _det_overlap(mf, other):
    """Evaluate the spin determinant products directly, in insertion order."""
    ao = gto.intor_cross('int1e_ovlp', mf.mol, other.mol)

    def coeff(obj):
        c = np.asarray(obj.mo_coeff)
        return (c, c) if c.ndim == 2 else c

    overlap = 1.
    for c, d, i, j in zip(coeff(mf), coeff(other), _determinants(mf), _determinants(other)):
        s = c.T @ ao @ d
        overlap *= np.linalg.det(s[i[:, None, :, None], j[None, :, None, :]])
    return overlap


def _reference(mf, opts, model):
    """Use all three Cartesian fields and all nuclear coordinates on small bases."""
    mol = mf.mol
    coords = mol.atom_coords()
    dm = mf.make_rdm1()
    ref = dense(mf, model, spectrum=_spectrum)

    def sample(direction, step, *, probe=False):
        shift = step*direction
        field = shift[:3]
        if field.any():
            trial = _field_run(mf, field)
        else:
            geom = mol.set_geom_(coords+shift[3:].reshape(coords.shape), unit='Bohr', inplace=False)
            trial = _scf(geom, opts, opts.level, model, dm)
        result = dense(trial, model, spectrum=_spectrum)
        overlap = _det_overlap(mf, trial)
        for kind, row in result.items():
            ov = ref[kind]['vectors'] @ overlap @ row.pop('vectors').T
            row['overlap'] = ov[:2].tolist()
            if not probe and min(abs(ov.diagonal()[:2])) < .99:
                raise ValueError(f'check the displaced {kind} roots, overlap {ov}')
        energy = trial.e_tot - (mol.atom_charges() @ coords) @ field
        return dict(ground_energy=float(energy), occupied=_minimum(mf, trial), channels=result)

    directions = np.eye(3+coords.size)
    if opts.directional:
        rng = np.random.default_rng(928+mol.spin)
        f, r = (rng.normal(size=n) for n in (3, coords.size))
        directions = [f/np.linalg.norm(f) @ directions[:3], r/np.linalg.norm(r) @ directions[3:]]
    series = []
    # The def2-SVP water second singlet has a close neighbour. Retain the
    # rejected wide-field sample separately from the stricter derivative series.
    diagnostic = []
    if opts.directional and not mol.spin:
        for step in (-.004, .004):
            data = sample(directions[0], step, probe=True)
            diagnostic.append(dict(step=step, sample=data))
            print('  wide field', step, data['channels']['singlet']['overlap'], flush=True)
    steps = (.001, .0005, .00025) if opts.directional else (.004, .002, .001)
    for h in steps:
        samples = []
        for i, vec in enumerate(directions):
            samples.extend(sample(vec, sign*h) for sign in (-1., 1.))
            print('  step', h, 'axis', i, flush=True)
        series.append(dict(step=h, samples=samples))
    for row in ref.values():
        row.pop('vectors')
    result = dict(channels=ref, directions=np.asarray(directions).tolist(), differences=series)
    if diagnostic:
        result['wide_field'] = diagnostic
    return result


def _analytic_channel(td):
    """Use the public derivative API and retain all unsymmetrized diagnostics."""
    td.conv_tol = 3.e-7
    td.chkfile = None
    td.kernel(nstates=3)
    print('  ', td.singlet, td.e, td.residuals, flush=True)
    rows = []
    driver = td.nuc_grad_method()
    for state in (1, 2):
        result = driver.kernel(state=state, with_dipole=True, return_info=True)
        rows.append({key: np.asarray(value).tolist() for key, value in result.items()})
        print('   ', state, 'energy error', result['energy_error'],
              'dipole', result['dipole'], flush=True)
    return dict(energies=td.e.tolist(), roots=rows)


def _analytic(mf):
    output = {}
    for name, spin in ([('unrestricted', None)] if mf.mol.spin else
                       [('singlet', True), ('triplet', False)]):
        td = mf.TDA()
        td.singlet = spin
        output[name] = _analytic_channel(td)
    return dict(channels=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--directional', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    opts = parser.parse_args()
    if opts.reference and opts.device != 'cpu':
        parser.error('the reference needs the Microsoft CPU model')
    packages = ('skala', 'dftd3') if opts.reference else ('pyscf-dispersion',)
    data = dict(versions={k: version(k) for k in ('pyscf', 'torch', *packages)},
                level=opts.level, basis=opts.basis, device=opts.device,
                reference=opts.reference, cases={})
    model = reference_model(opts.checkpoint) if opts.reference else None
    for name, atom, spin in MOLECULES:
        mol = gto.M(atom=atom, spin=spin, basis=opts.basis, verbose=0)
        mf = _scf(mol, opts, opts.level, model)
        row = dict(atom=atom, spin=spin, ground_energy=float(mf.e_tot), ngrid=int(mf.grids.size))
        print(name, row['ground_energy'], flush=True)
        row.update(_reference(mf, opts, model) if opts.reference else _analytic(mf))
        data['cases'][name] = row
        opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
