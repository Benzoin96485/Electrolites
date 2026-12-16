"""ORCA 7 finite-field MCD tables and independently broadened mapspc spectra."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from benchmarks.soc_td_bench import reference
from electrolites import mcd, qdpt

DATA = Path(__file__).with_name('data')
CASES = json.loads((DATA/'mcd_orca7.json').read_text())
CM_TO_EV = nist.HARTREE2EV/nist.HARTREE2WAVENUMBER


def build_reference(case, gpu=False):
    """Use identical host SCF preparation for the CPU and GPU response solvers."""
    name, xc = case['system'], case['xc']
    if xc == 'cas':
        ref = json.loads((DATA/'qdpt_orca7.json').read_text())[name]
        n = ref['spin']
        mol = gto.M(atom=ref['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
        device = 'gpu' if gpu else 'cpu'
        return qdpt.casci(scf.ROHF(mol), n, n, {n/2: 1, n/2-1: 3},
                          mo_coeff=np.array(ref['orbitals']), backend=device, somf_device=device)
    if xc == 'rhf' and name in ('tiocl2', 'h2co', 'h2o'):
        mf, _ = reference(name)
    else:
        atom = case['input'].split('xyz 0 1')[1].split('*')[0]
        mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
        mf = scf.RHF(mol) if xc == 'rhf' else dft.RKS(mol, xc=xc)
        if xc != 'rhf':
            mf.grids.atom_grid = (150, 974)
            mf.grids.prune = None
            mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
        if not mf.converged:
            raise RuntimeError('SCF failed to converge')
    return mf.to_gpu() if gpu else mf


def calculate(ref, case, gpu=False, convention='orca7'):
    if case['xc'] == 'cas':
        return mcd.from_cas(ref)
    return mcd.run(ref, case['nroots'], tda=case['tda'], solver='dense', convention=convention,
                   somf_device='gpu' if gpu else 'cpu')


def compare(model, case):
    rows = []
    for row in case['fields']:
        field, temp = row['field'], row['temperature']
        n = max(row['initial']) + 1
        out = mcd.analyze(model, field, temperature=temp, ninitial=n,
                          semiclassical='df_semiclassical' in row)
        i, j = out['initial'], out['final']
        np.testing.assert_array_equal(i, row['initial'])
        np.testing.assert_array_equal(j, row['final'])
        # Zero-field eigenvectors have arbitrary rotations in degenerate
        # subspaces. Sum both initial and final subspaces before comparison.
        labels = np.arange(len(model.energies))
        if not field:
            labels = np.cumsum(np.r_[0, np.diff(model.energies) > 1e-9])
        _, group = np.unique(labels[i]*len(labels)+labels[j], return_inverse=True)
        strengths, errors, intra = {}, {}, {}
        for key in row:
            if not key.startswith(('f_', 'df_')):
                continue
            values = out['weights'] @ out[key]
            strengths[key] = np.bincount(group, weights=values)
            diff = abs(strengths[key] - np.bincount(group, weights=row[key]))
            # Report transitions within the ground spin multiplet separately.
            low = np.bincount(group, weights=j < n) > 0
            errors[key] = diff[~low].max(initial=0.)
            intra[key] = diff[low].max(initial=0.)
        result = dict(field=field, temperature=temp, strengths=strengths, errors=errors,
                      intra_errors=intra)
        if not rows and 'mapspc' in case:
            result['spectra'], result['map_errors'] = compare_map(out, case['mapspc'])
        rows.append(result)
    return rows


def compare_map(out, reference):
    grid = np.linspace(10000., 150000., 1400)[::5]*CM_TO_EV
    spectra, errors = {}, {}
    for gauge, ref in reference.items():
        spec = mcd.spectrum(out, grid, gauge=gauge, fwhm_ev=2000*CM_TO_EV)
        # mapspc receives one field and therefore includes the natural CD.
        for key, curve in [('absorption', spec['epsilon']), ('cd', spec['cd']*CM_TO_EV/4.33e-9)]:
            tag = key + '_' + gauge
            spectra[tag] = curve
            errors[tag] = np.max(abs(curve-ref[key]))/np.max(np.abs(ref[key]))
        if gauge == 'semiclassical':
            magnetic = np.subtract(ref['cd'], ref['zero_cd'])
            spectra['mcd_semiclassical'] = spec['delta_epsilon']
            errors['mcd_semiclassical'] = np.max(abs(spec['delta_epsilon']-magnetic))/np.max(
                abs(magnetic))
    return spectra, errors


def run(names, gpu=False, convention='orca7'):
    if gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    prev_ref = prev_model = None
    for name in sorted(names):
        case = CASES[name]
        key = (case['system'], case['xc'])
        if key != prev_ref:
            ref = build_reference(case, gpu)
            prev_ref = key
        basis = (key, case.get('nroots'), case.get('tda'))
        if basis != prev_model:
            model = calculate(ref, case, gpu, convention)
            prev_model = basis
        record = dict(name=name, gpu=gpu, convention=model.metadata.get('convention'),
                      energies=model.energies, fields=compare(model, case))
        print('RESULT', json.dumps(record, default=lambda a: a.tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--convention', choices=['singles', 'orca7'], default='orca7')
    args = parser.parse_args()
    run(args.names or CASES, args.gpu, args.convention)
