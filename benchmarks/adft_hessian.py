"""Stationary analytical ADFT Hessians and dipole derivatives vs ORCA NumFreq.

    python -m benchmarks.adft_hessian
    python -m benchmarks.adft_hessian --full-fd
    python -m benchmarks.adft_hessian --inputs NEW
    python -m benchmarks.adft_hessian --extract NEW --output NEW.json
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist
from pyscf.hessian import thermo

from benchmarks.adft import DATA, _options, _read, molecule
from benchmarks.adft_excitation import systems
from benchmarks.rraman import read_hessian
from benchmarks.triplet_grad import _polish
from electrolites import adft

ARCHIVE = DATA.with_name('adft_hessian_orca7.json')
NAMES = ('h2', 'water', 'cation', 'nh2', 'water_3', 'water_l')
H = .002
COLUMNS = ['frequency (cm^-1)', 'intensity (km/mol)', 'Tx (au)', 'Ty (au)', 'Tz (au)']


def decks():
    centers = dict(systems())
    centers['water_3'] = centers['water'].replace(' def2/J ', ' def2/J XFit/3 ')
    centers['water_l'] = centers['water'].replace(
        '%method\n', '%method\n ADFTLmaxAuxJ 2\n ADFTLmaxAuxX 1\n')
    for key in NAMES:
        for h in (H, 2*H):
            text = centers[key].replace(' EnGrad\n', f' NumFreq\n%freq Increment {h} end\n')
            yield f'{key}_{h}', h, text


def extract(folder):
    rows = {}
    for key, h, text in decks():
        path = folder/key
        raw = _read(path, text)
        mol = molecule(text)
        size = 3*mol.natm
        # The charged system retains all displacements to evaluate d(mu).
        count = 2*size - (0 if mol.charge else 6)
        translation = 'not used' if mol.charge else 'used'
        points = re.findall(r'Calculating gradient on displaced geometry\s+(\d+)', raw)
        if (not re.search(r'Central differences\s+\.\.\. used', raw)
                or not re.search(r'Translation invariance\s+\.\.\. '+translation, raw)
                or float(re.search(r'Numerical increment\s+\.\.\. (\S+) bohr', raw)[1]) != h
                or list(map(int, points)) != list(range(1, count+1))):
            raise ValueError(f'{key}: unexpected NumFreq run')
        values = read_hessian(path, text, 'calc.hess')
        np.testing.assert_allclose(values['bohr'], mol.atom_coords(), atol=5e-9, rtol=0)
        if values['atoms'] != [mol.atom_symbol(i) for i in range(mol.natm)]:
            raise ValueError(f'{key}: incorrect atomic order')
        source = (path/'calc.hess').read_text()
        dip = source.split('$dipole_derivatives\n')[1]
        lines = dip.split('\n\n')[0].splitlines()
        dmu = np.asarray([line.split() for line in lines[1:]], float)
        if int(lines[0]) != size or dmu.shape != (size, 3):
            raise ValueError(f'{key}: incorrect dipole derivatives')
        rigid = 5 if mol.natm == 2 else 6
        lines = source.split('$ir_spectrum\n')[1].split('\n\n')[0].splitlines()
        ir = np.asarray([line.split() for line in lines[1:]], float)
        freq = np.array(values['frequency'])
        if (int(lines[0]) != size or ir.shape != (size, 6) or freq.shape != (size,)
                or not np.allclose(ir[:, 0], freq, atol=.005, rtol=0)
                or np.any(ir[:rigid]) or np.any(freq[:rigid])
                or float(source.split('$frequency_scale_factor\n')[1].splitlines()[0]) != 1):
            raise ValueError(f'{key}: incorrect IR spectrum')
        energy = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', raw)[-1])
        rows[key] = dict(energy=energy, displacements=len(points),
                         hessian_upper=values['hessian_upper'], dipole=dmu.tolist(),
                         mass=values['mass'],
                         spectrum=np.column_stack((freq, ir[:, 2:]))[rigid:].tolist())
    return dict(version='ORCA 7.0.0', steps=[H, 2*H], units='Hartree, bohr, amu',
                spectrum_columns=COLUMNS, cases=rows)


def spectrum(mol, h, mu, mass):
    """Project rotations and translations at the archived masses and contract IR modes."""
    mass = np.asarray(mass)
    if mass.shape != (mol.natm,) or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError('invalid nuclear masses')
    tensor = h.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    info = thermo.harmonic_analysis(mol, tensor, mass=mass, imaginary_freq=False)
    freq = info['freq_wavenumber']
    # These fixed test cases have positive, nondegenerate internal modes.
    if not np.all(freq > 0) or np.any(np.diff(freq) < 1):
        raise ValueError('expected isolated positive internal modes')
    polar = info['norm_mode'].reshape(len(freq), -1) @ mu.reshape(-1, 3)
    conversion = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)
    intensity = conversion*np.einsum('ij,ij->i', polar, polar)
    transition = polar*np.sqrt(nist.HARTREE2WAVENUMBER/(2*nist.AMU2AU*freq[:, None]))
    return np.column_stack((freq, intensity, transition))


def aligned(row, target):
    """Only the overall sign of each normal coordinate is arbitrary."""
    ref = np.array(row['spectrum'], float)
    if ref.shape != target.shape or not np.isfinite(ref).all():
        raise ValueError('invalid IR spectrum')
    flip = (ref[:, 2:]*target[:, 2:]).sum(axis=1) < 0
    ref[flip, 2:] *= -1
    return ref


def collect(data):
    if (data['version'] != 'ORCA 7.0.0' or data['steps'] != [H, 2*H]
            or data['spectrum_columns'] != COLUMNS or data['units'] != 'Hartree, bohr, amu'
            or set(data['cases']) != {key for key, _, _ in decks()}):
        raise ValueError('incomplete NumFreq reference set')
    base = json.loads(DATA.read_text())
    for name in NAMES:
        model = base[name]
        mol = molecule(model['input'])
        n = 3*mol.natm
        count = 2*n - (0 if mol.charge else 6)
        values = []
        for step in data['steps']:
            row = data['cases'][f'{name}_{step}']
            if (row['displacements'] != count or np.shape(row['dipole']) != (n, 3)
                    or [len(v) for v in row['hessian_upper']] != list(range(n, 0, -1))
                    or not abs(model['energy']-row['energy']) <= 1e-9):
                raise ValueError(f'{name}: inconsistent NumFreq record')
            h = np.zeros((n, n))
            h[np.triu_indices(n)] = np.concatenate(row['hessian_upper'])
            h[np.tril_indices(n, -1)] = h.T[np.tril_indices(n, -1)]
            calc = spectrum(mol, h, np.asarray(row['dipole']), row['mass'])
            reported = aligned(row, calc)
            if (row['mass'] != data['cases'][f'{name}_{H}']['mass']
                    or not np.allclose(reported[:, :2], calc[:, :2], atol=1e-8, rtol=7e-8)
                    or not np.allclose(reported[:, 2:], calc[:, 2:], atol=5.2e-7, rtol=0)):
                raise ValueError(f'{name}: inconsistent NumFreq spectrum')
            values.append(np.hstack((h, row['dipole'])))
        yield name, model, values[0], values[1], (4*values[0]-values[1])/3


def reference(row, backend='cpu'):
    mf = adft.ADFT(molecule(row['input']), fit_backend=backend, fit_tol=4e-13, **_options(row))
    mf.run(conv_tol=1e-13, conv_tol_grad=5e-10, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('ADFT SCF did not converge')
    _polish(mf, tol=8e-12)
    return mf


def finite_difference(mf, direction, step=.001):
    """Fourth-order reconverged SCF gradient and dipole differences in one direction."""
    mol = mf.mol
    rows = []
    for i in (-2, -1, 1, 2):
        displaced = mol.set_geom_(mol.atom_coords() + i*step*direction, unit='Bohr', inplace=False)
        trial = mf.copy().reset(displaced)
        trial.chkfile = None
        trial.kernel(dm0=mf.make_rdm1())
        if not trial.converged:
            raise RuntimeError('unconverged displaced calculation')
        _polish(trial, tol=8e-12)
        grad = trial.Gradients().kernel()
        d = trial.make_rdm1()
        r = displaced.intor('int1e_r')
        mu = displaced.atom_charges() @ displaced.atom_coords() - np.einsum(
            'xij,ij->x', r, d.sum(axis=0) if trial._fac == 1 else d)
        rows.append(np.r_[grad.ravel(), mu])
    return np.array([1., -8, 8, -1]) @ rows / (12*step)


def replay(data, backend='cpu', full=False):
    errors, mode_errors = [], []
    for name, model, fine, coarse, extrapolated in collect(data):
        mf = reference(model, backend)
        calc = mf.Hessian(analytic=True)
        n = 3*mf.mol.natm
        h = calc.kernel().transpose(0, 2, 1, 3).reshape(n, n)
        mu = calc.dipole_derivatives.reshape(n, 3)
        both = np.hstack((h, mu))
        rows = [data['cases'][f'{name}_{step}'] for step in data['steps']]
        modes = spectrum(mf.mol, h, mu, rows[0]['mass'])
        low, high = (aligned(row, modes) for row in rows)
        mode_errors.append([[abs(modes[:, s]-ref[:, s]).max() for s in (0, 1, slice(2, None))]
                            for ref in (low, high, (4*low-high)/3)])
        if full:
            directions = np.eye(n)
        else:
            vector = np.random.default_rng(178).standard_normal(n)
            directions = np.atleast_2d(vector/np.linalg.norm(vector))
        fd = np.array([finite_difference(mf, d.reshape(-1, 3)) for d in directions])
        diff = [both-fine, both-coarse, both-extrapolated, directions @ both-fd]
        errors.append([abs(q[:, section]).max() for q in diff
                       for section in (slice(None, n), slice(n, None))])
        print(f'{name:10s} max H/dμ errors vs ORCA(h, 2h, extrapolated), local FD',
              *(f'{x:.4g}' for x in errors[-1]))
    maxima = np.max(errors, axis=0)
    print('Maxima', maxima)
    peaks = np.max(mode_errors, axis=0)
    print('Frequency, intensity, transition dipole maxima (h, 2h, extrapolated)', peaks, sep='\n')
    if not np.all(peaks <= [[.020, .003, 2e-6], [.07, .007, 2e-6], [.004, .002, 2e-6]]):
        raise AssertionError(peaks)
    if not np.all(maxima <= [6e-6, 8e-6, 2e-5, 5e-6, 2e-6, 1e-5, 1e-7, 1e-7]):
        raise AssertionError(maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--full-fd', action='store_true')
    parser.add_argument('--fit-backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    if bool(args.output) != bool(args.extract):
        parser.error('use --extract and --output together')
    if args.inputs:
        args.inputs.mkdir(parents=True)
        for key, _, text in decks():
            path = args.inputs/key
            path.mkdir()
            (path/'calc.inp').write_text(text)
    elif args.extract:
        result = extract(args.extract)
        list(collect(result))
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    else:
        replay(json.loads(ARCHIVE.read_text()), args.fit_backend, args.full_fd)


if __name__ == '__main__':
    main()
