"""Extract or replay ORCA 7 Raman, VCD and orca_vib iron NRVS calculations."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf, solvent

from electrolites import vibrations

DATA = Path(__file__).with_name('data')/'vibrations_orca7.json'
VCD_DATA = DATA.with_name('vcd_orca7.json')
# ORCA uses xx, yy, zz, xy, xz, yz rather than NumPy triangular order.
_CART = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])


def _nrvs(text, n):
    def rows(section):
        body = text.split(section)[1].split('\n\n\n')[0].splitlines()
        return [line.split() for line in body if re.match(r'^\s+\d+ ', line)]

    comp = rows('Fe(57) NORMAL MODE COMPOSITION FACTORS')
    if len(comp) != n:
        raise ValueError('incomplete NRVS mode table')
    rf = text.split('RF     :')[1].splitlines()[0].split()
    dos = rows('WEIGHTED VIBRATIONAL DENSITY OF STATES')
    lines = []
    for row in rows('NUCLEAR RESONANCE VIBRATIONAL SPECTRUM'):
        label = ''.join(row[2:-len(rf)-1])
        modes = []
        for term in label.split('+'):
            count, mode = map(int, term.split('M'))
            modes.extend([mode]*count)
        if len(modes) not in (1, 2):
            raise ValueError(f'unexpected transition {label}')
        lines.append(dict(modes=modes, frequency=float(row[1]), weights=list(map(float, row[-len(rf):]))))
    if not lines:
        raise ValueError('empty NRVS spectrum')
    return dict(composition=[list(map(float, row[1:])) for row in comp],
                recoilless=list(map(float, rf)), pvdos=[list(map(float, row[3:])) for row in dos],
                lines=lines)


def hessian_data(path, deck, rows):
    """Read molecular inputs from ORCA Hessian sections shared by spectral benchmarks."""
    atoms = [line.split() for line in rows('atoms')]
    n = 3*len(atoms)
    block = rows('hessian')
    h = np.empty((n, n))
    columns = []
    for start in range(0, len(block), n+1):
        cols = list(map(int, block[start].split()))
        columns.extend(cols)
        for k in range(n):
            row = block[start+1+k].split()
            if int(row[0]) != k or len(row) != len(cols)+1:
                raise ValueError(f'invalid Hessian row in {path}')
            h[k, cols] = row[1:]
    if columns != list(range(n)) or not np.allclose(h, h.T, atol=1e-10, rtol=0):
        raise ValueError(f'incomplete or asymmetric Hessian in {path}')
    return dict(input=deck, atoms=[a[0] for a in atoms], mass=[float(a[1]) for a in atoms],
                bohr=[list(map(float, a[2:])) for a in atoms],
                hessian_upper=[h[i, i:].tolist() for i in range(n)],
                frequency=[float(line.split()[1]) for line in rows('vibrational_frequencies')])


def extract(directory):
    """Read ORCA inputs, Cartesian Hessians and independent printed spectra."""
    cases = {}
    for path in sorted(directory.iterdir()):
        deck = (path/'calc.inp').read_text()
        output = (path/'calc.out').read_text()
        if 'Program Version 7.0.0' not in output or 'ORCA TERMINATED NORMALLY' not in output:
            raise ValueError(f'incomplete ORCA reference in {path}')
        text = (path/'calc.hess').read_text()

        def rows(section):
            return text.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

        case = hessian_data(path, deck, rows)
        n = 3*len(case['atoms'])
        if 'doVCD true' in deck:
            spectrum = output.split('VCD-Intensity')[1].split('---\n')[1].split('\n\n')[0]
            table = [line.split() for line in spectrum.splitlines() if line.strip()]
            # These nonlinear controls use the default cutoff. Keep the
            # original row numbers when ORCA skips an imaginary mode.
            indices = [int(line[0]) for line in table]
            pos = [i for i, w in enumerate(case['frequency']) if i >= 6 and w > 0]
            if not indices or indices != pos:
                raise ValueError(f'incomplete VCD table in {path}')
            ir = rows('ir_spectrum')
            case.update(energy=float(output.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0]),
                        apt=[list(map(float, line.split())) for line in rows('dipole_derivatives')],
                        indices=indices, ir_intensity=[float(ir[i].split()[2]) for i in indices],
                        rotatory_strength=[float(line[2]) for line in table])
            tau = re.search(r'Tau option for meta-GGA DFT with GIAOs\s+\.\.\. (.+)', output)
            if tau:
                case['tau'] = tau[1].strip()
            leb = re.search(r'num_leb\s+(\d+)', deck, re.I)
            if leb:
                case['num_leb'] = int(leb[1])
                case['points'] = int(re.search(r'Cavity surface points\s+\.\.\.\s+(\d+)', output)[1])
            if path.name == 'perion-uhf':
                case['localized_guess'] = True
        elif ' Raman' in deck:
            spectrum = output.split('RAMAN SPECTRUM')[1].split('The first frequency')[0]
            table = [line.split() for line in spectrum.splitlines() if re.match(r'^\s+\d+:', line)]
            if not table or int(table[-1][0][:-1]) != n-1:
                raise ValueError(f'incomplete Raman table in {path}')
            case.update(energy=float(output.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0]),
                        derivative=[list(map(float, line.split())) for line in rows('polarizability_derivatives')],
                        activity=[float(line[2]) for line in table],
                        depolarization=[float(line[3]) for line in table])
        else:
            case.update(_nrvs((path/'calc.vib.out').read_text(), n))
        cases[path.name] = case
    if not cases:
        raise ValueError('no ORCA cases found')
    return dict(version='ORCA 7.0.0', cases=cases)


def inputs(row):
    # Use the input for charge and spin. The .hess multiplicity header can
    # say singlet even for a UHF calculation. Coordinates follow the Hessian.
    charge, mult = map(int, row['input'].split('* xyz ')[1].splitlines()[0].split())
    mol = gto.M(atom=list(zip(row['atoms'], row['bohr'])), basis='def2-svp', unit='Bohr',
                charge=charge, spin=mult-1, verbose=0)
    h = np.zeros((3*mol.natm,)*2)
    h[np.triu_indices(len(h))] = np.concatenate(row['hessian_upper'])
    return mol, h + np.triu(h, 1).T, np.array(row['mass'])


def scf_driver(row, mol, *, gpu=False, level=3, order=29):
    method = row['input'].split()[1].lower()
    if method in ('rhf', 'uhf'):
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=method)
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    eps = re.search(r'epsilon (\S+)', row['input'])
    if gpu:
        mf = mf.to_gpu()
    if 'num_leb' in row:
        from pyscf.dft.gen_grid import LEBEDEV_ORDER
        from electrolites import td_point_potential
        order = {n: k for k, n in LEBEDEV_ORDER.items()}[row['num_leb']]
        mf = td_point_potential.attach(
            mf, eps=float(eps[1]), lebedev_order=order, width_table='jpcb2005',
            switch_cutoff=1.e-7, surface_discretization_method='ISWIG')
    elif eps:
        # Attach after conversion so the driver and cavity share one molecule.
        mf = mf.PCM() if gpu else solvent.PCM(mf)
    if row.get('localized_guess'):
        # H2O2+ has two nearly degenerate UHF solutions. Bias only the
        # initial core guess toward the lower root, then solve at zero field.
        guess = scf.UHF(mol)
        core = guess.get_hcore() - .05*mol.intor('int1e_r')[2]
        guess.get_hcore = lambda *args: core
        dm = guess.init_guess_by_1e()
        mf.max_cycle = 180
        mf.level_shift = .25
        mf.conv_tol = 1e-10
        mf.kernel(dm0=dm)
        mf.level_shift = 0.
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        mf.kernel(dm0=mf.make_rdm1())
        return mf
    if eps and 'num_leb' not in row:
        mf.with_solvent.eps = float(eps[1])
        mf.with_solvent.lebedev_order = order
        mf.with_solvent.surface_discretization_method = 'ISWIG'
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=180)


def maxdiff(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError('reference shape mismatch')
    return float(np.max(np.abs(np.subtract(a, b))))


def compare_nrvs(row):
    mol, h, mass = inputs(row)
    r = vibrations.nrvs(mol, h, mass=mass)
    n = len(r['all_frequencies'])
    start = len(h)-n
    lines = {(i+start,): (freq, w) for i, freq, w in
             zip(r['mode_index'], r['frequency'], r['one_phonon'])}
    lines.update({tuple(pair+start): (freq, w) for pair, freq, w in
                  zip(r['pairs'], r['two_frequency'], r['two_phonon'])})
    printed = row['lines']
    calc = [lines[tuple(sorted(entry['modes']))] for entry in printed]
    return dict(frequency=maxdiff(row['frequency'][-n:], r['all_frequencies']),
                composition=maxdiff(row['composition'][-n:], r['composition']),
                pvdos=maxdiff(row['pvdos'], 1000*r['pvdos']),
                recoilless=maxdiff(row['recoilless'], r['recoilless']),
                line_frequency=maxdiff([v['frequency'] for v in printed], [v[0] for v in calc]),
                lines=maxdiff([v['weights'] for v in printed], [1000*v[1] for v in calc]))


def cartesian(row):
    data = np.asarray(row['derivative']).reshape(-1, 3, 6)
    return data[:, :, _CART]


def compare_raman(row, gpu=False, native_hessian=False):
    mol, h, mass = inputs(row)
    start = perf_counter()
    mf = scf_driver(row, mol, gpu=gpu)
    t0 = perf_counter()
    r = vibrations.raman(mf, None if native_hessian else h, mass=mass)
    dt = perf_counter()-t0
    if r['backend'] != ('gpu' if gpu else 'cpu'):
        raise RuntimeError('unexpected response backend')
    errors = {k: maxdiff(r[k], row[k]) for k in ('activity', 'depolarization')}
    errors.update(energy=abs(float(mf.e_tot)-row['energy']),
                  frequency=maxdiff(r['frequency'], row['frequency'][-len(r['frequency']):]),
                  derivative=maxdiff(r['derivative'], cartesian(row)))
    return dict(backend=r['backend'], scf_s=t0-start, raman_s=dt, errors=errors,
                hessian_asymmetry=r['hessian_asymmetry'],
                translation=float(abs(r['derivative'].sum(axis=0)).max()),
                cycles=sum(r['cycles']), residual=r['residual'])


def compare_vcd(row, gpu=False, native_hessian=False, level=5, grid_response=False):
    mol, h, mass = inputs(row)
    start = perf_counter()
    mf = scf_driver(row, mol, gpu=gpu, level=level)
    if 'points' in row and len(mf.with_solvent.surface['area']) != row['points']:
        raise ValueError('C-PCM point count changed')
    t0 = perf_counter()
    # Match the printed response model, which can differ from the
    # default for other properties in the same program.
    tau = {'Ad-hoc gauge-invariant': 'gi', 'Maximoff-Scuseria': 'ms',
           'Dobson': 'dobson'}[row.get('tau', 'Dobson')]
    result = vibrations.vcd(mf, None if native_hessian else h, mass=mass, tau=tau,
                            grid_response=grid_response)
    dt = perf_counter()-t0
    if result['backend'] != ('gpu' if gpu else 'cpu'):
        raise RuntimeError('unexpected response backend')
    if not np.array_equal(result['mode_index']+6, row['indices']):
        raise ValueError('different sets of positive modes')
    strength = result['rotatory_strength']
    ref = np.array(row['rotatory_strength'])
    errors = dict(energy=abs(float(mf.e_tot)-row['energy']),
                  frequency=maxdiff(result['all_frequencies'], row['frequency'][6:]),
                  apt=maxdiff(result['apt'].reshape(-1, 3), row['apt']),
                  ir=maxdiff(result['ir_intensity'], row['ir_intensity']),
                  strength=maxdiff(strength, ref))
    # Diagnostic only. Fixed ratio from the earlier, independent RHF
    # series (M3_VCD.md), never applied to results or the raw error.
    ratio_err = maxdiff(.9938223*strength, ref)
    return dict(backend=result['backend'], tau=tau, scf_s=t0-start, vcd_s=dt, errors=errors,
                rhf_ratio_diagnostic=ratio_err, grid_response=result['grid_response'],
                frequency=result['frequency'].tolist(), strength=strength.tolist(),
                magnetic_residual=result['magnetic_residual'],
                response_residual=result['response_residual'],
                hessian_asymmetry=result['hessian_asymmetry'])


def write_fixture(path, records):
    """Keep each numeric vector on one line for reviewable reference diffs."""
    data = json.dumps(records, indent=2, allow_nan=False)
    data = re.sub(r'\[\s*[-+0-9.eE,\s]+\]', lambda m: json.dumps(json.loads(m[0])), data)
    path.write_text(data+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--vcd', action='store_true', help='use the VCD fixture')
    parser.add_argument('--vcd-level', type=int, default=5)
    parser.add_argument('--vcd-grid-response', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.data is None:
        args.data = VCD_DATA if args.vcd else DATA
    if args.extract:
        write_fixture(args.data, extract(args.extract))
    else:
        if args.gpu and args.fast_jk:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk')
        cases = json.loads(args.data.read_text())['cases']
        for name in args.names or cases:
            row = cases[name]
            if 'rotatory_strength' in row:
                result = compare_vcd(row, args.gpu, args.native_hessian, args.vcd_level,
                                     args.vcd_grid_response)
            elif 'activity' in row:
                result = compare_raman(row, args.gpu, args.native_hessian)
            else:
                result = dict(backend='cpu', errors=compare_nrvs(row))
            print('RESULT', json.dumps(dict(name=name, **result), allow_nan=False), flush=True)
