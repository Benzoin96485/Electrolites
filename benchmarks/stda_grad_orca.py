"""Compare analytic sTDA/sTD-DFT gradients to displaced ORCA 7.0.0 spectra.

python -m benchmarks.stda_grad_orca --inputs DIR
# Run serially in each folder with "$ORCA_PATH/orca" calc.inp > calc.out.
# Expect both simplified EnGrad decks to abort. In each displaced
# single-point folder also run "$ORCA_PATH/orca_2json" calc.gbw.
python -m benchmarks.stda_grad_orca --extract DIR
python -m benchmarks.stda_grad_orca
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, scf
from pyscf.data.nist import BOHR, HARTREE2EV

from benchmarks.stda import extract
from benchmarks.stda_solvent import inputs as decks, _cavity, _molecule, _read_orbitals
from electrolites import stda, stda_grad

DATA = Path(__file__).with_name('data') / 'stda_grad_orca7.npz'
CASES = ('h2s-sTDA', 'h2s-sTDDFT', 'h2s-sTDA-triplet', 'ph2-sTDDFT',
         'strong-ph2-sTDDFT', 'sih2-sTDA', 'hocl-sTDA',
         'h2s-sTDDFT-water', 'strong-ph2-sTDA-cpcmc')
STEPS = (-4, -2, 0, 2, 4)   # millibohr


def inputs():
    source = dict(decks())
    for name in CASES:
        suffix = '' if name.endswith(('-water', '-cpcmc')) else '-vac'
        control = source[name.removeprefix('strong-')+suffix]
        if name.startswith('strong-'):
            control = control.replace('PThresh 1e-5\n PTLimit 18', 'PThresh 1e-3')
        header, geom = control.split('*xyz 0 ')
        spin, *rows = geom.splitlines()
        for h in STEPS:
            xyz = rows.copy()
            row = xyz[2].split()
            row[2] = f'{float(row[2])+BOHR*h*1.e-3:.14f}'
            xyz[2] = ' '.join(row)
            yield f'{name}_{h}', header+'*xyz 0 '+spin+'\n'+'\n'.join(xyz)+'\n'
    for mode in ('sTDA', 'sTDDFT'):
        deck = source['h2s-'+mode+'-vac']
        yield f'{mode}_engrad', deck.replace('DefGrid3', 'DefGrid3 EnGrad').replace(
            '%tddft', '%tddft\n IRoot 1')
    yield 'gs_engrad', deck.split('%tddft')[0].replace('DefGrid3', 'DefGrid3 EnGrad')+'*xyz'+deck.split('*xyz')[1]


def write(path):
    path.mkdir(parents=True)
    for name, deck in inputs():
        root = path / name
        root.mkdir()
        (root / 'calc.inp').write_text(deck)


def collect(path):
    """Keep the external energies and exported orbitals separate from our replay."""
    cases, arrays, controls = {}, {}, {}
    for key, deck in inputs():
        root = path / key
        text = (root / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in text or (root / 'calc.inp').read_text() != deck:
            raise ValueError(f'{root} input or version differs')
        if key.endswith('_engrad'):
            if key == 'gs_engrad':
                if 'ORCA TERMINATED NORMALLY' not in text:
                    raise ValueError('SCF EnGrad failed')
                controls[key] = float(re.search(r'Norm of the Cartesian gradient +\.\.\. +([\d.]+)', text)[1])
            else:
                warning = 'WARNING: sTDA/sTDDFT analytic gradient is not implemented!'
                if warning not in text or 'aborting the run' not in text:
                    raise ValueError('unexpected EnGrad behavior')
                controls[key] = warning
            continue
        ref = extract(root)
        ef = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', text)[-1])
        if abs(ef-float(re.search(r'Total Energy +: +(-?\d+\.\d+) Eh', text)[1])) > 1.e-9:
            raise ValueError(f'{key} final energy differs from SCF')
        omega = [r[0] for r in ref['states']]
        cases[key] = dict(input=deck, primary=ref['primary'], selected=ref['selected'],
                          candidates=[int(v) for v in re.findall(r'CSF considered in PT2: +(\d+)', text)],
                          scf_Eh=ef, excitation_eV=omega)
        mol = _molecule(deck)
        arrays[key+'_c'], arrays[key+'_e'] = _read_orbitals(root, mol)
        if 'CPCM' in deck:
            scaling = re.search(r'Epsilon function type\s*\.\.\.\s+(\S+)', text)[1]
            if (scaling != ('COSMO' if 'CPCMC' in deck else 'CPCM')
                    or 'CPCM SOLVENT SHIFT' in text or 'LR-CPCM (' in text):
                raise ValueError(f'{key} unexpected polarization model')
            surface = (root / 'calc.cpcm').read_text().split('CARTESIAN COORDINATES (A.U.)')[1]
            coords = np.array([r.split() for r in surface.splitlines()[2:2+mol.natm]], float)
            np.testing.assert_allclose(coords[:, :3], mol.atom_coords(), atol=1.e-7, rtol=0)
            np.testing.assert_array_equal(coords[:, 4], mol.atom_charges())
            cases[key]['cavity'] = dict(scaling=scaling, radii=coords[:, 3].tolist(),
                                        eps=float(re.search(r'Epsilon\s*\.\.\.\s+(\S+)', text)[1]),
                                        points=int(re.search(r'Cavity surface points\s*\.\.\.\s+(\d+)', text)[1]))
    metadata = dict(program='ORCA 7.0.0', controls=controls, cases=cases)
    np.savez_compressed(DATA, metadata=json.dumps(metadata, allow_nan=False), **arrays)


def _setup(deck):
    mol = _molecule(deck)
    xc = deck.split()[1+mol.spin]
    if xc == 'HF':
        mf = scf.RHF(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc.lower().replace('-', ''))
        mf.grids.level = 5
        mf.small_rho_cutoff = 0.
    opts = {k.lower(): float(v) for k, v in re.findall(r'(EThresh|PThresh|PTLimit) +(\S+)', deck)}
    opts.update(tda='sTDA' in deck, singlet='Triplets' not in deck,
                mo_window=2*(1+.8*stda.parameters(mf).ax)*opts['ethresh'])
    return mf, opts


def _selection(result):
    return np.column_stack((result['configurations'], result['primary']))


def replay(name, state, archive, cases):
    """Solve on the displaced external orbitals, without a PySCF response."""
    rows, selected, candidates, omega, gaps, y_norm = [], [], [], [], [], []
    for h in STEPS:
        key = f'{name}_{h}'
        row = cases[key]
        mf, opts = _setup(row['input'])
        mf.mo_coeff, mf.mo_energy = archive[key+'_c'], archive[key+'_e']
        mf.mo_occ = mf.get_occ()
        mf.converged = True
        out = stda.analyze(mf, nroots=state, multipoles=False, **opts)
        channel = out['configurations'][:, 0]
        for field, mask in (('selected', channel >= 0), ('primary', out['primary'])):
            counts = [int((mask & (channel == m)).sum()) for m in range(len(row[field]))]
            if counts != row[field]:
                raise ValueError(f"{key} {field} differs {counts} != {row[field]}")
        # Also check the discarded PT2 space, which can move even if the
        # selected list stays unchanged. These external models are small.
        full = stda.matrices(mf, tda=True, singlet=opts['singlet'], ethresh=np.inf,
                             mo_window=opts['mo_window'])
        d = full['a'].diagonal()*HARTREE2EV
        pool = full['configurations'][(d > opts['ethresh']) & (d <= opts.get('ptlimit', np.inf))]
        counts = [int((pool[:, 0] == m).sum()) for m in range(len(row['primary']))]
        if counts != row['candidates']:
            raise ValueError(f"{key} PT2 pool differs {counts} != {row['candidates']}")
        candidates.append(pool)
        omega.append(out['energy'][state-1])
        y_norm.append(float(np.linalg.norm(out['y'][state-1])))
        energies = [0.]+row['excitation_eV']
        gaps.append(float(np.diff(energies[state-1:state+2]).min()))
        selected.append(_selection(out))
        rows.append(row)
    scf_energy = np.array([row['scf_Eh'] for row in rows])
    printed = np.array([row['excitation_eV'][state-1] for row in rows])
    result = dict(stable=all(np.array_equal(a[2], s) for a in (selected, candidates) for s in a)
                  and all(r.get('cavity') == rows[2].get('cavity') for r in rows),
                  max_replay_error_eV=float(abs(printed-np.array(omega)*HARTREE2EV).max()),
                  min_gap_eV=min(gaps), center_y_norm=y_norm[2])
    if result['stable']:
        def slopes(values):
            a, b, _, c, d = values
            return np.array([(d-a)/.008, (c-b)/.004]).tolist()

        result.update(scf=slopes(scf_energy), printed=slopes(printed/HARTREE2EV), replay=slopes(omega))
    return result, selected[2]


def compare(name, state, archive, cases):
    """Our independent SCF gradient vs the two central-difference step sizes."""
    result, selected = replay(name, state, archive, cases)
    if not result['stable']:
        return result
    center = cases[name+'_0']
    mf, opts = _setup(center['input'])
    if 'cavity' in center:
        mf = _cavity(mf, center['cavity'])
        opts.update(solvent='orbitals')
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if 'cavity' in center and center['cavity']['points'] != len(mf.with_solvent.v_grids_n):
        raise ValueError(f'{name} different cavity size')
    grad = stda_grad.analyze(mf, state=state, **opts)
    if not np.array_equal(_selection(grad), selected):
        raise ValueError(f'{name} selected pairs differ between programs')
    result.update(energy_error_eV=grad['excitation']*HARTREE2EV-center['excitation_eV'][state-1],
                  excitation=grad['excitation_gradient'][2, 1], total=grad['gradient'][2, 1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--inputs', type=Path)
    options.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        write(args.inputs)
    elif args.extract:
        collect(args.extract)
    else:
        with np.load(DATA) as archive:
            meta = json.loads(str(archive['metadata']))
            print(meta['controls'])
            for name in CASES:
                for state in ((1, 3) if name.startswith('h2s-') else (1,)):
                    row = compare(name, state, archive, meta['cases'])
                    print(f'{name}/{state}', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
