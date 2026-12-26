"""Replay native NDDO against ORCA 7 and OpenMOPAC, or rerender the decks.

Use scratch for --inputs. Run each reference executable independently in
its case directory, then use --extract DIR --output FILE. No executable,
binary scratch or vendor library is needed for the default replay.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from electrolites.nddo import NDDO

ARCHIVE = Path(__file__).with_name('data')/'nddo.json'
STEPS = (-.01, .01, -.0001, .0001)
BOHR = {'orca7': .5291772083, 'mopac': .529177210903}
EV = 27.211386245988
KCAL = 23.060547830619029*EV


def _deck(spec, method, name, engine, params='', step=None):
    xyz, charge, spin = spec
    atoms = xyz.split(';')
    if engine == 'orca7':
        deck = f'! {method} VeryTightSCF'
        if step is None:
            deck += ' EnGrad'
        else:
            words = atoms[1].split()
            words[-1] = f"{float(words[-1])+step*BOHR[engine]:.15f}"
            atoms[1] = ' '.join(words)
        if params:
            deck += '\n%ndoparas\n'+params+'\nend'
        return deck+f'\n* xyz {charge} {spin+1}\n'+'\n'.join(atoms)+'\n*\n'
    deck = f'{method} 1SCF GRADIENTS DISP AUX(PRECISION=9) PRECISE SCFCRT=1e-10 THREADS=1 NOMM'
    if spin:
        deck += ' UHF '+{1: 'DOUBLET', 2: 'TRIPLET', 3: 'QUARTET'}[spin]
    deck += f' CHARGE={charge}\n{method.lower()}:{name}\n\n'
    for line in atoms:
        el, *pos = line.split()
        deck += el+' '+ ' '.join(v+' 1' for v in pos)+'\n'
    return deck+'\n'


def _orca(folder, n, *, single=False):
    out = (folder/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in out:
        if 'available for this element - Aborting the run' in out and not single:
            return None
        raise ValueError(f'ORCA calculation failed in {folder}')

    def energy(label):
        return float(re.findall(label+r'\s*:\s+([-0-9.]+)', out)[-1])

    if single:
        return energy('Total Energy')
    lines = (folder/'calc.engrad').read_text().splitlines()
    if int(lines[3]) != n or abs(float(lines[7])-energy('Total Energy')) > 2e-10:
        raise ValueError(f'ORCA engrad mismatch in {folder}')
    return [float(lines[7]), energy('Nuclear Repulsion'), list(map(float, lines[11:11+3*n]))]


def _mopac(folder, n):
    out = (folder/'job.out').read_text()
    if 'JOB ENDED NORMALLY' not in out or 'NOMM' not in out:
        raise ValueError(f'OpenMOPAC calculation failed or missing NOMM in {folder}')

    def energy(tag):
        value = re.findall(tag+r'\s*=\s+([-0-9.]+)\s*EV', out)[-1]
        return round(float(value)/EV, 13)

    aux = (folder/'job.aux').read_text()
    values = aux.split('GRADIENTS:KCAL/MOL/ANGSTROM')[1].split('=', 1)[1].split()[:3*n]
    g = [round(float(x)*BOHR['mopac']/KCAL, 12) for x in values]
    if len(g) != 3*n:
        raise ValueError(f'OpenMOPAC gradient missing in {folder}')
    return [energy('TOTAL ENERGY'), energy('CORE-CORE REPULSION'), g]


def reference(data, root, make_inputs):
    """Read packed external results, or write the matching input files."""
    if make_inputs:
        root.mkdir(parents=True, exist_ok=False)
    for key, item in data['cases'].items():
        method, name, *_ = key.split(':')
        spec = data['molecules'][name]
        stem = key.lower().replace(':', '_')
        n = spec[0].count(';')+1

        def task(folder, engine, step=None, overlap=False):
            deck = _deck(spec, method, name, engine, item.get('ndoparas', ''), step)
            if overlap:
                deck = deck.replace("* xyz", "%output\n Print[P_Overlap] 1\nend\n* xyz")
            inp = folder/('calc.inp' if engine == 'orca7' else 'job.mop')
            if make_inputs:
                folder.mkdir()
                inp.write_text(deck)
                return
            if inp.read_text().split() != deck.split():
                raise ValueError(f'Input differs in {folder}')
            if engine == 'mopac':
                return _mopac(folder, n)
            return _orca(folder, n, single=step is not None)

        item['orca7'] = task(root/stem, 'orca7')
        if 'mopac' in item:
            item['mopac'] = task(root/('nomm_'+stem), 'mopac')
        if 'displaced' in item:
            item['displaced'] = [task(root/f'{stem}_f_{step:+}', 'orca7', step) for step in STEPS]
        if 'overlap' in item:
            # Tetrahydride first H has equal x, y and z. ORCA prints
            # s,pz,px,py and MOPAC stores s,px,py,pz.
            if not make_inputs:
                aux = (root/('nomm_'+stem)/'job.aux').read_text()
                row = aux.split('OVERLAP_MATRIX[')[1].split('triangle only')[1].split()
                item['overlap']['mopac'] = list(map(float, row[10:12]))
            if method == 'PM3':
                folder = root/(stem+'_q')
                out = task(folder, 'orca7', overlap=True)
                if not make_inputs:
                    if out[0] != item['orca7'][0]:
                        raise ValueError(f'Unexpected overlap probe energy in {folder}')
                    text = (folder/'calc.out').read_text()
                    rows = text.split('OVERLAP MATRIX')[1].splitlines()
                    item['overlap']['orca7'] = [float(rows[i].split()[5]) for i in (3, 5)]


def molecule(spec, engine):
    xyz, charge, spin = spec
    atoms = [(line.split()[0], np.array(line.split()[1:], float)/BOHR[engine])
             for line in xyz.split(';')]
    return gto.M(atom=atoms, charge=charge, spin=spin, unit='Bohr', basis='sto-3g', verbose=0)


def displaced(mf, step, frozen):
    dm = mf.make_rdm1()

    def energy(h):
        xyz = mf.mol.atom_coords()
        xyz[1, 2] += h
        mol = mf.mol.set_geom_(xyz, unit='Bohr', inplace=False)
        new = NDDO(mol, mf.method, profile=mf.profile, backend=mf.backend)
        return new.energy_tot(dm) if frozen else new.kernel(dm)

    return (energy(step)-energy(-step))/(2*step)


def replay(data, backend='cpu', verbose=False):
    errors = {}
    missing = 0
    for key, item in data['cases'].items():
        method, name, *_ = key.split(':')
        for profile in ('orca7', 'mopac'):
            if profile not in item:
                continue
            mol = molecule(data['molecules'][name], profile)
            if item[profile] is None:
                try:
                    NDDO(mol, method, profile=profile)
                except NotImplementedError:
                    missing += 1
                    continue
                raise AssertionError(f'{key} silently selected an unverified parameter set')
            mf = NDDO(mol, method, profile=profile, backend=backend,
                      parameters=item.get('parameters')).run()
            ref, nuc, g = item[profile]
            grad = mf.gradient()
            diff = abs(grad.ravel()-g).max()
            # GeH4 scan across a known discontinuity in reference overlaps.
            # See test_ge_h_breathing_limit for the independent smoothness test.
            tag = 'cutoff.' if name.startswith(('gem', 'gep')) else ''
            values = {profile+'.energy': mf.e_tot-ref, profile+'.nuc': mf.energy_nuc()-nuc,
                      profile+'.gradient': diff}
            if profile == 'orca7' and 'displaced' in item:
                large_m, large_p, small_m, small_p = item['displaced']
                reported = g[5]
                small = (small_p-small_m)/.0002
                values.update({
                    'fd.native_analytic_minus_orca_small': grad[1, 2]-small,
                    'fd.native_frozen_large_minus_orca_grad': displaced(mf, .01, True)-reported,
                    'fd.orca_grad_minus_small': reported-small,
                    'fd.orca_relaxed_large_minus_grad': (large_p-large_m)/.02-reported,
                })
            if verbose:
                print(key, profile, mf.cycles, *(f'{x:.4e}' for x in values.values()))
            for label, val in values.items():
                if not np.isfinite(val):
                    raise ValueError(f'{key} nonfinite {label}')
                errors.setdefault(tag+label, {})[key] = abs(float(val))
    limits = {'mopac.energy': 4e-6, 'mopac.nuc': 3e-7, 'mopac.gradient': 2e-6,
              'orca7.energy': 4e-6, 'orca7.nuc': 1e-11, 'orca7.gradient': 1.2e-4,
              'fd.native_analytic_minus_orca_small': 3e-8,
              'fd.native_frozen_large_minus_orca_grad': 2e-7}
    print(f'{missing} ORCA input rejections reproduced')
    for label, cases in sorted(errors.items()):
        worst = max(cases, key=cases.get)
        print(f'{label:42s} {len(cases):3d}  max {cases[worst]:.6e}  {worst}')
    for label, limit in limits.items():
        if max(errors[label].values()) > limit:
            raise AssertionError(f'{label} exceeds {limit}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--verbose', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inputs', type=Path)
    mode.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.archive.read_text())
    if args.inputs:
        reference(data, args.inputs, True)
    elif args.extract:
        if not args.output:
            parser.error('--extract requires --output')
        reference(data, args.extract, False)
        with args.output.open('x') as out:
            for line in packed(data):
                print(line, file=out)
    else:
        replay(data, args.backend, args.verbose)


def packed(data):
    """Keep each geometry and each reference on its own diffable line."""
    yield '{'
    for k, v in data.items():
        yield f'  "{k}": {{'
        for i, (name, row) in enumerate(v.items()):
            suffix = ',' if i < len(v)-1 else ''
            yield f'    "{name}": {json.dumps(row, allow_nan=False)}{suffix}'
        yield '  }' + (',' if k != list(data)[-1] else '')
    yield '}'


if __name__ == '__main__':
    main()
