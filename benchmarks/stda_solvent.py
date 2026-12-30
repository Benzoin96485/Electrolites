"""Compare solvent-polarized and vacuum sTDA and sTD-DFT with ORCA 7.0.0.

    python -m benchmarks.stda_solvent --inputs DIR
    # In each case run orca calc.inp > calc.out and orca_2json calc.gbw
    python -m benchmarks.stda_solvent --collect DIR
    python -m benchmarks.stda_solvent --archive DIR/stda_solvent_orca7.npz
    python -m benchmarks.stda_solvent             # bundled archive
    python -m benchmarks.stda_solvent --shifts   # conventional H2S controls only
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import stda, td_point_potential
from electrolites._population import host

from . import stda as base
from .cas_xray import molecule, orbitals


ARCHIVE = Path(__file__).with_name('data') / 'stda_solvent_orca7.npz'
MOLECULES = {
    'h2s': ('PBE0', 0, 'S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8'),
    'ph2': ('PBE0', 1, 'P 0 0 0; H .12 .99 .99; H -.08 -1.07 .9'),
    'sih2': ('HF', 0, 'Si 0 0 0; H .04 1.08 1.03; H -.08 -1.1 .96'),
    'hocl': ('CAM-B3LYP', 0, 'Cl 0 0 0; O 0 0 1.69; H .18 .91 1.96'),
    'hsseh': ('PBE0', 0, 'S 0 0 0; Se 0 0 2.17; H 1.30 .12 -.28; H -.31 1.37 2.5'),
    'hobr': ('wB97X', 0, 'Br 0 0 0; O 0 0 1.82; H .18 .91 2.07'),
}
FIELDS = {'vac': '', 'water': '', 'off': ' LRCPCM 0\n',
          'opt': ' LRCPCM 1\n CPCMEq false\n', 'eq': ' LRCPCM 1\n CPCMEq true\n'}


def inputs():
    for name, (xc, spin, atoms) in MOLECULES.items():
        modes = ['sTDA', 'sTDDFT']
        if name == 'h2s':
            modes += ['sTDA-triplet', 'sTDDFT-triplet', 'TDA', 'TDDFT']
        for mode in modes:
            if mode.startswith('s'):
                setup = ' Mode '+mode.split('-')[0]+'\n'
                if mode.endswith('triplet'):
                    setup += ' Triplets true\n'
                if name == 'ph2':
                    setup += ' EThresh 13\n PThresh 1e-5\n PTLimit 18\n'
                else:
                    setup += ' EThresh '+('18' if xc == 'HF' else '12')+'\n PThresh 1e-4\n'
            else:
                setup = f' TDA {str(mode == "TDA").lower()}\n NRoots 5\n'
            probe = name in ('h2s', 'ph2') and not mode.endswith('triplet')
            fields = dict(FIELDS) if probe else dict(vac='', water='')
            if name in ('h2s', 'ph2') and mode in ('sTDA', 'sTDDFT'):
                fields['cpcmc'] = ''
            if mode in ('TDA', 'TDDFT'):
                fields.update(offopt=' LRCPCM 0\n CPCMEq false\n',
                              offeq=' LRCPCM 0\n CPCMEq true\n', lrminus=' LRCPCM -1\n')
            if probe and name == 'h2s':
                for tag in ('unit', 'higher'):
                    fields[tag] = FIELDS['off']
                    fields[tag+'lr'] = FIELDS['opt']
            for field, lr in fields.items():
                method = ('UKS ' if spin else '')+xc
                solvent = '' if field == 'vac' else ' CPCM(Water)\n%cpcm\n num_leb 110\nend'
                if field == 'cpcmc':
                    solvent = solvent.replace('CPCM(Water)', 'CPCMC(Water)')
                if field.startswith(('unit', 'higher')):
                    n = 1. if field.startswith('unit') else 1.6
                    solvent = f' CPCM\n%cpcm\n epsilon 80.151\n refrac {n}\n num_leb 110\nend'
                xyz = atoms.replace('; ', '\n')
                yield f'{name}-{mode}-{field}', (
                    f'! {method} def2-SVP NoRI NoFrozenCore NoAutoStart VeryTightSCF DefGrid3{solvent}\n'
                    f'%tddft\n{setup}{lr}end\n*xyz 0 {spin+1}\n{xyz}\n*\n')


def write(path):
    path.mkdir(parents=True)
    for name, deck in inputs():
        root = path/name
        root.mkdir()
        (root/'calc.inp').write_text(deck)


def _molecule(deck):
    return molecule(deck.replace('*xyz', '* xyz'), 'def2-svp')


def _read_orbitals(path, mol):
    data = json.loads((path/'calc.json').read_text())['Molecule']
    mos = data['MolecularOrbitals']
    n = mol.nao
    count = n*(2 if mol.spin else 1)
    xyz = [atom['Coords'] for atom in data['Atoms']]
    labels, entries = mos['OrbitalLabels'], mos['MOs']
    if (data['CoordinateUnits'] != 'Angs' or mos['EnergyUnit'] != 'Eh'
            or data['HFTyp'] != ('UHF' if mol.spin else 'RHF')
            or len(entries) != count or len(labels) != count
            or not np.allclose(xyz, mol.atom_coords(unit='Ang'), atol=1.e-7, rtol=0.)):
        raise ValueError(f'{path}: inconsistent MO export')
    coeff = []
    for start in range(0, count, n):
        # The UKS export repeats the orbital labels for the second spin.
        block = dict(OrbitalLabels=labels[start:start+n], MOs=entries[start:start+n])
        coeff.append(orbitals(mol, dict(Molecule=dict(MolecularOrbitals=block))))
    c = np.asarray(coeff).squeeze()
    e, occ = (np.array([mo[k] for mo in entries]).reshape(-1, n).squeeze()
              for k in ('OrbitalEnergy', 'Occupancy'))
    expected = np.array([np.arange(n) < no for no in mol.nelec], dtype=float)
    if (not np.array_equal(occ, expected if mol.spin else expected.sum(axis=0))
            or not np.isfinite(c).all() or not np.isfinite(e).all()):
        raise ValueError(f'{path}: invalid occupations or orbitals')
    return c, e


def _vectors(folder, text, tda):
    """Only the five conventional H2S singlets in these def2-SVP decks."""
    raw = (folder/'calc.cis').read_bytes()
    n = 5 if tda else 10
    record = np.dtype([('label', '<6i4'), ('scalars', '<2f8'), ('a', '<f8', (9, 19))])
    if (len(raw) != 36+n*record.itemsize or
            np.frombuffer(raw, '<i4', 9).tolist() != [n, 0, 8, 9, 27, -1, -1, -1, -1]):
        raise ValueError(f'{folder}: unexpected CIS vector layout')
    rows = np.frombuffer(raw, record, offset=36)
    p, m = (rows['a'], rows['a']) if tda else (rows['a'][::2], rows['a'][1::2])
    # Use the property file for state energies and the printed configuration
    # weights and X+Y : X-Y metric for the ordering of the binary vectors.
    if (not np.array_equal(rows['label'][:, 4], np.repeat(np.arange(5), n//5))
            or not np.allclose((p*m).sum((1, 2)), 1., atol=1.e-10, rtol=0.)):
        raise ValueError(f'{folder}: incorrect order or normalization')
    for w, state in zip(p*m, text.split('STATE ')[1:], strict=True):
        lines = re.findall(r' +(\d+)a ->\s+(\d+)a +: +([-\d.]+)', state.split('\n\n')[0])
        if not lines or any(abs(w[int(i), int(a)-9]-float(x)) > 5.1e-7 for i, a, x in lines):
            raise ValueError(f'{folder}: amplitudes disagree with the printed weights')
    return np.stack([p, m])


def _conventional(folder, text, ground):
    """Keep the Davidson result, solvent correction and final spectrum separately."""
    lowest = float(re.findall(r'Lowest Energy\s*:\s*(\S+)', text)[-1])
    final = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
    de = float(re.search(r'DE\(CIS\)\s*=\s*(\S+) Eh \(Root +1\)', text)[1])
    shifts, term = [], None
    if 'CPCM SOLVENT SHIFT' in text:
        block = text.split('CALCULATED SOLVENT SHIFTS')[1].split('Storing amplitudes')[0]
        term = re.search(r"Contributions of the '(fast|slow)' term", block)[1]
        shifts = list(map(float, re.findall(r'^ +\d+: +([-\d.]+) +[-\d.]+ ', block, re.M)))
        if len(shifts) != 5 or 'Making difference densities' not in text:
            raise ValueError('incomplete solvent correction')
    block = text.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE')[1].split('SPECTRUM')[0]
    ev = list(map(float, re.findall(r'-> +\d+-1A +([\d.]+) ', block)))
    prop = (folder/'calc.property.txt').read_text().split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 .*?\]\s+(\S+)', prop)[1])
    roots = np.array([float(r.split()[1]) for r in prop.split('&totalEnergy')[1].splitlines()[3:8]])-e0
    if (len(ev) != 5 or abs(e0-ground) > 1.e-10 or abs(final-ground-de) > 1.e-9
            or abs(roots[0]-de) > 1.e-9 or abs(roots*HARTREE2EV-ev).max() > 2.e-6
            or abs(de-lowest-(shifts[0] if shifts else 0.)) > 5.1e-8):
        raise ValueError('inconsistent Davidson energy, solvent correction or final spectrum')
    return dict(davidson=lowest, shift_eh=shifts, term=term, de=de, final=final, energy_ev=ev, roots=roots.tolist())


def collect(path):
    """Store one set of canonical orbitals per distinct ground-state calculation."""
    arrays, cases, references = {}, {}, {}
    for name, deck in inputs():
        folder = path/name
        text = (folder/'calc.out').read_text()
        marks = ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER')
        echo = re.findall(r'^\| *\d+> (.*)$', text, re.M)
        if ((folder/'calc.inp').read_text() != deck or echo[:-1] != deck.splitlines()
                or not all(k in text for k in marks)):
            raise ValueError(f'{name}: incomplete calculation or wrong input')
        mol = _molecule(deck)
        system, mode, *_, field = name.split('-')
        c, e = _read_orbitals(folder, mol)
        ground = float(re.search(r'^Total Energy\s*:\s*(\S+) Eh', text, re.M)[1])
        wet = field != 'vac'
        key = system+'_'+(field if field in ('vac', 'cpcmc') else 'water')
        lr = re.findall(r'LR-CPCM \(([^)]+)\)', text)
        row = dict(input=deck, reference=key, lr=lr, scf=ground)
        info = dict(system=system, scf=ground, points=0)
        if wet != ('CPCM SOLVATION MODEL' in text):
            raise ValueError(f'{name}: unexpected solvent')
        if wet:
            info['scaling'] = re.search(r'Epsilon function type\s*\.\.\.\s+(\S+)', text)[1]
            if info['scaling'] != ('COSMO' if field == 'cpcmc' else 'CPCM'):
                raise ValueError(f'{name}: unexpected charge scaling')
            info['points'] = int(re.search(r'Cavity surface points\s*\.\.\.\s+(\d+)', text)[1])
            info['eps'] = float(re.search(r'Epsilon\s*\.\.\.\s+(\S+)', text)[1])
            row['refrac'] = float(re.search(r'Refrac\s*\.\.\.\s+(\S+)', text)[1])
            if info['eps'] != 80.151 or row['refrac'] != (
                    1. if field.startswith('unit') else 1.6 if field.startswith('higher') else 1.3328):
                raise ValueError(f'{name}: wrong static or optical dielectric')
            data = (folder/'calc.cpcm').read_text().split('CARTESIAN COORDINATES (A.U.)')[1]
            coords = np.array([r.split() for r in data.splitlines()[2:2+mol.natm]], float)
            if (not np.array_equal(coords[:, 4], mol.atom_charges())
                    or not np.allclose(coords[:, :3], mol.atom_coords(), atol=1.e-7, rtol=0.)):
                raise ValueError(f'{name}: cavity does not match the input')
            info['radii'] = coords[:, 3].tolist()
        if key in references:
            if (references[key] != info or not np.array_equal(arrays[key+'_e'], e)
                    or not np.array_equal(arrays[key+'_c'], c)):
                raise ValueError(f'{name}: ground state changed in the TD comparison')
        else:
            arrays[key+'_e'], arrays[key+'_c'], references[key] = e, c, info
        if mode.startswith('s'):
            ref = base.extract(folder)
            n = int(re.search(r'(\d+) roots found', text)[1])
            if (n != len(ref['states']) or n < 1 or 'CPCM SOLVENT SHIFT' in text
                    or lr or len(ref['primary']) != mol.spin+1
                    or len(ref['selected']) != mol.spin+1):
                raise ValueError(f'{name}: unexpected spectrum, selection or solvent term')
            row.update({k: ref[k] for k in ('options', 'primary', 'selected', 'ax', 'alpha', 'beta')})
            row['states'] = [state[:5] for state in ref['states']]
        else:
            row.update(_conventional(folder, text, ground))
            if row['shift_eh']:
                if row['term'] != ('slow' if field == 'offeq' else 'fast'):
                    raise ValueError(f'{name}: unexpected solvent term')
                vectors = _vectors(folder, text, mode == 'TDA')
                if not np.array_equal(arrays.setdefault(mode, vectors), vectors):
                    raise ValueError(f'{name}: changed response vectors in the refractive index control')
        cases[name] = row
    arrays['metadata'] = json.dumps(dict(program='ORCA 7.0.0', references=references, cases=cases,
                                         columns=['energy_ev', 'f_length', 'f_velocity',
                                                  'R_length_cgs', 'R_velocity_cgs']), allow_nan=False)
    with (path/ARCHIVE.name).open('xb') as f:
        np.savez_compressed(f, **arrays)


def _cavity(mf, ref):
    from pyscf.solvent.pcm import modified_Bondi
    # ORCA manual Eq. (2.112). Match the static COSMO factor on the same
    # surface by solving 1-1/eps_eff = (eps-1)/(eps+1/2) for eps_eff.
    eps = ref['eps']
    if ref['scaling'] == 'COSMO':
        eps = (2*eps+1)/3
    mf = td_point_potential.attach(mf, eps=eps, lebedev_order=17,
                                   width_table='jpcb2005', switch_cutoff=1.e-7)
    radii = 1.2*modified_Bondi
    radii[mf.mol.atom_charges()] = ref['radii']
    mf.with_solvent.radii_table = radii
    return mf


def conventional_shifts(data):
    """Diagnose the conventional LRCPCM 0 output, separately from simplified TD."""
    meta = json.loads(str(data['metadata']))
    cases, ref = meta['cases'], meta['references']['h2s_water']
    mol = _molecule(cases['h2s-TDA-off']['input'])
    pcm = _cavity(scf.RHF(mol), ref).with_solvent
    pcm.build()
    c = data['h2s_water_c']
    occ, vir = c[:, :9], c[:, 9:]
    for method in ('TDA', 'TDDFT'):
        p, m = data[method]
        # Unrelaxed difference density from ORCA's spin-adapted X+Y, X-Y.
        dd = sum(vir @ z.transpose(0, 2, 1) @ z @ vir.T
                 - occ @ z @ z.transpose(0, 2, 1) @ occ.T for z in (p, m))*.5
        potential = pcm._get_v(dd)
        energy = -.5*np.sum(potential.T*np.linalg.solve(pcm._intermediates['S'], potential.T), axis=0)
        baseline = np.asarray(cases[f'h2s-{method}-unit']['roots'])
        for field in ('unit', 'off', 'higher', 'offeq'):
            name = f'h2s-{method}-{field}'
            row = cases[name]
            eps = ref['eps'] if row['term'] == 'slow' else row['refrac']**2
            shift = (1.-1./eps)*energy
            yield dict(case=name, term=row['term'], shifts_eh=shift.tolist(),
                       printed_error=float(abs(shift-row['shift_eh']).max()),
                       energy_error=float(abs(baseline+shift-row['roots']).max()))


def reference(data, metadata, key, *, independent=False, gpu=False):
    """Import fixed MOs or converge a fresh SCF on the same kind of surface."""
    ref = metadata['references'][key]
    system = ref['system']
    deck = metadata['cases'][system+'-sTDA-'+key.split('_')[1]]['input']
    mol = _molecule(deck)
    xc = MOLECULES[system][0].lower().replace('-', '')
    mf = scf.RHF(mol) if xc == 'hf' else (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    if gpu:
        mf = mf.to_gpu()
    if not independent:
        # Leave solvent detached. The archive contains converged SCF data,
        # not a live PCM solver, and none is needed by the simplified matrices.
        xp = np
        if gpu:
            import cupy as xp
        mf.mo_coeff = xp.asarray(data[key+'_c'])
        mf.mo_energy = xp.asarray(data[key+'_e'])
        occ = xp.array([np.arange(mol.nao) < n for n in mol.nelec], dtype=float)
        mf.mo_occ = occ if mol.spin else occ.sum(axis=0)
        mf.converged = True
        return mf
    if xc != 'hf':
        mf.grids.level = 5
    if ref['points']:
        mf = _cavity(mf, ref)
    # For Br, 1e-12 Eh would be only a few units in the last place of
    # the total energy. Require a tight orbital gradient as well.
    mf.run(conv_tol=1.e-10, conv_tol_grad=1.e-7)
    if not mf.converged:
        raise ValueError(f'{key}: unconverged SCF')
    if ref['points'] and len(mf.with_solvent.v_grids_n) != ref['points']:
        raise ValueError(f'{key}: mismatched cavity')
    return mf


def compare(mf, name, ref, columns):
    """Absolute errors over all roots. Group intensities as in benchmarks.stda."""
    width = 2*(1+.8*ref['ax'])*ref['options']['ethresh']
    wet = getattr(mf, 'with_solvent', None) is not None
    result = stda.analyze(mf, tda='-sTDA-' in name, singlet='triplet' not in name,
                          mo_window=width, origin=np.zeros(3), **ref['options'],
                          solvent='orbitals' if wet else None)
    spin = result['configurations'][:, 0]
    par = result['parameters']
    states = np.asarray(ref['states'])
    if (len(states) != len(result['energy'])
            or np.bincount(spin, minlength=mf.mol.spin+1).tolist() != ref['selected']
            or np.bincount(spin[result['primary']], minlength=mf.mol.spin+1).tolist() != ref['primary']
            or any(abs(getattr(par, k)-ref[k]) > 1.e-10 for k in par._fields)):
        raise ValueError(f'{name}: different parameters, configuration counts or roots')
    groups = base._groups(states[:, 0])
    delta = dict(energy_ev=float(abs(result['energy_ev']-states[:, 0]).max()))
    for n, key in enumerate(columns[1:], 1):
        delta[key] = float(max(abs(result[key][i:j].sum()-states[i:j, n].sum()) for i, j in groups))
    return delta


def replay(data, *, independent=False, gpu=False):
    meta = json.loads(str(data['metadata']))
    for key, info in meta['references'].items():
        mf = reference(data, meta, key, independent=independent, gpu=gpu)
        for name, ref in meta['cases'].items():
            if 'states' not in ref or ref['reference'] != key:
                continue
            errors = compare(mf, name, ref, meta['columns'])
            if independent:
                errors.update(scf_eh=abs(float(mf.e_tot)-info['scf']),
                              orbital_ev=float(abs(host(mf.mo_energy)-data[key+'_e']).max()*HARTREE2EV))
            yield dict(case=name, roots=len(ref['states']), errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inputs', type=Path)
    mode.add_argument('--shifts', action='store_true', help='audit conventional LRCPCM 0 solvent shifts')
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--independent', action='store_true', help='reconverge SCF on matched cavities')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='reference data for replay')
    args = parser.parse_args()
    if args.gpu and (args.inputs or args.collect or args.shifts):
        parser.error('--gpu is for replay of the simplified spectra')
    if args.inputs:
        write(args.inputs)
    elif args.collect:
        collect(args.collect)
    else:
        with np.load(args.archive) as data:
            rows = conventional_shifts(data) if args.shifts else replay(data, independent=args.independent, gpu=args.gpu)
            for row in rows:
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
