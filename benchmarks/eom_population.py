"""Compare EOM-EE-CCSD state densities and populations with ORCA 7 AUTOCI.

Run --extract DIR --output reference.npz on the ORCA and orca_2json output.
The default uses the saved AO matrices and the cc-pVDZ cases in eom_grad.
"""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import gto, scf
from scipy.linalg import eigh

from benchmarks import eom_grad

DATA = Path(__file__).with_name('data') / 'eom_population_orca7.npz'


def _molecule(row):
    return gto.M(atom=row['atom'], spin=row['spin'], charge=row['charge'],
                 basis='cc-pvdz', verbose=0)


def _matrices(folder, mol, reference, *, fixed=False, scf_density=False):
    label = 'scf{}' if scf_density else 'autoci{}' + ('ur' if fixed else 're')
    return _read_pair(folder, mol, reference, label)


def _read_pair(folder, mol, reference, label):
    """Read a named ORCA charge and spin density in the PySCF AO order."""
    d = json.loads((folder / 'calc.json').read_text())['Molecule']
    if (d['CoordinateUnits'] != 'Angs' or d['HFTyp'] != reference
            or d['Multiplicity'] != mol.spin+1 or d['Charge'] != mol.charge
            or [a['ElementNumber'] for a in d['Atoms']] != mol.atom_charges().tolist()
            or not np.allclose([a['Coords'] for a in d['Atoms']],
                               mol.atom_coords(unit='Angstrom'), atol=1e-8, rtol=0)):
        raise ValueError(f'unexpected reference in {folder}')
    # The cc-pVDZ and def2-SVP H/C/N/O controls use the same spherical shell order.
    order = []
    for _, _, start, end in mol.aoslice_by_atom():
        block = {5: (0, 1, 3, 4, 2),
                 14: (0, 1, 2, 4, 5, 3, 7, 8, 6, 13, 11, 9, 10, 12)}[end-start]
        order.extend(start+i for i in block)
    p = np.ix_(order, order)
    overlap = np.array(d['S-Matrix'])[p]
    if not np.allclose(overlap, mol.intor_symmetric('int1e_ovlp'), rtol=0, atol=1e-8):
        raise ValueError(f'check AO order and basis in {folder}')
    tables = d['Densities']
    total = np.array(tables[label.format('p')])[p]
    spin = np.zeros_like(total) if reference == 'RHF' else np.array(tables[label.format('r')])[p]
    pair = .5*np.stack((total+spin, total-spin))
    if (not np.allclose(pair, pair.transpose(0, 2, 1), rtol=0, atol=1e-10)
            or not np.allclose(np.einsum('sij,ji->s', pair, overlap), mol.nelec,
                               rtol=0, atol=1e-8)):
        raise ValueError(f'invalid density in {folder}')
    return overlap, pair


def _partition(mol, overlap, pair, method):
    # Independent full matrix contractions in the exported ORCA metric.
    if method == 'mulliken':
        product = pair @ overlap
    else:
        e, v = eigh(overlap)
        root = v @ np.diag(np.sqrt(e)) @ v.T
        product = root @ pair @ root
    a, b = np.stack([np.trace(product[:, i:j, i:j], axis1=1, axis2=2)
                     for _, _, i, j in mol.aoslice_by_atom()], axis=1)
    return mol.atom_charges()-a-b, a-b


def _check_printed(mol, output, overlap, pair, reference):
    for method, key in (('mulliken', 'MULLIKEN'), ('lowdin', 'LOEWDIN')):
        table = output.split(key+' ATOMIC CHARGES')[1].splitlines()[2:2+mol.natm]
        values = np.array([line.split(':')[1].split() for line in table], dtype=float)
        expected = np.array(_partition(mol, overlap, pair, method)).T
        if reference == 'RHF':
            expected = expected[:, :1]
        if values.shape != expected.shape or not np.allclose(values, expected, atol=5.1e-7, rtol=0):
            raise ValueError(f'inconsistent {method} charges or spin')


def extract(path):
    """Verify the geometry, selected state, AO order and ground-state populations."""
    rows = json.loads(eom_grad.DATA.read_text())
    observed = eom_grad.extract(path / 'ae')
    if rows.keys() != observed.keys():
        raise ValueError('incomplete EOM controls')
    data = {}
    for name, row in rows.items():
        mol = _molecule(row)
        ctrl = observed[name]
        if (any(row[k] != ctrl[k] for k in ('index', 'atom', 'spin', 'charge', 'reference'))
                or abs(ctrl['energy'] - row['energy']) > 1e-7
                or not np.allclose(ctrl['dipole'], row['dipole'], atol=1e-6, rtol=0)):
            raise ValueError(f'unexpected state in {name}')
        group = name.rsplit('_', 1)[0]
        folder = path / 'ground' / group
        inp = (folder / 'calc.inp').read_text()
        out = (folder / 'control.out').read_text()
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', out)[1])
        if ('cc-pVDZ AUTOCI-CCSD' not in inp or 'NoFrozenCore' not in inp
                or 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out
                or abs(energy - (ctrl['energy'] - ctrl['excitation'])) > 1e-7):
            raise ValueError(f'inconsistent CCSD control in {folder}')
        if group not in data:
            s, data[group] = _matrices(folder, mol, row['reference'])
            data[group+'_S'] = s
            _, data[group+'_fixed'] = _matrices(folder, mol, row['reference'], fixed=True)
            for tag, key in (('UNRELAXED', group+'_fixed'), (' RELAXED', group)):
                section = out.split(tag+' DENSITY POPULATION ANALYSIS')[1]
                _check_printed(mol, section, s, data[key], row['reference'])
        metric, data[name] = _matrices(path / 'ae' / name, mol, row['reference'])
        if not np.allclose(metric, data[group+'_S'], atol=1e-12, rtol=0):
            raise ValueError('ground and excited AO metrics differ')
        mu = scf.hf.dip_moment(mol, data[name].sum(axis=0), unit='AU', verbose=0)
        if not np.allclose(mu, ctrl['dipole'], atol=2e-7, rtol=0):
            raise ValueError(f'relaxed dipole mismatch for {name}')
    return data


def check_hirshfeld(native=None):
    """Check grid sensitivity and optionally identify ORCA's printed density."""
    from electrolites import stockholder

    def integrate(mf, dm, level):
        h = stockholder.hirshfeld(mf, dm=dm, level=level, moments=False)
        return np.column_stack((h['charges'], h['spin']))

    rows = json.loads(eom_grad.DATA.read_text())
    errors = []
    with np.load(DATA, allow_pickle=False) as data:
        for name, row in rows.items():
            mol = _molecule(row)
            mf = (scf.UHF if row['reference'] == 'UHF' else scf.RHF)(mol)
            excited = integrate(mf, data[name], 5)
            diff = abs(integrate(mf, data[name], 3) - excited).max(axis=0)
            errors.append(diff)
            print(name, 'level 3 vs 5, charge and spin', *diff)
            if not native or name not in ('water_1', 'nh2_1'):
                continue
            folder = Path(native) / name
            output = (folder / 'calc.out').read_text()
            if output.count('HIRSHFELD ANALYSIS') != 1 or 'ORCA TERMINATED NORMALLY' not in output:
                raise ValueError(f'expected a single Hirshfeld table in {folder}')
            section = output.split('HIRSHFELD ANALYSIS')[1]
            lines = re.split(r'ATOM\s+CHARGE\s+SPIN', section)[1].strip().splitlines()
            printed = np.array([line.split()[-2:] for line in lines[:mol.natm]], dtype=float)
            _, dm = _matrices(folder, mol, row['reference'])
            np.testing.assert_allclose(dm, data[name], atol=1e-7, rtol=0)
            _, hf = _matrices(folder, mol, row['reference'], scf_density=True)
            scf_error = abs(integrate(mf, hf, 5) - printed).max(axis=0)
            eom_error = abs(excited - printed).max(axis=0)
            print(name, 'printed vs SCF', *scf_error, 'printed vs EOM', *eom_error)
            assert scf_error.max() < 1e-5 and eom_error[0] > .01
    worst = np.max(errors, axis=0)
    print('largest grid changes', *worst)
    assert worst.max() < 2e-6


def differences(state, name, data, mf):
    """Compare with an independent generalized eigenproblem and host contractions."""
    from electrolites import stockholder

    group = name.rsplit('_', 1)[0]
    ground, excited, s = data[group], data[name], data[group+'_S']
    mol = mf.mol
    obs = state.analyze(methods=('mulliken', 'lowdin', 'hirshfeld'))
    change = (excited-ground).sum(axis=0)
    values, orbitals = eigh(s @ change @ s, s)
    pos, neg = [(orbitals * np.maximum(sign*values, 0)) @ orbitals.T for sign in (1, -1)]
    ref = stockholder.hirshfeld(mf, dm=excited, level=3, moments=False)
    err = dict(ground_dm=abs(state.ground.get()-ground).max(),
               fixed_ground_dm=abs(state.fixed_ground.get()-data[group+'_fixed']).max(),
               excited_dm=abs(state.excited.get()-excited).max(),
               weight=abs(obs['weight']-np.maximum(values, 0).sum()))
    for method in ('mulliken', 'lowdin'):
        ng, sg = _partition(mol, s, ground, method)
        ne, se = _partition(mol, s, excited, method)
        table = obs[method]
        for key, exact in (('charges', ne), ('spin', se), ('ground_charges', ng),
                           ('ground_spin', sg), ('delta_charges', ne-ng), ('delta_spin', se-sg)):
            err[key] = max(err.get(key, 0.), abs(table[key]-exact).max())
        for key, d in (('attachment', pos), ('detachment', neg)):
            exact = _partition(mol, s, [d, np.zeros_like(d)], method)[1]
            err[key] = max(err.get(key, 0.), abs(table[key]-exact).max())
    for k in ('charges', 'spin'):
        err['hirshfeld_'+k] = abs(obs['hirshfeld'][k]-ref[k]).max()
    return {k: float(v) for k, v in err.items()}


def run(groups, auxbasis):
    from electrolites import eom_population
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    rows = json.loads(eom_grad.DATA.read_text())
    data = dict(np.load(DATA, allow_pickle=False))
    errors = []
    for group in groups or sorted({name.rsplit('_', 1)[0] for name in rows}):
        start = time.perf_counter()
        row = rows[group+'_1']
        mol = _molecule(row)
        uhf = row['reference'] == 'UHF'
        mf = (scf.UHF if uhf else scf.RHF)(mol)
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
        mc = (DFUCCSD if uhf else DFCCSD)(mf, auxbasis=auxbasis)
        mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
        mc.kernel()
        states = eom_population.solve(mc, (0, 1), nroots=row['nroots'])
        for state in states:
            name = f'{group}_{state.index+1}'
            err = differences(state, name, data, mf)
            err['excitation'] = abs(state.excitation - rows[name]['excitation'])
            print(json.dumps(dict(case=name, errors=err)), flush=True)
            errors.append(err)
        print(group, 'seconds', time.perf_counter()-start, flush=True)
    worst = {k: max(e[k] for e in errors) for k in errors[0]}
    print('maxima', json.dumps(worst))
    assert all(np.isfinite(v) for e in errors for v in e.values())
    if auxbasis is None:
        assert max(worst.values()) < .01
    elif auxbasis.lower() == 'cc-pv5z-ri':
        assert max(worst.values()) < 1.e-4
    print('all passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extract', type=Path)
    mode.add_argument('--check-hirshfeld', nargs='?', const='', metavar='DIR',
                      help='compare two grids and optionally identify native Hirshfeld tables')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--auxbasis')
    parser.add_argument('groups', nargs='*')
    args = parser.parse_args()
    if args.check_hirshfeld is not None:
        check_hirshfeld(args.check_hirshfeld)
    elif args.extract:
        matrices = extract(args.extract)
        if args.output:
            np.savez_compressed(args.output, **matrices)
        else:
            with np.load(DATA, allow_pickle=False) as saved:
                assert set(saved.files) == set(matrices)
                for key, array in matrices.items():
                    np.testing.assert_allclose(array, saved[key], atol=1e-7, rtol=0)
            print('all controls matched')
    else:
        run(args.groups, args.auxbasis)
