"""ORCA 7.0.0 SOC0 displacement tests for analytic hyperfine gradients.

Use --inputs DIR, run orca calc.inp >calc.out under each generated directory,
then --collect DIR --output FILE. With no options, use the committed archive.
Use --predict to solve new SCFs, or run orca_2json calc.gbw in each directory
and --densities DIR to test the printed tensors at fixed response density.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks import dkh_hfc_orca as audit, magnetic_pc_grad as spin
from electrolites import dkh_hfc, efg_hfc

ARCHIVE = Path(__file__).with_name('data')/'dkh_hfc_grad_orca7.json'
STEP = .0025
SHIFTS = (-4, -2, -1, 1, 2, 4)
CASES = ('dkh11', 'dkh21', 'dkh22', 'dkh22_gauss')
SYSTEMS = ('base', 'nh2', 'ph2')


def inputs():
    def xyz(s):
        return s.split('* xyz ')[1].split('*')[0]

    for label in SYSTEMS:
        for case in CASES:
            template = audit.deck(label, case, True)
            for i in SHIFTS:
                if label == 'base':
                    source = audit.one.diagnostic_input(case, label)
                    delta = audit.one.diagnostic_input(case, label, displacement=i*STEP*spin.AXIS)
                    text = template.replace(xyz(source), xyz(delta))
                else:
                    text = template
                    for row, vec in zip(audit.ref.SYSTEMS[label], spin.AXIS):
                        elem, *pos = row
                        old = ' '.join(map(str, row))
                        new = ' '.join([elem, *(f'{x:.12f}' for x in pos+i*STEP*vec)])
                        text = text.replace('\n'+old+'\n', '\n'+new+'\n')
                if text == template:
                    raise ValueError('failed to displace the geometry')
                yield f'{label}_{case}_{i:+d}', text


def archive(work=None):
    decks = dict(inputs())
    digest = hashlib.sha256(json.dumps(decks, sort_keys=True).encode()).hexdigest()
    if work is None:
        data = json.loads(ARCHIVE.read_text())
        if data['inputs'] != digest or set(data['records']) != set(decks):
            raise ValueError('archive and generated inputs differ')
        return data
    records = {}
    for name, text in decks.items():
        row = audit.parse(work/name, text)
        if 'failed' in row:
            raise ValueError(f'no converged tensor for {name}')
        records[name] = [row['energy'], row['residual'], row['DIA'][-1]/1.e6,
                         *(np.asarray(row['raw'])/1.e6).ravel().tolist()]
    return dict(version='ORCA 7.0.0', inputs=digest, step_bohr=STEP,
                columns='energy (Eh), CP residual, DIA iso, raw Aorb+DIA row major (bohr^-3)',
                records=records)


def compare(data, label, case, *, fresh=False):
    rows = {i: np.asarray(data[f'{label}_{case}_{i:+d}']) for i in SHIFTS}
    mf = audit.reference(label, case)
    axes = spin.AXIS[:mf.mol.natm]
    order = audit.ref._options(case)[1]
    a = dkh_hfc.gradients(mf, [0], picture_change=order, directions=axes,
                          g_factors={0: 1.}, conv_tol=1.e-12)
    factor = efg_hfc._hyperfine_site(mf.mol, 0, {0: 1.})[2]
    orbital, mixed = [a[k][0, 0]/factor for k in ('dA_orb', 'dA_mixed')]
    # The two five-point stencils address convergence of the external slopes.
    coarse, fine = [spin._five(rows, k, h=STEP) for k in (2, 1)]
    raw = fine[3:].reshape(3, 3)
    row = dict(system=label, case=case,
               change=float(np.max(abs(fine[3:]-coarse[3:]))),
               full=float(abs(raw-orbital-mixed).max()),
               half=float(abs(raw-orbital-.5*mixed).max()),
               mixed_iso=float(mixed.trace()/3), printed_dia=float(fine[2]),
               orbital_iso=float(orbital.trace()/3), printed_orb=float(raw.trace()/3-fine[2]),
               residual=float(max(a['response_residual'], a['nuclear_residual'])))
    if fresh:
        stats = predict(data, label, case)
        row['local_fd'] = float(abs(stats.pop('local_fd')-orbital-mixed).max())
        row.update(stats)
    return row


def density_check(root, label, case, records):
    """Test the fixed upper-triangle rule on geometries outside its derivation."""
    from benchmarks.dkh_noc_audit import mirror_noc
    from electrolites.scalar_rel import ScalarHelper

    errors = []
    method, order, finite = audit.ref._options(case)
    for i in SHIFTS:
        name = f'{label}_{case}_{i:+d}'
        if label == 'base':
            xyz, basis, charge = audit.one._model(label)
        else:
            xyz = [(s, r) for s, *r in audit.ref.SYSTEMS[label]]
            basis, charge = audit.ref._basis(label), 0
        mol = audit.gto.M(atom=[(s, r+i*STEP*vec) for (s, r), vec in zip(xyz, spin.AXIS)],
                          spin=1, charge=charge, basis=basis, unit='Bohr', verbose=0,
                          nucmod=audit.gto.mole.dyall_nuc_mod if finite else {})
        data = json.loads((root/name/'calc.json').read_text())['Molecule']
        idx = audit.permutation(mol)
        overlap = mol.intor_symmetric('int1e_ovlp')
        np.testing.assert_allclose(np.array(data['S-Matrix'])[idx], overlap,
                                   rtol=0., atol=1.e-11)

        def read(key):
            return np.asarray(data['Densities'][key])[idx]

        spin_dm = read('scfr')
        np.testing.assert_allclose(np.trace(spin_dm @ overlap), 1., atol=1.e-9, rtol=0.)
        d = -np.stack([read(f'psoc0_el_{k}.tmp') for k in range(3)])
        np.testing.assert_allclose(d+d.swapaxes(-1, -2), 0., atol=1.e-10)
        model = dkh_hfc._Model(ScalarHelper(mol, method, light_speed=audit.ref.C_ORCA), order)
        mixed = model.terms(0, 'charge')['mixed']
        direct = np.einsum('abij,ji->ab', mixed, spin_dm)
        orbital = np.einsum('aij,bij->ab', d, mirror_noc(model, 0).imag)
        errors.append(orbital + .5*direct - np.array(records[name][3:]).reshape(3, 3))
    delta = dict(zip(SHIFTS, errors))
    return dict(recontraction=float(np.max(np.abs(errors))),
                stencil=float(abs(spin._five(delta, 1, h=STEP)).max()))


def predict(records, label, case):
    """Reoptimize the displaced reference and solve both spin channels locally."""
    from benchmarks.dkh_noc_audit import mirror_noc, soc_scale

    order = audit.ref._options(case)[1]
    scale = soc_scale(audit.ref.C_ORCA)
    physical, delta, energy = {}, {}, []
    for i in SHIFTS:
        row = records[f'{label}_{case}_{i:+d}']
        if label == 'base':
            mf = spin.model(case, i*STEP)
        else:
            symbols, coords = zip(*[(s, xyz) for s, *xyz in audit.ref.SYSTEMS[label]])
            mf = audit.frames.iron.molecular_scf(
                case, symbols, coords+i*STEP*spin.AXIS[:len(symbols)], 1, audit.ref._basis(label))
        if not mf.converged:
            raise RuntimeError(f'SCF failed at {label} {case} {i}')
        energy.append(float(mf.e_tot)-row[0])
        model = dkh_hfc._Model(mf.with_x2c, order)
        op = model.terms(0, 'charge')
        alpha, beta = mf.make_rdm1()
        direct = np.einsum('abij,ji->ab', op['mixed'], alpha-beta)
        d = audit.response_density(mf, op['soc'])
        physical[i] = np.einsum('aij,bij->ab', d, op['noc'].imag) + direct
        trial = scale*np.einsum('aij,bij->ab', d, mirror_noc(model, 0).imag) + .5*direct
        delta[i] = trial - np.array(row[3:]).reshape(3, 3)
    return dict(energy=float(np.max(np.abs(energy))),
                prediction=float(np.max(np.abs(list(delta.values())))),
                predicted_stencil=float(abs(spin._five(delta, 1, h=STEP)).max()),
                local_fd=spin._five(physical, 1, h=STEP))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument('--inputs', type=Path)
    actions.add_argument('--collect', type=Path)
    actions.add_argument('--densities', type=Path)
    actions.add_argument('--predict', action='store_true', help='recompute all 72 displaced SCFs')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.inputs:
        for name, deck in inputs():
            d = args.inputs/name
            d.mkdir(exist_ok=True, parents=True)
            (d/'calc.inp').write_text(deck)
            (d/'calc.json.conf').write_text(json.dumps(audit.CONFIG))
    elif args.collect:
        text = json.dumps(archive(args.collect), allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(text+'\n')
        else:
            print(text)
    else:
        data = archive(args.densities)['records']
        for label in SYSTEMS:
            for case in CASES:
                row = compare(data, label, case, fresh=args.predict)
                if args.densities:
                    row.update(density_check(args.densities, label, case, data))
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
