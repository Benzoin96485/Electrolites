"""Hyperfine couplings of high-spin DLPNO-CCSD against canonical CCSD and ORCA 7.0.0.

    python benchmarks/dlpno_hfc.py                       # nh2, about two minutes
    python benchmarks/dlpno_hfc.py ch3 --cuts 1e-9 0     # one more molecule, threshold series
    python benchmarks/dlpno_hfc.py --stored              # print the stored results

A number in --cuts replaces T_CUT_PNO and switches off all other thresholds.
ORCA is not needed. Its results are in data/dlpno_hfc_orca7.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import df, gto, scf

DATA = Path(__file__).with_name('data') / 'dlpno_hfc_orca7.json'
OPEN = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1.,
            T_CUT_PRE=0., T_CUT_PAIRS_MP2=0.)


def molecule(record):
    basis = {'H': 'cc-pvdz', 'C': 'cc-pcvdz', 'N': 'cc-pcvdz', 'O': 'cc-pcvdz'}
    atom = record['atom']
    return gto.M(atom=atom, charge=record['charge'], spin=record['spin'], verbose=0,
                 basis={x.split()[0]: basis[x.split()[0]] for x in atom.split(';')})


def thresholds(cut):
    """Preset name and options of one entry of --cuts."""
    if cut.startswith('dlpno'):
        return cut, {}
    x = float(cut)
    return 'dlpno-hfc2', dict(OPEN, T_CUT_PNO=x, T_CUT_PNO_MP2=.01*x, **({} if x else dict(MIN_PNOS=10000)))


def run(record, cuts, kinds):
    from electrolites import dlpno_hfc
    mol = molecule(record)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    assert mf.converged
    for cut in cuts:
        preset, options = thresholds(cut)
        r = dlpno_hfc.kernel(mf, preset, auxbasis=df.autoaux(mol), density=kinds, **options)
        yield cut, dict(energy=r.e_tot, **{k: [h['A_iso'] for h in r.hfc[k]] for k in kinds})


def show(name, label, energy, a_iso):
    print(f'{name:14s} {label:28s} {energy:16.8f}  ' + ' '.join(f'{a:9.3f}' for a in a_iso))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('molecules', nargs='*', default=['nh2'])
    parser.add_argument('--cuts', nargs='+', default=['dlpno-hfc1', 'dlpno-hfc2', '0'])
    parser.add_argument('--density', nargs='+', default=['unrelaxed'])
    parser.add_argument('--stored', action='store_true')
    args = parser.parse_args()
    data = json.loads(DATA.read_text())['molecules']
    print('Total energy (Eh) and isotropic couplings (MHz) in the order of the atoms')
    for name in data if args.stored else args.molecules:
        record = data[name]
        for key, row in record['orca'].items():
            if 'energy' in row:
                show(name, 'ORCA '+key, row['energy'], row['a_iso'])
        canonical = record['canonical']
        show(name, 'canonical CCSD (PySCF)', canonical['energy'], canonical['a_iso'])
        rows = (record['electrolites'].items() if args.stored else
                run(record, args.cuts, tuple(args.density)))
        for cut, row in rows:
            for kind in [k for k in row if k != 'energy']:
                show(name, f'{cut} {kind}', row['energy'], row[kind])
                if cut == '0' and kind == 'unrelaxed':
                    error = np.max(np.abs(np.subtract(row[kind], canonical['a_iso'])))
                    assert error < 1e-3, f'canonical limit missed by {error:.1e} MHz'


if __name__ == '__main__':
    main()
