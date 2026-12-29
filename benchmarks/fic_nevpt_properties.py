"""ORCA 7 natural orbitals versus FIC-NEVPT properties on the same CAS orbitals.

    python -m benchmarks.fic_nevpt_properties [--gpu]
    python -m benchmarks.fic_nevpt_properties --run NEW_SCRATCH_DIRECTORY
    python -m benchmarks.fic_nevpt_properties --collect SCRATCH_DIRECTORY
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites.fic_nevpt import fic_nevpt

DATA = Path(__file__).with_name('data')/'fic_nevpt_properties_orca7.json'
ORDERS = (3, 4, 7)
ATOMS = 'C 0 0 0.1\nH 0 1.9 -0.9\nH 0 -1.8 -1.0'
METHODS = {3: 'FIC-NEVPT3', 4: 'FIC-NEVPT4(SD)', 7: 'FIC-NEVPTX(SD)'}


def deck(order):
    setting = f'CIType {METHODS[order]}'
    if order > 4:
        setting += f'\n NEVPTOrder {order}'
    return f"""! STO-3G KeepDens TightSCF NoFrozenCore NoAutoStart Bohrs
%casscf
 nel 2
 norb 2
 mult 1
 nroots 1
end
%autoci
 {setting}
 density unrelaxed
 natorbs true
end
* xyz 0 1
{ATOMS}
*
"""


def run(root):
    exe = shutil.which('orca')
    if not exe:
        raise ValueError('put ORCA 7 and orca_2json on PATH')
    root.mkdir()
    for order in ORDERS:
        folder = root/f'c{order}'
        folder.mkdir()
        (folder/'job.inp').write_text(deck(order))
        with (folder/'job.out').open('w') as out:
            subprocess.run([exe, 'job.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        # In ORCA 7.0.0 the X(SD) order-seven file carries a "5.SD" label.
        path, = folder.glob('job.mult.1.root.0.*.nat')
        shutil.copy(path, folder/'natural.gbw')
        for name in ('job', 'natural'):
            subprocess.run([Path(exe).with_name('orca_2json'), name+'.gbw'],
                           cwd=folder, stdout=subprocess.DEVNULL, check=True)


def _orbitals(path):
    record = json.loads(path.read_text())
    if record['ORCA Header']['Version'] != '7.0.0':
        raise ValueError('expected ORCA 7.0.0')
    mol = record['Molecule']
    if mol['CoordinateUnits'] != 'Bohrs' or mol['Multiplicity'] != 1 or mol['Charge'] != 0:
        raise ValueError('unexpected orbital file')
    coords = [[float(i) for i in line.split()[1:]] for line in ATOMS.splitlines()]
    np.testing.assert_allclose([atom['Coords'] for atom in mol['Atoms']], coords, atol=1.e-12)
    mos = mol['MolecularOrbitals']
    labels = [tuple(s.split()) for s in mos['OrbitalLabels']]
    rows = [labels.index((a, t)) for a, t in
            [('0C', '1s'), ('0C', '2s'), ('0C', '1px'), ('0C', '1py'), ('0C', '1pz'),
             ('1H', '1s'), ('2H', '1s')]]
    coeff = np.array([v['MOCoefficients'] for v in mos['MOs']]).T[rows]
    return coeff.tolist(), [v['Occupancy'] for v in mos['MOs']]


def collect(root):
    archive = {}
    for order in ORDERS:
        folder = root/f'c{order}'
        source = (folder/'job.inp').read_text()
        log = (folder/'job.out').read_text()
        path, = folder.glob('job.mult.1.root.0.*.nat')
        if (source.split() != deck(order).split() or 'ORCA TERMINATED NORMALLY' not in log
                or path.name not in log or path.read_bytes() != (folder/'natural.gbw').read_bytes()):
            raise ValueError(f'unexpected inputs or incomplete ORCA output in {folder}')
        terms = re.findall(r'^ E\(\s*(\d+)\)R?\s*=\s*([-+.\d]+) Eh', log, re.M)
        if [int(n) for n, _ in terms] != list(range(order+1)):
            raise ValueError('missing energy order')
        mo, _ = _orbitals(folder/'job.json')
        no, occ = _orbitals(folder/'natural.json')
        printed = re.findall(r'N\[\s*\d+\] =\s*([-+.\d]+)', log.split('Computing unrelaxed 1-RDM')[1])
        np.testing.assert_allclose(np.array(printed[:len(occ)], float), occ, atol=6.e-9, rtol=0)
        label = re.search(r'Correlation treatment\s+\.{3} (\S+)', log)[1]
        c0 = float(re.search(r'WRef\(C0\)\s+\.{3}\s+([.\d]+)', log)[1])
        archive[str(order)] = dict(deck=source, mo=mo, natural=no, occupations=occ,
                                   terms=[float(e) for _, e in terms],
                                   label=label, nat_file=path.name, c0=c0)
    DATA.write_text(json.dumps(archive, indent=2)+'\n')


def replay(order, case, backend):
    if case['deck'].split() != deck(order).split():
        raise ValueError('mismatched ORCA deck')
    mol = gto.M(atom=ATOMS, basis='sto-3g', unit='B', verbose=0)
    mo, natural = np.array(case['mo']), np.array(case['natural'])
    s = mol.intor_symmetric('int1e_ovlp')
    for c in mo, natural:
        np.testing.assert_allclose(c.T @ s @ c, np.eye(len(s)), atol=1.e-8, rtol=0.)
    expected = (natural * case['occupations']) @ natural.T
    dipole = mol.atom_charges() @ mol.atom_coords()
    dipole -= np.einsum('xpq,pq->x', mol.intor('int1e_r', comp=3), expected)
    mc = mcscf.CASCI(scf.RHF(mol), 2, 2)
    mc.fix_spin_(ss=0)
    mc.fcisolver.conv_tol = 1.e-13
    mc.kernel(mo)
    r = fic_nevpt(mc, order, backend=backend)
    energy = np.r_[r.e_ref, r.energies[1:]]
    p = r.properties()
    report = dict(order=order, backend=backend, energy=float(abs(energy-case['terms']).max()),
                  reference_dipole=dipole.tolist(), trace=float(np.trace(expected @ s)),
                  label=case['label'], c0=float(abs(np.sqrt(r.c0)-case['c0'])))
    for kind in ('expectation', 'dyall', 'fixed'):
        dm, mu = p.make_rdm1(True, kind=kind), p.dipole(kind=kind)
        report[kind] = dict(density=float(abs(dm-expected).max()),
                            dipole=float(abs(mu-dipole).max()), moment=mu.tolist())
    if order == 7:
        # The text heading and .nat stem say "5" in ORCA 7.0.0. Use
        # precisely the same reference orbitals for the fifth-order test.
        other = fic_nevpt(mc, 5, backend=backend)
        report['order5'] = dict(
            density=float(abs(other.make_rdm1(True)-expected).max()),
            dipole=float(abs(other.properties().dipole(kind='expectation')-dipole).max()),
            c0=float(abs(np.sqrt(other.c0)-case['c0'])),
            energy=float(abs(other.e_corr-sum(case['terms'][2:]))))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', type=Path)
    action.add_argument('--collect', type=Path)
    action.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.collect:
        collect(args.collect)
    else:
        for key, case in json.loads(DATA.read_text()).items():
            print(json.dumps(replay(int(key), case, 'gpu' if args.gpu else 'cpu')), flush=True)


if __name__ == '__main__':
    main()
