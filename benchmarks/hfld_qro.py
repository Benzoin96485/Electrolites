"""Rebuild two-fragment HFLD and QRO controls from ORCA 7 and PySCF.

Use python -m benchmarks.hfld_qro --help from the repository root.
The native inputs and outputs stay in the given scratch directory.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks.hfld_led import CASES, two_fragment_input
from electrolites.dlpno import led
from electrolites.dlpno.reference_cpu import CPUUDLPNO


ARCHIVE = Path(__file__).parent / 'data/hfld_qro_orca7.json'
CONTROLS = dict(pairs='TCutPairs 0', nodo='TCutMKN 0\n  TCutDO 0',
                pno='TCutPNO 0', lmp2='UseFullLMP2Guess true',
                normal_tight='TCutPNO 1e-7', normal_loose='TCutPNO 1e-6')
NAMES = ('heoh', 'water_oh_limit', 'henh2', 'hech2',
         'heoh_all', 'water_oh_all', 'henh2_all', 'water_oh_fixed', *CONTROLS)


def deck(name):
    """An all-electron control always starts from a small-cutoff input."""
    base = name.removesuffix('_all')
    if base in ('henh2', 'hech2'):
        inp = CASES['heoh']['input'].split('He(1)')[0] + """He(1) 2.3 1.1 1.0
N(2) 0.0 0.0 0.0
H(2) 1.016 0.0 0.0
H(2) -0.237 0.988 0.0
*
"""
        if base == 'hech2':
            inp = inp.replace('0 2\nHe(1)', '0 3\nHe(1)').replace('N(2)', 'C(2)')
    elif base in CONTROLS:
        inp = CASES['water_oh_fixed']['input'].replace(
            'PrintLevel 3', 'PrintLevel 3\n  ' + CONTROLS[base])
    else:
        inp = CASES['water_oh_limit' if base == 'water_oh' else base]['input']
    return inp.replace('! HFLD', '! HFLD NoFrozenCore') if name.endswith('_all') else inp


def inputs(name):
    # The historical benchmark uses a TCutPNO keyword to select a complete
    # small-cutoff preset. Keep each new single-factor control independent.
    inp = CASES['water_oh_fixed']['input'] if name in CONTROLS else deck(name)
    mf, groups, opts = two_fragment_input(name, inp)
    changes = dict(pairs=dict(T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.),
                   nodo=dict(T_CUT_MKN=0., T_CUT_MKN_PRE=0., T_CUT_DO=0.),
                   pno=dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0.),
                   normal_tight=dict(T_CUT_PNO=1e-7), normal_loose=dict(T_CUT_PNO=1e-6))
    opts.update(changes.get(name, {}))
    opts['frozen_core'] = not name.endswith('_all')
    return mf, groups, opts


def solve(mf, groups, opts, mode, gpu=False):
    if gpu:
        from electrolites.hfld import HFLD
        d = HFLD(mf, groups, strong_model='pair_domain', qro_fock=mode,
                 uhf_stability=None, **opts)
        d.kernel()
        s, x, ld = d.solver, d.excitations, d.e_corr
    else:
        opts = dict(opts, localizer='boys', ensure_minimum=True)
        s = CPUUDLPNO(mf, fragments=groups, triples=None, reference='qro',
                      qro_fock=mode, **opts)
        s.fragment_plan.restrict_doubles(strong_model='pair_domain')
        s.kernel()
        with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
            x = led._strong(s, mf.mol.intor_symmetric('int1e_r', comp=3))
        ld = x.dispersion.sum()+s.fragment_plan.weak_dispersion.sum()
    return dict(strong=float(x.pairs[0, 1]), singles=float(x.singles.sum()),
                local_dipole=float(x.local_dipole.sum()), cross=float(x.cross.sum()),
                to_second=float(x.charge_transfer[0, 1]), to_first=float(x.charge_transfer[1, 0]),
                weak=float(s.fragment_plan.weak_dispersion.sum()), dispersion=float(ld),
                hf=float(mf.e_tot), reference=float(s.e_ref), total=float(mf.e_tot+ld))


def _orbitals(path):
    mol = json.loads(path.read_text())['Molecule']
    mo = mol['MolecularOrbitals']['MOs']
    return (np.asarray(mol['S-Matrix']), np.array([x['MOCoefficients'] for x in mo]).T,
            np.array([x['Occupancy'] for x in mo]), np.array([x['OrbitalEnergy'] for x in mo]))


def qro_signature(folder):
    """Reconstruct both UHF Fock operators in the native QRO frame."""
    s, c, u, e = _orbitals(folder / 'raw-gbw.json')
    _, q, v, eq = _orbitals(folder / 'raw-qro.json')
    d, ns = int((v == 2).sum()), int((v == 1).sum())
    blocks = dict(domo=slice(d), somo=slice(d, d+ns), virtual=slice(d+ns, None))
    np.testing.assert_allclose(q.T @ s @ q, np.eye(len(q)), rtol=0, atol=1e-10)
    b = q.T @ s @ c
    fa, fb = [(a*w) @ a.T for a, w in zip(np.split(b, 2, axis=1), np.split(e, 2))]
    density = (b*u) @ b.T
    other = density.copy()
    out = dict(nd=d, ns=ns)
    for key, idx in blocks.items():
        other[idx, idx] = 0.
        entry = out[key] = {}
        for label, op in [('alpha', fa), ('beta', fb), ('average', .5*(fa+fb))]:
            sub = op[idx, idx]
            off = sub-np.diag(np.diag(sub))
            entry[label] = dict(off_diagonal=float(np.linalg.norm(off)),
                                max_energy_error=float(np.max(abs(np.diag(sub)-eq[idx]))))
    out['off_block_density'] = float(np.linalg.norm(other))
    return out


def parse(folder):
    text = (folder/'x.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise RuntimeError(f'ORCA did not complete in {folder}')

    def value(pattern):
        return float(re.findall('^' + pattern + r'\s+(-?\d+\.\d+)', text, re.M)[-1])

    out = dict(hf=value(r'Total Energy\s+:'), reference=value(r'Reference energy\s+\.{3}'),
               strong=value('Inter strong pairs'), singles=value(r'Singles contribution .*sum='),
               local_dipole=value(r'  Total local dipole excitations\s+\S+'),
               cross=value(r'  Total Cross excitations\s+\S+'),
               to_second=value('Charge Transfer 1 to 2'), to_first=value('Charge Transfer 2 to 1'),
               weak=value('Inter weak pairs'), dispersion=value('Inter-fragment dispersion'),
               total=value('FINAL SINGLE POINT ENERGY'))
    return dict(energy=out, ump2_pao=value(r' UMP2 correlation energy \(PAO\) \.{3}'),
                ump2_pno=value(r' UMP2 correlation energy \(PNO\) \.{3}'))


def native(folder, name, orca):
    folder = folder.resolve()
    inspect = name in ('heoh', 'henh2', 'hech2', 'water_oh_limit', 'water_oh_fixed')
    if orca:
        folder.mkdir(parents=True, exist_ok=True)

        def run(exe, arg, logfile):
            with (folder/logfile).open('w') as log:
                subprocess.run([str(exe), arg], cwd=folder, stdout=log,
                               stderr=subprocess.STDOUT, check=True)

        (folder/'x.inp').write_text(deck(name))
        run(orca, 'x.inp', 'x.out')
        if inspect:
            for ext in ('gbw', 'qro'):
                tag = f'raw-{ext}'
                shutil.copyfile(folder/f'x.{ext}', folder/f'{tag}.gbw')
                (folder/f'{tag}.json.conf').write_text(
                    json.dumps(dict(MOCoefficients=True, **{'1elIntegrals': ['S']})))
                run(orca.with_name('orca_2json'), f'{tag}.gbw', f'{tag}.log')
    if (folder/'x.inp').read_text() != deck(name):
        raise ValueError(f'Unexpected ORCA input in {folder}')
    record = parse(folder)
    if inspect:
        record['qro'] = qro_signature(folder)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', choices=NAMES, nargs='+')
    parser.add_argument('--native', type=Path, help='root of native scratch runs to read or generate')
    parser.add_argument('--orca', type=Path, help='run this ORCA executable under --native')
    parser.add_argument('--backend', choices=['cpu', 'gpu', 'none'], default='cpu')
    parser.add_argument('--mode', choices=['average', 'spin_blocks', 'both'], default='both')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.orca and not args.native:
        parser.error('--orca requires --native')
    if not args.native:
        archive = json.loads(ARCHIVE.read_text())
    records = {}
    for name in args.cases:
        if args.native:
            ref = native(args.native/name, name, args.orca.resolve() if args.orca else None)
        else:
            ref = archive[name]
        records[name] = dict(ref)
        if args.backend == 'none':
            continue
        mf, groups, opts = inputs(name)
        for mode in (['average', 'spin_blocks'] if args.mode == 'both' else [args.mode]):
            result = solve(mf, groups, opts, mode, args.backend == 'gpu')
            records[name][mode] = result
            errors = {k: round((v-ref['energy'][k])*1e6, 6) for k, v in result.items()}
            print(name, mode, 'errors in microhartree', errors, flush=True)
    if args.output:
        args.output.write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()
