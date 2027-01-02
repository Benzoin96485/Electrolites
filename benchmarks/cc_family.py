"""MPn, QCI, CI and coupled-pair energies against ORCA 7.0.0.

    python benchmarks/cc_family.py                   # compare with the data
    python benchmarks/cc_family.py --inputs DIR      # write the ORCA inputs
    python benchmarks/cc_family.py --extract DIR     # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'cc_family_orca7.json'
BASIS = 'cc-pVDZ'
# reference, spin, frozen core orbitals, geometry in angstrom
MOLECULES = {
    'h2o': ('RHF', 0, 1, 'O 0 0 0; H .1 .76 .6; H 0 -.8 .55'),
    'nh2': ('UHF', 1, 1, 'N 0 0 0; H 0 .8 .63; H 0 -.8 .63'),
    'cn': ('UHF', 1, 2, 'C 0 0 0; N 0 0 1.1718'),
}
AUTOCI = 'MP3', 'MP4(SDQ)', 'MP4', 'CCD', 'QCISD', 'CISD', 'CEPA(0)'
MDCI = ('CISD', 'QCISD', 'QCISD(T)', 'CEPA/1', 'ACPF', 'AQCC', 'ACPF/2', 'NACPF', 'NCEPA/1',
        'NCEPA/2', 'NCEPA/3')


def cases():
    """(name, molecule, reference, keyword, frozen core, conventional)."""
    for mol, (ref, *_) in MOLECULES.items():
        for key in [f'AUTOCI-{m}' for m in AUTOCI]+list(MDCI):
            if ref == 'UHF' and key in ('NCEPA/2', 'NCEPA/3'):
                continue                        # closed shells only
            for fc in (False, True):
                yield mol, ref, key, fc, False
    # stored integrals change the UHF results of AUTOCI
    for mol in ('h2o', 'nh2'):
        for key in ('AUTOCI-MP3', 'AUTOCI-CISD', 'CISD'):
            yield mol, 'UHF', key, False, True


def label(mol, ref, key, fc, conv):
    return '_'.join((mol, ref, re.sub(r'[()/]', '', key), 'fc' if fc else 'all',
                     'conv' if conv else 'direct'))


def write_inputs(root):
    for case in cases():
        mol, ref, key, fc, conv = case
        path = root / label(*case)
        path.mkdir(parents=True)
        block = '%autoci STol 1e-9 end' if 'AUTOCI' in key else '%mdci STol 1e-9 MaxIter 100 end'
        if key == 'ACPF/2':                     # has no simple keyword
            key, block = 'CISD', block.replace('%mdci', '%mdci citype ACPF_2')
        (path / 'calc.inp').write_text('\n'.join([
            f'! {ref} {key} {BASIS} VeryTightSCF {"" if fc else "No"}FrozenCore'
            + (' Conv' if conv else ''),
            '%maxcore 3000', '%scf Thresh 1e-14 TCut 1e-15 end', block,
            f'* xyz 0 {MOLECULES[mol][1]+1}', *MOLECULES[mol][3].split('; '), '*', '']))


def extract(root):
    rows = []
    for case in cases():
        text = (root / label(*case) / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in text:
            raise ValueError(f'{label(*case)}: not ORCA 7.0.0')
        ok = 'ORCA TERMINATED NORMALLY' in text and 'not fully converged' not in text
        energy = re.findall(r'FINAL SINGLE POINT ENERGY +(-?[\d.]+)', text)
        rows.append(dict(zip(('molecule', 'reference', 'keyword', 'frozen_core', 'conventional'),
                             case), energy=float(energy[-1]) if ok and energy else None))
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS, unit='hartree', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


def _split_core(mf, method, solve=None, core=1):
    """The occupied localization of ORCA's MDCI module with all electrons
    correlated: alpha (and closed-shell) core and valence orbitals apart,
    the beta orbitals of a UHF together."""
    from electrolites import _localize, cc_family
    plain, spin = _localize._joint_diagonalize, iter((0, 1))

    def rotate(ops, *args):
        if next(spin):
            return plain(ops, *args)
        u = np.eye(ops.shape[1])
        u[core:, core:] = plain(ops[:, core:, core:], *args)
        if core > 1:
            u[:core, :core] = plain(ops[:, :core, :core], *args)
        return u
    _localize._joint_diagonalize = rotate
    try:
        return (solve or cc_family.kernel)(mf, method, localize=True)
    finally:
        _localize._joint_diagonalize = plain


def scf_reference(mol, ref):
    from pyscf import gto, scf
    m = gto.M(atom=MOLECULES[mol][3], basis=BASIS, spin=MOLECULES[mol][1], verbose=0)
    mf = getattr(scf, ref)(m).run(conv_tol=1e-13, conv_tol_grad=1e-8)
    if ref == 'UHF':                            # lowest solution
        mf.kernel(mf.make_rdm1(mf.stability()[0], mf.mo_occ))
    return mf


def compare():
    from electrolites import cc_family
    mfs = {}
    worst = 0.
    for row in json.loads(DATA.read_text())['rows']:
        mol, ref, fc = row['molecule'], row['reference'], row['frozen_core']
        if (mol, ref) not in mfs:
            mfs[mol, ref] = scf_reference(mol, ref)
        mf = mfs[mol, ref]
        method = row['keyword'].removeprefix('AUTOCI-')
        note = ''
        if 'CEPA/' in method and not fc and mol != 'cn':
            r, note = _split_core(mf, method), 'ORCA core localization'
        else:
            r = cc_family.kernel(mf, method, frozen=MOLECULES[mol][2] if fc else 0,
                                 localize='CEPA/' in method)
        d = None if row['energy'] is None else row['energy']-r.e_tot
        if d is not None and not row['conventional']:
            worst = max(worst, abs(d))
        print(f'{mol:4s}{ref:4s}{row["keyword"]:17s}{"fc" if fc else "all":4s}'
              f'{"conv" if row["conventional"] else "direct":7s}{r.e_tot:17.9f} '
              + ('ORCA not converged' if d is None else f'{d:+.1e}'), note,
              '' if r.converged else 'NOT CONVERGED', flush=True)
    print(f'largest difference with direct integrals: {worst:.1e} Eh')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        extract(args.extract)
    else:
        compare()
