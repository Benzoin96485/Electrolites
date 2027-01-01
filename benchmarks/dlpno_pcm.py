"""DLPNO-CCSD(T1) in C-PCM against ORCA 7.0.0 on the reconstructed ORCA cavity.

    python -m benchmarks.dlpno_pcm                  # compare with stored values
    python -m benchmarks.dlpno_pcm --write DIR      # ORCA inputs, run calc.inp > calc.out
    python -m benchmarks.dlpno_pcm --read DIR       # store the ORCA energies

'full' switches every truncation of the local spaces off in our code and sets
it to negligible values in ORCA. 'tight' uses TightPNO of each program.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from electrolites import dlpno_pcm
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from . import solvent_corr
from .solvent_corr import EPS

PATH = Path(__file__).with_name('data')/'dlpno_pcm_orca7.json'
GEOMETRY = dict(solvent_corr.GEOMETRY)
GEOMETRY['h2o2'] = (0, 'O 0 .71 -.05\nO 0 -.71 -.05\nH .78 .88 .42\nH -.78 -.88 .42\n')
SCHEMES = {'pte': 0, 'pte(s)': 1, 'ptes-half': 2}
# every truncation of the local spaces off
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_PAIRS_MP2=0., T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_PRE=0., F_CUT=0.,
            MIN_PNOS=10000, T_CUT_TNO=0., T_CUT_TNO_PRE=0., T_CUT_DO_TRIPLES=0.,
            T_CUT_DO_TRIPLES_PRE=0., T_CUT_MKN_TRIPLES=0., T_CUT_MKN_TRIPLES_PRE=0.,
            T_CUT_TRIPLES_WEAK=0., F_CUT_T=0., T_CUT_ITER=0., MIN_TNOS=10000,
            TRIPLES_MAX_WEAK_PAIRS=3)
ORCA_FULL = ('TCutPNO 1e-14\n TCutPairs 0\n TCutDO 1e-6\n TCutMKN 1e-10\n TCutTNO 1e-14\n'
             ' TCutPNOSingles 1e-16\n')
LEVELS = ('tight', 'full')


def cases():
    for name, (spin, xyz) in GEOMETRY.items():
        for level in LEVELS:
            for key in ('vac', *SCHEMES.values()):
                ref = 'UHF' if spin else 'RHF'
                solv = '' if key == 'vac' else (f'%cpcm\n epsilon {EPS}\n CPCMccm {key}\nend\n')
                yield f'{name}-{level}-{key}', (
                    f'! {ref} DLPNO-CCSD(T1) NoRI def2-SVP def2-SVP/C TightPNO ExtremeSCF '
                    f'NoFrozenCore NoAutoStart{"" if key == "vac" else " CPCM"}\n'
                    '%scf\n Thresh 1e-14\n TCut 1e-15\n MaxIter 250\nend\n'
                    f'{solv}%mdci\n STol 1e-8\n MaxIter 150\n {ORCA_FULL if level == "full" else ""}'
                    f'end\n* xyz 0 {spin+1}\n{xyz}*\n')


def write(folder):
    for key, text in cases():
        d = folder/key
        d.mkdir(parents=True, exist_ok=True)
        (d/'calc.inp').write_text(text)


def read(folder):
    """Reference, CCSD, solvent and triples energies of completed ORCA 7.0.0 runs."""
    out = {}
    for key, text in cases():
        d = folder/key
        if (d/'calc.inp').read_text() != text:
            raise ValueError(f'{key}: input mismatch')
        log = (d/'calc.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in log or 'iterations have converged' not in log
                or not re.search(r'Program Version\s+7\.0\.0', log)):
            raise RuntimeError(f'{key}: needs a completed and converged ORCA 7.0.0 output')

        def last(label, default=None):
            found = re.findall('^'+re.escape(label)+r'\s*\.\.\.\s+([+\-.0-9]+)', log, re.M)
            if not found and default is None:
                raise ValueError(f'{key}: missing {label}')
            return float(found[-1]) if found else default
        out[key] = dict(ref=last('E(0)'), ccsd=last('E(CORR)(corrected)', last('E(CORR)', 0.)),
                        field=last('C-PCM corr. term (included in E(CORR))', 0.),
                        t=last('Triples Correction (T)'))
    return out


def reference(name, solvent):
    return solvent_corr.reference(
        solvent_corr.gto.M(atom=GEOMETRY[name][1], spin=GEOMETRY[name][0], basis='def2-svp',
                           verbose=0), solvent=solvent)


def compute(mf, level, key, c_lmo=None):
    """(reference, CCSD, solvent, triples) energies of this work and the LMOs."""
    opts = dict(E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, MAXITER=150)
    if level == 'full':
        opts.update(FULL)
    opts.update(pno='tight', triples='t1', frozen_core=False, auxbasis='def2-svp-ri',
                c_lmo=c_lmo)
    if key != 'vac':
        r = dlpno_pcm.kernel(mf, key, **opts)
        return np.array([r.e_ref, r.e_ccsd, r.e_field, r.e_t]), r.solver.orb.C_lmo
    if mf.mol.spin:
        s = CPUUDLPNO(mf, reference='qro', ensure_minimum=True, **opts)
    else:
        s = dlpno_pcm._Closed(mf, **opts)           # the localization of the solvated runs
    s.kernel()
    return np.array([s.e['tot']-s.e['corr'], s.e['ccsd'], 0., s.e['t']]), None


def compare():
    data = json.loads(PATH.read_text())
    print('Differences from ORCA in micro-Eh. Shifts are relative to the same level in vacuum.')
    for name in GEOMETRY:
        vacuum, solvated = reference(name, False), reference(name, True)
        for level in LEVELS:
            zero, c_lmo = {}, None      # the schemes share the SCF and its LMOs
            for key, number in (('vac', 'vac'), *SCHEMES.items()):
                mine, c_lmo = compute(vacuum if key == 'vac' else solvated, level, key, c_lmo)
                orca = np.array([data[f'{name}-{level}-{number}'][k]
                                 for k in ('ref', 'ccsd', 'field', 't')])
                zero.setdefault('mine', mine)
                zero.setdefault('orca', orca)
                shift, other = mine-zero['mine'], orca-zero['orca']
                print(f'{name:5s} {level:5s} {key:9s} dE', *(f'{x*1e6:9.3f}' for x in mine-orca),
                      '| CCSD shift', f'{shift[1]*1e6:9.3f} {other[1]*1e6:9.3f}',
                      '| field', f'{mine[2]*1e6:7.3f} {orca[2]*1e6:7.3f}',
                      '| (T) shift', f'{shift[3]*1e6:8.3f} {other[3]*1e6:8.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--read', type=Path)
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.read:
        PATH.write_text(json.dumps(read(args.read), indent=1)+'\n')
    else:
        compare()


if __name__ == '__main__':
    main()
