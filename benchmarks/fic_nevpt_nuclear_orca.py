"""CH2 CASSCF analytic gradients versus displaced ORCA 7.0.0 FIC-NEVPTX energies.

    python -m benchmarks.fic_nevpt_nuclear_orca [--backend gpu] [--resolve]
    python -m benchmarks.fic_nevpt_nuclear_orca --run NEW_SCRATCH_DIRECTORY
    python -m benchmarks.fic_nevpt_nuclear_orca --collect SCRATCH_DIRECTORY
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import gto

from benchmarks.fic_nevpt_nuclear import displaced
from benchmarks.fic_nevpt_relax import _optimize, _rhf, canonical_core
from electrolites.fic_nevpt import fic_nevpt

DATA = Path(__file__).with_name('data') / 'fic_nevpt_nuclear_orca7.json'
STEPS = (.008, -.008, .004, -.004)


def geometry(step):
    return f'C 0 0 0.1\nH 0 {1.9+step:.8f} -0.9\nH 0 -1.8 -1.0'


def deck(frozen, step):
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    return f"""! STO-3G VeryTightSCF {core} NoAutoStart Bohrs
%casscf
 nel 2
 norb 2
 mult 1
 nroots 1
 GTol 1e-9
 ETol 1e-20
 MaxIter 200
end
%autoci
 CIType FIC-NEVPTX(SD)
 NEVPTOrder 7
end
* xyz 0 1
{geometry(step)}
*
"""


def folders(root):
    for f in (0, 1):
        for h in STEPS:
            yield f, h, root / f'f{f}' / f'step{h:+.4f}'


def run(root):
    orca = shutil.which('orca')
    if not orca:
        raise ValueError('put ORCA 7.0.0 on PATH')
    root.mkdir()
    for f, h, folder in folders(root):
        folder.mkdir(parents=True)
        (folder / 'job.inp').write_text(deck(f, h))
        with (folder / 'job.out').open('w') as out:
            subprocess.run([orca, 'job.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=True)


def collect(root):
    records = []
    for f, h, folder in folders(root):
        source = (folder / 'job.inp').read_text()
        log = (folder / 'job.out').read_text()
        if (source.split() != deck(f, h).split() or 'ORCA TERMINATED NORMALLY' not in log
                or 'Program Version 7.0.0 ' not in log or 'CI-ITERATIONS NOT CONVERGED' in log
                or 'THE CAS-SCF GRADIENT HAS CONVERGED' not in log
                or 'All renormalization terms are omitted' not in log
                or not re.search(rf'Internal orbitals:\s+{f} \.\.\.\s+2\b', log)):
            raise ValueError(f'unexpected or incomplete ORCA calculation in {folder}')
        norm = float(re.findall(r'\|\|g\|\|\s*=\s*([0-9.eE+-]+)', log)[-1])
        terms = re.findall(r'^ E\(\s*(\d+)\)R?\s*=\s*([-+.\d]+) Eh', log, re.M)
        if [int(i) for i, _ in terms] != list(range(8)) or not 0 <= norm <= 1e-9:
            raise ValueError(f'wrong order or excessive orbital gradient ({norm}) in {folder}')
        total = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-.0-9]+)', log)[1])
        values = [float(e) for _, e in terms]
        if abs(sum(values) - total) > 4.1e-9:
            raise ValueError(f'inconsistent total in {folder}')
        label = re.search(r'Correlation treatment\s+\.{3} (\S+)', log)[1]
        records.append(dict(version='7.0.0', label=label, frozen=f, step=h,
                            orbital_gradient=norm, terms=values, total=total))
    return records


def _slopes(points):
    large, small = [(points[h] - points[-h]) / (2*h) for h in STEPS[::2]]
    return np.array([large, small, (4*small - large)/3])


def replay(records, frozen, *, backend='cpu', resolve=False):
    """At the centre use PySCF alone. No ORCA orbitals are transferred."""
    mf = _rhf(gto.M(atom=geometry(0), unit='Bohr', basis='sto-3g', verbose=0))
    mc = canonical_core(_optimize(mf, 2, 2, mf.mo_coeff))
    r = fic_nevpt(mc, 7, nfrozen=frozen, backend=backend)
    p = r.properties().relaxed('casscf', mc=mc)
    grad = p.nuclear_gradient(by_order=True)[:, 1, 1]
    exact = np.r_[grad, grad.sum()]
    points = [v for v in records if v['frozen'] == frozen]
    if sorted(v['step'] for v in points) != sorted(STEPS) or any(
            not 0 <= v['orbital_gradient'] <= 1e-9 for v in points):
        raise ValueError('expected four converged displaced energy records')
    energies = {v['step']: np.r_[v['terms'], v['total']] for v in points}
    slopes = _slopes(energies)
    result = dict(frozen=frozen, gradient=grad.tolist(), total=float(grad.sum()),
                  order_errors=abs(slopes[:, :-1] - grad).max(1).tolist(),
                  total_errors=abs(slopes[:, -1] - exact[-1]).tolist(),
                  extrapolation_by_order=(slopes[-1, :-1] - grad).tolist())
    if resolve:
        direction = np.zeros((3, 3))
        direction[1, 1] = 1.
        local, overlaps = {}, []
        for step in STEPS:
            pt, ov = displaced(mc, 'casscf', 0, step * direction)
            field = fic_nevpt(pt, 7, nfrozen=frozen)
            if field.dimension != r.dimension:
                raise ArithmeticError('rank changed at displaced geometry')
            local[step] = np.r_[field.e_ref, field.energies[1:], field.e_tot]
            overlaps.append(ov)
        # Reproduce the effect of the nine-decimal order listing versus
        # the twelve-decimal final energy before forming differences.
        printed = {h: np.r_[e[:-1].round(9), e[-1].round(12)] for h, e in local.items()}
        delta = np.array([local[h] - energies[h] for h in STEPS])
        result.update(min_overlap=float(min(overlaps)),
                      internal_errors=abs(_slopes(local) - exact).max(1).tolist(),
                      point_order_error=float(abs(delta[:, :-1]).max()),
                      point_total_error=float(abs(delta[:, -1]).max()),
                      mismatched_terms=sum(int(np.count_nonzero(printed[h][:-1] != energies[h][:-1]))
                                           for h in STEPS),
                      rounded_errors=abs(_slopes(printed) - slopes).max(1).tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', type=Path)
    action.add_argument('--collect', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--resolve', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.collect:
        print(json.dumps(collect(args.collect), indent=2))
    else:
        for frozen in (0, 1):
            print(json.dumps(replay(json.loads(DATA.read_text()), frozen,
                                    backend=args.backend, resolve=args.resolve)), flush=True)
