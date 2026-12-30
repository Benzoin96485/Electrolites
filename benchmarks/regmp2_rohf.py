"""Native semicanonical ROHF checks for fixed-orbital MP2.

Use --write DIR, run 'orca case.inp >case.out' inside each case, and
collect with --read DIR --save FILE. The default replays archived numbers.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from electrolites.oomp2 import MP2
from .oomp2 import GEOMETRY
from .regmp2_kappa import collect, native_input, orientations
from .regmp2_response import correction

SYSTEMS = dict(GEOMETRY, o2=('O 0 0 0; O 0 0 1.197', 2),
               h3=('H 0 0 0; H 0 .2 .7; H .2 0 1.8', 1))
SYSTEMS.update({name: (p.geometry, p.spin) for name, p in orientations()
                if name.startswith('o2_')})
PATH = Path(__file__).with_name('data')/'regmp2_rohf.json'


def cases():
    options = [('bare', 0), ('kappa', 1.1), ('sigma', .5), ('sigma2', .5),
               ('kappa', .0001), ('sigma2', .02)]
    for name, (atom, spin) in SYSTEMS.items():
        if name.startswith('o2_'):
            continue
        for frozen in ((0, 1) if name != 'h3' else (0,)):
            for kind, par in options:
                core = 'FrozenCore' if frozen else 'NoFrozenCore'
                inp = f'! ROHF RI-MP2 NoRI {core} ExtremeSCF NoSym def2-SVP def2-SVP/C\n'
                if par:
                    t = ['kappa', 'sigma', 'sigma2'].index(kind)
                    label = 'Sigma' if t else 'Kappa'
                    inp += f'%mp2 DoRegMP2 true RegMP2Type {t} RegMP2{label} {par} end\n'
                inp += f'* xyz 0 {1+spin}\n'+atom.replace('; ', '\n')+'\n*\n'
                key = f'{name}-{frozen}-{kind}-{par}'
                nf = frozen*(2 if name == 'o2' else 1)
                yield key, name, kind, par, nf, inp
                if name == 'o2' and par in (1.1, .5) and frozen:
                    for h in (.002, .005, .01, .02):
                        field = f'%scf\n EField {h},0,0\n EFieldOrigin 0,0,0\nend\n'
                        yield (f'{key}-x{h}', f'o2@{h}', kind, par, nf,
                               inp.replace('* xyz', field+'* xyz'))

                if name == 'h2o' and kind in ('bare', 'kappa') and par != .0001:
                    yield 'rhf-'+key, 'rhf', kind, par, nf, inp.replace('! ROHF', '! RHF')
                if name == 'h2o' and not frozen and kind == 'bare':
                    yield 'scf-water', name, kind, par, nf, inp.replace('RI-MP2 ', '')
    for label, p in orientations():
        if label.startswith('o2_'):
            for k in (.81, 1.1, 100.):
                if label == 'o2_0' and k == 1.1:
                    continue
                inp = native_input(p, k).replace('! UHF', '! ROHF')
                yield f'{label}-{k}', label, 'kappa', k, p.frozen, inp


@lru_cache(maxsize=8)
def reference(name):
    system, _, field = name.partition('@')
    atom, spin = SYSTEMS['h2o' if system == 'rhf' else system]
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
    mf = scf.ROHF(mol)
    if field:
        # The molecule lies on z. The nuclear field energy is zero.
        h = mf.get_hcore()+float(field)*mol.intor('int1e_r')[0]
        mf.get_hcore = lambda *args: h
    return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=200)


def native(text):
    if (re.search(r'Program Version\s+7\.0\.0', text) and 'TMatrix::CopyBlock' in text
            and 'ORCA finished by error termination in GUESS' in text):
        return dict(stopped='GUESS')
    row = collect(text)
    row['singles'] = [float(re.findall(rf'ROMP2-{s} SINGLES\s+:\s+([-+.0-9]+)', text)[-1])
                      for s in ('ALPHA', 'BETA')]
    return row


def compare(name, kind, par, nf, row):
    kw = {kind: par} if par else {}
    mp = MP2(reference(name), 'def2-svp-ri', frozen=nf, **kw).run()
    error = row['total']-mp.e_tot
    estimate = None
    if name == 'rhf':
        return dict(total=float(error), scf=float(row['ref']-mp.e_ref), residual=float(error))
    if kind != 'kappa':
        estimate = 0.
    elif not name.startswith('o2_') and name != 'o2':
        # O2 has degenerate semicanonical spin blocks. The spatial
        # reference alone does not specify their native orientations.
        estimate = correction(mp, kind)
    singles = max(abs(x-y) for x, y in zip(row['singles'], mp.e_singles))
    separation = min(float(np.min(np.diff(e))) for e in mp._r['e'])
    return dict(total=float(error), scf=float(row['ref']-mp.e_ref), singles=singles,
                os=row['ab']-mp.e_os, separation=separation,
                residual=None if estimate is None else float(error-estimate))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--read', type=Path)
    cli.add_argument('--save', type=Path)
    args = cli.parse_args()
    data = {} if args.read or args.write else json.loads(PATH.read_text())
    for key, name, kind, par, nf, inp in cases():
        if args.write:
            dest = args.write/key
            dest.mkdir(exist_ok=True, parents=True)
            (dest/'case.inp').write_text(inp)
            continue
        if args.read:
            src = args.read/key
            if (src/'case.inp').read_text() != inp:
                raise ValueError(f'input mismatch for {key}')
            output = (src/'case.out').read_text()
            data[key] = collect(output) if name == 'rhf' else native(output)
        if 'stopped' in data[key]:
            print(key, data[key])
            continue
        errors = compare(name, kind, par, nf, data[key])
        print(key, {k: None if x is None else round(x, 12) for k, x in errors.items()})
    if args.save:
        args.save.write_text(json.dumps(data, indent=1)+'\n')


if __name__ == '__main__':
    main()
