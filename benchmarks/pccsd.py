"""pCCSD, Brueckner and orbital-optimized CCD against ORCA 7.0.0 (MDCI).

    python -m benchmarks.pccsd                   # compare with the data
    python -m benchmarks.pccsd --inputs DIR      # write the ORCA inputs
    python -m benchmarks.pccsd --extract DIR     # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re

from benchmarks.cc_family import MOLECULES, scf_reference

DATA = Path(__file__).with_name('data') / 'pccsd_orca7.json'
BASIS = 'cc-pVDZ'
METHODS = 'pCCSD/1a', 'pCCSD/1b', 'pCCSD/2a', 'pCCSD/2b', 'BCCD', 'OOCCD'


def cases():
    """(molecule, reference, method, frozen core)."""
    for mol, (ref, *_) in MOLECULES.items():
        for method in METHODS:
            for fc in (False, True):
                yield mol, ref, method, fc
    yield 'h2o', 'UHF', 'pCCSD/1a', True


def label(mol, ref, method, fc):
    return '_'.join((mol, ref, method.replace('/', ''), 'fc' if fc else 'all'))


def write_inputs(root):
    for case in cases():
        mol, ref, method, fc = case
        path = root / label(*case)
        path.mkdir(parents=True)
        (path / 'calc.inp').write_text('\n'.join([
            f'! {ref} {method} {BASIS} VeryTightSCF {"" if fc else "No"}FrozenCore',
            '%maxcore 3000', '%scf Thresh 1e-14 TCut 1e-15 end',
            '%mdci STol 1e-9 MaxIter 100 end',
            f'* xyz 0 {MOLECULES[mol][1]+1}', *MOLECULES[mol][3].split('; '), '*', '']))


def extract(root):
    rows = []
    for case in cases():
        text = (root / label(*case) / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in text:
            raise ValueError(f'{label(*case)}: not ORCA 7.0.0')
        ok = 'ORCA TERMINATED NORMALLY' in text and 'not fully converged' not in text
        energy = re.findall(r'FINAL SINGLE POINT ENERGY +(-?[\d.]+)', text)
        rows.append(dict(zip(('molecule', 'reference', 'method', 'frozen_core'), case),
                         energy=float(energy[-1]) if ok and energy else None))
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS, unit='hartree', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


@contextmanager
def scaled_cubic_term():
    """ORCA's singles equation for gamma != 1, which scales the term
    -v^kl_cd t_i^c t_k^a t_l^d along with E + F. The article does not."""
    from electrolites import pccsd
    plain = pccsd._Engine.full_residual

    def residual(self, t2, t1=None):
        r1, r2 = plain(self, t2, t1)
        for s in self.spins() if t1 is not None else ():
            n = self.nocc[s]
            r1[s] -= (self.gamma-1)*t1[s] @ self.fock[s][:n, n:].T @ t1[s]
        return r1, r2
    pccsd._Engine.full_residual = residual
    try:
        yield
    finally:
        pccsd._Engine.full_residual = plain


def compare(molecules=tuple(MOLECULES)):
    """(row, energy, difference from ORCA or None) for each case. The
    difference of the b sets is taken with ``scaled_cubic_term``."""
    from electrolites import pccsd
    mfs = {}
    for row in json.loads(DATA.read_text())['rows']:
        key = row['molecule'], row['reference']
        if key[0] not in molecules:
            continue
        if key not in mfs:
            mfs[key] = scf_reference(*key)
        r = pccsd.kernel(mfs[key], row['method'],
                         frozen=MOLECULES[key[0]][2] if row['frozen_core'] else 0)
        if not r.converged:
            raise RuntimeError(f'{row} did not converge')
        energy = r.e_tot
        if row['method'].endswith('b'):
            with scaled_cubic_term():
                r = pccsd.kernel(mfs[key], row['method'],
                                 frozen=MOLECULES[key[0]][2] if row['frozen_core'] else 0)
        yield row, energy, None if row['energy'] is None else r.e_tot-row['energy']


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
        for row, energy, d in compare():
            print(f'{row["molecule"]:4s}{row["reference"]:4s}{row["method"]:9s}'
                  f'{"fc" if row["frozen_core"] else "all":4s}{energy:17.9f} '
                  + ('no ORCA value' if d is None else f'{d:+.1e}'), flush=True)
