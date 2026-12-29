"""pCCSD, Brueckner and orbital-optimized CCD against ORCA 7.0.0 (MDCI).

    python -m benchmarks.pccsd                   # compare with the data
    python -m benchmarks.pccsd --inputs DIR      # write the ORCA inputs
    python -m benchmarks.pccsd --extract DIR     # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between.
"""
import argparse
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


def scaled_cubic_term(mf, parameters, frozen=0):
    """Test the hypothesis that gamma also multiplies the cubic singles term.

    This diagnostic re-solves the energy with a private residual. It never
    patches the library and is not one of the published pCCSD methods.
    """
    from pyscf.lib import logger
    from electrolites import cc_family as cf, pccsd
    from electrolites.cc_triples import Factors, _three_index

    class Trial(pccsd._Engine):
        def full_residual(self, t2, t1):
            r1, r2 = super().full_residual(t2, t1)
            for s in self.spins():
                n = self.nocc[s]
                r1[s] -= (self.gamma-1)*t1[s] @ self.fock[s][:n, n:].T @ t1[s]
            return r1, r2

    xp, c, eps, nocc, rhf = cf._reference(mf, frozen)
    n = 1 if rhf else 2
    b = _three_index(mf, c[:n], None, xp, 1e-11, mf.max_memory)
    eng = Trial(cf._Factored(xp, b*2 if rhf else b, nocc), eps, rhf, xp)
    eng.alpha, eng.beta, eng.gamma = parameters
    problem = pccsd._Clusters(eng, Factors(eps[:n], b, nocc[:n]))
    zero = [xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
    e, ok, *_ = cf._solve(eng, problem.step, problem.energy, zero, eng.start(),
                          1e-11, 1e-9, 100, 10, logger.new_logger(mf), 'scaled cubic trial')
    if not ok:
        raise RuntimeError('scaled cubic trial did not converge')
    return float(mf.e_tot)+e


def compare(molecules=tuple(MOLECULES)):
    """Yield the input row, published energy and optional cubic-model energy."""
    from electrolites import pccsd
    mfs = {}
    for row in json.loads(DATA.read_text())['rows']:
        key = row['molecule'], row['reference']
        if key[0] not in molecules:
            continue
        if key not in mfs:
            mfs[key] = scf_reference(*key)
        frozen = MOLECULES[key[0]][2] if row['frozen_core'] else 0
        r = pccsd.kernel(mfs[key], row['method'], frozen=frozen)
        if not r.converged:
            raise RuntimeError(f'{row} did not converge')
        trial = None
        if row['method'].endswith('b'):
            trial = scaled_cubic_term(mfs[key], pccsd.PARAMETERS[row['method'].lower()], frozen)
        yield row, r.e_tot, trial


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
        print('molecule / spin / method / core / energy / E-ORCA / trial-ORCA (Eh)')
        for row, energy, trial in compare():
            target = row['energy']
            print(f'{row["molecule"]:4s}{row["reference"]:4s}{row["method"]:9s}'
                  f'{"fc" if row["frozen_core"] else "all":4s}{energy:17.9f} '
                  + ('no ORCA value' if target is None else f'{energy-target:+.2e}')
                  + ('' if trial is None or target is None else f'  {trial-target:+.2e}'),
                  flush=True)
