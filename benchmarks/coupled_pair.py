"""NCEPA/2 and /3 of a UHF, CPF, NCPF and OOCCD(T) against ORCA 7.0.0 (MDCI).

    python -m benchmarks.coupled_pair                  # compare with the data
    python -m benchmarks.coupled_pair --inputs DIR     # write the ORCA inputs
    python -m benchmarks.coupled_pair --extract DIR    # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between.
"""
import argparse
import json
from pathlib import Path
import re

DATA = Path(__file__).with_name('data') / 'coupled_pair_orca7.json'
BASIS = 'cc-pVDZ'
WATER = [[0, 0, 0], [.1, .76, .6], [0, -.8, .55]]


def _water(order=(0, 1, 2), axes=(0, 1, 2), signs=(1, 1, 1)):
    return '; '.join(' '.join(['OHH'[i], *(f'{s*WATER[i][k]:g}' for k, s in zip(axes, signs))])
                     for i in order)


# unpaired electrons, frozen core orbitals, geometry in angstrom
MOLECULES = {
    'h2': (0, 0, 'H 0 0 0; H 0 0 1.5'),
    'h2o': (0, 1, _water()),
    'nh3': (0, 1, 'N 0 0 0.1; H 0 .94 -.28; H .82 -.47 -.27; H -.8 -.48 -.26'),
    'h2co': (0, 2, 'C 0 0 0; O 0 0 1.21; H 0 .94 -.58; H 0 -.95 -.57'),
    'nh2': (1, 1, 'N 0 0 0; H 0 .8 .63; H 0 -.8 .63'),
    'ch2': (2, 1, 'C 0 0 0; H 0 .99 .33; H 0 -1 .32'),
    'ch3': (1, 1, 'C 0 0 0.05; H 0 1.08 0; H .93 -.54 0; H -.94 -.55 .01'),
}
# the same water molecule with another atom order or orientation
SAME = {
    'h2o-swap': (0, 1, _water(order=(0, 2, 1))),
    'h2o-invert': (0, 1, _water(signs=(-1, -1, -1))),
    'h2o-cycle': (0, 1, _water(axes=(1, 2, 0))),
    'h2o-rotate': (0, 1, _water(axes=(1, 0, 2), signs=(-1, 1, 1))),
}
# ORCA 7 no longer offers CPF/n
NCPF = 'NCPF/1', 'NCPF/2', 'NCPF/3'
RHF = (*NCPF, 'OOCCD', 'OOCCD(T)')
UHF = ('NCEPA/1', 'NCEPA/2', 'NCEPA/3', *NCPF)


def cases():
    """(molecule, reference, method, frozen core)."""
    for mol, (spin, core, _) in MOLECULES.items():
        for fc in (False, True) if core else (False,):
            for method in UHF if spin else RHF:
                yield mol, 'UHF' if spin else 'RHF', method, fc
    for method in UHF:
        yield 'h2', 'UHF', method, False
        yield 'h2o', 'UHF', method, True
    for mol in SAME:
        for method in ('OOCCD(T)', 'CCSD(T)'):
            yield mol, 'RHF', method, True
    yield 'h2o', 'RHF', 'CCSD(T)', True


def molecule(name):
    return MOLECULES.get(name) or SAME[name]


def label(mol, ref, method, fc):
    return '_'.join((mol, ref, re.sub('[()/]', '', method), 'fc' if fc else 'all'))


def write_inputs(root):
    for case in cases():
        mol, ref, method, fc = case
        path = root / label(*case)
        path.mkdir(parents=True)
        (path / 'calc.inp').write_text('\n'.join([
            f'! {ref} {method} {BASIS} VeryTightSCF {"" if fc else "No"}FrozenCore',
            '%maxcore 3000', '%scf Thresh 1e-14 TCut 1e-15 end',
            '%mdci STol 1e-9 MaxIter 150 end',
            f'* xyz 0 {molecule(mol)[0]+1}', *molecule(mol)[2].split('; '), '*', '']))


def extract(root):
    rows = []
    for case in cases():
        text = (root / label(*case) / 'calc.out').read_text(errors='replace')
        if 'Program Version 7.0.0' not in text:
            raise ValueError(f'{label(*case)}: not ORCA 7.0.0')
        ok = 'ORCA TERMINATED NORMALLY' in text and 'not fully converged' not in text
        energy = re.findall(r'FINAL SINGLE POINT ENERGY +(-?[\d.]+)', text)
        row = dict(zip(('molecule', 'reference', 'method', 'frozen_core'), case),
                   energy=float(energy[-1]) if ok and energy else None)
        triples = re.findall(r'Triples Correction \(T\) +\.\.\. +(-?[\d.]+)', text)
        if triples:
            row['triples'] = float(triples[-1])
        rows.append(row)
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS, unit='hartree', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


def singles_row(mf, method, **kw):
    """Test the hypothesis that the RHF NCPF of ORCA doubles the whole singles row of T,
    with T(i, k) = 2 T_CPF(i, k) in place of zero. This diagnostic replaces a
    method of the engine for one calculation and is not a library method."""
    from electrolites import cc_family as cf
    plain = cf._Engine.coupled

    def coupled(self, kind, p, single=None, transpose=False):
        x1, x2 = plain(self, kind, p, single, transpose)
        if single is not None:
            # T_CPF(i, i) = 1 for spatial orbitals, whose x sums both spins
            x1 = [x+4*y for x, y in zip(x1, single)]
        return x1, x2
    cf._Engine.coupled = coupled
    try:
        return cf.kernel(mf, method, **kw)
    finally:
        cf._Engine.coupled = plain


def reference(mol, ref):
    from pyscf import gto, scf
    spin, _, atom = molecule(mol)
    m = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
    return getattr(scf, ref)(m).run(conv_tol=1e-13, conv_tol_grad=1e-8)


def compare(molecules=None, references=('RHF', 'UHF'), core=(False, True)):
    """Yield the ORCA row, the energy here and, for RHF NCPF, that of ``singles_row``.
    A correlated core is localized as in ORCA (see benchmarks/cc_family.py)."""
    from benchmarks.cc_family import _split_core
    from electrolites import cc_family as cf, pccsd
    mfs, tight = {}, dict(conv_tol=1e-10, conv_tol_normt=1e-8)
    for row in json.loads(DATA.read_text())['rows']:
        mol, ref, method, fc = (row[k] for k in ('molecule', 'reference', 'method', 'frozen_core'))
        if (molecules and mol not in molecules or ref not in references or fc not in core
                or method == 'CCSD(T)'):
            continue
        if (mol, ref) not in mfs:
            mfs[mol, ref] = reference(mol, ref)
        mf, n, trial = mfs[mol, ref], molecule(mol)[1] if fc else 0, None
        if 'OOCCD' in method:
            r = pccsd.kernel(mf, method, frozen=n, **tight)
        else:
            solve = [cf.kernel]+([singles_row] if 'NCPF' in method and ref == 'RHF' else [])
            if fc or mol == 'h2':
                out = [f(mf, method, frozen=n, localize=True, **tight) for f in solve]
            else:
                out = [_split_core(mf, method, f, molecule(mol)[1]) for f in solve]
            r, trial = out[0], out[1].e_tot if len(out) > 1 else None
        if not r.converged:
            raise RuntimeError(f'{row} did not converge')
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
            print(f'{row["molecule"]:11s}{row["reference"]:4s}{row["method"]:9s}'
                  f'{"fc" if row["frozen_core"] else "all":4s}{energy:17.9f} '
                  + ('no ORCA value' if target is None else f'{energy-target:+.2e}')
                  + ('' if trial is None or target is None else f'  {trial-target:+.2e}'),
                  flush=True)
