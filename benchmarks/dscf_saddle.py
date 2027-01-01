"""Compare Delta-SCF saddle points with GMF and freeze-and-release of ORCA 7.0.0.

UHF and UKS with LibXC(PBE), def2-SVP, NORI, VeryTightSCF and DEFGRID3, started
from the converged ground state. The replay needs no ORCA files:

    python -m benchmarks.dscf_saddle [case ...]

Methods: gmf (GMF without constraints), fgmf (freeze, then GMF), fr (freeze,
then L-SR1). In meoh.hf mode following got the order 5 in the input (SOSCFSPO),
otherwise ORCA estimated it. --extract DIR writes the reference from DIR/<case>/*.out.
"""
import argparse
import json
from pathlib import Path
import re

from pyscf import dft, gto, scf

from electrolites import dscf_saddle

DATA = Path(__file__).with_name('data')/'dscf_saddle_orca7.json'
METHODS = {'gmf': 'gmf', 'fgmf': 'freeze-gmf', 'fr': 'freeze-newton'}


def extract(root):
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        name, xc = folder.name.split('.')
        ground = (folder/'gs.out').read_text()
        if 'Program Version 7.0.0' not in ground:
            raise ValueError(f'unfinished reference {folder.name}')
        atom = re.search(r'\* xyz 0 1\n(.*?)\n\*', (folder/'gs.inp').read_text(), re.S)[1]
        row = dict(atom=atom, xc=None if xc == 'hf' else xc, ground=_energy(ground), states=[])
        for path in sorted(folder.glob('*_*_*.out')):
            text = path.read_text()
            method, i, a = path.stem.split('_')
            initial = re.search(r'Target saddle point order(?: after constrained optimization:'
                                r'|\s+\.\.\.) (\d+)', text)
            final = re.search(r'Target saddle point order set to (\d+)', text)
            requested = re.search(r'SOSCFSPO (\d+)', text)
            gradient = re.search(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', text)
            modes = re.findall(r'Eigenvalues:\s+(.*)', text)
            done = 'ORCA TERMINATED NORMALLY' in text
            row['states'].append(dict(
                method=method, pair=[int(i), int(a)], energy=_energy(text) if done else None,
                estimate=int(initial[1]) if initial else None,
                target=int(final[1]) if final else None,
                requested=int(requested[1]) if requested else None,
                gradient=float(gradient[1]) if gradient else None,
                eigenvalues=[float(x) for x in modes[-1].split()] if modes else None))
        out[folder.name] = row
    DATA.write_text(json.dumps(out, indent=1)+'\n')


def _energy(text):
    found = re.search(r'^FINAL SINGLE POINT ENERGY\s+(\S+)', text, re.M)
    return float(found[1]) if found else None


def ground_state(row):
    mol = gto.M(atom=row['atom'], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc=row['xc']) if row['xc'] else scf.RHF(mol)
    if row['xc']:
        mf.grids.level = 6
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


def compare(row, mf=None):
    """Rows (pair, method, estimate and target of ORCA, order found here from
    the same start with Newton steps, energy difference, largest difference of
    the eigenvalues in Eh) and the results of this module for every pair.

    Mode following gets the order requested in the ORCA input, or the order of
    the freeze-newton solution. A difference then means another state or an
    unconverged reference. ORCA prints half of d2E/dx2.
    """
    mf, found, rows = mf or ground_state(row), {}, []
    for state in row['states']:
        pair = tuple(state['pair'])
        if pair not in found:
            first = dscf_saddle.excite(mf, [('a', *pair)], 'freeze-newton')
            order = max([first['order']]+[x['requested'] or 0 for x in row['states']
                                          if tuple(x['pair']) == pair])
            found[pair] = {'fr': first, **{m: dscf_saddle.excite(
                mf, [('a', *pair)], METHODS[m], order=order) for m in ('gmf', 'fgmf')},
                **{m+'_auto': dscf_saddle.excite(mf, [('a', *pair)], METHODS[m])
                   for m in ('gmf', 'fgmf')}}
        here = found[pair][state['method']]
        shift = modes = None
        if state['energy'] is not None and here['converged']:
            shift = here['e_tot']-state['energy']
            if state['eigenvalues'] and abs(shift) < 1e-4:
                modes = max(abs(x-2*y) for x, y in zip(here['eigenvalues'], state['eigenvalues']))
        rows.append((pair, state['method'], state['estimate'], state['target'], here['order'],
                     shift, modes))
    return rows, found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
        return
    data = json.loads(DATA.read_text())
    for name in args.cases or data:
        mf = ground_state(data[name])
        print(f"{name}: E(ground) - ORCA = {mf.e_tot-data[name]['ground']:.1e} Eh\n"
              '      pair method estimate target | order here  dE / Eh   d(modes) / Eh')
        rows, found = compare(data[name], mf)
        for (i, a), method, estimate, target, order, shift, modes in rows:
            print(f'{i:>5} ->{a:>3} {method:>5} {estimate!s:>8} {target!s:>6} | {order!s:>10} '
                  f"{'-' if shift is None else format(shift, '.1e'):>9} "
                  f"{'-' if modes is None else format(modes, '.1e'):>9}")
        for (i, a), r in found.items():
            print(f'{i:>5} ->{a:>3} ' + '; '.join(
                f"{m}: {x['status']}, order {x['order']}, {x['omega_ev']} eV"
                for m, x in r.items()), flush=True)


if __name__ == '__main__':
    main()
