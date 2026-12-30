"""Native ORCA 7 electric-field slopes in the expanded fragment limit."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, mp, scf
from pyscf.data.nist import BOHR

from benchmarks.dlpno_fragment_field import perturbation, problem
from benchmarks.dlpno_fragment_orca import _input, _run
from benchmarks.dlpno_fragment_ucc_orca import EXPANDED, result as high_spin_cc


def system(kind, level, geometry='full'):
    mol, opts = problem('full', kind, level)
    if geometry == 'tilted' and kind in ('rohf', 'uhf') and level == 'mp2':
        mol = gto.M(atom='H 0 0 0; H .15 -.08 .815; H 1.115 .21 1.82', spin=1,
                    basis='def2-svp', verbose=0)
    elif geometry != 'full':
        raise ValueError('The tilted control is an open-shell MP2 case')
    return mol, opts


def deck(kind, level, field, control='expanded', geometry='full', tol_e=None, strict=False):
    mol, _ = system(kind, level, geometry)
    _, _, axis = perturbation(mol, 'electric')
    atoms = ';'.join(mol.atom_symbol(i)+' '+' '.join(f'{x:.15f}' for x in r)
                     for i, r in enumerate(mol.atom_coords()*BOHR))
    controls = EXPANDED if level == 'ccsd' else 'TCutDO 1e-12\n TCutMKN 1e-12\n TCutPNO 1e-14'
    text = _input(atoms, [1, 1, 2], kind.upper(), mol.spin+1, controls, gradient=False)
    if level != 'mp2' and control != 'expanded':
        raise ValueError('The additional controls apply to MP2')
    if level == 'ccsd':
        text = text.replace('DLPNO-MP2', 'DLPNO-CCSD').replace(
            '%mp2', '%mdci\n PrintLevel 3\n LocRandom 0\n STol 1e-10')
    vector = ','.join(f'{x*field:.15f}' for x in axis)
    text = text.replace('* xyz', f'%scf\n EField {vector}\n EFieldOrigin 0,0,0\nend\n* xyz')
    if tol_e is not None:
        if not np.isfinite(tol_e) or tol_e <= 0.:
            raise ValueError('Expected a positive SCF energy tolerance')
        text = text.replace('%scf\n', f'%scf\n TolE {tol_e:.8g}\n')
    if strict:
        text = text.replace('%scf\n', '%scf\n ConvCheckMode 0\n TolG 1e-9\n TolX 1e-9\n')
    if control == 'canonical':
        text = text.replace('DLPNO-MP2 NormalPNO', 'RI-MP2')
        return text[:text.index('%mp2')]+text[text.index('%scf'):]
    if control in ('coeff', 'fcut'):
        extra = '\n TCutC 1e-12' + ('\n FCut 1e-12' if control == 'fcut' else '')
        return text.replace('TCutPNO 1e-14', 'TCutPNO 1e-14'+extra)
    if control in ('zero', 'decoupled', 'decoupled-zero'):
        if kind == 'rhf':
            raise ValueError('The null-space control requires open-shell MP2')
        cut = '0.0' if control.endswith('zero') else '1e-14'
        extra = '\n FCut 1.0' if control.startswith('decoupled') else ''
        return text.replace('TCutPNO 1e-14', 'TCutPNO '+cut+extra)
    if control != 'expanded':
        raise ValueError(f'Unknown control {control}')
    return text


def _compare(energy):
    result = dict(energy=energy(0.), differences=[])
    for h in (4.e-4, 2.e-4, 1.e-4):
        plus, minus = energy(h), energy(-h)
        result['differences'].append(dict(h=h, plus=plus, minus=minus, dipole=(minus-plus)/(2*h)))
    a, b, c = (d['dipole'] for d in result['differences'])
    result['extrapolations'] = [(4*b-a)/3, (4*c-b)/3]
    return result


def _ump2(field, geometry):
    """Independent unrestricted orbitals, without QROs or a singles correction."""
    mol, opts = system('uhf', 'mp2', geometry)
    v, nuclear, _ = perturbation(mol, 'electric')
    mf = scf.UHF(mol)
    h = mf.get_hcore()
    mf.get_hcore = lambda *args: h+field*v
    mf.run(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
    if not mf.converged:
        raise RuntimeError('Independent UHF reference did not converge')
    calc = mp.UMP2(mf).density_fit(auxbasis=opts['auxbasis'])
    calc.kernel()
    return float(calc.e_tot+nuclear*field)


def _open_ranks(text):
    def ranks(name):
        block = text.split(f'Average number of {name} per pair:')[1].split('\n\n')[0]
        # No beta-beta excitations for the sole occupied beta orbital.
        return [float(block.split(tag+':')[1].split()[0])
                for tag in ('alpha/alpha', 'alpha/beta (alpha)', 'alpha/beta (beta)')]

    return dict(nrpaos=ranks('nrPAOs'), pnos=ranks('PNOs'))


def run(root, kind, level, executable=None, *, control='expanded', compare_ump2=False,
        geometry='full', static=False, tol_e=None, strict=False):
    if compare_ump2 and (kind, level) != ('uhf', 'mp2'):
        raise ValueError('The unrestricted control requires --kind uhf --level mp2')
    if executable:
        root.mkdir(parents=True, exist_ok=False)
    ranks, convergence = {}, {}

    def energy(field):
        path = root/f'{field:+.6f}'
        text = deck(kind, level, field, control, geometry, tol_e, strict)
        _run(path, executable, text)
        if (path/'test.inp').read_text() != text:
            raise RuntimeError(f'Unexpected field input in {path}')
        out = (path/'test.out').read_text(errors='replace')
        if 'ORCA TERMINATED NORMALLY' not in out or int((path/'returncode').read_text()):
            raise RuntimeError(f'ORCA failed in {path}')
        if tol_e is not None or strict:
            # The final "Last Energy change" line can be absent even
            # after a successful SCF. Check the actual settings table.
            table = re.findall(r'Energy Change\s+TolE\s+\.+\s+(\S+)', out)
            expected = tol_e if tol_e is not None else 1.e-9
            if not table or not np.isclose(float(table[-1]), expected, atol=0., rtol=1.e-3):
                raise RuntimeError(f'Unexpected SCF tolerance in {path}')
            if strict and (not re.search(r'ConvCheckMode\s+\.+\s+All-Criteria', out)
                           or any(not re.search(rf'{key}\s+\.+\s+1\.000e-09', out)
                                  for key in ('TolG', 'TolX'))):
                raise RuntimeError(f'Unexpected SCF criteria in {path}')
            values = re.findall(r'Last Energy change\s+\.\.\.\s+(\S+)', out)
            convergence[path.name] = float(values[-1]) if values else None
        if field:
            requested = np.fromstring(text.split(' EField ')[1].splitlines()[0], sep=',')
            applied = out.split('An Electric Field will be added:')[-1].splitlines()[0]
            actual = np.array(applied.split()[:3], dtype=float)
            if not np.allclose(actual, requested, atol=1.e-15, rtol=5.1e-4):
                raise RuntimeError(f'Applied field differs in {path}')
        if kind != 'rhf' and level == 'ccsd':
            return high_spin_cc(path)
        if level == 'ccsd' and not re.search(r'Total Number of PNOs\s+\.\.\.\s+39\b', out):
            raise RuntimeError(f'Expected three pairs with 13 PNOs in {path}')
        if (kind == 'rhf' and level == 'mp2' and control != 'canonical'
                and not re.search(r'Average number of PNOs per pair\s+13\.0\b', out)):
            raise RuntimeError(f'Expected 13 PNOs per pair in {path}')
        if kind != 'rhf' and level == 'mp2' and control != 'canonical':
            ranks[path.name] = _open_ranks(out)
        return float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-.\d]+)', out)[-1])

    evaluate = (lambda fn: dict(energy=fn(0.))) if static else _compare
    result = dict(kind=kind, level=level, control=control, geometry=geometry,
                  strict=strict, **evaluate(energy))
    if ranks:
        if any(r != ranks['+0.000000'] for r in ranks.values()):
            raise RuntimeError(f'The native calculation changed ranks across fields {ranks}')
        result.update(ranks=ranks, constant_ranks=True)
    if convergence:
        result.update(scf_tol_e=tol_e if tol_e is not None else 1.e-9,
                      last_energy_changes=convergence)
    if compare_ump2:
        result['pyscf_ump2'] = evaluate(lambda f: _ump2(f, geometry))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--kind', choices=('rhf', 'rohf', 'uhf'), default='rhf')
    parser.add_argument('--level', choices=('mp2', 'ccsd'), default='ccsd')
    parser.add_argument('--orca', type=Path, help='omit to parse completed jobs')
    parser.add_argument('--geometry', choices=('full', 'tilted'), default='full')
    parser.add_argument('--static', action='store_true', help='zero field only')
    parser.add_argument('--tol-e', type=float, help='set SCF TolE (can also tighten integral cutoffs)')
    parser.add_argument('--strict', action='store_true',
                        help='add ConvCheckMode 0, TolG and TolX of 1e-9')
    parser.add_argument('--control', choices=('expanded', 'coeff', 'fcut', 'canonical',
                                               'zero', 'decoupled', 'decoupled-zero'),
                        default='expanded')
    parser.add_argument('--compare-ump2', action='store_true')
    args = parser.parse_args()
    exe = args.orca.resolve(strict=True) if args.orca else None
    result = run(args.root, args.kind, args.level, exe, control=args.control,
                 compare_ump2=args.compare_ump2, geometry=args.geometry, static=args.static,
                 tol_e=args.tol_e, strict=args.strict)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
