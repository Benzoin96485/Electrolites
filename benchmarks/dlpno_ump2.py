"""UHF-DLPNO-MP2 against stored ORCA 7.0.0 results and canonical RI-UMP2.

Compare:  python -m benchmarks.dlpno_ump2 [--case NAME ...]
Time:     python -m benchmarks.dlpno_ump2 --time N [N ...] [--basis B] [--gpu] [--gradient]
Extract:  python -m benchmarks.dlpno_ump2 --extract ROOT   (ROOT/<case>_<level>/calc.{inp,out})
"""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.mp import dfump2_native

from electrolites.dhdft import PARAMETERS
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options, tighten

DATA = Path(__file__).with_name('data')/'dlpno_ump2_orca7.json'
LEVELS = ('LoosePNO', 'NormalPNO', 'TightPNO', 'VeryTightPNO', 'Exact')


def read_orca(path, ri=False):
    """Read a completed ORCA 7 energy and its scaled AA/BB/AB components."""
    path = Path(path)
    text = path.read_text()
    if 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'expected a completed ORCA 7.0.0 run in {path}')
    corr = float(re.findall(r'MP2 CORRELATION ENERGY: *(-?\d+\.\d+)', text)[-1])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY +(-?\d+\.\d+)', text)[-1])
    if ri:
        s2 = re.findall(r'Expectation value of <S\*\*2> +: +(\d+\.\d+)', text)
        return dict(input=path.with_suffix('.inp').read_text(), e_scf=final-corr, canonical=corr,
                    s2=float(s2[-1]) if s2 else 0.)
    values = dict(corr=corr, e_scf=final-corr)
    for key, pattern in (('pairs', r'LMP2 correlation energy \(all non-screened pairs\)'),
                         ('pno_trunc', 'Semicanonical PNO correction to energy'),
                         ('dipole', 'Sum of pair energies estimated for screened out pairs')):
        values[key] = [float(x) for x in re.findall(pattern+r' +\.\.\. +(-?\d+\.\d+)', text)][-3:]
        if len(values[key]) != 3:
            raise ValueError(f'missing UHF spin components of {key} in {path}')
    if abs(corr-sum(sum(values[k]) for k in ('pairs', 'pno_trunc', 'dipole'))) > 1e-10:
        raise ValueError(f'inconsistent DLPNO-UMP2 totals in {path}')
    return values


def extract(root):
    cases = {}
    for path in sorted(Path(root).glob('*/calc.out')):
        case, level = path.parent.name.rsplit('_', 1)
        entry = cases.setdefault(case, {'levels': {}})
        if level == 'RI':
            entry.update(read_orca(path, ri=True))
        else:
            entry['levels'][level] = read_orca(path)
    return cases


def setup(deck):
    """Converged PySCF reference and method options of one stored ORCA input."""
    words = re.search(r'^! *(.*)', deck, re.M)[1].split()
    charge, mult = map(int, re.search(r'\* xyz (\S+) (\S+)', deck).groups())
    atom = deck.split('* xyz')[1].split('\n', 1)[1].split('\n*')[0]
    basis = next(w for w in words if w+'/C' in words)
    broken = 'BrokenSym' in deck
    mol = gto.M(atom=atom, charge=charge, spin=mult-1, basis=basis, verbose=0, max_memory=100000)
    options = dict(auxbasis=basis+'-ri')
    guess = None
    if broken:
        # Flip the spin density on half of the atoms of the high-spin state.
        high = scf.UHF(mol).run()
        guess = np.array(high.make_rdm1())
        ao = np.flatnonzero(mol.atom_coords()[[x[0] for x in mol.ao_labels(fmt=False)], 0] < 0)
        ix = np.ix_(ao, ao)
        guess[0][ix], guess[1][ix] = guess[1][ix].copy(), guess[0][ix].copy()
        mol = mol.copy()
        mol.spin = 0
        mol.build()
    name = next((w for w in words if 'B2PLYP' in w), None)
    if name:
        xc, options['c_os'], options['c_ss'] = PARAMETERS['B2PLYP']
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = 5
    else:
        mf = scf.UHF(mol)
    mf.set(conv_tol=1e-9, conv_tol_grad=1e-5, max_cycle=200).kernel(guess)
    assert mf.converged
    return tighten(mf, 1e-9), options


def compare(names=None):
    """Correlation energies per level and their differences (Eh).

    ORCA prints the pair contributions with the spin-component scaling.
    """
    rows = []
    for name, case in json.loads(DATA.read_text()).items():
        if names and name not in names:
            continue
        mf, options = setup(case['input'])
        scale = options.get('c_os', 1.), options.get('c_ss', 1.)
        exact = dfump2_native.DFUMP2(mf, frozen=DLPNO_UMP2(mf).ncore, auxbasis=options['auxbasis'])
        exact.ps, exact.pt = scale
        canonical = float(exact.kernel())
        print(f'{name}: SCF {mf.e_tot-case["e_scf"]:+.1e}  S2 {mf.spin_square()[0]:.4f} ({case["s2"]:.4f})  '
              f'canonical {canonical:.8f} ({canonical-case["canonical"]:+.1e})')
        for level in LEVELS:
            if level not in case['levels']:
                continue
            extra = exact_options() if level == 'Exact' else {}
            kind = 'normal' if level == 'Exact' else level.replace('VeryTight', 'very_tight')
            mp = DLPNO_UMP2(mf, pno=kind, **options, **extra)
            mp.kernel()
            # The same thresholds with one-electron Mulliken fitting domains.
            same = DLPNO_UMP2(mf, pno=kind, FIT_POPULATION='mulliken', **options, **extra)
            same.kernel()
            orca = case['levels'][level]
            row = dict(case=name, level=level, corr=mp.e_corr, error=mp.e_corr-canonical,
                       error_mulliken=same.e_corr-canonical, orca_error=orca['corr']-case['canonical'], pno_trunc=mp.e['pno_trunc'],
                       orca_pno_trunc=sum(orca['pno_trunc']),
                       canonical=canonical)
            rows.append(row)
            print(f'  {level:13s} error {row["error"]:+.3e}  Mulliken {row["error_mulliken"]:+.3e}  ORCA '
                  f'{row["orca_error"]:+.3e}  PNO term {row["pno_trunc"]:+.2e}  ORCA {row["orca_pno_trunc"]:+.2e}', flush=True)
    return rows


def alkyl(n, basis='def2-svp'):
    """All-trans primary alkyl radical with idealized bond lengths."""
    half = np.radians(56.)
    dx, dz = 1.53*np.sin(half), 1.53*np.cos(half)
    atoms = []
    for i in range(n):
        x, z, s = i*dx, dz*(i % 2), 1 if i % 2 else -1
        y, h = (.93, .55) if i == 0 else (.88, .64)
        atoms += [('C', x, 0, z), ('H', x, y, z+s*h), ('H', x, -y, z+s*h)]
        if i == n-1:
            atoms.append(('H', x+.9, 0, z-s*.62))
    return gto.M(atom=atoms, spin=1, basis=basis, verbose=0, max_memory=100000)


def timing(sizes, basis='def2-svp', gpu=False, gradient=False, level='normal'):
    """Wall times (s) after the SCF on the same reference."""
    print('threads', lib.num_threads())
    for n in sizes:
        mol = alkyl(n, basis)
        # A fitted SCF keeps the reference cheap. It does not enter the timings.
        mf = scf.UHF(mol).density_fit().run(conv_tol=1e-9, conv_tol_grad=1e-5)
        if not mf.converged:
            raise RuntimeError('timing benchmark needs a converged UHF reference')
        if gradient:
            tighten(mf)
        aux = basis+'-ri'
        start = time.perf_counter()
        exact = dfump2_native.DFUMP2(mf, frozen=n, auxbasis=aux)
        canonical = float(exact.kernel())
        row = dict(n=n, nao=mol.nao, basis=basis, canonical_cpu=time.perf_counter()-start)
        if gpu:
            import cupy
            from gpu4pyscf.mp import dfump2
            device = mf.to_gpu()
            for _ in range(2):                                  # the first run includes warm-up
                cupy.cuda.Stream.null.synchronize()
                start = time.perf_counter()
                e = dfump2.DFUMP2(device, frozen=n, auxbasis=aux).kernel()[0]
                cupy.cuda.Stream.null.synchronize()
                row['canonical_gpu'] = time.perf_counter()-start
            row['gpu_difference'] = float(e)-canonical
        start = time.perf_counter()
        mp = DLPNO_UMP2(mf, pno=level, auxbasis=aux)
        mp.kernel()
        row.update(dlpno_cpu=time.perf_counter()-start, error=mp.e_corr-canonical,
                   recovered=100*mp.e_corr/canonical, pairs=len(mp.pair),
                   distant=len(mp.selection.distant), stages=mp.timings)
        if gpu:
            for _ in range(2):
                cupy.cuda.Stream.null.synchronize()
                start = time.perf_counter()
                local = DLPNO_UMP2(mf, pno=level, auxbasis=aux, backend='gpu')
                local.kernel()
                cupy.cuda.Stream.null.synchronize()
                row['dlpno_gpu'] = time.perf_counter()-start
            row.update(local_difference=local.e_corr-mp.e_corr, gpu_stages=local.timings,
                       gpu_stats=local.gpu_stats)
        if gradient:
            def derivatives(work, prefix):
                start = time.perf_counter()
                work.response()
                row[prefix+'response'] = time.perf_counter()-start
                g = work.nuc_grad_method().kernel()
                row[prefix+'gradient_total'] = time.perf_counter()-start
                return g
            grad = derivatives(mp, '')
            if gpu:
                other = derivatives(local, 'gpu_')
                row['gradient_difference'] = float(np.max(abs(grad-other)))
                row['density_difference'] = float(np.max(abs(mp.make_rdm1()-local.make_rdm1())))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--extract')
    parser.add_argument('--case', nargs='*')
    parser.add_argument('--time', nargs='*', type=int)
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--level', default='normal')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--gradient', action='store_true')
    args = parser.parse_args()
    if args.extract:
        DATA.write_text(json.dumps(extract(args.extract), indent=1)+'\n')
    elif args.time:
        timing(args.time, args.basis, args.gpu, args.gradient, args.level)
    else:
        compare(args.case)
