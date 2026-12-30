"""Rebuild the canonical controls and the near-zero-cut comparison of F05."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from pyscf import df, gto, scf


ARCHIVE = Path(__file__).with_name('data') / 'dlpno_hfc_orca7.json'
CASES = {
    'nh2': ('N 0 0 0; H 0 .8 .6; H 0 -.8 .6', 0),
    'ch3': ('C 0 0 0; H 0 1.079 0; H .934441 -.5395 0; H -.934441 -.5395 0', 0),
    'ch3_pyramidal': ('C 0 0 0; H 0 1.079 .2; H .934 -.54 .25; H -.93 -.55 .15', 0),
    'h2co': ('C 0 0 -.6; O 0 0 .6; H 0 .96 -1.15; H 0 -.96 -1.15', 1),
}
CUTS = ('0', '1e-11')
CONTROLS = {'tiny': ('1e-14', []), 'core': ('1e-11', [' TScalePNO_Core 0']),
            'singles': ('1e-11', [' TCutPNOSingles 0'])}


def molecule(name):
    atoms, charge = CASES[name]
    basis = {a.split()[0]: 'cc-pvdz' if a.split()[0] == 'H' else 'cc-pcvdz'
             for a in atoms.split(';')}
    return gto.M(atom=atoms, charge=charge, spin=1, basis=basis, verbose=0)


def mean_field(name):
    mf = scf.UHF(molecule(name)).run(conv_tol=1e-12, conv_tol_grad=5e-10, max_cycle=200)
    if not mf.converged:
        raise RuntimeError(f'{name} UHF did not converge')
    return mf


def deck(name, cut):
    """Use exactly the orbital and fitting basis coefficients used by PySCF."""
    mol = molecule(name)
    cut, controls = CONTROLS.get(cut, (cut, []))
    lines = ['! UHF DLPNO-CCSD NoFrozenCore VeryTightSCF NoRI NoCOSX NoAutoStart NoSym '
             'def2-SVP def2-SVP/C',
             '%maxcore 4500', '%mdci', ' Density Unrelaxed', f' TCutPNO {cut}', *controls,
             ' TCutPairs 0', ' TCutPreScr 0', ' TCutMKN 0', ' TCutDO 0', ' PrintLevel 3',
             'end', '%basis']
    for tag, bas in [('NewGTO', mol._basis), ('NewAuxCGTO', df.autoaux(mol))]:
        for symbol in mol.basis:
            sh = bas[symbol]
            lines.append(f'{tag} {symbol}')
            for angular, *terms in sh:
                data = np.array(terms)
                for i in range(1, data.shape[1]):
                    rows = data[data[:, i] != 0]
                    lines.append(f' {"SPDFGHI"[angular]} {len(rows)}')
                    lines.extend(f'  {j+1} {r[0]:.15g} {r[i]:.15g}' for j, r in enumerate(rows))
            lines.append('end')
    lines += ['end', f'* xyz {mol.charge} {mol.spin+1}', *CASES[name][0].split(';'), '*', '%eprnmr']
    lines.extend(' Nuclei = all '+s+' { aiso, adip, fgrad, rho }' for s in mol.basis)
    return '\n'.join(lines+['end', ''])


def native(name, cut, root, orca):
    folder = root / f'{name}-{cut}'
    inp, out = folder/'x.inp', folder/'x.out'
    text = deck(name, cut)
    if orca:
        folder.mkdir(exist_ok=False, parents=True)
        inp.write_text(text)
        with out.open('w') as log:
            subprocess.run([str(orca.resolve()), 'x.inp'], cwd=folder, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    if inp.read_text() != text:
        raise ValueError(f'Unexpected input in {folder}')
    report = out.read_text()
    if 'ORCA TERMINATED NORMALLY' not in report or 'Program Version 7.0.0' not in report:
        raise ValueError(f'Expected a completed ORCA 7.0.0 job in {folder}')
    n = len(CASES[name][0].split(';'))

    def last(pattern):
        return float(re.findall(pattern + r'\s*(-?\d+\.\d+)', report)[-1])

    def count(kind):
        return int(re.findall(rf'Total Number of {kind}-PNOs\s+\.{{3}}\s+(\d+)', report)[-1])

    def tensors(title):
        rows = [np.array([line.split() for line in group.splitlines()[2:5]], dtype=float)
                for group in report.split(title)[1:]]
        if len(rows) != 2*n or any(row.shape != (3, 3) for row in rows):
            raise ValueError(f'Unexpected {title} in {folder}')
        return [row.tolist() for row in rows[-n:]]

    losses = re.findall(r'\|\s+Viab\s+\(-1\) \.\.\.\s+(-?\d+\.\d+)(?: \(err=\s*(-?\d+\.\d+))?',
                        report)
    spin = re.findall(r'\| (?:alpha-alpha|alpha-beta |beta -beta ) \.\.\.\s+-?\d+\.\d+'
                      r' \(err=\s*(-?\d+\.\d+),', report)
    if len(spin) < 3 or len(losses) < 2:
        raise ValueError(f'Missing spin-resolved initial pair energies in {folder}')
    row = dict(energy=last(r'FINAL SINGLE POINT ENERGY'),
               a_iso=[float(x) for x in re.findall(r'A\(iso\)=\s*(-?\d+\.\d+)', report)[-n:]],
               ip_trace=last(r'Av\. % of trace\(Dip\) retained\s+\.{3}')/100,
               ip_count=count('IP'), ij_count=count('IJ'),
               viab=float(losses[-2][0]), viab_loss=float(losses[-1][1]),
               ump2_loss=[float(x) for x in spin[-3:]])
    if cut not in CONTROLS:
        row.update(hfc=tensors('Total HFC matrix'), efg=tensors('Raw EFG matrix'))
    return row


def evaluate(mf, driver, qro_fock, *, strict=False, profile=False):
    from electrolites import dlpno_hfc
    if driver == 'canonical':
        from benchmarks.dlpno_hfc_fields import canonical
        from electrolites import efg_hfc
        energy, dm = canonical(mf, df.autoaux(mf.mol), qro_fock=qro_fock)
        hfc = efg_hfc.hfc(mf, dm=dm, verbose=0)
        efg = efg_hfc.efg(mf, dm=dm, verbose=0)
        return dict(energy=energy, a_iso=[i['A_iso'] for i in hfc],
                    hfc=[i['A'].tolist() for i in hfc], efg=[i['V'].tolist() for i in efg])
    gpu = driver == 'gpu'
    options = dict(uhf_stability=None) if gpu else {}
    if strict:
        options.update(E_CONVERGENCE=2e-12, R_CONVERGENCE=2e-11, MAXITER=220)
    start = time.perf_counter()
    r = dlpno_hfc.kernel(mf, pno='full', auxbasis=df.autoaux(mf.mol), driver=driver,
                         qro_fock=qro_fock, backend='cupy' if gpu else 'numpy', **options)
    a = r.hfc['unrelaxed']
    record = dict(energy=r.e_tot, a_iso=[i['A_iso'] for i in a],
                  hfc=[i['A'].tolist() for i in a],
                  efg=[i['V'].tolist() for i in r.efg['unrelaxed']])
    if profile:
        import resource
        import sys
        info = r.diagnostics['unrelaxed']
        cc = info['ccsd']
        operator = cc.get('operator', {})
        sources = info.get('ccsd_sources', {})
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record['profile'] = dict(
            seconds=time.perf_counter()-start,
            process_peak_rss_mib=rss/(2**20 if sys.platform == 'darwin' else 1024),
            electron_error=info['electron_error'].tolist(), energy_error=float(info['energy_error']),
            adjoint_residual=float(cc['adjoint_residual']), reused_root=bool(cc['reused_root']),
            primal_iterations=int(cc['primal_iterations']), variables=int(cc['variables']),
            primal_residual=float(cc['primal_residual']), iterations=int(cc['iterations']),
            root_check={k: float(v) for k, v in (cc.get('root_check') or {}).items()},
            operator={k: int(v) for k, v in operator.items() if k.endswith('_bytes')},
            sources={k: int(sources[k]) for k in ('external_blocks', 'external_bytes',
                     'external_max_rank', 'external_fallbacks', 'reduced_domains') if k in sources})
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('molecules', nargs='*', default=['nh2'])
    parser.add_argument('--native', type=Path, help='read an existing native directory')
    parser.add_argument('--orca', type=Path, help='run ORCA in a fresh directory under --native')
    parser.add_argument('--controls', action='store_true',
                        help='include the NH2 and planar CH3 core, singles and smaller-cut controls')
    parser.add_argument('--driver', choices=('cpu', 'gpu', 'canonical', 'none'), default='none')
    parser.add_argument('--strict', action='store_true', help='tighten the parent CC solve')
    parser.add_argument('--profile', action='store_true',
                        help='record diagnostics and process peak RSS, use one molecule per run')
    parser.add_argument('--qro-fock', choices=('average', 'spin_blocks'), default='spin_blocks')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.orca and not args.native:
        parser.error('--orca requires --native')
    if args.profile and args.driver not in ('cpu', 'gpu'):
        parser.error('--profile requires a local cpu or gpu driver')
    if args.profile and len(args.molecules) != 1:
        parser.error('--profile requires a fresh process for each molecule')
    results = {}
    for name in args.molecules:
        if args.native:
            ref = {c: native(name, c, args.native, args.orca) for c in CUTS}
            if args.controls and name in ('nh2', 'ch3'):
                ref.update({c: native(name, c, args.native, args.orca) for c in CONTROLS})
        else:
            ref = json.loads(ARCHIVE.read_text())[name]
        row = results[name] = dict(ref)
        print(name, 'ORCA E(0) and positive-cut loss (Eh)', ref['0']['energy'],
              ref['1e-11']['energy']-ref['0']['energy'])
        if args.driver != 'none':
            value = row[args.driver] = evaluate(mean_field(name), args.driver, args.qro_fock,
                                                strict=args.strict, profile=args.profile)
            if args.profile:
                print(name, json.dumps(value['profile'], allow_nan=False))
            for key in ('energy', 'a_iso', 'hfc', 'efg'):
                print(name, key, 'max error', np.max(abs(np.subtract(value[key], ref['0'][key]))))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
