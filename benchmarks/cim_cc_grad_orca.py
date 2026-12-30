"""ORCA 7 CIM-CCSD and CCSD(T) dispatch and independent SP differences.

    python -m benchmarks.cim_cc_grad_orca run DIRECTORY --orca /path/to/orca --jobs 4
    python -m benchmarks.cim_cc_grad_orca collect DIRECTORY --compare --json result.json

Every input gets its own fresh directory. Never reuse a wrong-method AutoCI
energy as a CC single point, even if the requested CC energy also appears.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

from pyscf.data.nist import BOHR

from .cim import system
from .cim_orca import input_text

DATA = Path(__file__).with_name('data')/'cim_cc_grad_orca7.json'
METHODS = 'CCSD', 'CCSD(T)'
CUTS = 'off', '2.51', '2.49'
STEPS = .004, .002
NUM_STEP = .005


def _folder(root, method, cut, key):
    # orca_numfreq invokes a shell with this absolute directory path.
    name = method.replace('(T)', '_T')
    return root/f'{name}_{cut}_{key}'


def inputs(method, cut):
    text = input_text(method, 'he2.5', cut).replace('NoAutoStart', 'NoAutoStart NoSOSCF NoTRAH')
    scf = ('%scf TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11 TolErr 1e-10 TolG 1e-10 '
           'TolX 1e-10 ConvCheckMode 0 MaxIter 250 end\n')
    mdci = '%mdci STol 1e-11 MaxIter 180 end\n'
    autoci = '%autoci STol 1e-10 ETol 1e-12 MaxIter 180 end\n'
    sp = text.replace('%maxcore', scf+mdci+'%maxcore')
    both = sp.replace('%maxcore', autoci+'%maxcore')
    yield 'sp', sp
    yield 'engrad', sp.replace('! ', '! ENGRAD ')
    tight = both.replace('! ', '! ENGRAD ')
    yield 'tight', tight
    yield 'z', tight.replace('%scf', '%method Z_Tol 1e-11 end\n%scf')
    if cut == 'off':
        # Separate diagnostic. Adding a bare AutoCI block also to the
        # conventional SP may start another calculation after MDCI.
        yield 'sp_with_autoci', both
    elif cut == '2.49':
        yield 'num', sp.replace('! ', '! NumGrad ')
        yield 'numgrad', sp.replace('! ', '! ENGRAD NumGrad ')
    atom, (x, y, z) = system('he2.5')[-1]
    lines = sp.splitlines()
    for h in STEPS if cut == '2.51' else (*STEPS, NUM_STEP):
        for sign in (1, -1):
            step = h*sign
            lines[-2] = f'{atom:<2s} {x:20.13f} {y:20.13f} {z+step*BOHR:20.13f}'
            yield str(step), '\n'.join(lines)+'\n'


def _run(folder, text, binary):
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'job.inp').write_text(text)
    with (folder/'job.out').open('x') as out:
        p = subprocess.run([str(binary), 'job.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=False)
    (folder/'returncode').write_text(str(p.returncode))
    print(folder.name, p.returncode, flush=True)


def _read(folder, text, method, key):
    if (folder/'job.inp').read_text() != text:
        raise ValueError(f'input mismatch in {folder}')
    out = (folder/'job.out').read_text(errors='replace')
    code = int((folder/'returncode').read_text())
    row = dict(version=re.search(r'Program Version\s+(\S+)', out)[1], returncode=code,
               normal='ORCA TERMINATED NORMALLY' in out)
    if code or not row['normal']:
        raise RuntimeError(f'failed ORCA job in {folder}')
    m = re.search(r'There are\s+(\d+) Subsystems', out)
    row.update(subsystems=int(m[1]) if m else None,
               modules=re.findall(r'ORCA-MATRIX DRIVEN (CI|AUTOCI)\b', out),
               treatments=re.findall(r'Correlation treatment\s+\.\.\.\s+(\S+)', out),
               triples=re.findall(r'Perturbative triple excitations\s+\.\.\.\s+(\S+)', out),
               triples_energy=list(map(float, re.findall(
                   r'^Triples Correction \(T\)\s+\.\.\.\s+([-.\d]+)', out, re.M))),
               ao=list(map(int, re.findall(r"Number of AO's\s+\.\.\.\s+(\d+)", out))),
               virtual=list(map(int, re.findall(r"Virtual\s+Orbitals:.*\(\s*(\d+) MO's", out))),
               correlated=list(map(int, re.findall(
                   r"Number of correlated electrons\s+\.\.\.\s+(\d+)", out))),
               reasonable="'reasonable' density convergence" in out,
               scf_energy_change=float(re.search(r'Last Energy change\s+\.\.\.\s+(\S+)', out)[1]),
               scf_max_density=float(re.search(r'Last MAX-Density change\s+\.\.\.\s+(\S+)', out)[1]),
               scf_rms_density=float(re.search(r'Last RMS-Density change\s+\.\.\.\s+(\S+)', out)[1]),
               scf_error=float(re.search(r'Last DIIS Error\s+\.\.\.\s+(\S+)', out)[1]),
               tolerances=list(map(float, re.findall(
                   r'Convergence tolerance \(max\. residuum\)\s+\.\.\.\s+(\S+)', out))),
               final=float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-.\d]+)', out)[1]))
    row['engrad_file'] = (folder/'job.engrad').is_file()
    if key in ('engrad', 'tight', 'z', 'numgrad'):
        values = [s.strip() for s in (folder/'job.engrad').read_text().splitlines()
                  if s.strip() and not s.strip().startswith('#')]
        if int(values[0]) != 2 or abs(float(values[1])-row['final']) > 1e-10:
            raise ValueError(f'energy mismatch in {folder}')
        row['gradient'] = list(map(float, values[2:8]))
        if key == 'numgrad':
            row['num_step'] = float(re.search(r'Numerical increment\s+\.\.\.\s+(\S+)', out)[1])
            row['ndisp'] = int(re.search(r'Number of displacements\s+\.\.\.\s+(\d+)', out)[1])
            row['numerical'] = 'CARTESIAN GRADIENT (NUMERICAL)' in out
            return row
        row['lambda'] = method+' Lambda Iterations' in out
        main = re.search(r'RHF CCSD Iterations(.*?)Calculation CONVERGED in', out, re.S)[1]
        last = re.findall(r'^\s*\d+\s+[-.\d]+\s+([\d.eE+-]+)\s+([\d.eE+-]+)', main, re.M)[-1]
        row['cc_energy_change'], row['cc_residual'] = map(float, last)
        residuals = re.findall(r'MaxResidual\s*=\s*([\d.eE+-]+)', out)
        row['lambda_residual'] = float(residuals[-1]) if residuals else None
        z = re.findall(r'\|\|err\|\|_max\s*=\s*([\d.eE+-]+)', out)
        row['z_residuals'] = list(map(float, z))
    elif key != 'sp_with_autoci':
        n = row['subsystems'] or 1
        triples = 'ON' if method.endswith('(T)') else 'OFF'
        if (row['modules'] != ['CI']*n or row['treatments'] != ['CCSD']*n
                or row['triples'] != [triples]*n):
            raise ValueError(f'unexpected treatment in single point {folder}')
    return row


def _compare(method, cut):
    from pyscf import gto
    from .cim_grad import _scf, _selection
    from electrolites.cim import CIM
    mol = gto.M(atom=system('he2.5'), basis='cc-pvdz', verbose=0)
    mf = _scf(mol, False)
    mode = dict(threshold=0.) if cut == 'off' else dict(distance=float(cut))
    kw = dict(integrals='exact', virtual_threshold=.03, frozen=0, **mode)
    x = CIM(mf, method, **kw)
    r = x.response()
    selected = _selection(x, x)

    def energy(h):
        xyz = mol.atom_coords()
        xyz[-1, -1] += h
        m = mol.set_geom_(xyz, unit='bohr', inplace=False)
        parent = CIM(_scf(m, False, mf.make_rdm1()), method, **kw)
        parent.conv_tol = parent.conv_tol_normt = 1e-12
        e = parent.kernel().e_tot
        if _selection(x, parent) != selected:
            raise ValueError('Electrolites branch changed at displacement')
        return e

    fd = [(energy(h)-energy(-h))/(2*h) for h in STEPS]
    return dict(model=kw, domains=len(x.clusters), ranks=r.diagnostics['virtual_ranks'],
                energy=r.result.e_tot, z=float(r.gradient()[-1, -1]), fd=fd,
                extrapolated=(4*fd[1]-fd[0])/3)


def collect(folder, method, cut):
    points = {k: _read(_folder(folder, method, cut, k), v, method, k)
              for k, v in inputs(method, cut)}
    fd = [(points[str(h)]['final']-points[str(-h)]['final'])/(2*h) for h in STEPS]
    return dict(method=method, cimthresh=cut, points=points, fd_z=fd,
                sp_extrapolated_z=(4*fd[1]-fd[0])/3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'collect'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.mode == 'run':
        if not args.orca:
            parser.error('run requires --orca')
        binary = args.orca.resolve(strict=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(_run, _folder(args.directory, method, cut, k), text, binary)
                    for method in METHODS for cut in CUTS for k, text in inputs(method, cut)]
            for job in jobs:
                job.result()
    rows = [collect(args.directory, method, cut) for method in METHODS for cut in CUTS]
    if args.compare:
        for row in rows:
            row['electrolites'] = _compare(row['method'], row['cimthresh'])
    data = json.dumps(rows, indent=2)+'\n'
    if args.json:
        args.json.write_text(data)
    else:
        print(data)


if __name__ == '__main__':
    main()
