"""Check the ORCA 7.0.0 external-MRCC handshake independently of dmrcc.

Default: replay saved numerical records. Regeneration requires ORCA without
dmrcc. Never use final energies from these incomplete external calculations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

ARCHIVE = Path(__file__).with_name('data')/'mrcc_orca7.npz'
SYSTEMS = {
    'H4': ('STO-3G', 'H 0 0 0;H 0 0 .78;H 1 .2 0;H 1.13 .09 .8'),
    'H2O': ('STO-3G', 'O 0 0 0;H .961 0 .02;H -.26 .904 .03'),
    'HF': ('cc-pVDZ', 'F 0 0 0;H 0 0 .95'),
}
METHODS = ('CCSD', 'CCSDT', 'CCSDTQ', 'CCSDTQP', 'CCSDTQPH', 'CC3', 'CCSD(T)',
           'CCSD[T]', 'CCSD(T)_L', 'CCSDT-1a', 'CCSDT-1b', 'CISD', 'CISDT',
           'CISDTQ', 'CCSDT(Q)', 'CCSDT[Q]', 'CCSDT(Q)_L', 'MP4')


def _case(orca, folder, system, method, freeze):
    basis, atoms = SYSTEMS[system]
    name = f'{system}-{method}-{freeze}'
    d = folder/name
    d.mkdir()
    fc = 'FrozenCore' if freeze else 'NoFrozenCore'
    geom = atoms.replace(';', '\n')
    inp = (f'! {basis} Conv SCFConv10 NoSym {fc}\n'
           f'%mrcc method "{method}" ETol 9 end\n* xyz 0 1\n{geom}\n*\n')
    (d/'case.inp').write_text(inp)
    with (d/'case.log').open('w') as stream:
        code = subprocess.call([orca, 'case.inp'], cwd=d, stdout=stream, stderr=subprocess.STDOUT)
    log = (d/'case.log').read_text(errors='replace')
    if ('Program Version 7.0.0 ' not in log or 'SCF CONVERGED AFTER' not in log or
            not re.search(r'dmrcc: No such file or directory', log)):
        raise RuntimeError(f'{d} is not the intended missing-program control')
    e_scf, = re.findall(r'Total Energy\s+:\s+(-?\d+\.\d+) Eh', log)
    e_final, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', log)
    status, = re.findall(r'returned from MRCC program \(res=(\d+)\)', log)
    ctr, _, occ = (d/'fort.56').read_text().splitlines()
    ints = d/'fort.55'
    with ints.open() as f:
        norb, nelec = map(int, next(f).split())
        if next(f).split() != ['1']*norb or int(next(f)) != 150000:
            raise ValueError('unexpected integral header')
    row = dict(system=system, method=method, frozen=freeze, norb=norb, nelec=nelec,
               control=list(map(float, ctr.split())), occupation=list(map(int, occ.split())),
               e_scf=float(e_scf), orca_exit=code, child_status=int(status), final=float(e_final),
               normal='ORCA TERMINATED NORMALLY' in log, mrcc_bytes=(d/'case.mrcc.out').stat().st_size)
    return name, row, np.loadtxt(ints, skiprows=3)


def collect(orca, folder, archive, jobs):
    orca = orca.resolve(strict=True)
    if orca.with_name('dmrcc').exists() or shutil.which('dmrcc'):
        raise RuntimeError('this experiment requires an ORCA installation without dmrcc')
    folder.mkdir(parents=True)
    cases = [('H4', method, False) for method in METHODS]
    cases += [(s, 'CCSDT', fc) for s in ('HF', 'H2O') for fc in (False, True)]
    records, data = {}, {}
    with ThreadPoolExecutor(jobs) as pool:
        for name, meta, arr in pool.map(lambda k: _case(orca, folder, *k), cases):
            records[name] = meta
            # Keep the full triangular records for both core choices.
            if meta['method'] == 'CCSDT':
                data[name] = arr
    with archive.open('xb') as out:
        np.savez_compressed(out, meta=json.dumps(records), **data)


def decode(arr, n):
    h, g = np.zeros((n, n)), np.zeros((n,)*4)
    for v, *ids in arr:
        p, q, r, s = (int(x)-1 for x in ids)
        if p < 0:
            core = v
        elif r < 0:
            h[p, q] = h[q, p] = v
        else:
            for i, j in [(p, q), (q, p)]:
                for k, lidx in [(r, s), (s, r)]:
                    g[i, j, k, lidx] = g[k, lidx, i, j] = v
    return core, h, g


def analyse(data):
    """Return determinants, core contractions and signed index comparisons."""
    records = json.loads(str(data['meta']))
    tensors, errors = {}, {}
    for name, job in records.items():
        if job['method'] != 'CCSDT':
            continue
        n, no = job['norb'], job['nelec']//2
        core, h, g = tensors[name] = decode(data[name], n)
        occ = g[:no, :no, :no, :no]
        ref = core + 2*np.trace(h[:no, :no]) + 2*np.einsum('iijj', occ) - np.einsum('ijij', occ)
        errors[name] = float(ref-job['e_scf'])
    comparison = {}
    for system in ('H2O', 'HF'):
        name = f'{system}-CCSDT-True'
        c0, h0, g0 = tensors[f'{system}-CCSDT-False']
        c1, h1, g1 = tensors[name]
        ref = h0 + 2*g0[:, :, 0, 0] - g0[:, 0, :, 0]
        row = dict(h_error=float(np.max(abs(h1-ref[1:, 1:]))),
                   core_error=float(c1-(c0+2*h0[0, 0]+g0[0, 0, 0, 0])))
        arr = data[name]
        i, j, k, ell = (arr[arr[:, 3] > 0, 1:].astype(int)-1).T
        for shift in (1, 2):
            mask = (i+shift < len(h0)) & (j+shift < len(h0))
            a, b, c, d = i[mask], j[mask], k[mask], ell[mask]
            error = abs(g1[a, b, c, d] - g0[a+shift, b+shift, c+1, d+1])
            row[f'left_{shift}'] = dict(count=len(a), matched=int(sum(error < 1.e-8)),
                                        max_error=float(error.max()))
        comparison[system] = row
    return records, errors, comparison


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--orca', type=Path)
    p.add_argument('--work', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    opts = p.parse_args()
    if opts.orca:
        if opts.work is None or opts.archive.exists():
            p.error('regeneration requires a new --work and a new --archive')
        collect(opts.orca, opts.work, opts.archive, opts.jobs)
    with np.load(opts.archive, allow_pickle=False) as data:
        rows, residuals, stats = analyse(data)
    for name, r in rows.items():
        print(name, r['control'][0], r['control'][4], r['orca_exit'], r['child_status'], r['final'])
    print(json.dumps(dict(determinant_errors=residuals, frozen_controls=stats), indent=2))
