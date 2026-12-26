"""H2O low-singles EA satellite. Test the exchange grid and the bare ladder.

This tiny diagnostic deliberately assembles dense matrices and four-centre
integrals. The local RI solver never needs this code. See docs/M3_LOCAL_EOM_RI.md.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from pyscf import ao2mo, cc
from scipy.linalg import eig

from electrolites import local_eom as le, local_eom_ri as ri
from .local_eom import ATOM, TIGHT
from .local_eom_ri import _cc
from .local_steom import _check


DATA = Path(__file__).parent / 'data' / 'local_eom_cosx_orca7.json'


def _input(method, *extra, grid=0):
    name = 'bt-PNO-EA-EOM-CCSD' if method == 'bt' else 'EA-EOM-CCSD'
    if grid in (1, 3):
        name = f'DefGrid{grid} '+name
    options = dict(bt=[TIGHT], ri=['TrafoType trafo_ri', 'RootHoming true'],
                   exact=['RootHoming true'])[method]+list(extra)
    if grid == 6:
        options += ['GridX 6', 'IntAccX 6']
    block = '\n  '.join(options)
    return f"""! {name} def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart
%maxcore 3200
%mdci
  NRoots 3
  DTol 1e-8
  {block}
end
* xyz 0 1
{ATOM}
*
"""


def cases():
    k, ext = 'DoCOSXEOM true', 'DoAOX3e true'
    out = dict(ri=_input('ri'), exact=_input('exact'), ri_3e=_input('ri', ext),
               ri_both=_input('ri', k, ext),
               bt_off=_input('bt', 'DoCOSXEOM false', 'DoAOX3e false', 'TrafoType trafo_ri'))
    for grid in (0, 1, 3, 6):
        out['bt'+str(grid)] = _input('bt', grid=grid)
        out['ri_x'+str(grid)] = _input('ri', k, grid=grid)
        if grid != 1:
            out['exact_x'+str(grid)] = _input('exact', k, grid=grid)
        if grid in (0, 3):
            out['ri_aoblas'+str(grid)] = _input('ri', k, ext, 'KCOpt KC_AOBLAS', grid=grid)
    return out


def _run(binary, directory):
    root = Path(tempfile.mkdtemp(dir=directory, prefix='local-eom-cosx-'))
    print('ORCA run directory', root, flush=True)
    for key, inp in cases().items():
        dest = root/key
        dest.mkdir()
        (dest/'test.inp').write_text(inp)
        with (dest/'test.out').open('w') as fd:
            subprocess.run([str(binary.resolve()), 'test.inp'], cwd=dest, stdout=fd,
                           stderr=subprocess.STDOUT, check=False)
    return [root]


def _read(folder):
    text = (folder/'test.out').read_text()
    if 'Program Version 7.0.0' not in text:
        raise ValueError(f'expected ORCA 7.0.0 in {folder}')
    echo = re.findall(r'^\|\s*\d+> (.*)$', text.partition('****END OF INPUT****')[0], re.M)
    if ' '.join(echo).split() != (folder/'test.inp').read_text().split():
        raise ValueError(f'input and output differ in {folder}')
    if ('error termination in MDCI' in text
            and 'CCSD with RI integrals and AO-basis K(C) not yet implemented' in text):
        return dict(status='RI and AO K(C) combination unavailable')
    roots = [float(x) for x in re.findall(r'IROOT=\s*\d+:\s*([-\d.]+) au', text)]
    pct = [float(x) for x in re.findall(r'Percentage singles character=\s+([\d.]+)', text)]
    steps = re.findall(r'(\d+)\s+[-.\d]+\s+([-.\d]+)\s+[-.\d]+\s+\*+\s+'
                       r'CONVERGENCE OF RESIDUAL NORM REACHED', text)
    if ('ORCA TERMINATED NORMALLY' not in text or 'Faking convergence' in text
            or len(roots) != 3 or len(pct) != 3 or not steps or float(steps[-1][1]) > 1e-8):
        raise ValueError(f'unresolved EOM in {folder}')
    section = text.split('RHF EOM-CCSD CALCULATION')[-1]
    kind = re.search(r'K\(R\) Formation\s+\.\.\.\s+(\S+)', section)[1]
    result = dict(exchange=kind, energy=roots, pct=pct, residual=float(steps[-1][1]))
    if kind == 'COSX':
        result.update(points=int(re.search(r'Total number of grid points\s+\.\.\.\s+(\d+)',
                                           section)[1]),
                      intacc=float(re.search(r'IntAcc\s+\.\.\.\s+([\d.]+)', section)[1]),
                      grid=int(re.search(r'AngularGrid\s+\.\.\.\s+(\d+)', section)[1]))
    return result


def collect(folders):
    index = {tuple(f.read_text().split()): f.parent for p in folders
             for f in p.glob('*/test.inp')}
    return {name: _read(index[tuple(inp.split())]) for name, inp in cases().items()}


def _spectrum(mat, v):
    w, r = eig(mat)
    ix = np.argsort(w.real)[:6]
    w, r = w[ix], r[:, ix].T
    if np.max(abs(w.imag)) > 1e-10:
        raise RuntimeError('expected six real poles')
    a = np.sum(r[:, :v].real**2, axis=1)
    x = r[:, v:].real.reshape(len(w), -1, v, v)
    b = np.sum(x*(2*x-x.swapaxes(2, 3)), axis=(1, 2, 3))
    return dict(energy=w.real.round(10).tolist(), pct=(100*a/(a+b)).round(6).tolist())


def host():
    fitted = _cc(ATOM, 1, tight=True)
    p = ri.Problem(fitted, 'EA')
    o, v = fitted.t1.shape
    space = le.full_space(fitted, 'EA')
    mat = p.matrix(space, batch=24)
    cv = p.active_mo[:, o:]
    eri = ao2mo.kernel(fitted.mol, cv, compact=False).reshape((v,)*4)
    b = p._fit.b[:, o:, o:]
    delta = eri.transpose(0, 2, 1, 3) - np.einsum('Pac,Pbd->abcd', b, b, optimize=True)
    out = dict(ri=_spectrum(mat, v))
    for j in range(o):
        sl = slice(v+j*v*v, v+(j+1)*v*v)
        mat[sl, sl] += delta.reshape(v*v, v*v)
    out['ladder'] = _spectrum(mat, v)
    for j in range(o):
        sl = slice(v+j*v*v, v+(j+1)*v*v)
        mat[sl, :v] += (delta @ fitted.t1[j]).reshape(v*v, v)
    out['ladder_and_dressing'] = _spectrum(mat, v)
    exact = cc.CCSD(fitted._scf, frozen=1).run(conv_tol=1e-12, conv_tol_normt=1e-10)
    if not exact.converged:
        raise RuntimeError('conventional CCSD failed')
    out['exact'] = _spectrum(le.Problem(exact, 'EA').matrix(space), v)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--orca', type=Path)
    source.add_argument('--collect', nargs='+', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    folders = _run(args.orca, args.scratch) if args.orca else args.collect
    if args.out and not folders:
        parser.error('--out requires --orca or --collect')
    archive = None if args.out else json.loads(DATA.read_text())
    external = collect(folders) if folders else archive['external']
    internal = host()
    for key, row in internal.items():
        print(key, row['energy'][5], row['pct'][5])
    for key, row in external.items():
        print(key, row.get('points', ''), row['energy'][2] if 'energy' in row else row['status'])
    if args.out:
        args.out.write_text(json.dumps(dict(host=internal, external=external),
                                        indent=2, allow_nan=False)+'\n')
    else:
        _check(internal, archive['host'], 'host')
        _check(external, archive['external'], 'external')


if __name__ == '__main__':
    main()
