"""Independent attachment channels of NH2. See docs/M3_LOCAL_EOM.md.

Run as python -m benchmarks.local_uea. Raw ORCA files stay in scratch.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.cc import uccsd
from pyscf.cc.dfuccsd import DFUCCSD
from scipy.linalg import eig

from electrolites import local_ueom as le
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from .local_ueom import ATOM, AUX, TIGHT, UNCUT, values
from .local_steom import _check

DATA = Path(__file__).parent / 'data' / 'local_uea_orca7.json'


def _cases():
    cases = {}
    for spin in ('Alpha', 'Beta'):
        for tag in ('DL', 'BT', 'RI', 'BTzero', 'BTall', 'RIall', 'UHF', 'EX'):
            for flag in (False, True):
                cases[tag+spin+('Dy' if flag else '')] = _input(tag, spin, dyson=flag)
        for tag in ('BTzero', 'RI'):
            cases[tag+'5'+spin] = _input(tag, spin, n=5)
            cases[tag+'off'+spin] = _input(tag, spin, home=False)
        cases['BT4'+spin] = _input('BTzero', spin, n=4)
        cases['BT5long'+spin] = _input('BTzero', spin, n=5, extra='MaxIter 250')
        cases['RIunfiltered'+spin] = _input('RI', spin, extra='EASThrs 0')
    for label, tweak in [('repeat', ''), ('nofake', 'EASThrs 0'),
                         ('wise', 'DoRootWise true\n  FollowCIS true'),
                         ('wise0', 'DoRootWise true\n  FollowCIS true\n  EASThrs 0')]:
        opts = 'MaxIter 250'+('\n  '+tweak if tweak else '')
        cases['BT5'+label+'Beta'] = _input('BTzero', 'Beta', n=5, extra=opts)
    return cases


def _input(tag, spin, n=3, dyson=False, home=True, extra=''):
    method = 'EA-EOM-CCSD'
    opts = [f'NRoots {n}', 'DTol 1e-8']
    if tag == 'DL' or tag.startswith('BT'):
        method = 'EA-EOM-DLPNO-CCSD' if tag == 'DL' else 'bt-PNO-EA-EOM-CCSD'
        opts.append(TIGHT.replace('PNO 1e-12', 'PNO 0') if tag == 'BTzero' else TIGHT)
    elif tag != 'EX':
        opts.extend(['UseQROs '+str(tag != 'UHF').lower(), 'TrafoType trafo_ri'])
    if not home:
        opts.append('RootHoming false')
    if extra:
        opts.append(extra)
    opts.extend([f'Do{spin} true', 'DoDyson '+str(dyson).lower()])
    block = '\n  '.join(opts)
    core = ' NoFrozenCore' if tag.endswith('all') else ''
    return f"""! UHF {method} def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart{core}
%maxcore 3200
%mdci
  {block}
end
* xyz 0 2
{ATOM}
*
"""


def _external(binary, scratch, cases):
    folder = Path(tempfile.mkdtemp(prefix='local-uea-', dir=scratch))
    print('ORCA work directory', folder, flush=True)
    for key, text in cases.items():
        case = folder / key
        case.mkdir()
        (case / 'test.inp').write_text(text)
        with (case / 'test.out').open('w') as file:
            code = subprocess.run([str(binary.resolve()), 'test.inp'], cwd=case, stdout=file,
                                  stderr=subprocess.STDOUT, check=False).returncode
        print(key, code, flush=True)
    return folder


def _extract(case, key):
    text = (case / 'test.out').read_text()
    if 'Program Version 7.0.0' not in text:
        raise ValueError(f'need ORCA 7.0.0 in {case}')
    inp = (case / 'test.inp').read_text()
    # This particular input validation abort precedes the input echo.
    if ('UHF EOM-DLPNO is not implemented yet for UHF' in text
            and 'EA-EOM-DLPNO-CCSD' in inp and 'Skipping actual calculation' in text):
        return dict(status='direct UHF EA unavailable')
    echoed = re.findall(r'^\|\s*\d+> (.*)$', text.partition('****END OF INPUT****')[0], re.M)
    if ' '.join(echoed).split() != inp.split():
        raise ValueError(f'input and output disagree in {case}')
    roots = [float(e) for e in re.findall(r'IROOT=\s*\d+:\s*([-\d.]+) au', text)]
    pct = [float(w) for w in re.findall(r'Percentage singles character=\s+([\d.]+)', text)]
    n = int(re.search(r'NRoots\s+(\d+)', inp)[1])
    fake = re.findall(r'Faking convergence for IROOT =\s+(\d+)', text)
    last = re.findall(r'(\d+)\s+([-.\d]+)\s+([-.\d]+)\s+[-.\d]+\s+\*+\s+'
                      r'CONVERGENCE OF RESIDUAL NORM REACHED', text)
    if 'The EOM iterations have NOT converged' in text and 'error termination in MDCI' in text:
        return dict(status='EOM failed to converge', fake_count=len(fake))
    if ('Solution of UHF-DLPNO-CCSD failed' in text and 'error termination in MDCI' in text
            and len(last) == n-1 and 'complex eigenvalues and eigenvectors' in text):
        return dict(status='MDCI error during final root', solved_before_abort=len(last))
    if len(roots) != n or len(pct) != n:
        raise ValueError(f'missing roots or singles weights in {case}')
    if not last:
        raise ValueError(f'no residual diagnostics in {case}')
    if 'ORCA TERMINATED NORMALLY' in text:
        if fake:
            result = dict(status='early stop reported as converged', printed=roots, pct=pct)
        else:
            result = dict(status='normal', energy=roots, pct=pct)
    elif ('Making Dyson orbitals at second order' in text and 'BLAS-ERROR' in text
          and 'INCOMPATIBLE MATRICES OR VECTORS FOUND' in text
          and 'error termination in MDCI' in text and key.endswith('Dy')):
        result = dict(status='Dyson BLAS error', before_abort=roots)
    else:
        raise ValueError(f'unrecognized exit state in {case}')
    if fake:
        result.update(fake_count=len(fake), fake_roots=sorted(set(map(int, fake))))
    step, delta, residual = last[-1]
    result.update(last_step=int(step), delta=float(delta), residual=float(residual))
    if any(float(row[-1]) > 1e-8 for row in last) and result['status'] == 'normal':
        result['status'] = 'unresolved residual'
        result['printed'] = result.pop('energy')
    count = re.search(r'Number of PNO amplitudes to be optimized\s+\.\.\.\s+(\d+)', text)
    if count:
        result['pno'] = int(count[1])
    return result


def collect(folders):
    indexed, used = {}, set()
    for folder in folders:
        for file in folder.glob('*/test.inp'):
            indexed.setdefault(tuple(file.read_text().split()), []).append(file.parent)
    out = {}
    for key, text in _cases().items():
        named = [p / key for p in folders if (p / key / 'test.inp').is_file()
                 and (p / key / 'test.inp').read_text().split() == text.split()]
        candidates = named+indexed.get(tuple(text.split()), [])
        folder = next((p for p in candidates if p.resolve() not in used), None)
        if folder is None:
            raise ValueError(f'missing ORCA input for {key}')
        used.add(folder.resolve())
        out[key] = _extract(folder, key)
    for key, case in out.items():
        if 'before_abort' in case:
            other = out[key[:-2]]
            if case['before_abort'] != other.get('energy', other.get('printed')):
                raise RuntimeError(f'{key} roots differ before Dyson')
    return out


def _cache(cc):
    """Materialize the tiny fitted tensors for repeated dense CPU actions."""
    df = cc.ao2mo()
    out = uccsd._ChemistsERIs()
    for name, value in vars(df).items():
        if name in ('feri', 'vvL', 'VVL'):
            continue
        if len(name) == 4 and set(name.lower()) <= {'o', 'v'} and value is not None:
            value = np.asarray(value)
        setattr(out, name, value)
    a, b = np.asarray(df.vvL), np.asarray(df.VVL)
    out.vvvv, out.vvVV, out.VVVV = a @ a.T, a @ b.T, b @ b.T
    return out


def _packed(roots):
    return dict(dim=roots.space.size, energy=values(roots.energies),
                residue=values(roots.dyson.residue), strength=values(roots.dyson.pole_strength),
                projected=values(roots.projected_residual), residual=values(roots.full_residual))


def _dense(problem, space, roots):
    # Sorting on Re(E) here makes nearby satellites visible. Retain imaginary
    # parts explicitly and never use complex poles as real-energy references.
    w, y = eig(problem.matrix(space, batch=24))
    idx = np.argsort(w.real)[:32]
    w, y = w[idx], y[:, idx]
    weight = (abs(y[:space.nvir[int(space.spin == 'beta')]])**2).sum(axis=0)
    err = max(abs(w[:len(roots.energies)] - roots.energies))
    if err > 1e-8:
        raise RuntimeError('iterative roots disagree with complete diagonalization')
    return dict(energy=values(w.real), imag=values(abs(w.imag)), singles=values(weight),
                iterative_error=float(err))


def _canonical(ref):
    c = DFUCCSD(ref.cc._scf, frozen=1)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
    if not c.converged or abs(c.e_tot-ref.e_reference) > 1e-7:
        raise RuntimeError('independent DF-UCCSD limit failed')
    return le.Problem(c, 'EA', eris=_cache(c))


def _adapt(problem, space):
    path = problem.refine(space, 2, target=1e-3, add=4, max_steps=8, method='davidson')
    if not path.converged or not all(m.accepted.all() for m in path.matches):
        raise RuntimeError('adaptive spaces did not reach target or lost a state')
    return dict(dim=[r.space.size for r in path.steps],
                energy=values([r.energies for r in path.steps]),
                residual=values([r.full_residual for r in path.steps]),
                matches=values([m.scores for m in path.matches]))


def run_host():
    mol = gto.M(atom=ATOM, basis='def2-svp', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    data = {}
    for cut in (1e-4, 1e-5, 1e-6, 0.):
        print('QRO EA cutoff', cut, flush=True)
        d = CPUUDLPNO(mf, reference='qro', triples=None, auxbasis=AUX,
                      E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10,
                      **dict(UNCUT, T_CUT_PNO=cut))
        d.kernel()
        ref = le.back_transform(d)
        p = le.Problem(ref, 'EA', eris=_cache(ref.cc))
        if not cut:
            raw, independent = le.Problem(ref, 'EA'), _canonical(ref)
        label = f'{cut:g}'
        data[label] = dict(reference=ref.e_reference, corrected=ref.e_corrected)
        for spin in ('alpha', 'beta'):
            print('  ', spin, flush=True)
            local, full = (f(spin, sector='EA') for f in (ref.local_space, ref.full_space))
            r = p.solve(local, 2, dyson='fixed_t')
            bt = p.solve(full, 2 if cut else 5, dyson='fixed_t')
            match = le.track(r, bt)
            if not match.accepted.all():
                raise RuntimeError('ambiguous local to full mapping')
            row = data[label+'_'+spin] = dict(local=_packed(r), bt=_packed(bt),
                                              order=match.order.tolist(), score=values(match.scores))
            if cut == 1e-4:
                row['adaptive'] = _adapt(p, local)
            if not cut:
                if local.size != full.size:
                    raise RuntimeError('QRO space did not reach full dimension')
                x = np.random.default_rng(33).normal(size=(3, full.size))
                err = max(np.max(abs(p.action(full, x, left=k) - raw.action(full, x, left=k)))
                          for k in (False, True))
                if err > 1e-10:
                    raise RuntimeError('packed integral cache changed EOM operator')
                exact = independent.solve(full, 5, dyson=True)
                if (np.max(abs(bt.energies-exact.energies)) > 1e-7
                        or np.max(abs(bt.dyson.residue-exact.dyson.residue)) > 1e-6):
                    raise RuntimeError('untruncated spin EA limit failed')
                row.update(cache_error=float(err), canonical=_packed(exact),
                           dense=_dense(p, full, bt))
    return data


def _save(path, host, external):
    meta = dict(pyscf=pyscf.__version__, orca='7.0.0', atom=ATOM, spin=1, basis='def2-svp', aux=AUX)

    def block(rows):
        return ',\n'.join(f'    "{k}": '+json.dumps(v, allow_nan=False) for k, v in rows.items())
    path.write_text('{\n  "meta": '+json.dumps(meta)+',\n  "host": {\n'+block(host)+
                    '\n  },\n  "external": {\n'+block(external)+'\n  }\n}\n')


def report(host, external):
    for spin in ('alpha', 'beta'):
        dense = host['0_'+spin]['dense']
        for tag in ('BTzero', 'RIunfiltered'):
            key = tag+spin.capitalize()
            if external[key]['status'] != 'normal':
                print(key, external[key]['status'])
                continue
            dist = abs(np.subtract.outer(external[key]['energy'], dense['energy']))
            dist[:, np.array(dense['imag']) > 1e-10] = np.inf
            idx = dist.argmin(axis=1)
            print(key, 'nearest real poles', idx+1, 'absolute differences in Eh', dist.min(axis=1))
    for key, x in external.items():
        if x['status'] != 'normal':
            print(key, x['status'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--orca', type=Path)
    source.add_argument('--collect', nargs='+', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and not (args.orca or args.collect):
        parser.error('--out needs new ORCA data, use --orca or --collect')
    stored = json.loads(DATA.read_text()) if not args.out else None
    folders = [_external(args.orca, args.scratch, _cases())] if args.orca else args.collect
    external = collect(folders) if folders else stored['external']
    host = run_host()
    report(host, external)
    if args.out:
        _save(args.out, host, external)
    else:
        _check(host, stored['host'], 'host')
        if folders:
            _check(external, stored['external'], 'external')


if __name__ == '__main__':
    main()
