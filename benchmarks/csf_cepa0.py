"""Reproduce the CSF-ROPT2 internal CEPA(0) equation and ORCA 7.0.0 controls.

Run this file directly with no options for the one- and two-dimensional
checks using only the Python standard library. Use the module entry point
with --full to recompute the projections, amplitudes and external classes.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
import re

DATA = Path(__file__).with_name('data')/'csf_cepa0_orca7.json'


def algebra(block, *, scale=1., reverse=False):
    """Solve the projected equations and evaluate two alternative contractions.

    F contains D on the diagonal and the strict lower triangle of L reflected
    across the diagonal, for the unpivoted A=L D L^T of the archived blocks.
    No 2 by 2 or interchanged pivot is needed for these small examples.
    """
    v = [x*scale for x in block['v']]
    a = [[x*scale for x in row] for row in block['a']]
    if len(v) == 1:
        x, d = v[0], a[0][0]
        return -x*x/d, -x*x*d, -x*x*d
    if len(v) != 2:
        raise ValueError('the analytic control requires a one- or two-dimensional block')
    i, j = (1, 0) if reverse else (0, 1)
    x, y = v[i], v[j]
    d, b, c = a[i][i], a[i][j], a[j][j]
    lower = b/d
    d2 = c-lower*b
    solve = -(x*x/d+(y-lower*x)**2/d2)
    multiply = -(x*x*d+2*x*y*b+y*y*c)
    storage = -(x*x*d+2*x*y*lower+y*y*d2)
    return solve, multiply, storage


def _small_block(mf, ref, auxbasis):
    """Obtain each reduced control by direct FCI actions, independent of ROPT2."""
    import numpy as np
    from pyscf import df, fci, mcscf, scf
    from electrolites.csf_rohf import ci_vector

    pattern = ref['csf']
    n = len(pattern)
    ne = pattern.count('+'), pattern.count('-')
    c = ref['mo_coeff']
    cas = mcscf.CASCI(scf.ROHF(mf.mol), n, ne)
    h, _ = cas.get_h1eff(c)
    g = cas.get_h2eff(c)
    r = ci_vector(pattern).ravel()
    if n == 2:
        # Double occupancy of the first or second spatial orbital.
        q = np.eye(4)[:, [0, 3]]
    elif pattern == '++-':
        q = ci_vector('+-+').reshape(-1, 1)
    else:
        raise ValueError('unrecognized reference for the analytic control')

    def action(v):
        heff = fci.direct_spin1.absorb_h1e(h, g, n, ne, .5)
        return fci.direct_spin1.contract_2e(heff, v, n, ne).ravel()

    e0 = r @ action(r)
    if auxbasis:
        active = c[:, cas.ncore:cas.ncore+n]
        g = df.DF(mf.mol, auxbasis=auxbasis).ao2mo((active,)*4)
    hr = action(r)
    hq = np.column_stack([action(v) for v in q.T])
    coupled = q.T @ hr
    shifted = q.T @ hq-e0*np.eye(len(coupled))
    # Both the source and every Krylov image stay in the stated block.
    u = np.column_stack((r, q))
    images = np.column_stack((hr, hq))
    leak = float(np.linalg.norm(images-u @ (u.T @ images)))
    if leak > 1.e-8:
        raise ValueError(f'insufficiently isolated coupled block ({leak:.2g} Eh)')
    return dict(a=shifted.tolist(), v=coupled.tolist(), leakage=leak)


def collect(folder):
    from benchmarks.csf_ropt2 import collect as energies, reference

    data = energies(folder)
    for label, row in data['cases'].items():
        if 'DoCEPA true' not in row['deck']:
            raise ValueError(f'expected DoCEPA in {label}')
        out = (folder/label/'calc.out').read_text()
        row['line'] = re.findall(r'^CEPA correction:.*$', out, re.MULTILINE)[-1]
        if (label.startswith(('h4', 'lih')) or
                label.startswith('ch') and not label.startswith('ch2p')):
            mf, r, opts = reference(data, label)
            row['block'] = _small_block(mf, r, opts['auxbasis'])
    return data


def save(data, path):
    """One line per molecule and one per input. All deck paths are relative."""
    with path.open('x') as f:
        print('{"program": '+json.dumps(data['program'])+',', file=f)
        for group in ('occupied', 'cases'):
            print('  '+json.dumps(group)+': {', file=f)
            items = data[group].items()
            for i, (name, value) in enumerate(items):
                suffix = ',' if i < len(items)-1 else ''
                print('    '+json.dumps(name)+': '+json.dumps(value, separators=(',', ':'))
                      +suffix, file=f)
            print('  },' if group == 'occupied' else '  }', file=f)
        print('}', file=f)


def small(data):
    rows = data['cases']
    errors = {1: [], 2: []}
    print('case          linear solve    direct product    factor storage      ORCA (Eh)')
    for name, row in rows.items():
        if float(row['line'].split()[2]) != row['e_internal']:
            raise ValueError(f'inconsistent output line for {name}')
        if 'block' not in row:
            continue
        b = row['block']
        linear, product, packed = algebra(b)
        reported = row['e_internal']
        print(f'{name:14s} {linear:15.10f} {product:16.10f} {packed:16.10f} {reported:16.10f}')
        if not isfinite(linear) or abs(linear-algebra(b, reverse=True)[0]) > 1e-12:
            raise AssertionError(f'permutation test failed for {name}')
        if abs(algebra(b, scale=1000.)[0]/1000.-linear) > 1e-12:
            raise AssertionError(f'unit conversion failed for {name}')
        error = abs(packed-reported)
        if not isfinite(error) or error > 1e-10 or abs(reported-linear) < 1e-5:
            raise AssertionError(f'unexpected small-block comparison for {name}')
        errors[len(b['v'])].append(error)
    for k, group in errors.items():
        print(f'{k}D  count {len(group)}  max factor-storage discrepancy {max(group):.3g} Eh')


def replay(data, *, gpu=False):
    import numpy as np
    from benchmarks.csf_ropt2 import reference
    from electrolites.csf_ropt2 import kernel

    errors = {}
    for label, case in data['cases'].items():
        mf, r, opts = reference(data, label, gpu)
        if 'block' in case:
            cpu, cpu_ref, _ = reference(data, label) if gpu else (mf, r, opts)
            block = _small_block(cpu, cpu_ref, opts['auxbasis'])
            for key in ('a', 'v'):
                np.testing.assert_allclose(block[key], case['block'][key], atol=1e-10, rtol=0)
        pt = kernel(mf, r, internal='cepa0', **opts)
        # Independent Schur-complement identity from all CISD roots and
        # reference weights. Here the origin is the exact SCF energy.
        ci = kernel(mf, r, cisd_thresh=0., auxbasis=opts['auxbasis'])
        w = ci['cisd_weights']
        den = ci['cisd_energies']+ci['cisd_offset']
        resolvent = (w/den).sum()
        energy = 1/resolvent-ci['cisd_offset']
        norm = (w/den**2).sum()/resolvent**2-1
        discrepancy = dict(
            spectral=abs(pt['e_cepa0']-energy),
            relative_norm=abs(pt['cepa0_norm2']-norm)/(1+abs(norm)),
            residual=pt['cepa0_residual'],
            external=max(abs(e-case['e_class'][k]) for k, e in pt['e_class'].items()))
        if 'block' in case:
            discrepancy['linear'] = abs(pt['e_cepa0']-algebra(case['block'])[0])
        if not all(isfinite(x) and x < 1e-8 for x in discrepancy.values()):
            raise AssertionError((label, discrepancy))
        for key, val in discrepancy.items():
            errors[key] = max(errors.get(key, 0.), val)
        print(f'{label:14s} {r["csf"]:6s} {pt["cepa0_dimension"]:4d} '
              f'linear {pt["e_cepa0"]:+.10f}  ORCA {case["e_internal"]:+.10f}  '
              f'norm^2 {pt["cepa0_norm2"]:.5g}')
    for key, val in errors.items():
        print(f'max {key:15s} {val:.3e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--full', action='store_true')
    actions.add_argument('--collect', type=Path)
    actions.add_argument('--write-inputs', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.output:
            parser.error('--collect requires --output')
        save(collect(args.collect), args.output)
        return
    data = json.loads(args.archive.read_text())
    if args.write_inputs:
        for label, row in data['cases'].items():
            folder = args.write_inputs/label
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(row['deck'])
        return
    small(data)
    if args.full or args.gpu:
        replay(data, gpu=args.gpu)


if __name__ == '__main__':
    main()
