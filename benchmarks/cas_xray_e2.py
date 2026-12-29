"""Reproduce the ORCA 7.0.0 CAS/RAS electric-quadrupole checks in M4_CAS_XRAY_E2.md.

    python -m benchmarks.cas_xray_e2
    python -m benchmarks.cas_xray_e2 --run /scratch/path --orca /path/to/orca
    python -m benchmarks.cas_xray_e2 --collect /scratch/path --output /scratch/refs.json
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import scf
from pyscf.data.nist import ALPHA, HARTREE2EV, HARTREE2WAVENUMBER

from benchmarks import cas_xray as bench
from electrolites import cas_xray as cx


DATA = Path(__file__).with_name('data')/'cas_xray_e2_orca7.json'
# (first acceptor/valence orbital, valence electron count, archived runs)
CASES = {
    'ti4': (9, 0, ('xas_coeff', 'xas_rot_coeff', 'xas_csf_coeff')),
    'cu': (9, 9, ('xas_coeff', 'xas_rot_coeff', 'xas_csf_coeff', 'xas_cas_coeff', 'xes_mos')),
    'ti': (14, 1, ('xas', 'xas_zero', 'xas_charge', 'xas_offset', 'xas_rot', 'xes_mos')),
    'nh2': (2, 5, ('xas', 'xes')),
    'mno4': (29, 0, ('xas_mos', 'xas_1s')),
    'mno4d': (29, 0, ('xas_l_edge', 'xas_k_edge')),
}
Q = ' SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE + ELECTRIC QUADRUPOLE SPECTRUM'
SCALE = 1.e-11  # one unit of the last printed decimal of fosc(Q2)


def _rows(text, title):
    rows = {}
    table = text[text.index(title):].split('\n\n', 1)[0]
    if 'fosc(Q2)' not in table:
        raise ValueError('missing fosc(Q2) column')
    for row in table.splitlines():
        if '->' not in row:
            continue
        w = row.split()
        if float(w[3]) > 100.:
            i, f = int(w[0].split('-')[0]), int(w[2].split('-')[0])
            rows[i, f] = (int(round(1.e5*float(w[8]))), float(w[3]), float(w[9]))
    if not rows:
        raise ValueError('empty ORCA table')
    return rows


def _atomic(text, name):
    # Both atoms have a spherical 1s <-> 3d transition. E1 and M1
    # vanish, so the unweighted spin-free total gives more digits of E2.
    rows = [_rows(text, 'ABSORPTION'+Q+suffix) for suffix in ('', ' (Velocity)')]
    sf = [next(iter(row.values())) for row in rows]
    if any(abs(q*SCALE-total) > SCALE for row in rows for q, ev, total in row.values()):
        raise ValueError('non-E2 strength on spherical control')
    block = text[text.rindex('Eigenvectors:'):].split('Timings within')[0]
    # Retain just the singlet components on Ti(IV) or the doublet
    # components on Cu(II). Six decimals as in the QDPT output.
    states = []
    for line in block.splitlines():
        if line.strip().startswith('STATE'):
            k = int(line.split()[1].split(':')[0])
            if k != len(states):
                raise ValueError('unexpected QDPT state order')
            states.append([])
        if re.fullmatch(r'\s*[\d.]+ +[-\d.]+ +[-\d.]+ +: +\d+ +\d+ +[\d/]+ +[-\d/]+\s*', line):
            _, x, y, _, _, root, spin, ms = line.split()
            if spin == ('0' if name == 'ti4' else '1/2'):
                states[-1].append([int(root), int(ms.startswith('-')), float(x), float(y)])
    return dict(spin_free_ev=sf[0][1], spin_free_q2=[t[2] for t in sf], coefficients=states)


def projection(name, run):
    """An ORCA-only test using the spin-free strengths and printed SOC vectors."""
    data = run['atomic']
    coeff = np.zeros((len(data['coefficients']), 6, 2), complex)
    for n, state in enumerate(data['coefficients']):
        for j, m, x, y in state:
            coeff[n, j, m] = complex(x, y)
    error = []
    for i, f, q, v in run['q2']:
        if name == 'ti4':
            a = coeff[i, 0].conj() @ coeff[f, 1:].T
        else:
            a = coeff[i, :5].conj() @ coeff[f, 5]
        ratio = ((run['levels_cm'][f]-run['levels_cm'][i])*HARTREE2EV
                 / (HARTREE2WAVENUMBER*data['spin_free_ev']))
        fl, fv = data['spin_free_q2']
        full, partial = np.vdot(a, a).real, a.real @ a.real
        error.append([full*ratio**3*fl-q*SCALE, full*ratio*fv-v*SCALE,
                      partial*ratio*fv-v*SCALE])
    return dict(zip(('length', 'velocity', 'velocity_real_only'),
                    np.max(np.abs(error), axis=0).tolist()))


def _table(text, name, step):
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError('expected complete ORCA 7.0.0 output')
    s = text[text.rindex('Eigenvalues:     cm-1'):]
    levels = [float(x) for x in re.findall(r'^\s*\d+:\s+(\S+)\s+\S+\s+\S+\s*$', s, re.M)]
    origin = re.findall(r'Position of electric origin +\.\.\. +(-?[\d.]+) +(-?[\d.]+) +(-?[\d.]+)',
                        text)[-1]
    kind = '  EMISSION' if step.startswith('xes') else 'ABSORPTION'
    label = 'SOC CORRECTED '+kind+Q
    a, b = (_rows(text, label+suffix) for suffix in ('', ' (Velocity)'))
    if a.keys() != b.keys():
        raise ValueError('different transitions in the two gauges')
    atom = step.endswith('coeff')
    # Sparse output for large emission tables. Every printed zero
    # contributes as a zero in comparisons, including missing rows.
    rows = [[i, f, a[i, f][0], b[i, f][0]] for i, f in sorted(a)
            if atom or a[i, f][0] or b[i, f][0]]
    out = dict(levels_cm=levels, origin_bohr=list(map(float, origin)), nrows=len(a), q2=rows)
    if atom:
        out['atomic'] = _atomic(text, name)
    return out


def _map(e, products, x, y, gamma, width):
    """Unpolarized E1 map from the raw (or rank-one restored) path file."""
    i_ev, loss, g, w = [np.asarray(t)/HARTREE2EV for t in (x, y, gamma, width)]
    out = np.zeros((len(x), len(y)))
    for i, f, v, a in products:
        pole = (e[v]-e[i]-.5j*g)[:, None]-i_ev
        amp = np.einsum('vab,vx->xab', a, 1/pole)
        out += (abs(amp)**2).sum(axis=(1, 2))[:, None]*w/((e[f]-e[i]-loss)**2+.25*w*w)
    return out*((8*np.pi/9)*ALPHA**4*i_ev[:, None]*(i_ev[:, None]-loss)**3)


def _path_strength(e, products):
    """Sum degenerate intermediate amplitudes before squaring."""
    label = bench.level_index(e)
    finals = sorted({label[f] for _, f, _, _ in products})
    _, indices = np.unique(label[products[0][2]], return_inverse=True)
    out = np.zeros((len(finals), indices.max()+1))
    for _, f, _, a in products:
        terms = np.zeros((out.shape[1], 3, 3), dtype=complex)
        np.add.at(terms, indices, a)
        out[finals.index(label[f])] += (abs(terms)**2).sum(axis=(1, 2))
    return out


def _scattering(path, l_edge):
    e, raw = bench.read_rixs(path)
    repaired = [(i, f, v, bench.rank_one(a)) for i, f, v, a in raw]
    if l_edge:
        grid = (np.linspace(656., 676., 21), np.linspace(3., 8., 21), .4, .35)
    else:
        grid = (np.linspace(6529., 6539., 21), np.linspace(654., 677., 47), 1.15, .55)
    a = np.vstack([x for _, _, _, x in raw])
    b = np.vstack([x for _, _, _, x in repaired])
    # Rank one is a necessary condition on each outer product. Its
    # independent real xx value is a check on the reconstruction.
    return dict(incident_ev=grid[0].tolist(), loss_ev=grid[1].tolist(),
                gamma_ev=grid[2], fwhm_ev=grid[3],
                xx_repeated=float(abs(a[:, 0, 0].real-a[:, 0, 0].imag).max()),
                xx_real_error=float(abs((a[:, 0, 0]-b[:, 0, 0]).real).max()/abs(a).max()),
                singular_ratio=float(np.linalg.svd(b, compute_uv=False)[:, 1].max()/abs(b).max()),
                raw=_map(e, raw, *grid).tolist(),
                restored=_map(e, repaired, *grid).tolist(),
                path_strengths=_path_strength(e, repaired).tolist())


def collect(directory, names=CASES):
    """Read ORCA decks, the leading RHF/ROHF columns and printed transition tables."""
    cases = {}
    for name in names:
        start, _, steps = CASES[name]
        d = directory/name
        deck = (d/'scf.inp').read_text()
        basis = 'cc-pvdz' if name == 'nh2' else 'def2-svp'
        mo = bench.orbitals(bench.molecule(deck, basis), json.loads((d/'scf.json').read_text()))
        runs = {}
        for step in steps:
            run = _table((d/(step+'.out')).read_text(), name, step)
            run['input'] = (d/(step+'.inp')).read_text()
            if (name, step) in (('mno4', 'xas_mos'), ('mno4d', 'xas_l_edge')):
                run['rixs'] = _scattering(d/(step+'.inel.casscf.rixssoc'), name == 'mno4d')
            runs[step] = run
        cases[name] = dict(scf=deck, basis=basis, mo=mo[:, :start+5].round(13).tolist(), runs=runs)
    return cases


def manifold(name, case, step, *, backend='cpu'):
    start, n, _ = CASES[name]
    mol = bench.molecule(case['scf'], case['basis'])
    mf = scf.ROHF(mol) if mol.spin else scf.RHF(mol)
    mo = np.array(case['mo'])
    ionized = step.startswith('xes')
    if name == 'cu' and not ionized:
        roots = {.5: None}
    elif ionized or not mol.spin:
        roots = {0.: None, 1.: None}
    else:
        roots = {.5: None, 1.5: None}
    if step == 'xas_l_edge':
        core, donor = (2, 3, 4), (28,)
    else:
        core = (0,)
        donor = (2, 3, 4) if name.startswith('mno4') and step != 'xas_1s' else ()
    if '_rot' in step:
        for i, j, angle in ((start+1, start+2, 37.), (start, start+4, 24.)):
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            mo[:, [i, j]] = mo[:, [i, j]] @ np.array([[c, -s], [s, c]])
    return cx.states(mf, core, range(start, start+5), n, roots, mo_coeff=mo, ionized=ionized,
                     donor=donor, space='cas' if '_cas_' in step else 'ras', backend=backend)


def _compare_rixs(r, data):
    opts = {k: data[k] for k in ('incident_ev', 'loss_ev', 'gamma_ev', 'fwhm_ev')}
    e1 = cx.rixs(r, **opts)
    expected = e1['total']
    v, d = e1['intermediate'], r['dipoles']
    paths = [(0, f, v, np.einsum('av,bv->vab', d[:, f, v], d[:, v, 0])) for f in e1['final']]
    strength = _path_strength(r['energies'], paths)
    out = dict(n_intermediate=len(v), n_final=len(e1['final']),
               path_error=float(abs(strength-data['path_strengths']).max()/strength.max()))
    for key in ('raw', 'restored'):
        out[key+'_map_error'] = float(abs(expected-data[key]).max()/expected.max())
    for mode in ('integrated', 'fixed', 'powder'):
        if mode != 'integrated':
            opts.update(directions=([0., 0., 1.], [1., 0., 0.]),
                        polarization=([1., 0., 0.], None), powder=mode == 'powder')
        out[mode] = {k: float(cx.rixs(r, operators=op, **opts)['total'].max())
                     for k, op in (('E1', 'E1'), ('E2_E1', ('E2', 'E1')), ('E1_E2', ('E1', 'E2')),
                                   ('E2', 'E2'), ('electric', 'E1+E2'))}
    return out


def compare(name, case, step, *, backend='cpu'):
    """Compare unweighted Q2 columns between energy eigenspaces."""
    run = case['runs'][step]
    m = manifold(name, case, step, backend=backend)
    r = cx.couple(m, quadrupole=True, velocity=True, temperature=300., density='all',
                  origin=run['origin_bohr'], somf_device=backend)
    x = cx.emission(r) if step.startswith('xes') else r
    label = bench.level_index(np.array(run['levels_cm'])/HARTREE2WAVENUMBER)
    out = dict(lines=run['nrows'], levels=len(label),
               level_cm=float(abs(r['levels_cm']-run['levels_cm']).max()))
    if 'atomic' in run:
        out['projection'] = projection(name, run)
    select = x['energy_ev'] > 100.
    ni = len(set(row[0] for row in run['q2']))
    copper = name == 'cu' and x is r
    if copper:
        # The output covers two of six initial J=5/2 states. The sum over
        # the complete final pair is the same for each initial orientation.
        select &= label[x['initial']] == 0
    elif select.sum() != run['nrows']:
        raise ValueError(f'unexpected transition count for {name} {step}')
    for index, gauge in enumerate(('length', 'velocity')):
        key = 'f_quadrupole_'+gauge+'_unweighted'
        table = bench.by_level(label, ((i, f, q[index]*SCALE) for i, f, *q in run['q2']))
        have = bench.by_level(label, zip(x['initial'][select], x['final'][select], x[key][select]))
        if copper:
            have *= ni/(label == 0).sum()
        out[gauge] = dict(max_error=float(abs(have-table).max()), peak=float(have.max()),
                          sum=float(have.sum()), orca_sum=float(table.sum()))
    if 'rixs' in run:
        out['rixs'] = _compare_rixs(r, run['rixs'])
    return out


def _run(data, directory, orca):
    """Regenerate the decks in a fresh directory. Run each step in serial."""
    exe = orca.resolve()
    directory.mkdir(parents=True)
    for name, case in data.items():
        d = directory/name
        d.mkdir()
        for step in ('scf', *case['runs']):
            if step == 'scf':
                text = case['scf']
            else:
                text = case['runs'][step]['input']
                shutil.copyfile(d/'scf.gbw', d/(step+'.in.gbw'))
            (d/(step+'.inp')).write_text(text)
            with (d/(step+'.out')).open('w') as out:
                subprocess.run([exe, step+'.inp'], cwd=d, stdout=out, stderr=subprocess.STDOUT,
                               check=True)
            if step == 'scf':
                with (d/'convert.log').open('w') as log:
                    subprocess.run([exe.with_name('orca_2json'), 'scf.gbw'], cwd=d, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--run', type=Path, help='rerun ORCA in a new scratch directory')
    actions.add_argument('--collect', type=Path, help='read a complete ORCA scratch directory')
    parser.add_argument('--orca', type=Path, help='path to the ORCA 7.0.0 executable')
    parser.add_argument('--output', type=Path, help='write the collected reference data')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--case', choices=CASES, help='compare one case')
    args = parser.parse_args()
    data = json.loads(DATA.read_text())
    if args.case:
        data = {args.case: data[args.case]}
    if args.run:
        if not args.orca:
            parser.error('--run requires --orca')
        _run(data, args.run, args.orca)
    if args.run or args.collect:
        data = collect(args.run or args.collect, data)
    if args.output:
        args.output.write_text(json.dumps(data, separators=(',', ':'))+'\n')
    for name in data:
        for step in data[name]['runs']:
            result = compare(name, data[name], step, backend=args.backend)
            print(name, step, json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
