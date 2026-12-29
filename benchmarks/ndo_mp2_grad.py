"""Replay NDO-family MP2 energies, derivative checks and ORCA controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from benchmarks._ndo_mp2_archive import ARCHIVE, MODELS, MOLECULES, OFFSETS, decks, references
from benchmarks.ndo import reference, save
from electrolites._population import host
from electrolites.znddo import ZNDDO


def model(deck, backend='cpu'):
    method = re.search(r'%method Method (\w+)', deck)[1]
    if method.startswith('ZNDDO'):
        base = reference(deck.replace(method, 'ZINDO_1'))
        match = re.search(r'P\[1,0\] ([-.\d]+)', deck)
        params = {'H': {'us': float(match[1])}} if match else None
        mf = ZNDDO(base.mol, method, backend=backend, parameters=params)
    else:
        mf = reference(deck, backend)
    mf.conv_tol_grad, mf.conv_tol, mf.max_cycle = 1.e-12, 1.e-13, 350
    return mf


def _overlap(mf, other, frozen, nvir):
    """Least singular value for each corresponding occupied and active space."""
    a = host(mf.mo_coeff).reshape(-1, mf.nao, mf.nao)
    b = host(other.mo_coeff).reshape(a.shape)
    least = 1.
    for s, n in enumerate(mf._occupied):
        lo = frozen[s] if isinstance(frozen, tuple) else frozen
        nv = nvir[s] if isinstance(nvir, tuple) else nvir
        for sub in (slice(n), slice(lo, n), slice(n, n+nv if nv else None)):
            left = a[s, :, sub]
            if left.size:
                sv = np.linalg.svd(left.T @ b[s, :, sub], compute_uv=False)
                least = min(least, sv[-1])
    return least


def native_difference(mf, *, frozen=0, nvir=None, step=.00035, direction=None):
    """Fourth-order total and correlation derivatives of reoptimized MP2."""
    xyz = mf.mol.atom_coords()
    if direction is None:
        direction = np.random.default_rng(852).standard_normal(xyz.shape)
        direction /= np.linalg.norm(direction)
    values = []
    for i in (-2, -1, 1, 2):
        mol = mf.mol.set_geom_(xyz+i*step*direction, unit='bohr', inplace=False)
        trial = mf.copy().reset(mol)
        trial.kernel(mf.make_rdm1(), mom=True)
        if _overlap(mf, trial, frozen, nvir) < .99:
            raise ValueError('displaced orbitals changed valence or correlation spaces')
        result = trial.mp2(frozen=frozen, nvir=nvir)
        values.append([result.e_tot, result.e_corr])
    deriv = np.array([1., -8., 8., -1.]) @ values/(12*step)
    return direction, deriv[0], deriv[1]


def orca_difference(rows, prefix):
    """Second- and fourth-order slopes for total and correlation energies."""
    a = [rows[f'{prefix}_{i}'] for i in OFFSETS]
    energies = np.array([[x['total'], x['total']-x['scf']] for x in a])
    return (energies[2]-energies[1])/.002, np.array([1., -8., 8., -1.]) @ energies/.012


def _validate(rows):
    inputs = {k: deck for _, k, deck in decks()}
    if len(inputs) != 459 or rows.keys() != inputs.keys():
        raise ValueError('unexpected MP2 reference set')
    for key, row in rows.items():
        if key.startswith(('orig_', 'lowon_', 'mulliken_')):
            if row.get('failure') != 'LEANSCF / matrix calc.SP12.tmp':
                raise ValueError(f'{key}: MP2 printing failure changed, review the control')
        elif key.startswith(('window_ZINDO_', 'window_ZNDDO_')):
            if row.get('failure') != 'MP2 / no virtual orbitals to correlate electrons':
                raise ValueError(f'{key}: unexpected virtual cutoff behavior')
        elif not abs(row['scf']+row['mp2']-row['total']) < 5.1e-10:
            raise ValueError(f'{key}: inconsistent energy components')
    return inputs


def replay(rows, backend='cpu', *, native=False, auxiliary=False, verbose=False):
    inputs = _validate(rows)
    errors = defaultdict(list)

    def report(label, key, value):
        error = float(abs(value))
        if not np.isfinite(error):
            raise ValueError(f'nonfinite {key} {label}')
        errors[label].append((error, key))
        if verbose:
            print(f'{key:28s} {label:29s} {value: .12g}')

    def gradients(key, mf, kw):
        result = mf.mp2_gradient(**kw)
        direct = mf.mp2(**kw)
        for field in ('e_corr_os', 'e_corr_ss'):
            report('MO transform '+field, key, getattr(result, field)-getattr(direct, field))
        alt = mf.mp2_gradient(solver='davidson', **kw)
        report('iterative gradient', key, np.max(abs(result.gradient-alt.gradient)))
        report('iterative density', key, np.max(abs(result.density_correction-alt.density_correction)))
        if native:
            q, total, corr = native_difference(mf, **kw)
            report('native total FD4', key, np.sum(q*result.gradient)-total)
            report('native correlation FD4', key, np.sum(q*result.correlation_gradient)-corr)
        return result

    def compare(key, group, result, row):
        report(group+' total', key, result.e_tot-row['total'])
        report(group+' correlation', key, result.e_corr-(row['total']-row['scf']))
        if 'aa_bb_ab' in row:
            aa, bb, ab = row['aa_bb_ab']
            report(group+' OS', key, result.e_corr_os-ab)
            report(group+' SS', key, result.e_corr_ss-(aa+bb))

    def displaced(key, group, result, prefix, coord):
        two, four = orca_difference(rows, prefix)
        report(group+' FD2', key, result.gradient[coord]-two[0])
        report(group+' FD4', key, result.gradient[coord]-four[0])
        report(group+' correlation FD4', key, result.correlation_gradient[coord]-four[1])
        return four[0]

    if auxiliary:
        from benchmarks._ndo_mp2_proxy import conventional, h2_shift, proxy
        if backend != 'cpu':
            raise ValueError('the independent PySCF auxiliary control requires --backend cpu')

    for key in sorted(k for k in inputs if k.startswith('low_')):
        ref = model(inputs[key], backend).run()
        label = 'minimal' if key.startswith('low_mpc') else 'extended'
        compare(key, label, ref.mp2(), rows[key])
    for m in MODELS:
        for s in MOLECULES:
            key = f'{m}_{s}'
            coord = (1, 2 if s == 'h2' else 0)
            mf = model(inputs['sp_'+key], backend).run()
            result = gradients(key, mf, {})
            center = rows['sp_'+key]
            aux = rows['aux_'+key]
            direct = rows['engrad_'+(s if m == 'AM1' else key)]
            compare(key, 'full', result, center)
            slope = displaced(key, 'full', result, 'disp_'+key, coord)
            old = direct['gradient'][3+coord[1]]
            tight = aux['gradient'][3+coord[1]]
            report('EnGrad - ORCA FD4', key, old-slope)
            report('tight EnGrad - ORCA FD4', key, tight-slope)
            report('tight - default EnGrad', key, tight-old)
            report('EnGrad - SP energy', key, direct['total']-center['total'])
            report('tight - SP energy', key, aux['total']-center['total'])
            if auxiliary:
                report('PySCF total', key, conventional(mf, aux['basis'])-result.e_tot)
                for i, axis in np.ndindex(result.gradient.shape):
                    slope = proxy(mf, aux['basis'], (i, axis))
                    report('auxiliary - tight EnGrad', f'{key}_{i}_{axis}',
                           slope-aux['gradient'][3*i+axis])
                if key == 'AM1_water':
                    all_z = proxy(mf, aux['basis'], coord, all_electron=True)
                    report('full Z - tight EnGrad', key, all_z-tight)
            selected = {}
            if s != 'h2':
                spaces = [(1, None), (0, 1), (1, 1)]
                if mf.unrestricted:
                    spaces.append(((1, 0), (1, 2)))
                    if 'sync_'+key+'_0' in rows:
                        spaces.insert(-1, (1, (1, 2)))
                for frozen, nv in spaces:
                    options = dict(frozen=frozen, nvir=nv)
                    name = f'{key}_{frozen}_{nv}'
                    selected[frozen, nv] = gradients(name, mf, options)
                if auxiliary:
                    alt = conventional(mf, aux['basis'], **options)
                    report('PySCF window', key, alt-mf.mp2(**options).e_tot)
            if m == 'AM1':
                for control in ('mini', 'nopop', 'incore', 'win'):
                    report('print and MP2 controls', key,
                           rows[control+'_'+s]['total']-center['total'])
            if 'bare_'+key in rows:
                report('bare EWin - full', key, rows['bare_'+key]['total']-center['total'])
                if m == 'AM1':
                    report('FC_EWIN repeat', key,
                           rows['window_'+key]['total']-rows['sync_'+key+'_0']['total'])
            for label in ('sync', 'asym'):
                name = label+'_'+key
                if name+'_0' not in rows:
                    continue
                frozen = (1, 0) if label == 'asym' else 1
                nv = (1, 2) if mf.unrestricted else 1
                value = selected[frozen, nv]
                compare(name, 'FC_EWIN', value, rows[name+'_0'])
                displaced(name, 'FC_EWIN', value, name, coord)

    for m in ('CNDO_2', 'ZNDDO_1'):
        values = []
        for tag in ('U1', 'U2'):
            key = f'{tag}_{m}_h2'
            mf = model(inputs[key], backend).run()
            result = gradients(key, mf, {})
            obs = rows[key]
            numeric = (rows[key+'_1']['total']-rows[key+'_-1']['total'])/.0002
            report('on-site U FD2', key, result.gradient[1, 2]-numeric)
            report('on-site U energy', key, result.e_tot-obs['total'])
            values.append([result.gradient[1, 2], numeric, obs['gradient'][5], mf._atoms[0].u[0]])
        native_shift, numeric_shift, printed, du = np.subtract(values[1], values[0])
        report('on-site U exact change', m, native_shift)
        report('on-site U FD change', m, numeric_shift)
        report('on-site U printed change', m, printed)
        if auxiliary:
            report('on-site U metric - printed', m, h2_shift(mf, obs['basis'], du)-printed)
    for label, results in errors.items():
        peak, key = max(results)
        low = min(results)[0]
        print(f'{label:29s} {len(results):3d} min {low:.3e} max {peak:.3e}  {key}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--native', action='store_true', help='four-point reoptimized derivatives')
    parser.add_argument('--auxiliary', action='store_true', help='independent PySCF controls')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if args.inputs:
        references(args.inputs, write=True)
    elif args.extract:
        if args.output is None or args.output.exists():
            parser.error('provide a fresh --output path to preserve previous results')
        data = references(args.extract)
        _validate(data)
        save(args.output, data)
    else:
        replay(json.loads(args.archive.read_text()), args.backend, native=args.native,
               auxiliary=args.auxiliary, verbose=args.verbose)


if __name__ == '__main__':
    main()
