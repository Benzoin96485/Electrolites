"""Electrostatic picture-change derivatives for a one-electron ion and FeF3."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, lib, scf

from benchmarks import magnetic_pc as ref
from benchmarks import magnetic_pc_grad as spin
from benchmarks import magnetic_pc_sandhoefer as audit
from benchmarks.efg_hfc_grad import TightDIIS
from benchmarks.mossbauer_grad import _refine
from electrolites import efg_hfc, mossbauer
from electrolites._population import host
from electrolites.scalar_rel import scalar_relativistic


ARCHIVE = Path(__file__).parent / 'data/electric_pc_grad_orca7.json'
FE_COORDS = np.array([[.1, -.05, .2], [.25, .12, 1.96], [1.57, -.32, -.68],
                      [-1.49, .19, -.70]]) / lib.param.BOHR
FE_SYMBOLS = ('Fe', 'F', 'F', 'F')
FE_DIR = np.array([[.37, -.16, .21], [.12, -.08, -.35], [-.33, .19, -.11],
                   [.35, .22, .04]])
FE_STEP = .004
FE_SPIN = np.array([.25, -.6, 1.2])
FE_STEPS = (-4, -2, -1, 1, 2, 4)
FE_GRID = np.linspace(-12., 12., 241)
CASES = {'carbon': ('nr0', 'dkh11', 'dkh22', 'dkh22_gauss', 'x2c2', 'x2c2_gauss'),
         'iron': ('nr0', 'dkh11', 'dkh22', 'x2c2', 'dkh22_gauss')}


def deck(system, case, i):
    if system == 'carbon':
        raw = audit.diagnostic_input(case, 'base', displacement=i*spin.STEP*spin.AXIS)
        return raw.replace('aiso, adip, PPP=1000000', 'rho, fgrad')
    return molecular_deck(case, FE_SYMBOLS, FE_COORDS+i*FE_STEP*FE_DIR, 5, 'sto-3g')


def molecular_deck(case, symbols, coordinates, spin, basis):
    """Neutral all-electron UHF control with electric and magnetic probes on atom zero."""
    method, order, finite = ref._options(case)
    rel = method.upper() if method != 'nr' else ''
    lines = [f'! UHF {rel} NoRI NoCOSX ExtremeSCF Bohrs NoAutoStart NoSOSCF NoSym',
             '%scf', ' ConvCheckMode 0', ' TolE 1e-12', ' TolG 1e-11',
             ' TolX 1e-11', ' TolMaxP 1e-11', ' TolRMSP 1e-11',
             ' TolErr 1e-11', ' Thresh 1e-14', ' TCut 1e-15', ' MaxIter 300', 'end']
    if rel:
        lines += ['%rel', f' PictureChange {order}', f' FiniteNuc {str(finite).lower()}',
                  ' OneCenter false', 'end']
    lines += ['%basis']
    for symbol in dict.fromkeys(symbols):
        lines += [f' NewGTO {symbol}']
        for ell, *values in gto.basis.load(basis, symbol):
            data = np.asarray(values)
            for j in range(1, data.shape[1]):
                lines += [f'  {"SPDF"[ell]} {len(data)}']
                lines += [f'   {n+1} {v[0]} {v[j]}' for n, v in enumerate(data)]
        lines += [' end']
    if 'Fe' in symbols:
        lines += [' DelECP Fe']
    lines += ['end', f'* xyz 0 {spin+1}']
    for s, (x, y, z) in zip(symbols, coordinates, strict=True):
        lines += [f'{s} {x:.14f} {y:.14f} {z:.14f}']
    lines += ['*', '%eprnmr', f' Nuclei = all {symbols[0]} {{ rho, fgrad, aiso, adip, PPP=1000000 }}',
              'end', '']
    return '\n'.join(lines)


def _matrix(prop, key, block, charge):
    name = f'$SCF_{block}_Tensor\n'
    if prop.count(name) != 1:
        raise ValueError(f'expected one {block} tensor')
    fields, end, _ = prop.split(name)[1].partition('$End')
    if not end or fields.count(f'&{key} [&Type "ArrayOfDoubles", &Dim (3,3)]') != 1:
        raise ValueError(f'incomplete {block} tensor')
    for entry, value in (('numOfNucs', 1), ('NUC', 0), ('Elems?', charge),
                         ('Mult', 6 if charge == 26 else 2)):
        if not re.search(rf'&{entry} \[&Type "Integer"\]\s+{value}\s', fields):
            raise ValueError(f'unexpected {entry} for {block}')
    lines = fields.split(f'&{key} [')[1].splitlines()[3:6]
    raw = np.array([line.split()[1:] for line in lines], dtype=float)
    if (raw.shape != (3, 3) or not np.isfinite(raw).all()
            or not np.allclose(raw, raw.T, atol=2.e-9, rtol=0)):
        raise ValueError(f'invalid {block} tensor')
    return raw[np.triu_indices(3)]


def parse(path, expected, system):
    """Check the echoed deck and cross-check the two numerical output files."""
    text = path.with_suffix('.out').read_text()
    fields = path.with_suffix('.property.txt').read_text()
    inputs = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    energy = re.findall(r'FINAL SINGLE POINT ENERGY\s+([+-]?[0-9]+\.[0-9]+)', text)
    s2 = re.findall(r'Expectation value of <S\*\*2>\s+:\s+([0-9.]+)', text)
    rho = re.findall(r'RHO\(0\)=\s+([+-]?[0-9]+\.[0-9]+)', text)
    if (not inputs or inputs[:-1] != expected.splitlines()
            or inputs[-1].strip() != '****END OF INPUT****'
            or len(energy) != 1 or len(s2) != 1 or len(rho) != 1
            or 'Program Version 7.0.0 ' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or 'SCF CONVERGED AFTER' not in text or text.count(' Raw EFG matrix') != 1):
        raise ValueError(f'incomplete or mismatched {path}')
    charge = {'carbon': 6, 'iron': 26, 'phf': 15}[system]
    v = _matrix(fields, 'V', 'EFG', charge)
    printed = text.split(' Raw EFG matrix')[1].splitlines()[2:5]
    matrix = np.array([line.split() for line in printed], float)
    if not np.allclose(v, matrix[np.triu_indices(3)], atol=5.1e-8, rtol=0):
        raise ValueError(f'mismatched EFG output in {path}')
    row = [float(energy[0]), float(s2[0]), float(rho[0]), *v]
    if system in ('iron', 'phf'):
        if ('P=1000000.0000 MHz.au**3' not in text or text.count(' Total HFC matrix') != 1):
            raise ValueError(f'unexpected hyperfine prefactor at {path}')
        a = _matrix(fields, 'ARaw', 'A', charge)
        printed = text.split(' Total HFC matrix')[1].splitlines()[2:5]
        matrix = np.array([line.split() for line in printed], float)
        if not np.allclose(a, matrix[np.triu_indices(3)], atol=5.1e-5, rtol=0):
            raise ValueError(f'mismatched HFC output in {path}')
        row.extend(a/1.e6)
    return row


def _parameters(system):
    if system == 'carbon':
        return spin.AXIS, spin.STEP, spin.SHIFTS, spin.model
    return FE_DIR, FE_STEP, FE_STEPS, iron


def collect(work, orca, save):
    """Run ORCA or validate files from a completed run before archiving."""
    archive = dict(version='ORCA 7.0.0 UHF', columns=(
        'energy (Eh), <S^2>, rho0 (bohr^-3), V (a.u.), Fe only A / 1e6 (P=1e6 MHz bohr^3). '
        'Upper triangles xx xy xz yy yz zz.'))
    for system, cases in CASES.items():
        axis, step, shifts, _ = _parameters(system)
        data = dict(step=step, direction=axis.tolist())
        for case in cases:
            block = {}
            for i in shifts:
                path = work / f'{system}_{case}_{i:+d}' / 'calc.inp'
                expected = deck(system, case, i)
                if orca:
                    path.parent.mkdir(parents=True)
                    path.write_text(expected)
                    with path.with_suffix('.out').open('w') as f:
                        subprocess.run([str(orca.resolve()), path.name], cwd=path.parent,
                                       stdout=f, stderr=subprocess.STDOUT, check=True)
                if path.read_text() != expected:
                    raise ValueError(f'input mismatch for {path}')
                block[str(i)] = parse(path, expected, system)
            data[case] = block
            print('validated', system, case, flush=True)
        archive[system] = data
    save.write_text(json.dumps(archive, indent=2, allow_nan=False) + '\n')


def iron(case, h=0., dm=None, *, basis='sto-3g', prepare=None):
    """High-spin FeF3 at a fixed displacement in bohr."""
    return molecular_scf(case, FE_SYMBOLS, FE_COORDS+h*FE_DIR, 5, basis, dm=dm, prepare=prepare)


def molecular_scf(case, symbols, coordinates, spin, basis, *, dm=None, prepare=None):
    method, _, finite = ref._options(case)
    mol = gto.M(atom=list(zip(symbols, coordinates, strict=True)),
                basis=basis, unit='Bohr', spin=spin, charge=0, verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    mf = scalar_relativistic(scf.UHF(mol), method, light_speed=ref.C_ORCA)
    if prepare is not None:
        mf = prepare(mf)
    mf.chkfile = None
    mf.DIIS, mf.diis_space = TightDIIS, 16
    mf.max_cycle = 300
    mf.conv_tol = 1.e-12
    mf.conv_tol_grad = 2.e-11
    mf.direct_scf_tol = 1.e-15
    original = mf._eigh

    def eig(h, s, overwrite=False, x=None):
        return _refine(*original(h, s, overwrite=False, x=x), h, s)

    mf._eigh = eig
    mf.kernel(dm0=dm)
    del mf._eigh, mf.DIIS
    if not mf.converged:
        raise RuntimeError(f'{case} UHF on {symbols} did not converge')
    return mf


def standard(mf):
    """An artificial affine transformation only for testing a chain rule."""
    return mossbauer.Calibration(-.41, .2, efg_hfc.efg(mf, [0])[0]['rho0'],
                                 mossbauer.protocol(mf, 'model'),
                                 'derivative control', 'no experimental interpretation')


def spectrum(mf, options, gradient=False):
    """Static 57Fe spectrum or its slope for a fixed spin expectation."""
    profile = dict(temperature=8., direction=[4./9, 8./9, -1./9])
    width = dict(fwhm_mm_s=.25, gaussian_fwhm_mm_s=.13)
    if gradient:
        row, = mossbauer.gradients(mf, directions=FE_DIR, tol=1.e-11, **options)
        v = mossbauer.spectrum_gradient(row, FE_GRID, **profile, **width)['derivative'][0]
        return dict(efg=row['dV'][0], rho=row['drho0'][0],
                    shift=row['d_isomer_shift_mm_s'][0], splitting=row['d_dEQ_mm_s'][0],
                    field=row['d_field_t'][0], profile=v)
    row, = mossbauer.analyze(mf, **options)
    lines = mossbauer.lines(row, **profile)
    return dict(efg=row['V'], rho=row['rho0'], shift=row['isomer_shift_mm_s'],
                splitting=row['dEQ_mm_s'], field=row['field_t'],
                profile=mossbauer.spectrum(lines, FE_GRID, **width))


def _occupied_overlap(x, y):
    s = gto.intor_cross('int1e_ovlp', x.mol, y.mol)

    def occupied(mf):
        occ = np.atleast_2d(host(mf.mo_occ))
        coeff = host(mf.mo_coeff).reshape(len(occ), mf.mol.nao, -1)
        return [c[:, o > 0] for c, o in zip(coeff, occ)]

    return min(np.linalg.svd(cx.T @ s @ cy, compute_uv=False)[-1]
               for cx, cy in zip(occupied(x), occupied(y)) if cx.shape[1])


def slopes(case, *, gpu=False, basis='sto-3g', h=.002, prepare=None):
    refmf = iron(case, basis=basis, prepare=prepare)
    opts = dict(spin=FE_SPIN, geometry='model', calibration=standard(refmf))
    analytic = spectrum(refmf.to_gpu() if gpu else refmf, opts, gradient=True)
    if gpu:
        cpu = spectrum(refmf, opts, gradient=True)
        delta = {k: float(np.max(abs(analytic[k]-v))) for k, v in cpu.items()}
        print(case, basis, 'GPU vs CPU', json.dumps(delta), flush=True)
    values = {}
    scores = []
    for i in FE_STEPS:
        x = iron(case, i*h, refmf.make_rdm1(), basis=basis, prepare=prepare)
        scores.append(_occupied_overlap(refmf, x))
        if scores[-1] < .95:
            raise ValueError(f'check the occupied space for {case} at {i*h} bohr')
        values[i] = spectrum(x, opts)
    print(case, basis, 'minimum occupied overlap', min(scores), flush=True)
    rows = []
    for k, estimate in _estimates(values, h, (2, 1)).items():
        diff = {key: float(np.max(abs(estimate[key]-g))) for key, g in analytic.items()}
        rows.append(diff)
        print(case, basis, 'GPU' if gpu else 'CPU', k*h, json.dumps(diff), flush=True)
    return rows


def _estimates(values, step, keys):
    estimates = {k: {name: spin._five({i: row[name] for i, row in values.items()},
                                      k, step)
                     for name in next(iter(values.values()))} for k in keys}
    estimates[0] = {name: (16*v-estimates[2][name])/15 for name, v in estimates[1].items()}
    return estimates


def compare(system, case, rows, *, gpu=False):
    """Hold the SCF branch fixed and compare displacements against ORCA."""
    axis, step, shifts, model = _parameters(system)
    if set(rows) != set(map(str, shifts)):
        raise ValueError(f'unexpected displacement grid for {system} {case}')
    values = np.stack([rows[str(i)] for i in shifts])
    size = 9 if system == 'carbon' else 15
    if values.shape != (len(shifts), size) or not np.isfinite(values).all():
        raise ValueError(f'invalid {system} {case} data')
    refmf = model(case)
    mf = refmf.to_gpu() if gpu else refmf
    row, = efg_hfc.gradients(mf, [0], directions=axis, tol=1.e-11)
    tri = np.triu_indices(3)
    analytic = np.r_[row['drho0'][0], row['dV'][0][tri]]
    if system == 'iron':
        # ORCA multiplies by the specified prefactor divided by 2S.
        a = row['dA'][0] / (row['prefactor'] * mf.mol.spin)
        analytic = np.r_[analytic, (.5*(a+a.T))[tri]]
    energies, spins, statics, mirrored = [], [], [], {}
    for i in shifts:
        x = (model(case, i*step) if system == 'carbon'
             else model(case, i*step, refmf.make_rdm1()))
        energies.append(x.e_tot)
        spins.append(x.spin_square()[0])
        v, = efg_hfc.efg(x, [0])
        statics.append(np.r_[v['rho0'], v['V'][tri]])
        if system == 'iron':
            method, order, _ = ref._options(case)
            da, db = x.make_rdm1()
            direct, reverse, _ = audit.tensors(x.with_x2c, order, da-db)
            # Diagnostic only. Use exactly the selection inferred on HeH3.
            mirrored[i] = audit.mirrored(direct, reverse, method)[tri] / x.mol.spin
    records = {i: dict(orca=v[2:]) for i, v in zip(shifts, values)}
    if mirrored:
        for i in shifts:
            records[i].update(mirror=mirrored[i])
    keys = (4, 2, 1) if system == 'carbon' else (2, 1)
    summary = dict(energy=max(abs(energies-values[:, 0])),
                   spin=max(abs(spins-values[:, 1])),
                   static_rho=max(abs(np.array(statics)[:, 0]-values[:, 2])),
                   static_v=np.max(abs(np.array(statics)[:, 1:]-values[:, 3:9])))
    results = []
    if summary['energy'] > 1.e-7 or summary['spin'] > 1.e-5:
        raise ValueError(f'check the displaced SCF solutions for {system} {case}')
    for k, record in _estimates(records, step, keys).items():
        slope = record['orca']
        error = analytic - slope
        diff = dict(step=k*step, rho=abs(error[0]), v=max(abs(error[1:7])))
        if system == 'iron':
            iso = np.mean(error[[7, 10, 12]])
            err = error[7:].copy()
            err[[0, 3, 5]] -= iso
            diff.update(iso=abs(iso), sd=max(abs(err)),
                        mirror=max(abs(record['mirror']-slope[7:])))
        results.append(dict(summary, **diff))
    return results


def replay(path=ARCHIVE, *, gpu=False):
    archive = json.loads(path.read_text())
    if archive.get('version') != 'ORCA 7.0.0 UHF':
        raise ValueError('unexpected reference version')
    for system, cases in CASES.items():
        data = archive[system]
        axis, step = _parameters(system)[:2]
        if data['step'] != step or not np.array_equal(axis, data['direction']):
            raise ValueError(f'incompatible displacements for {system}')
        for case in cases:
            series = compare(system, case, data[case], gpu=gpu)
            print(system, case, *(' '.join(f'{k}={v:.5g}' for k, v in s.items())
                                  for s in series), sep='\n', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, help='collect calc.out and calc.property.txt from this tree')
    parser.add_argument('--orca', type=Path, help='run this executable in a new work tree')
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='archive to read or write')
    parser.add_argument('--gpu', action='store_true', help='run analytic responses on device')
    parser.add_argument('--spectra', action='store_true', help='also recompute all FeF3 spectrum slopes')
    parser.add_argument('--basis', default='sto-3g', help='basis for --spectra only')
    parser.add_argument('--step', type=float, default=.002, help='finer --spectra step in bohr')
    parser.add_argument('--case', choices=CASES['iron'], help='limit --spectra to one method')
    parser.add_argument('--spectra-only', action='store_true', help='skip ORCA comparison')
    opts = parser.parse_args()
    if opts.orca and not opts.work:
        parser.error('--orca requires --work')
    if opts.spectra_only and opts.work:
        parser.error('--spectra-only does not use --work')
    if not np.isfinite(opts.step) or opts.step <= 0:
        parser.error('--step must be finite and positive')
    if opts.work:
        collect(opts.work, opts.orca, opts.archive)
    if not opts.spectra_only:
        replay(opts.archive, gpu=opts.gpu)
    if opts.spectra or opts.spectra_only:
        for case in ((opts.case,) if opts.case else CASES['iron']):
            slopes(case, gpu=opts.gpu, basis=opts.basis, h=opts.step)


if __name__ == '__main__':
    main()
