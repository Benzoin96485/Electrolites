"""Reproduce the ORCA 7 two-mode xTB calculation from printed observables.

See docs/M3_NEARIR_XTB.md for the commands. Only the benchmark uses
rounded dipoles, one diagonal of a mode pair and a partner omission test.
"""
import argparse
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data import nist

from benchmarks.vpt2 import DATA, molecule
from benchmarks.vpt2_zpe import _read_job
from electrolites import anharmonic as an

ARCHIVE = DATA.with_name('nearir_xtb_orca7.json')
MASS = {'h2o': [15.999, 1.008, 1.008], 'h2co': [12.011, 15.999, 1.008, 1.008]}
STEPS = (.5, .25, .15, .1, .05, .025)
TRACKED = (.5, .1, .025)
_BOTH = (-550, 100, 201, 300, 401, 420, 438, 438.94, 438.948, 438.95, 438.96,
         439, 440, 449, 450, 451, 475, 499, 501, 600)
GAPS = {1150: sorted(_BOTH+(229, 231)),
        1750: sorted(_BOTH+(-500, 199, 250, 349, 351, 399, 700))}


def decks():
    """Ground state inputs at the stored RHF minima, serial execution."""
    data = json.loads(DATA.read_text())['cases']
    for case in MASS:
        row = data[case]
        mol = molecule(row)
        xyz = '\n'.join(mol.atom_symbol(i)+' '+' '.join(f'{c:.14f}' for c in x)
                        for i, x in enumerate(mol.atom_coords(unit='Angstrom')))
        start = f"! RHF {row['basis']} NORI ExtremeSCF NoAutoStart AnFreq NEARIR\n"
        geom = f'%scf MaxIter 220 end\n* xyz 0 1\n{xyz}\n*\n'
        yield case+'-default', start+geom
        yield case+'-true', start+'%freq\n XTBVPT2 True\nend\n'+geom
        for h in STEPS:
            yield f'{case}-{h}', start+f'%freq\n Delq {h}\nend\n'+geom
            if h in (.1, .5):
                yield f'{case}-rhf-{h}', start+f'%freq\n XTBVPT2 False\n Delq {h}\nend\n'+geom


def probes(root):
    """Shift only two eigenvalues of a fixed water Hessian for a diagnostic.

    Keep the modes, equilibrium geometry and polar tensor unchanged.
    The assignments below are synthetic tests of a frequency cutoff.
    """
    src = (root/'raw/h2o-default/calc.hess').read_text().splitlines()

    def matrix(field):
        i = src.index('$'+field)
        return np.hstack([np.array([row.split()[1:] for row in src[i+3+10*j:i+12+10*j]], float)
                          for j in range(2)])

    h = matrix('hessian')
    m = np.repeat(MASS['h2o'], 3)*nist.AMU2AU
    v = matrix('normal_modes')[:, 6:]*np.sqrt(m[:, None])
    v /= np.linalg.norm(v, axis=0)
    start = src.index('$vibrational_frequencies')+8
    old = np.array([float(line.split()[-1]) for line in src[start:start+3]])
    deck = dict(decks())['h2o-default'].replace(
        'AnFreq NEARIR', 'NEARIR PRINTTHERMOCHEM\n%geom InHessName "probe.hess" end')
    for w0, gaps in GAPS.items():
        for gap in gaps:
            w = np.array([w0, 2*w0-gap, old[2]])
            delta = v @ np.diag((w**2-old**2)/an.CM**2) @ v.T
            shifted = h+np.sqrt(m[:, None]*m[None, :])*delta
            lines = src[:src.index('$ir_spectrum')]
            for i in range(3):
                lines[start+i] = f'    {6+i}    {w[i]:.13f}'
            for block in (0, 1):
                for j in range(9):
                    values = ''.join(f'{x:19.10E}' for x in shifted[j, 5*block:5*block+5])
                    lines[src.index('$hessian')+3+10*block+j] = f'    {j}'+values
            yield f'probe-{w0}-{gap}', deck, '\n'.join(lines+['$end', '']), w0, gap


def run(root, orca, xtb):
    """Run serial ORCA jobs, preserving the text output for selected displacements."""
    capture = root/'logx'
    capture.mkdir()
    wrapper = root/'report-xtb'
    wrapper.write_text(r"""#!/bin/bash
set -eu
tmp=$(mktemp -d "$NEARIR_LOG/$(basename "$PWD").XXXXX")
printf '%q ' "$@" > "$tmp/args"
for f in "$@"; do
    if [[ $f == *_XTB.xyz ]]; then cp -- "$f" "$tmp"; fi
done
"$NEARIR_EXE" "$@" > "$tmp/out"
cat "$tmp/out"
for f in *.properties.out; do
    if [[ -f "$f" ]]; then cp -- "$f" "$tmp"; fi
done
""")
    wrapper.chmod(0o700)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.pop('XTBEXE', None)
    tracked = dict(env, XTBEXE=str(wrapper), NEARIR_EXE=str(xtb), NEARIR_LOG=str(capture))

    def job(folder, deck, settings):
        (folder/'calc.inp').write_text(deck)
        with (folder/'calc.out').open('w') as log:
            subprocess.run([orca, 'calc.inp'], cwd=folder, env=settings, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        _read_job(folder, deck)

    for name, deck in decks():
        folder = root/'raw'/name
        folder.mkdir(parents=True)
        log = name.split('-')[1] in {str(h) for h in TRACKED}
        job(folder, deck, tracked if log else env)
    # Independently obtain eight-place atomic-unit dipoles for the same
    # xyz files. ORCA has already completed using the original text.
    for xyz in sorted(capture.glob('*/calc_D*_XTB.xyz')):
        with (xyz.parent/'full.txt').open('w') as output:
            subprocess.run([xtb, xyz.name, '--grad', '-c', '0', '-u', '0', '-P', '1',
                            '--acc', '.01', '--json'], cwd=xyz.parent, env=env,
                           stdout=output, stderr=subprocess.STDOUT, check=True)
    for name, deck, hess, _, _ in probes(root):
        folder = root/'window'/name
        folder.mkdir(parents=True)
        (folder/'probe.hess').write_text(hess)
        job(folder, deck, env)


def samples(folder, tag, m):
    """Extract integer displacements from the externally supplied coordinates."""
    readings = {}
    for prop in sorted(folder.glob(tag+'.*/calc_D*.properties.out')):
        i = int(re.search(r'_D(\d+)', prop.name)[1])
        if i in readings:
            raise ValueError('duplicate output')
        step = prop.parent
        xyz = np.loadtxt(next(step.glob('*_XTB.xyz')), skiprows=2, usecols=(1, 2, 3))
        full = json.loads((step/'xtbout.json').read_text())
        if (full['method'] != 'GFN2-xTB' or not full['xtb version'].startswith('6.8.0')
                or '--acc 0.010000' not in (step/'args').read_text()):
            raise ValueError('expected GFN2-xTB 6.8.0 at accuracy 0.01')
        text = prop.read_text()
        mu = np.fromstring(re.search(r'full:(.*)', text)[1], sep=' ')[:3]
        e = float(re.search(r'TOTAL ENERGY\s+([\d.-]+)', text)[1])
        np.testing.assert_allclose(e, full['total energy'], atol=6.e-9, rtol=0.)
        more = np.array(full['dipole / a.u.'])
        np.testing.assert_allclose(mu, more, atol=.00050001, rtol=0.)
        readings[i] = xyz.ravel(), np.r_[e, mu, more]
    if set(readings) != set(range(1+3*m+2*m*m)):
        raise ValueError('incomplete set of displacements')
    coords = np.array([readings[i][0] for i in range(len(readings))])
    v = coords[1:1+2*m:2]-coords[0]
    q = (coords-coords[0]) @ np.linalg.pinv(v)
    np.testing.assert_allclose(q, np.rint(q), atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(coords, coords[0]+np.rint(q) @ v, atol=1.e-9, rtol=0.)
    unique = {}
    for i, row in enumerate(np.rint(q).astype(int)):
        key = tuple(row.tolist())
        if key in unique:
            np.testing.assert_allclose(readings[i][1], unique[key], atol=1.e-8, rtol=0.)
        unique[key] = readings[i][1]
    return dict(center_A=coords[0].tolist(), axis_A=v.tolist(), points=[
        [list(key)]+x.tolist() for key, x in unique.items()])


def spectrum(text, m):
    """Native signed moments, energies in cm^-1 and intensities in km/mol."""
    pattern = r'^\s*(\d+)\+\s*(\d+):\s+([\d.]+)\s+[\d.]+\s+([\d.]+)[^\n(]*\(([^)]+)\)'
    rows = [(int(i)-6, int(j)-6, float(nu), float(intensity), *map(float, mu.split()))
            for i, j, nu, intensity, mu in re.findall(pattern, text, re.M)]
    if [r[:2] for r in rows] != list(combinations_with_replacement(range(m), 2)):
        raise ValueError('missing or reordered bands')
    return [list(row[2:]) for row in rows]


def extract(root):
    result = dict(source='ORCA 7.0.0 and xtb 6.8.0, generated by benchmarks.nearir_xtb_orca. '
                         'Bands in i<=j order: cm^-1, km/mol and Tx Ty Tz (e bohr). '
                         'Points: q/h vector, energy in Eh, text then JSON dipole (e bohr). '
                         'Probe: w0 and 2w0-w1 (cm^-1), overtone Tz (e bohr).',
                  runs={}, inputs={}, probes=[])
    for tag, deck in decks():
        name, setting = tag.split('-')[:2]
        m = 3*len(MASS[name])-6
        folder = root/'raw'/tag
        text = _read_job(folder, deck)
        step = float(re.search(r'combination bands \(delq ([\d.]+)\)', text)[1])
        if step != (.5 if setting in ('default', 'true') else float(tag.split('-')[-1])):
            raise ValueError('inconsistent Delq')
        result['runs'][tag] = spectrum(text, m)
        if setting in {str(h) for h in TRACKED}:
            data = samples(root/'logx', tag, m)
            hess = (folder/'calc.hess').read_text().splitlines()
            k = hess.index('$vibrational_frequencies')+8
            data['omega_cm'] = [float(line.split()[-1]) for line in hess[k:k+m]]
            k = hess.index('$dipole_derivatives')+2
            p = np.array([s.split() for s in hess[k:k+m+6]], float)
            data['mu1'] = (np.array(data['axis_A']) @ p/(step*nist.BOHR)).tolist()
            result['inputs'][tag] = data
    for name, deck, hess, w0, gap in probes(root):
        folder = root/'window'/name
        text = _read_job(folder, deck)
        if ('Retrieving Hessian from file' not in text
                or (folder/'probe.hess').read_text() != hess):
            raise ValueError('expected read Hessian')
        first, mixed = spectrum(text, 3)[:2]
        if abs(first[0]-2*w0) > .01 or abs(mixed[0]-(3*w0-gap)) > .01:
            raise ValueError('probe frequency mismatch')
        result['probes'].append([w0, gap, first[-1]])
    return result


def replay(data, h, *, more=False, corners=False, screen=True):
    """Recompute the observed driver convention independently of an.nearir.

    The .002 Eh switch is a hypothesis from synthetic external Hessians.
    Its signed denominator and threshold have no effect on production.
    """
    w = np.array(data['omega_cm'])/an.CM
    p = np.array(data['mu1'])
    m = len(w)
    points = {tuple(q): np.r_[e, values[3:] if more else values[:3]]
              for q, e, *values in data['points']}

    def value(q):
        return points[tuple(q)]

    axes = np.eye(m, dtype=int)
    eq = value(axes[0]*0)
    d2 = np.empty((m, m, 3))
    f = np.empty((m, m))
    for i, a in enumerate(axes):
        for j, b in enumerate(axes):
            # Standard central differences for phi_ijj using the energy.
            odd = value(a+b)+value(a-b)-value(-a+b)-value(-a-b)
            f[i, j] = (odd[0]-2*(value(a)-value(-a))[0])/(2*h**3)
            if i == j:
                # Five points for diagonal dipole Hessians.
                change = 16*(value(a)+value(-a))-value(2*a)-value(-2*a)-30*eq
                d2[i, i] = change[1:]/(12*h**2)
            elif corners:
                change = value(a+b)+value(-a-b)-value(a-b)-value(-a+b)
                d2[i, j] = change[1:]/(4*h**2)
            else:
                # Only the i+j diagonal, minus the two single-axis terms.
                change = (value(a+b)+value(-a-b)-value(a)-value(-a)
                          -value(b)-value(-b)+2*eq)
                d2[i, j] = change[1:]/(2*h**2)
    out = []
    for i, j in combinations_with_replacement(range(m), 2):
        nu = w[i]+w[j]
        electric = .5*d2[i, j]
        mechanical = np.zeros(3)
        for k in range(m):
            if i == j:
                if screen and k != i and nu-w[k] < .002:
                    continue
                force = f[k, i]
            elif k == i:
                force = f[j, i]
            elif k == j:
                force = f[i, j]
            else:
                continue
            mechanical += .5*force*p[k]*w[k]/(nu**2-w[k]**2)
        out.append((electric+mechanical)/(np.sqrt(2.) if i == j else 1.))
    return np.array(out)


def verify(data):
    """Check the explicit and default runs and every printed moment component."""
    rows = data['runs']
    assert set(rows) == {tag for tag, _ in decks()}
    # Independent unit and column check. Account for rounding of all
    # three components, frequency and intensity in the printed spectra.
    for bands in rows.values():
        nu, intensity, *mu = np.array(bands).T
        mu = abs(np.array(mu).T)
        low = an._intensity((nu-.005)/an.CM, np.maximum(mu-.5e-6, 0.))
        high = an._intensity((nu+.005)/an.CM, mu+.5e-6)
        assert np.all(low <= intensity+.005) and np.all(high >= intensity-.005)
    for case in MASS:
        for setting in ('true', '0.5'):
            np.testing.assert_array_equal(rows[case+'-default'], rows[case+'-'+setting])
        m = 3*len(MASS[case])-6
        pairs = list(combinations_with_replacement(range(m), 2))
        line = pairs.index((0, 2) if case == 'h2o' else (4, 5))
        for h in TRACKED:
            tag = f'{case}-{h}'
            inputs = data['inputs'][tag]
            native = np.array(rows[tag])[:, -3:]
            calc = replay(inputs, h)
            more = replay(inputs, h, more=True)
            centered = replay(inputs, h, more=True, corners=True)
            rounded = replay(inputs, h, corners=True)
            error = abs(calc-native).max()
            full = abs(replay(inputs, h, screen=False)-native).max()
            print(f'{tag}  max |ΔT| {error:.3g}, without diagnostic screen {full:.3g}')
            if h == min(STEPS):
                peak = np.argmax(np.array(rows[tag])[:, 1])
                print('  strongest band', pairs[peak], 'Tz ORCA, text, JSON',
                      native[peak, 2], calc[peak, 2], more[peak, 2])
            print('  combination', pairs[line], 'Tx Ty Tz, e bohr')
            for name, table in [('ORCA', native), ('text', calc), ('JSON', more),
                                ('text, four corners', rounded), ('JSON, four corners', centered)]:
                print(f'  {name:22s}', table[line])
            # Mechanical terms from the twelve-place energies involve
            # division by h**3. Check the smallest grid separately.
            assert error < (3.e-6 if h == .025 else 6.e-7)
            assert full > 1.e-3
            assert abs(centered[line, 2]) < 2.e-7
    old_errors = 0
    for w0, gaps in GAPS.items():
        entries = {gap: moment for w, gap, moment in data['probes'] if w == w0}
        assert set(gaps) == set(entries)
        base = entries[100]
        for gap, moment in entries.items():
            old_errors += (2*w0-gap > 1.8*w0) != (abs(moment-base) < 1.e-6)
            if gap < .002*an.CM:
                assert abs(moment-base) < 1.e-6
            else:
                assert abs(moment-base) > 1.e-3
        print('  read Hessian', w0, 'Q6 overtone Tz at gaps 438.948 / 438.95 cm^-1',
              entries[438.948], entries[438.95])
    print('Old 1.8 ratio fit fails on', old_errors, 'of', len(data['probes']), 'probes')
    assert old_errors == 14


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='new scratch directory for serial ORCA jobs')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--xtb', type=Path)
    parser.add_argument('--extract', type=Path, help='read existing ORCA + xTB jobs')
    parser.add_argument('--write', type=Path, help='save extracted reference numbers')
    args = parser.parse_args()
    if args.run:
        if not args.orca or not args.xtb or args.extract:
            parser.error('--run requires --orca and --xtb and excludes --extract')
        root = args.run.resolve()
        root.mkdir(parents=True)
        run(root, args.orca.resolve(), args.xtb.resolve())
        args.extract = root
    data = extract(args.extract) if args.extract else json.loads(ARCHIVE.read_text())
    verify(data)
    if args.write:
        if not args.extract:
            parser.error('--write requires --run or --extract')
        text = json.dumps(data, indent=2, allow_nan=False)
        # One row per band, displacement or probe.
        for _ in range(2):
            text = re.sub(r'\[(?:\s*\[[^\[\]\n]+\],)?[\s0-9eE.,+-]+\]',
                          lambda m: json.dumps(json.loads(m[0])), text)
        args.write.write_text(text+'\n')


if __name__ == '__main__':
    main()
