"""Conventional ORCA 7 MDCI controls for IP/EA-EOM-CCSD gradients.

Compare the archived displacements with conventional CPU gradients via
`python -m benchmarks.eom_charged_orca`. Use --gpu for fitted gradients.
Generate new controls with --generate DIR --orca /absolute/path/to/orca
and re-extract them with --extract DIR. Each run has its own directory.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import cc, gto, lib, scf

from electrolites import eom_charged_grad as charged

DATA = Path(__file__).with_name('data') / 'eom_charged_orca7.json'
STEP = 0.006
XYZ = np.array([[0.0, 0.0, 0.0], [0.01, 0.71, -0.6], [0.05, -0.77, -0.58]])
SYSTEMS = {
    'water': ('O', None),
    'water_uhf': ('O', 'alpha'),
    'nh2_alpha': ('N', 'alpha'),
    'nh2_beta': ('N', 'beta'),
}
SHIFTS = (-2, -1, 1, 2)
CASES = [(name, sector) for name in SYSTEMS for sector in ('IP', 'EA')]
CONTROLS = [('water', sector, 'each') for sector in ('IP', 'EA')]
CONTROLS += [('water_uhf', sector, 'beta') for sector in ('IP', 'EA')]
CONTROLS += [(name, 'EA', 'ri5') for name in ('nh2_alpha', 'nh2_beta')]
CONTROLS += [
    ('nh2_beta', 'EA', option)
    for option in ('all', 'n1', 'n2', 'n4', 'n5', 'each', 'home', 'east', 'wise', 'upd')
]


def _input(name, sector, axis=-1, shift=0, control=None):
    atom, spin = SYSTEMS[name]
    if control == 'beta':
        spin = 'beta'
    aux = ' cc-pV5Z/C' if control == 'ri5' else ''
    method = 'UHF' if spin else 'RHF'
    block = f'Do{spin.title()} true' if spin else ''
    xyz = XYZ.copy()
    if shift:
        xyz.flat[axis] += STEP * shift * lib.param.BOHR
    coords = '\n'.join(
        f'{a} {x:.14f} {y:.14f} {z:.14f}' for a, (x, y, z) in zip((atom, 'H', 'H'), xyz)
    )
    core = 'NoFrozenCore' if control == 'all' else 'FrozenCore'
    extra = {
        'home': 'RootHoming false',
        'east': 'EASThrs 0',
        'wise': 'DoRootWise true',
        'upd': 'UseCISUpdate false',
        'ri5': 'TrafoType trafo_ri',
    }.get(control, '')
    n = int(control[1:]) if control and control.startswith('n') else 3
    each = 'true' if control == 'each' else 'false'
    return f"""! {method} {sector}-EOM-CCSD cc-pVDZ{aux} VeryTightSCF NoSOSCF NoTRAH NoRI NoAutoStart NoSym {core}
%maxcore 1800
%scf
  TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11
  TolErr 1e-10 TolG 1e-10 TolX 1e-10
  ConvCheckMode 0 MaxIter 250
end
%mdci
  NRoots {n}
  STol 1e-11
  DTol 1e-8
  CheckEachRoot {each}
  MaxIter 150
  UseQROs false
  DoDyson false
  {block}
  {extra}
end
* xyz 0 {2 if atom=='N' else 1}
{coords}
*
"""


def _read(text):
    if 'ORCA TERMINATED NORMALLY' not in text or 'EOM iterations have converged' not in text:
        raise ValueError('missing ORCA or EOM convergence marker')
    if 'Program Version 7.0.0' not in text:
        raise ValueError('this reference set is defined for ORCA 7.0.0')
    base = float(re.search(r'^E\(TOT\)\s+\.\.\.\s+([-\d.]+)', text, re.M)[1])
    total = float(re.search(r'^FINAL SINGLE POINT ENERGY\s+([-\d.]+)', text, re.M)[1])
    w = re.findall(r'^IROOT=\s+\d+:\s+([-\d.]+) au', text, re.M)
    if abs(total - base - float(w[0])) > 5.02e-7:
        raise ValueError('the final energy does not correspond to the first printed root')
    if len(w) > 1 and min(abs(np.array(w[1:], float) - float(w[0]))) < 1e-4:
        raise ValueError('insufficiently isolated ORCA state')
    return base, total


def _points():
    points = {}
    for name, sector in CASES:
        key = f'{name}_{sector}'
        points[key] = _input(name, sector)
        for axis in range(9):
            for step in SHIFTS:
                points[f'{key}_{axis}_{step}'] = _input(name, sector, axis, step)
    for name, sector, option in CONTROLS:
        points[f'{name}_{sector}_{option}'] = _input(name, sector, control=option)
    return points


def _probe(root, orca):
    """Test the analytic MDCI gradient request separately from energies."""
    for sector in ('IP', 'EA'):
        d = root / sector
        d.mkdir(parents=True)
        inp = _input('water', sector).replace('! RHF', '! EnGrad RHF', 1)
        (d / 'calc.inp').write_text(inp)
        p = subprocess.run(
            [str(orca.resolve()), 'calc.inp'],
            cwd=d,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (d / 'calc.out').write_text(p.stdout)
        message = next(
            (line for line in p.stdout.splitlines() if 'Error (ORCA/Gradient)' in line), None
        )
        print(sector, 'exit', p.returncode, message or 'inspect calc.out')


def _run(root, orca, workers, *, points=None):
    root.mkdir(exist_ok=True, parents=True)
    if workers < 1 or not orca.is_file():
        raise ValueError('supply a positive worker count and an ORCA executable')
    if points is None:
        points = _points()

    def one(key):
        d = root / key
        inp, out = d / 'calc.inp', d / 'calc.out'
        if d.exists():
            if inp.read_text() != points[key]:
                raise ValueError(f'changed input in {d}, use a fresh directory')
            _read(out.read_text())
            return
        d.mkdir()
        inp.write_text(points[key])
        with out.open('w') as file:
            p = subprocess.run(
                [str(orca.resolve()), inp.name],
                cwd=d,
                stdout=file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if p.returncode != 0:
            raise RuntimeError(f'ORCA exited with {p.returncode}, inspect {out}')
        try:
            _read(out.read_text())
        except (TypeError, ValueError, IndexError) as e:
            raise RuntimeError(f'inspect {out}') from e

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, points)):
            if (i + 1) % 20 == 0:
                print(f'{i+1} of {len(points)} complete', flush=True)


def _extract(root):
    values = {}
    for key, inp in _points().items():
        if (root / key / 'calc.inp').read_text() != inp:
            raise ValueError(f'changed input in {key}')
        values[key] = _read((root / key / 'calc.out').read_text())
    data = dict(
        program='ORCA 7.0.0',
        step_bohr=STEP,
        displacements=list(SHIFTS),
        energy_columns=['CCSD', 'charged'],
        cases={},
        controls={},
    )
    for name, sector in CASES:
        key = f'{name}_{sector}'
        rows = [[values[f'{key}_{axis}_{m}'] for m in SHIFTS] for axis in range(9)]
        data['cases'][key] = dict(center=values[key], energies=rows)
    for name, sector, option in CONTROLS:
        key = f'{name}_{sector}_{option}'
        data['controls'][key] = values[key]
    return data


def gradients(data, case):
    """Return total and signed-energy-difference gradients, in Eh/Bohr."""
    rows = np.asarray(data['cases'][case]['energies'])
    if (
        data['displacements'] != list(SHIFTS)
        or rows.shape != (9, 4, 2)
        or data['energy_columns'] != ['CCSD', 'charged']
        or not np.isfinite(rows).all()
    ):
        raise ValueError('unexpected displacement table')
    g = np.einsum('ijk,j->ki', rows, [1.0, -8.0, 8.0, -1.0]).reshape(2, 3, 3) / (
        12 * data['step_bohr']
    )
    return g[1], g[1] - g[0]


def _reference(name, gpu, fit, *, frozen=1):
    atom, spin = SYSTEMS[name]
    mol = gto.M(
        atom=list(zip((atom, 'H', 'H'), XYZ)), basis='cc-pvdz', spin=int(atom == 'N'), verbose=0
    )
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=180)
    if spin and not mol.spin:
        # UHF control with exactly the same closed-shell orbitals.
        mf = mf.to_uhf()
    if gpu:
        from electrolites.dfccsd import DFCCSD
        from electrolites.dfuccsd import DFUCCSD

        mc = (DFUCCSD if spin else DFCCSD)(mf, auxbasis=fit, frozen=frozen)
    else:
        mc = cc.CCSD(mf, frozen=frozen)
        if fit:
            mc = mc.density_fit(auxbasis=fit)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 150
    mc.kernel()
    if not (mf.converged and mc.converged):
        raise RuntimeError(f'{name} convergence HF={mf.converged}, CC={mc.converged}')
    return mc


def compare(data, gpu=False, fit=None):
    print('case    dE       domega       max_dgrad     max_drel      density_error')
    report = {}
    for name, (_, spin) in SYSTEMS.items():
        mc = _reference(name, gpu, fit)
        for sector in ('IP', 'EA'):
            key = f'{name}_{sector}'
            q = charged.kernel(mc, sector, spin=spin, z_tol=1e-10)
            g, dg = gradients(data, key)
            base, total = data['cases'][key]['center']
            diff = q.gradient - g
            drel = q.relative_gradient - dg
            stats = [
                q.energy - total,
                q.omega - (total - base),
                abs(diff).max(),
                abs(drel).max(),
                q.density_error,
            ]
            print(key, *[f'{x:+.4e}' for x in stats], flush=True)
            report[key] = dict(
                values=list(map(float, stats)),
                total_delta=diff.tolist(),
                relative_delta=drel.tolist(),
                omega=q.omega,
                energy=q.energy,
            )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--generate', type=Path)
    choice.add_argument('--extract', type=Path)
    choice.add_argument('--probe-engrad', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--report', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit')
    args = p.parse_args()
    if (args.generate or args.probe_engrad) and not args.orca:
        p.error('generation and the EnGrad probe require --orca')
    if args.probe_engrad:
        _probe(args.probe_engrad, args.orca)
        return
    if args.generate:
        _run(args.generate, args.orca, args.jobs)
    root = args.generate or args.extract
    if root:
        target = root / DATA.name
        target.write_text(json.dumps(_extract(root), indent=2) + '\n')
        print(target)
    else:
        report = compare(json.loads(args.data.read_text()), args.gpu, args.fit)
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
