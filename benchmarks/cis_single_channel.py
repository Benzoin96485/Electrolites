"""Replay the one-dimensional ORCA 7 CIS controls and optional independent solves."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'cis_single_channel_orca7.json'
MODELS = {
    # (left charge, left exponent, distances in bohr). Right center always H(.8).
    'h2': (1, .8, (1.4, 2.)),
    'heh': (2, 1.6, (1.2, 1.4, 1.8, 2.2, 2.6)),
    'equal': (2, .8, (1.4, 2.)),
    'unequal': (1, 1.6, (1.4, 2.)),
}
STEPS = (0, -4, -2, -1, 1, 2, 4)


def cases():
    for kind, (z, alpha, radii) in MODELS.items():
        for r in radii:
            yield f'{kind}-{r:.1f}', z, alpha, r


def deck(kind, r, mode='Freq', reference=False):
    z, alpha, _ = MODELS[kind]
    left, charge = ('He', 1) if z == 2 else ('H', 0)
    text = f"""! HF STO-3G NoSOSCF NoTRAH VeryTightSCF NoRI NoCOSX NoFrozenCore NoAutoStart NoSym Bohrs {mode}
%basis
 NewGTO H
  S 1
   1 0.8 1.0
 end
"""
    if left == 'He':
        text += f""" NewGTO He
  S 1
   1 {alpha} 1.0
 end
"""
    text += """end
%scf
 MaxIter 300
 TolE 1e-12
 TolMaxP 1e-10
 TolRMSP 1e-11
 TolG 1e-10
 TolX 1e-10
 TolErr 1e-11
 ConvCheckMode 0
 Thresh 1e-14
 TCut 1e-16
end
%method
 Z_Solver DIIS
 Z_tol 1e-10
 Zder_tol 1e-9
end
"""
    if mode == 'NumFreq':
        text += """%freq
 Increment 0.002
end
"""
    if not reference:
        text += """%tddft
 NRoots 1
 MaxDim 25
 TDA true
 Triplets false
 IRootMult Singlet
 IRoot 1
 OrbWin[0] = 0,-1,-1,-1
 ETol 1.e-12
 RTol 1.e-10
 CPTDDFT_tol 1.e-9
end
"""
    if kind == 'unequal':
        left += f' 0 0 0 NewGTO S 1 1 {alpha} 1.0 end'
    else:
        left += ' 0 0 0'
    return text + f"""* xyz {charge} 1
{left}
H 0 0 {r:.10f}
*
"""


def jobs():
    for name, _, _, r in cases():
        kind = name.split('-')[0]
        yield name + '-freq', deck(kind, r)
        yield name + '-scf', deck(kind, r, reference=True)
        if r == 1.4:
            yield name + '-num', deck(kind, r, 'NumFreq')
            yield name + '-scfnum', deck(kind, r, 'NumFreq', True)
        for d in STEPS:
            yield name + f'-g{d}', deck(kind, r + d / 1000, 'EnGrad')
    yield from probe_jobs()


def probe_cases():
    """Single-charge scan followed by four new two-charge controls."""
    for kind in ('h2', 'heh'):
        for charge, x in ((.5, .7), (-.5, .7), (.5, 0.), (.5, 1.4)):
            yield f'{kind}-q{charge}-{x}', kind, 1.4, ((charge, 1.2, x),)
    for kind in MODELS:
        yield kind + '-two', kind, 1.77, ((.45, 1.1, -.3), (-.35, -1.6, 1.1))


def probe_jobs():
    """Hold both nuclei fixed for the seven explicit gradients in each series."""
    for name, kind, r, probes in probe_cases():
        def placed(mode, delta=0, reference=False):
            coords = [f'Q {q} {rho} 0 {x + (delta if i == len(probes)-1 else 0):.10f}'
                      for i, (q, rho, x) in enumerate(probes)]
            return deck(kind, r, mode, reference).replace('\n*\n', '\n' + '\n'.join(coords) + '\n*\n')

        yield name + '-freq', placed('Freq')
        yield name + '-scf', placed('Freq', reference=True)
        for d in STEPS:
            yield name + f'-g{d}', placed('EnGrad', d / 1000)


def _hessian(path, atoms, coords, scf):
    raw = path.read_text()
    lines = raw.split('$atoms')[1].split('$')[0].strip().splitlines()
    n = 3 * len(atoms)
    # ORCA omits the zero-mass Q coordinates from the ground-state Freq
    # atom table. They are checked separately in the central output.
    labels = atoms[:2] if scf else atoms
    if int(lines[0]) != len(atoms) or [line.split()[0] for line in lines[1:]] != labels:
        raise ValueError(f'Wrong atom labels in {path}')
    xyz = np.loadtxt(lines[1:], usecols=(2, 3, 4))
    # Ground-state Freq can apply a translation before writing $atoms.
    np.testing.assert_allclose(xyz - xyz[0], coords[:len(labels)] - coords[0], rtol=0, atol=1e-10)
    lines = raw.split('$hessian')[1].split('$')[0].strip().splitlines()
    h = np.full((n, n), np.nan)
    if int(lines[0]) != n:
        raise ValueError(f'Wrong dimension in {path}')
    for i in range(1, len(lines), n+1):
        columns = np.array(lines[i].split(), dtype=int)
        rows = np.loadtxt(lines[i+1:i+n+1])
        np.testing.assert_array_equal(rows[:, 0], np.arange(n))
        h[:, columns] = rows[:, 1:]
    if not np.isfinite(h).all() or not np.allclose(h.T, h, rtol=0, atol=1.e-9):
        raise ValueError(f'Incomplete or asymmetric Hessian in {path}')
    return h.ravel().tolist()


def _read(path, text):
    out = (path / 'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', out, re.M)
    if ((path / 'calc.inp').read_text() != text or not echo or
            'END OF INPUT' not in echo[-1] or echo[:-1] != text.splitlines()):
        raise ValueError(f'Input mismatch in {path}')
    mode = text.splitlines()[0].split()[-1]
    singlet = '%tddft' in text
    required = ['Program Version 7.0.0 ', 'SCF CONVERGED AFTER',
                'ORCA TERMINATED NORMALLY']
    if singlet:
        required += ['CIS-EXCITED STATES (SINGLETS)', 'Orbital Window: 0...0 -> 1...1',
                     'EXCITED STATE GRADIENT DONE', 'DIIS EQUATION SOLVER']
        if (not re.search(r'Dimension of the eigenvalue problem\s+\.\.\.\s+1\s*$', out, re.M)
                or re.findall(r'^STATE\s+(\d+):', out, re.M) != ['1']):
            raise ValueError(f'Expected one CIS configuration and one root in {path}')
    if mode == 'Freq':
        required.append('CP-SCF equations solved')
        if ('EXCITED STATE HESSIAN' in out) != singlet:
            raise ValueError(f'Wrong Hessian type in {path}')
    if mode == 'NumFreq':
        required += ['ORCA NUMERICAL FREQUENCIES', '2.000e-03 bohr']
    scf = 'YES' if mode == 'Freq' and not singlet else 'NO'
    if (not all(x in out for x in required) or
            not re.search(r'Number of basis functions\s+\.\.\.\s+2\s*$', out, re.M) or
            not re.search(r'SCF Hessian\s+\.\.\.\s+' + scf, out)):
        raise ValueError(f'Incomplete or inconsistent {mode} in {path}')
    energy, = re.findall(r'^FINAL SINGLE POINT ENERGY\s+([\d.-]+)', out, re.M)
    data = {'energy': float(energy)}
    geometry = [s.split() for s in text.split('* xyz')[1].splitlines()[1:-1]]
    atoms = [s[0] for s in geometry]
    xyz = np.array([s[2:] if s[0] == 'Q' else s[1:4] for s in geometry], dtype=float)
    table = out.split('CARTESIAN COORDINATES (A.U.)')[1].splitlines()[3:3+len(atoms)]
    actual = [s.split() for s in table]
    if [s[1] for s in actual] != atoms:
        raise ValueError(f'Atom order mismatch in {path}')
    np.testing.assert_allclose(np.array([s[-3:] for s in actual], float), xyz, rtol=0, atol=1e-6)
    charges = {'He': 2, 'H': 1, 'Q': 119}
    actual_z = np.array([s[2] for s in actual], float)
    expected = [float(s[1]) if s[0] == 'Q' else charges[s[0]] for s in geometry]
    np.testing.assert_allclose(actual_z, expected, rtol=0, atol=1e-7)
    if mode == 'EnGrad':
        blocks = (path / 'calc.engrad').read_text().split('#')
        if int(blocks[3]) != len(atoms) or abs(float(blocks[6]) - data['energy']) > 1e-10:
            raise ValueError(f'Inconsistent engrad in {path}')
        table = np.loadtxt(blocks[12].strip().splitlines())
        # ORCA writes the geometry in the engrad file to seven decimals.
        np.testing.assert_allclose(table[:, 1:], np.round(xyz, 7), rtol=0, atol=1e-10)
        np.testing.assert_array_equal(table[:, 0], [charges[a] for a in atoms])
        data['gradient'] = np.array(blocks[9].split(), dtype=float).reshape(3 * len(atoms)).tolist()
    else:
        data['hessian'] = _hessian(path / 'calc.hess', atoms, xyz, scf == 'YES')
    return data


def collect(base):
    return {name: _read(base / name, text) for name, text in jobs()}


def finite_difference(data, name, step):
    """Independent three-point differences in the last center's z coordinate."""
    h = step / 1000
    m, c, p = (data[name + f'-g{d}'] for d in (-step, 0, step))
    return ((p['energy'] - 2*c['energy'] + m['energy']) / h**2,
            (p['gradient'][-1] - m['gradient'][-1]) / (2*h))


def matrix(data, key):
    h = np.asarray(data[key]['hessian'])
    return h.reshape(int(np.sqrt(h.size)), -1)


def reference(z, alpha, r, gpu=False):
    from pyscf import gto, scf

    left = 'He1' if z == 2 else 'H1'
    mol = gto.M(atom=[(left, (0, 0, 0)), ('H2', (0, 0, r))], unit='Bohr',
                charge=z-1, basis={left: [[0, [alpha, 1.]]], 'H2': [[0, [.8, 1.]]]},
                verbose=0)
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-14, conv_tol_grad=1.e-11, max_cycle=150)
    if not mf.converged or mol.nao != 2:
        raise RuntimeError('Expected two basis functions and a converged reference')
    for state in ('singlet', 'triplet'):
        td = mf.TDA().set(nstates=1, singlet=(state == 'singlet'), conv_tol=1.e-11).run()
        yield state, td


def electrolites(z, alpha, r, gpu=False):
    from electrolites import tda_hessian
    return {spin: tda_hessian.analyze(td) for spin, td in reference(z, alpha, r, gpu)}


def exact_matrix(r, values):
    diag = np.diag([values['gradient'] / r] * 2 + [values['curvature']])
    return np.block([[diag, -diag], [-diag, diag]])


def errors(calc, r, ref):
    expected = exact_matrix(r, ref)
    grad = np.zeros((2, 3))
    grad[:, 2] = np.array([-1, 1]) * ref['gradient']
    h = calc['hessian'].transpose(0, 2, 1, 3).reshape(6, 6)
    return [abs(calc['energy'] - ref['energy']), abs(calc['gradient'] - grad).max(),
            abs(h - expected).max()]


def rows(data, *, reference=False, backend=None):
    if reference or backend:
        from .cis_single_channel_reference import independent

    for name, z, alpha, r in cases():
        h = matrix(data, name + '-freq')
        vals = [finite_difference(data, name, n) for n in (1, 2, 4)]
        result = dict(name=name, freq=h[5, 5], energy_fd=vals[1][0], gradient_fd=vals[1][1],
                      grad_extrap=(4 * vals[0][1] - vals[1][1]) / 3)
        if name + '-num' in data:
            result['num'] = matrix(data, name + '-num')[5, 5]
        if reference or backend:
            model = independent(z, alpha, r)
            exact = exact_matrix(r, model['singlet'])
            ground = exact_matrix(r, model['rhf'])
            result.update(reference=model, delta=h[5, 5] - exact[5, 5],
                          ground_error=abs(matrix(data, name + '-scf') - ground).max())
            if 'num' in result:
                result.update(num_error=abs(matrix(data, name + '-num') - exact).max(),
                              scfnum_error=abs(matrix(data, name + '-scfnum') - ground).max())
            if backend:
                solved = electrolites(z, alpha, r, gpu=(backend == 'gpu'))
                if not all(t['backend'] == backend for t in solved.values()):
                    raise RuntimeError('Unexpected backend')
                result[backend] = {s: errors(t, r, model[s]) for s, t in solved.items()}
        yield result


def probe_rows(data, *, reference=False):
    for name, kind, r, probes in probe_cases():
        z, alpha, _ = MODELS[kind]
        h = matrix(data, name + '-freq')[6:, 6:]
        scf = matrix(data, name + '-scf')[6:, 6:]
        e, g = finite_difference(data, name, 2)
        ext = (4 * finite_difference(data, name, 1)[1] - g) / 3
        result = dict(name=name, freq=h[-1, -1], energy_fd=e, gradient_fd=g, grad_extrap=ext)
        if reference:
            from .cis_single_channel_reference import independent

            def solve(direction):
                return independent(z, alpha, r, probes=probes, direction=[0, *direction])

            # Reconstruct the entire Q-Q block by polarization. No nuclear
            # coordinates or nuclear orbital basis functions move here.
            eye = np.eye(len(h))
            diag = [solve(d) for d in eye]
            tables = {s: np.diag([v[s]['curvature'] for v in diag]) for s in ('singlet', 'rhf')}
            for i in range(len(h)):
                for j in range(i):
                    plus = solve(eye[i] + eye[j])
                    for state, table in tables.items():
                        value = (plus[state]['curvature'] - table[i, i] - table[j, j]) / 2
                        table[i, j] = table[j, i] = value

            theta = np.array([v['dtheta'] for v in diag])
            gap = np.array([v['gap_derivative'] for v in diag])
            lam = diag[0]['multiplier']
            # Empirical residual identifier, only for the fixed-basis block.
            # Never applied to any of the calculated energies or derivatives.
            estimate = -lam * (np.outer(theta, gap) + np.outer(gap, theta))
            delta = h - tables['singlet']
            ref = diag[-1]['singlet']
            central = data[name + '-g0']
            result.update(curvature=ref['curvature'], multiplier=lam,
                          dtheta=theta.tolist(), dgap=gap.tolist(),
                          prediction=estimate[-1, -1], delta=delta[-1, -1],
                          max_delta=abs(delta).max(), remaining=abs(delta - estimate).max(),
                          ground_error=abs(scf - tables['rhf']).max(),
                          energy_error=abs(central['energy'] - ref['energy']),
                          gradient_error=abs(central['gradient'][-1] - ref['gradient']))
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path, help='create a fresh directory of ORCA decks')
    mode.add_argument('--audit', type=Path, help='read fresh outputs and compare with archive')
    parser.add_argument('--reference', action='store_true', help='solve directly with mpmath')
    parser.add_argument('--backend', choices=('cpu', 'gpu'), help='compare to the direct solve')
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True)
        for name, text in jobs():
            path = args.write / name
            path.mkdir()
            (path / 'calc.inp').write_text(text)
        return
    data = json.loads(DATA.read_text())
    if args.audit:
        fresh = collect(args.audit)
        if fresh.keys() != data.keys():
            raise ValueError('Inconsistent archive keys')
        for job, row in data.items():
            for key, value in row.items():
                np.testing.assert_allclose(fresh[job][key], value, rtol=0,
                                           atol=1e-7 if key == 'hessian' else 1e-9,
                                           err_msg=job + ' ' + key)
        data = fresh
    for row in rows(data, reference=args.reference, backend=args.backend):
        print(json.dumps(row, allow_nan=False))
    for row in probe_rows(data, reference=args.reference or bool(args.backend)):
        print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()
