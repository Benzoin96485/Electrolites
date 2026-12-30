"""Reproduce the H2CO and HCN zero-point audit. See docs/M3_VPT2.md.

python -m benchmarks.vpt2_zpe                      # frozen ORCA fields
python -m benchmarks.vpt2_zpe --steps .05 .1 .025  # independent RHF fields
python -m benchmarks.vpt2_zpe --decks DIR          # inputs only
python -m benchmarks.vpt2_zpe --extract DIR        # print JSON after ORCA
python -m benchmarks.vpt2_zpe --check-hessians DIR # evaluate at ORCA geometries
python -m benchmarks.vpt2_zpe --hcn-df             # external RHF Hessian control
"""
import argparse
import json
import re
from copy import copy
from itertools import combinations_with_replacement, permutations
from pathlib import Path

import numpy as np
from pyscf.data import nist

from benchmarks.vpt2 import DATA, molecule, orca_moment, reference, reverse_partner, sign_diagnostic
from electrolites import anharmonic as an
from electrolites._anharmonic_states import Transformed

ARCHIVE = DATA.with_name('vpt2_zpe_orca7.json')


def decks(data):
    """Generate serial ORCA 7.0.0 jobs. One directory per calculation."""
    py = data['pyvpt2']['cases']['h2co']
    for key, row in [('py', py), ('svp', data['cases']['h2co']), ('h2o', data['cases']['h2o'])]:
        mol = molecule(row)
        xyz = '\n'.join(mol.atom_symbol(a)+' '+' '.join(f'{c:.14f}' for c in x)
                        for a, x in enumerate(mol.atom_coords(unit='Angstrom')))
        top = f"! RHF {row['basis']} NORI ExtremeSCF NoAutoStart "
        geom = f'\n%scf MaxIter 220 end\n* xyz 0 1\n{xyz}\n*\n'
        if key != 'h2o':
            for h, threshold in [(.05, 10), (.05, 200), (.025, 10), (.1, 10)]:
                tag = str(threshold) if h == .05 else f'step{h}'
                method = (f'VPT2\n%vpt2\n AnharmDisp {h}\n FermiThreshold {threshold}\n'
                          ' PrintLevel 2\nend')
                yield f'{key}-{tag}', top+method+geom
        if key != 'py':
            for q in (.1, .5):
                method = f'AnFreq NEARIR\n%freq\n XTBVPT2 False\n Delq {q}\nend'
                yield f'{key}-near{q}', top+method+geom
    hcn = data['pyvpt2']['cases']['hcn']
    yield 'hcn-vpt2', (f"! RHF {hcn['basis']} NORI ExtremeSCF NoAutoStart VPT2\n"
                       '%scf MaxIter 220 end\n* xyz 0 1\n'+hcn['zmat'].replace('; ', '\n')+'\n*\n')


def _tensor(text, prefix):
    rows = text.split('# '+prefix)[1].split('#')[0].strip().splitlines()[1:]
    shape = tuple(map(int, rows[0].split()))
    numbers = np.array([r.split() for r in rows[1:] if r.strip()], float)
    if not np.array_equal(numbers[:, :-1], np.indices(shape).reshape(len(shape), -1).T):
        raise ValueError(f'Unexpected ORCA indices for {prefix}')
    return numbers[:, -1].reshape(shape)


def _field(text):
    atoms = text.split('# Atomic coordinates')[1].split('#')[0].strip().splitlines()[2:]
    mass_xyz = np.array([r.split()[2:] for r in atoms], float)
    h = _tensor(text, 'Hessian')
    f = _tensor(text, 'Cubic')
    q = np.einsum('iik->ik', _tensor(text, 'Semi-quartic'))
    for a, b in [(f, f.transpose(0, 2, 1)), (f, f.transpose(2, 0, 1)), (q, q.T), (h, h.T)]:
        if not np.allclose(a, b, rtol=0., atol=1.e-10):
            raise ValueError('Expected a symmetric ORCA force field')
    return dict(nmode=len(f), mass_amu_xyz_angstrom=mass_xyz.tolist(),
                hessian_Eh_bohr2=h[np.triu_indices(len(h))].tolist(),
                cubic_cm=[f[t] for t in combinations_with_replacement(range(len(q)), 3)],
                quartic_iijj_cm=q[np.triu_indices(len(q))].tolist())


def _read_job(folder, deck):
    out = (folder/'calc.out').read_text()
    echoed = re.findall(r'^\|\s*\d+> (.*)$', out, re.M)
    if ('Program Version 7.0.0 ' not in out or 'ORCA TERMINATED NORMALLY' not in out
            or echoed[:len(deck.splitlines())] != deck.splitlines()):
        raise ValueError(f'Check ORCA version, convergence and input in {folder}')
    return out


def extract(root, data):
    """Collect reference numbers from normal terminations with matching inputs."""
    result = dict(source='ORCA 7.0.0, see benchmarks.vpt2_zpe.decks. '
                         'Energies in cm^-1. Symmetric arrays stored in upper simplex order.',
                  runs={}, fields={}, nearir={}, dipoles={}, x_lower_cm={})
    for name, deck in decks(data):
        folder = root/name
        out = _read_job(folder, deck)
        key, tag = name.split('-')
        if tag.startswith('near'):
            bands = re.findall(r'^\s*(\d+)\+\s*(\d+):\s+([\d.]+)[^\n(]*\(([^)]+)\)', out, re.M)
            observed = {(int(i)-6, int(j)-6): (float(nu), np.linalg.norm(np.fromstring(mu, sep=' ')))
                        for i, j, nu, mu in bands}
            record = data['cases']['h2co' if key == 'svp' else 'h2o']['nearir_'+tag[4:]]
            if len(observed) != len(record):
                raise ValueError(f'Incomplete overtone or combination spectrum for {name}')
            delta = np.array([observed[i, j] for i, j, *_ in record])-np.array(record)[:, 2:]
            result['nearir'][name] = dict(bands=len(record), max_energy_delta_cm=abs(delta[:, 0]).max(),
                                          max_moment_delta_au=abs(delta[:, 1]).max())
            continue
        if key == 'hcn':
            fields = ['Harmonic contribution:', 'Anharmonic correction:', 'Total:']
            b0 = re.search(r'^B_0\s+(.+)$', out, re.M)[1]
            result['hcn_b0_finite'] = np.isfinite(np.fromstring(b0, sep=' ')).tolist()
            portion = out.split('Zero-point ro-vibrational energy [1/cm]')[1]
        else:
            fields = ['harmonic zpe contrib.', 'anharmonic zpe contrib.', 'total zero point energy']
            portion = out
        values = [float(re.search(r'^\s*'+re.escape(k)+r'\s+(-?[\d.]+)', portion, re.M)[1]) for k in fields]
        result['runs'][name] = dict(zip(('zpe_harmonic', 'zpe_shift', 'zpe'), values))
        if tag in ('10', '200', 'vpt2'):
            field = _field((folder/'calc.vpt2').read_text())
            if field != result['fields'].setdefault(key, field):
                raise ValueError(f'Force field changed between thresholds for {name}')
            if key != 'hcn':
                dipoles = _project_dipoles(folder, out, field)
                if dipoles != result['dipoles'].setdefault(key, dipoles):
                    raise ValueError(f'Dipole data changed between thresholds for {name}')
            block = out.split('Anharmonic constants [1/cm]')[1].split('Fundamental transitions')[0]
            entries = re.findall(r'^\s*(\d+)\s+(\d+)\s+(-?[\d.]+)\s*$', block, re.M)
            constants = {(int(i), int(j)): float(v) for i, j, v in entries}
            result['x_lower_cm'][name] = [constants[p] for p in zip(*np.tril_indices(field['nmode']))]
    return result


def _modes(field):
    atoms = np.array(field['mass_amu_xyz_angstrom'])
    mass, x = atoms[:, 0], atoms[:, 1:]/nist.BOHR
    n, m = 3*len(mass), field['nmode']
    h = np.zeros((n, n))
    i, j = np.triu_indices(n)
    h[i, j] = h[j, i] = field['hessian_Eh_bohr2']
    root = np.repeat(np.sqrt(mass*nist.AMU2AU), 3)
    # Reconstruct the ORCA displacements from the highest m eigenpairs of the
    # full mass-weighted Hessian. The SCF path projects out rigid motions.
    e, u = np.linalg.eigh(h/root[:, None]/root)
    omega, modes = np.sqrt(e[-m:]), u.T[-m:].reshape(m, -1, 3)
    return mass, x, omega, modes


def decode(field):
    """Build only the data needed for Eq. 32 from the native force field."""
    mass, x, omega, modes = _modes(field)
    m = len(omega)
    cubic = np.zeros((m,)*3)
    for t, value in zip(combinations_with_replacement(range(m), 3), field['cubic_cm'], strict=True):
        for p in permutations(t):
            cubic[p] = value/an.CM
    quartic = np.zeros((m,)*4)
    for (i, j), value in zip(combinations_with_replacement(range(m), 2), field['quartic_iijj_cm'], strict=True):
        for p in permutations((i, i, j, j)):
            quartic[p] = value/an.CM
    return dict(omega=omega, cubic=cubic, quartic=quartic, **an._rotor(x, mass, modes, omega))


def vacuum(ff):
    """Ground-state energy shift from oscillator matrix elements in cm^-1."""
    flags = an.resonances(ff)
    return Transformed(ff, flags, 2, 200/an.CM, 1/an.CM).h[0, 0]*an.CM


def _read_hessian(path):
    """One blocked Cartesian Hessian and the actual sampling coordinates in bohr."""
    text = path.read_text()
    rows = text.split('$atoms')[1].split('$')[0].strip().splitlines()[1:]
    coords = np.array([line.split()[2:] for line in rows], float)
    rows = text.split('$hessian')[1].split('$')[0].strip().splitlines()[1:]
    n = coords.size
    h = np.full((n, n), np.nan)
    for j in range(0, len(rows), n+1):
        cols = np.fromstring(rows[j], dtype=int, sep=' ')
        block = np.array([r.split() for r in rows[j+1:j+n+1]], float)
        if not np.array_equal(block[:, 0], np.arange(n)):
            raise ValueError(f'Unexpected Hessian indices in {path}')
        h[:, cols] = block[:, 1:]
    if not np.isfinite(h).all():
        raise ValueError(f'Incomplete Hessian in {path}')
    return coords, h


def _project_dipoles(folder, out, field):
    """Obtain a common coordinate convention directly from the displaced files."""
    m = field['nmode']
    text = (folder/'calc.vpt2').read_text()
    samples = [_read_hessian(folder/f'calc_D{i+1:03d}.hess') for i in range(2*m)]
    coords, hess = map(np.array, zip(*samples))
    # In these jobs every odd/even pair is +h/-h, h=0.05. Check this
    # ordering and its signs against the cubic constants before proceeding.
    d = (coords[::2]-coords[1::2]).reshape(m, -1)/.1
    raw = d @ ((hess[::2]-hess[1::2])/.1) @ d.T
    cubic = (raw+raw.transpose(1, 0, 2)+raw.transpose(2, 1, 0))/3
    np.testing.assert_allclose(cubic*an.CM, _tensor(text, 'Cubic'), rtol=0., atol=3.e-6)
    p1 = d @ _tensor(text, 'Dipole Derivatives')
    p2 = d @ _tensor(text, '2nd Dipole')
    # Signed first-order transition vectors from the LAST harmonic analysis.
    last = out.split('Mode freq')[-1].split('Analysis of possible Fermi')[0]
    rows = re.findall(r'^\s*\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+\(([^)]+)\)', last, re.M)
    signed = np.array([np.fromstring(row, sep=' ') for row in rows[-m:]])
    pattern = r'^\s+(\d+)\s+(\d+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\(([^)]+)\)'
    observed = {(int(i), int(j)): np.linalg.norm(np.fromstring(v, sep=' '))
                for i, j, v in re.findall(pattern, out, re.M)}
    return dict(dipole1=p1.tolist(), dipole2=p2.tolist(), signed=signed.tolist(),
                observed=[observed[t] for t in combinations_with_replacement(range(m), 2)])


def band_control(native, record):
    """Compare full S2, two-mode S2, and a phase mismatch in the two-mode formula."""
    mu1, mu2 = np.array(record['dipole1']), np.array(record['dipole2'])
    signed = np.array(record['signed'])
    # Determine phases WITHOUT using any two-quantum transition moments.
    signs = np.sign(np.einsum('ix,ix->i', mu1, signed))
    np.testing.assert_allclose(mu1*signs[:, None]/np.sqrt(2), signed, rtol=0., atol=5.1e-7)
    ff = dict(native, dipole1=mu1, dipole2=(mu2+mu2.transpose(1, 0, 2))*.5)
    full = an.nearir(ff, all_modes=True)
    semi = an.nearir(ff)
    # Diagnostic for the raw ORCA data only. Use the unsymmetrized derivative
    # with first index displaced, second index projected, and the above phase.
    mismatched = [orca_moment(dict(ff, dipole2=mu2), i, j, signs, True) for i, j in full['modes']]
    values = [np.linalg.norm(full['moment'], axis=1), np.linalg.norm(semi['moment'], axis=1), mismatched]
    return signs, np.asarray(values)-record['observed']


def x_control(ff, threshold, ref):
    """Compare all x constants before and after an isolated regular-term sign test."""
    flags = an.resonances(ff, threshold, martin=0.)
    x = an._constants(ff, flags)[0]*an.CM
    changed = reverse_partner(ff, x, flags)
    lower = np.tril_indices(len(x))
    return np.stack([x[lower], changed[lower]])-ref


def check_hessians(folder, row):
    """Isolate the fourth-order energy difference using identical coordinates."""
    from pyscf import gto, scf

    field = _field((folder/'calc.vpt2').read_text())
    mass, x, w, modes = _modes(field)
    mol = gto.M(atom=list(zip(['C', 'O', 'H', 'H'], x)), unit='Bohr', basis=row['basis'], verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10, direct_scf_tol=1.e-15)
    evaluate = an.scf_evaluator(mf, tol=1.e-13)
    d = modes.reshape(len(w), -1)/np.repeat(np.sqrt(mass*nist.AMU2AU), 3)/np.sqrt(w[:, None])
    step = .05
    delta, coords = [], []
    for i in range(2*len(w)+1):
        path = folder/(f'calc_D{i:03d}.hess' if i else 'calc.hess')
        xi, hi = _read_hessian(path)
        h = an._cartesian(evaluate(xi)[0], len(mass), 'Hessian')
        delta.append(d @ (hi-h) @ d.T*an.CM)
        coords.append(xi)
    coords, delta = np.array(coords), np.array(delta)
    actual = (coords[1::2]-coords[2::2]).reshape(len(w), -1)/(2*step)
    np.testing.assert_allclose(abs(actual), abs(d), atol=5.e-9, rtol=0.)
    quartic = (delta[1::2]+delta[2::2]-2*delta[0])/step**2
    return np.einsum('ijj->', quartic)/32


def hcn_df_control(row, auxbasis):
    """Energy-only DF-RHF via an external PySCF Hessian, including auxiliary response."""
    from pyscf import scf

    mol = molecule(row)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('unconverged HCN reference')
    dm = mf.make_rdm1()

    def evaluate(x):
        obj = mf.copy()
        obj.chkfile = None
        obj.scf_summary = {}
        obj.with_df = copy(mf.with_df)
        obj.reset(mol.set_geom_(x, unit='Bohr', inplace=False))
        obj.kernel(dm0=dm)
        if not obj.converged:
            raise RuntimeError('unconverged HCN displacement')
        obj.conv_tol_cpscf = 1.e-11
        hess = obj.Hessian()
        hess.auxbasis_response = 2
        return hess.kernel(), None, float(obj.e_tot)

    result = an.vpt2(an.force_field(mol, evaluate))
    w = result['harmonic'][-3:]
    return w, result['fundamentals'][-3:]-w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--decks', type=Path)
    mode.add_argument('--extract', type=Path)
    mode.add_argument('--check-hessians', type=Path)
    mode.add_argument('--hcn-df', action='store_true')
    mode.add_argument('--steps', type=float, nargs='+', default=())
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='replay a freshly extracted JSON')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.gpu and not args.steps:
        parser.error('--gpu needs --steps for independent electronic calculations')
    data = json.loads(DATA.read_text())
    if args.decks:
        for name, deck in decks(data):
            folder = args.decks/name
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'calc.inp').write_text(deck)
        return
    if args.extract:
        print(json.dumps(extract(args.extract, data), indent=2))
        return
    if args.hcn_df:
        row = data['pyvpt2']['cases']['hcn']
        for aux in ('cc-pvdz-jkfit', 'def2-universal-jkfit'):
            w, shift = hcn_df_control(row, aux)
            print(aux, 'harmonic', w, 'shift', shift)
            print('  residuals vs PyVPT2', w-row['harmonic'], shift-row['shift'])
        return

    archive = json.loads(args.archive.read_text())
    for name, field in archive['fields'].items():
        native = decode(field)
        y = an.zero_point(native)
        row = (data['cases']['h2co'] if name == 'svp' else
               data['pyvpt2']['cases']['hcn' if name == 'hcn' else 'h2co'])
        print(name, row['basis'], 'ORCA force field')
        print('  zero-point terms', {k: round(float(v), 7) for k, v in y['zpe_terms'].items()})
        print('  closed form %.8f, matrix %.8f' % (y['zpe_shift'], vacuum(native)))
        if name in archive['dipoles']:
            signs, err = band_control(native, archive['dipoles'][name])
            print('  harmonic signs', signs.astype(int))
            print('  max moment residual (full, two-mode, mixed phases)', abs(err).max(axis=1))
        for key, result in archive['runs'].items():
            if key.startswith(name+'-'):
                print(f"  native {key}: {result['zpe_shift']:.6f}")
                if key in archive['x_lower_cm']:
                    threshold = 10. if key == 'hcn-vpt2' else float(key.split('-')[1])
                    err = x_control(native, threshold, archive['x_lower_cm'][key])
                    print('    max x residual (standard, partner sign test)', abs(err).max(axis=1))
        if args.check_hessians and name != 'hcn':
            value = check_hessians(args.check_hessians/f'{name}-10', row)
            print(f'  ORCA minus independent quartic term on ORCA points {value:+.8f}')
        if not args.steps:
            continue
        mf = reference(row, args.gpu)
        for step in args.steps:
            ff = an.force_field(mf, step=step, gradient_tol=1.e-3)
            r = an.vpt2(ff)
            z = r['zpe_shift']
            print(f'  h={step} independent {z:.8f}, matrix {vacuum(ff):.8f}')
            print('    terms', {k: round(float(v), 7) for k, v in r['zpe_terms'].items()})
            if name == 'py':
                d = sign_diagnostic(ff, r)
                print(f"    sign test {d:+.8f}, sum {z+d:.8f}, published {row['zpe_shift']:.4f}")


if __name__ == '__main__':
    main()
