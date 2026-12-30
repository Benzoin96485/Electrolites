"""External point charge tests of ORCA 7.0.0 CIS Hessians at fixed AO basis."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from . import cis_single_channel as single

DATA = Path(__file__).with_name('data') / 'cis_charge_control_orca7.json'
STEPS = (.002, .001)


@dataclass(frozen=True)
class Model:
    atoms: str
    basis: str
    probes: tuple  # rows of (charge, x, y, z) in atomic units
    charge: int = 0

    def molecule(self):
        basis = self.basis
        if basis in ('1s', '2s'):
            exponents = {'H': (.8,), 'He': (1.6,)} if basis == '1s' else {
                'H': (1.4, .27), 'He': (2.3, .49)}
            basis = {atom: [[0, [a, 1.]] for a in exponents[atom]]
                     for atom in exponents if atom in self.atoms.split()}
        return gto.M(atom=self.atoms, basis=basis, charge=self.charge, unit='Bohr', verbose=0)


# Probe one side of the occupied/virtual partition at a time, then both.
# Use the same triangle and probes with two and four electrons.
# The last two geometries are held out, including all their charge coordinates.
_TRIANGLE = 'H 0 0 0; H 1.65 .25 .05; H .42 1.62 .31'
_PAIR = ((.33, 1.16, .49, -1.28), (-.33, -.25, .67, .36))
CASES = {
    'virtual': Model('He 0 0 0; H 0 0 1.67', '2s', ((.35, 1.2, .35, -.25),), 1),
    'occupied': Model('He 0 0 0; H 1.55 .1 1.72; H .1 .35 2.5', '1s',
                      ((-.33, -1.45, .3, 1.25),)),
    'dimers': Model('H -.68 0 0; H .8 .05 .35; H .15 .1 2.55; H 1.56 .13 2.94', '1s',
                    ((.43, 1.2, -.95, -.4), (-.32, -.87, .51, 1.55))),
    'water': Model('O 0 0 0; H .2 1.36 .94; H -.05 -1.46 1.13', 'sto-3g',
                   ((.44, 1.3, -.25, .7), (-.37, -1.18, .6, 1.15))),
    'cation': Model(_TRIANGLE, '1s', _PAIR, 1),
    'anion': Model(_TRIANGLE, '1s', _PAIR, -1),
    'tetra': Model('H 0 0 0; H 1.55 .22 .35; H .64 1.84 .14; H .15 .37 1.65', '1s',
                   ((.32, -.04, .89, -.16), (-.32, 1.18, 1.43, .66),
                    (.32, .97, -.23, 1.24), (-.32, .2, 1.02, .69))),
    'bent': Model('O 0 0 0; H -.41 1.48 1.32; H .35 -1.42 .94', '6-31g',
                  ((-.19, 1.5, .62, .29), (.37, -1.6, .09, -.89))),
    'lih': Model('Li 0 0 0; H .31 .29 3.05', '6-31g',
                 ((-.28, 1.7, .1, 2.4), (.31, -.71, -1.73, .74))),
}
HOLDOUT = ('bent', 'lih')


def _basis(mol):
    """Send identical exponents and coefficients to both integral libraries."""
    lines = ['%basis']
    for atom, shells in sorted(mol._basis.items()):
        lines.append(f' NewGTO {atom}')
        for angular, *primitives in shells:
            lines.append(f'  {"SP"[angular]} {len(primitives)}')
            for i, (a, c) in enumerate(primitives, 1):
                lines.append(f'   {i} {a:.13f} {c:.13f}')
        lines.append(' end')
    return '\n'.join(lines)+'\nend\n'


def _coordinates(mol, probes):
    def fmt(row):
        return ' '.join(f'{x:.10f}' for x in row)

    labels = [mol.atom_symbol(a) for a in range(mol.natm)]
    lines = [f'* xyz {mol.charge} 1']
    lines.extend(atom+' '+fmt(x) for atom, x in zip(labels, mol.atom_coords()))
    lines.extend('Q '+fmt(q) for q in probes)
    return '\n'.join(lines)+'\n*\n'


def samples(probes):
    q = np.array(probes, float)
    yield 'g0', q
    for i, h in enumerate(STEPS):
        for j in range(3*len(q)):
            for sign in (-1, 1):
                moved = q.copy()
                moved[j//3, j%3+1] += sign*h
                yield f'g{i}_{j}_{sign}', moved


def jobs(cases=CASES):
    """Generate SCF and CIS Freq, central and displaced CIS EnGrad jobs."""
    for name, model in cases.items():
        mol = model.molecule()
        no = mol.nelectron//2
        nroots = min(4, no*(mol.nao-no))
        for state in (0, 1, 2):
            template = single.deck('h2', 1.4, reference=not state)
            controls = template[template.index('%scf'):template.index('* xyz')]
            text = template.split('%basis')[0]+_basis(mol)+controls
            text = text.replace(' NRoots 1\n', f' NRoots {nroots}\n')
            text = text.replace(' IRoot 1\n', f' IRoot {state}\n')
            prefix = f'{name}-{state}-'
            yield prefix+'freq', text+_coordinates(mol, model.probes)
            if state:
                for tag, q in samples(model.probes):
                    yield prefix+tag, text.replace(' Freq\n', ' EnGrad\n')+_coordinates(mol, q)


def write(path, decks=None):
    path.mkdir(parents=True)
    if decks is None:
        decks = jobs()
    for name, deck in decks:
        folder = path/name
        folder.mkdir()
        (folder/'calc.inp').write_text(deck)


def matrix(row):
    """Unpack a symmetric matrix stored by lower triangle after the energy."""
    n = int(np.sqrt(2*(len(row)-1)))
    i, j = np.tril_indices(n)
    h = np.empty((n, n))
    h[i, j] = h[j, i] = row[1:]
    return h


def _block(path, atoms, xyz, scf):
    """Check Cartesian order including the Q centers, then keep the Q–Q block."""
    lines = path.read_text().split('$atoms')[1].split('$')[0].strip().splitlines()
    labels = [a for a in atoms if a != 'Q'] if scf else atoms
    # SCF Freq omits the Q sites from its atom table, retaining their
    # Cartesian rows and columns. Its writer may also translate the origin.
    if int(lines[0]) != len(atoms) or [line.split()[0] for line in lines[1:]] != labels:
        raise ValueError(f'Unexpected atom order in {path}')
    coords = np.loadtxt(lines[1:], usecols=(2, 3, 4))
    np.testing.assert_allclose(coords-coords[0], xyz[:len(labels)]-xyz[0], rtol=0, atol=1.e-10)
    lines = path.read_text().split('$hessian')[1].split('$')[0].strip().splitlines()
    n = 3*len(atoms)
    if int(lines[0]) != n:
        raise ValueError(f'Unexpected Hessian dimension in {path}')
    h = np.full((n, n), np.nan)
    for j in range(1, len(lines), n+1):
        cols = np.array(lines[j].split(), int)
        rows = np.loadtxt(lines[j+1:j+n+1], ndmin=2)
        np.testing.assert_array_equal(rows[:, 0], np.arange(n))
        h[:, cols] = rows[:, 1:]
    if not np.isfinite(h).all() or np.max(np.abs(h-h.T)) > 1.e-9:
        raise ValueError(f'Incomplete or asymmetric Hessian in {path}')
    m = 3*atoms.count('Q')
    return h[-m:, -m:][np.tril_indices(m)].tolist()


def _vector(folder, output, data, mol, energy, state, nroots):
    """Recover the singlet determinant expansion from ORCA's own export."""
    from .cas_xray import orbitals
    td, = data['Molecule']['TD-DFT']
    no, n = mol.nelectron//2, mol.nao
    dim = no*(n-no)
    roots = np.array(re.findall(r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*Mult 1', output, re.M), float)
    e0 = float(re.search(r'Total Energy\s+:\s+([-\d.]+) Eh', output)[1])
    if (td['Multiplicity'] != 1 or td['TDA'] != 'ON' or td['IRoot'] != state
            or td['OrbWin'] != [0, no-1, no, n-1] or len(roots) != nroots
            or not re.search(r'Dimension of the eigenvalue problem\s+\.\.\.\s+'+str(dim)+r'\b', output)
            or abs(td['Energy']-roots[state-1]) > 5.1e-7
            or abs(td['Energy']+e0-energy) > 1.e-9):
        raise ValueError(f'Unexpected root, orbital window or energy in {folder}')
    x = np.asarray(td['X'][1:])
    if x.shape != (no, n-no) or abs(np.linalg.norm(x)-1.) > 1.e-8:
        raise ValueError(f'Unexpected CIS vector in {folder}')
    gap = min(abs(np.delete(roots, state-1)-roots[state-1]))
    eps = np.array([mo['OrbitalEnergy'] for mo in data['Molecule']['MolecularOrbitals']['MOs']])
    if min(np.diff(eps)) < 1.e-5:
        raise ValueError(f'Inspect near-degenerate or reordered MOs in {folder}')
    return (orbitals(mol, data), x/np.sqrt(2), eps[None, no:]-eps[:no, None], td['Energy']), gap


def _read(path, deck, mol, state):
    text = (path/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    if (not echo or (path/'calc.inp').read_text() != deck or echo[:-1] != deck.splitlines()
            or 'END OF INPUT' not in echo[-1]):
        raise ValueError(f'Input mismatch in {path}')
    freq = ' Freq\n' in deck
    required = ['Program Version 7.0.0 ', 'SCF CONVERGED AFTER', 'ORCA TERMINATED NORMALLY']
    if state:
        required += ['CIS-EXCITED STATES (SINGLETS)', 'EXCITED STATE GRADIENT DONE',
                     'DIIS EQUATION SOLVER', f'IROOT {state}']
    if freq:
        required += ['CP-SCF equations solved']
        if state:
            required += ['TDA Linear Equations CONVERGED Below 1.000e-09']
    if (not all(t in text for t in required)
            or ('EXCITED STATE HESSIAN' in text) != bool(state and freq)
            or not re.search(r'Number of basis functions\s+\.\.\.\s+'+str(mol.nao)+r'\b', text)
            or not re.search(r'SCF Hessian\s+\.\.\.\s+'+('NO' if state else 'YES'), text)):
        raise ValueError(f'Unexpected calculation or termination in {path}')
    geometry = [line.split() for line in deck.split('* xyz')[1].splitlines()[1:-1]]
    atoms = [row[0] for row in geometry]
    xyz = np.array([row[-3:] for row in geometry], float)
    charges = [float(row[1]) if row[0] == 'Q' else gto.charge(row[0]) for row in geometry]
    table = text.split('CARTESIAN COORDINATES (A.U.)')[1].splitlines()[3:3+len(atoms)]
    np.testing.assert_array_equal([s.split()[1] for s in table], atoms)
    # ZA is printed to four decimals. The unrounded values are in calc.json.
    np.testing.assert_allclose([float(s.split()[2]) for s in table], np.round(charges, 4),
                               rtol=0, atol=1.e-10)
    np.testing.assert_allclose(np.array([s.split()[-3:] for s in table], float), xyz, rtol=0, atol=1.e-6)
    energy, = map(float, re.findall(r'^FINAL SINGLE POINT ENERGY\s+([\d.-]+)', text, re.M))
    if freq:
        values = _block(path/'calc.hess', atoms, xyz, not state)
    else:
        blocks = (path/'calc.engrad').read_text().split('#')
        if int(blocks[3]) != len(atoms) or abs(float(blocks[6])-energy) > 1.e-10:
            raise ValueError(f'Unexpected gradient or energy in {path}')
        coords = np.loadtxt(blocks[12].strip().splitlines())
        np.testing.assert_array_equal(coords[:, 0], [119 if a == 'Q' else gto.charge(a) for a in atoms])
        np.testing.assert_allclose(coords[:, 1:], xyz, rtol=0, atol=5.1e-8)
        g = np.array(blocks[9].split(), float).reshape(len(atoms), 3)
        np.testing.assert_allclose(g.sum(axis=0), 0., rtol=0, atol=1.e-8)
        values = g[mol.natm:].ravel().tolist()
    vec = gap = None
    if state:
        data = json.loads((path/'calc.json').read_text())
        m = data['Molecule']
        if (m['CoordinateUnits'] != 'Bohrs' or m['Charge'] != mol.charge
                or m['Multiplicity'] != 1 or m['HFTyp'] != 'RHF'
                or any(a['Basis'] for a in m['Atoms'][mol.natm:])):
            raise ValueError(f'Unexpected reference or basis in {path}')
        np.testing.assert_array_equal([a['ElementLabel'] for a in m['Atoms']], atoms)
        np.testing.assert_allclose([a['NuclearCharge'] for a in m['Atoms']], charges, rtol=0, atol=1.e-12)
        np.testing.assert_allclose([a['Coords'] for a in m['Atoms']], xyz, rtol=0, atol=1.e-12)
        nroots = int(re.search(r' NRoots (\d+)\n', deck)[1])
        vec, gap = _vector(path, text, data, mol, energy, state, nroots)
    iterations = None
    if state and freq:
        solver = text.split('TDASOLVER Davidson-type linear equation solver')[1]
        iterations = max(map(int, re.findall(r'^\s*(\d+)\s+\(rhs\s+', solver, re.M)))
    return [energy, *values], vec, gap, iterations


def overlaps(mol, center, displaced):
    """Absolute overlap of normalized singlet states and worst canonical MO."""
    from electrolites._ic_subspace import _singles
    c, x = center[:2]
    b, y = displaced[:2]
    s = c.T @ mol.intor('int1e_ovlp') @ b
    overlap = abs(np.sum(x*_singles(s, mol.nelectron//2, True)(y)))
    return float(overlap), float(abs(np.diag(s)).min())


def collect(base):
    rows = {}
    centers = {}
    molecules = {key: model.molecule() for key, model in CASES.items()}
    for tag, deck in jobs():
        name, key, kind = tag.split('-', 2)
        mol = molecules[name]
        row, vec, gap, iterations = _read(base/tag, deck, mol, int(key))
        data = rows.setdefault(name, {})
        if key == '0':
            data['scf'] = row
            continue
        if kind == 'freq':
            if key == '1':
                data['input'] = deck
            centers[name, key] = vec
            data[key] = dict(freq=row, samples=[], weights=[], cp_iteration=iterations,
                             min_gap=gap, min_overlap=1., min_mo_overlap=1.)
        else:
            root = data[key]
            if kind == 'g0' and abs(row[0]-root['freq'][0]) > 1.e-9:
                raise ValueError(f'Central energies disagree in {name} root {key}')
            gaps = centers[name, key][2]
            _, y, _, excitation = vec
            overlap, mo = overlaps(mol, centers[name, key], vec)
            if min(overlap, mo) < .99:
                raise ValueError(f'Inspect {tag}, root overlap {overlap}')
            root['min_overlap'] = min(root['min_overlap'], overlap)
            root['min_mo_overlap'] = min(root['min_mo_overlap'], mo)
            root['min_gap'] = min(root['min_gap'], gap)
            root['samples'].append(row)
            # Keep the central orbital energies fixed, varying only the
            # squared CIS amplitudes. Both this moment and omega are in Eh.
            root['weights'].append([float(2*np.sum(gaps*y*y)), excitation])
    return rows


def differences(records):
    """Central energy slopes, energy curvature diagonals and gradient columns."""
    data = np.asarray(records)
    n = data.shape[1]-1
    pairs = data[1:].reshape(len(STEPS), n, 2, n+1)
    estimates = []
    for h, pair in zip(STEPS, pairs):
        minus, plus = pair[:, 0], pair[:, 1]
        slopes = (plus-minus)/(2*h)
        curvature = ((plus[:, 0]-data[0, 0]) + (minus[:, 0]-data[0, 0]))/h**2
        estimates.append((slopes[:, 0], curvature, slopes[:, 1:].T))
    # The half-step column is independent of the larger-step column.
    estimates.append(tuple((4*b-a)/3 for a, b in zip(*estimates)))
    return tuple(np.stack(column) for column in zip(*estimates))


def _errors(values, target):
    return [float(np.max(abs(x-target))) for x in values]


def weight_slopes(row):
    """Independent derivatives of the canonical CIS moment and excitation."""
    values = np.array(row['weights'])
    avg, excitation = values[0]
    p = values[1:].reshape(len(STEPS), -1, 2, 2)
    s = (p[:, :, 1]-p[:, :, 0])/(2*np.array(STEPS)[:, None, None])
    s = np.stack([*s, (4*s[1]-s[0])/3])
    return -.5*s[:, :, 0]/(avg-excitation), s[:, :, 1]


def raw(data):
    """Compare ORCA to its own derivatives, with no reference calculation."""
    for name, model in CASES.items():
        for state in (1, 2):
            row = data[name][str(state)]
            h = matrix(row['freq'])
            g, diag, fd = differences(row['samples'])
            error = h-fd[-1]
            i, j = np.unravel_index(np.argmax(abs(error)), error.shape)
            yield dict(name=name, state=state, holdout=name in HOLDOUT, probes=len(model.probes),
                       overlap=row['min_overlap'], gap=row['min_gap'], peak=[int(i), int(j)],
                       freq=h[i, j], gradient_fd=fd[:, i, j].tolist(), delta=error[i, j],
                       energy_fd=_errors(diag, np.diag(fd[-1])),
                       gradient_errors=_errors(g, row['samples'][0][1:]))


def audit(base, archive):
    actual = collect(base)
    if actual.keys() != archive.keys():
        raise ValueError('Unexpected cases in the ORCA archive')
    for name, data in actual.items():
        if data['input'] != archive[name]['input']:
            raise ValueError(f'Input changed for {name}')
        np.testing.assert_allclose(data['scf'], archive[name]['scf'], rtol=0, atol=1.e-8)
        for state in ('1', '2'):
            ref = archive[name][state]
            limits = dict(freq=1.e-7, samples=1.e-9, weights=1.e-9, min_gap=2.e-6,
                          min_overlap=1.e-8, min_mo_overlap=1.e-8, cp_iteration=0)
            for field, atol in limits.items():
                np.testing.assert_allclose(data[state][field], ref[field], rtol=0, atol=atol,
                                           err_msg=f'{name} S{state} {field}')
    return actual


def _null(a):
    """Orthonormal basis of probe directions annihilating a tensor derivative."""
    u, s, _ = np.linalg.svd(a.reshape(len(a), -1), full_matrices=True)
    return u[:, np.count_nonzero(s > 1.e-10):]


def _stationary(reference, error, fd):
    null = _null(reference['u'])
    if not null.size:
        return None
    val, vec = np.linalg.eigh(null.T @ error @ null)
    direction = null @ vec[:, np.argmax(abs(val))]
    direction *= np.sign(direction[np.argmax(abs(direction))])
    u = np.einsum('x,xai->ai', direction, reference['u'])
    return dict(nullity=null.shape[1], direction=direction.tolist(),
                orbital_norm=np.linalg.norm(u),
                projected=direction @ error @ direction,
                original=direction @ reference['prediction'] @ direction,
                estimate=direction @ reference['estimate'] @ direction,
                response=direction @ reference['response'] @ direction,
                fd_error=direction @ (fd-reference['hessian']) @ direction)


def compare(data, *, gpu=False, displace=False):
    """Evaluate the trial expression independently of all archived Hessians."""
    from .cis_charge_reference import reference, reoptimized
    for name, model in CASES.items():
        center = reference(model, gpu=gpu)
        ground = center[0]
        scf = data[name]['scf']
        if displace:
            check = reoptimized(model, gpu=gpu)
        for state in (1, 2):
            ref = center[state]
            row = data[name][str(state)]
            h = ref['hessian']
            error = matrix(row['freq'])-h
            g, diag, fd = differences(row['samples'])
            i, j = np.unravel_index(abs(error).argmax(), h.shape)
            c, omega = weight_slopes(row)
            residual = error-ref['estimate']
            w = ref['domega']
            p = np.eye(len(w))-np.outer(w, w)/(w @ w)
            result = dict(name=name, state=state, holdout=name in HOLDOUT,
                          backend=ref['backend'], cp_iteration=row['cp_iteration'],
                          shape=list(ref['z'].shape), gap=ref['gap'], overlap=row['min_overlap'],
                          ground_energy_error=abs(ground['energy']-scf[0]),
                          ground_hessian_error=abs(ground['hessian']-matrix(scf)).max(),
                          energy_error=abs(ref['energy']-row['freq'][0]),
                          gradient_error=abs(ref['gradient']-row['samples'][0][1:]).max(),
                          slopes=_errors(g, ref['gradient']), energy_fd=_errors(diag, np.diag(h)),
                          gradient_fd=_errors(fd, h), peak=[int(i), int(j)], delta=error[i, j],
                          analytic=h[i, j], freq=h[i, j]+error[i, j], predicted=ref['estimate'][i, j],
                          remaining=abs(residual).max(), projected=abs(p @ residual @ p).max(),
                          original=abs(error-ref['prediction']).max(),
                          orbital=abs(error-ref['orbital']).max(), bare=abs(error-ref['bare']).max(),
                          c_errors=_errors(c, ref['c']), omega_errors=_errors(omega, w),
                          stationary=_stationary(ref, error, fd[-1]))
            if displace:
                samples = check['samples'][state]
                g, diag, fd = differences(samples)
                deviation = abs(np.array(samples)-row['samples']).max(axis=0)
                result['reoptimized'] = dict(overlap=check['min_overlap'],
                                             gradient_fd=_errors(fd, h),
                                             energy_fd=_errors(diag, np.diag(h)),
                                             slopes=_errors(g, ref['gradient']),
                                             u_errors=check['u_errors'], f_errors=check['f_errors'],
                                             orca=deviation.tolist())
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path, help='write input decks into a new directory')
    mode.add_argument('--audit', type=Path, help='read and check a fresh set of ORCA calculations')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], help='solve the operator response')
    parser.add_argument('--displace', action='store_true', help='repeat the SCF/CIS displacements')
    args = parser.parse_args()
    if args.write:
        write(args.write)
        return
    data = json.loads(DATA.read_text())
    if args.audit:
        data = audit(args.audit, data)
    if args.displace and not args.backend:
        parser.error('--displace needs --backend')
    rows = (compare(data, gpu=args.backend == 'gpu', displace=args.displace) if args.backend
            else raw(data))
    for item in rows:
        print(json.dumps(item, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
