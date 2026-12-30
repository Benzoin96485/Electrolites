"""Moving-basis CIS curvatures along compensated RHF orbital paths."""
import argparse
import json
from pathlib import Path

import numpy as np

from .cis_single_channel import DATA as ORIGINAL, MODELS, _read, deck, matrix, probe_cases

DATA = Path(__file__).with_name('data')/'cis_moving_orca7.json'
STEPS = (4, 2, 1)
PATHS = ('bond', 'frame', 'occupied', 'virtual', 'fixed')


def cases():
    for name, kind, r, probes in probe_cases():
        if len(probes) == 2:
            yield name, kind, r, probes


def tangents(kind, radius, probes):
    """Columns for dR_H and Cartesian probe displacements. No ORCA inputs."""
    from mpmath import mp
    from .cis_single_channel_reference import _angle, _coefficients, _energy, _integrals

    def number(value):
        return mp.mpf(str(value))

    def pair(i, j):
        return mp.matrix([i[0]*j[0], i[0]*j[1]+i[1]*j[0], i[1]*j[1]])

    def orbitals(h, eri, s, angle):
        g = mp.matrix([1, 1])/mp.sqrt(2*(1+s))
        b = mp.matrix([1, -1])/mp.sqrt(2*(1-s))
        o = mp.cos(angle)*g + mp.sin(angle)*b
        v = -mp.sin(angle)*g + mp.cos(angle)*b
        oo, vv, ov = pair(o, o), pair(v, v), pair(o, v)
        eo = mp.fdot(oo, h + eri*oo)
        ev = mp.fdot(vv, h + 2*eri*oo) - mp.fdot(ov, eri*ov)
        return mp.matrix([eo, ev, ov[1], s])

    def axis(i):
        def varied(y, kernel):
            rr = r
            xyz = [list(q) for q in charges]
            if i == 0:
                rr += y
            else:
                xyz[(i-1)//3][1+(i-1) % 3] += y
            return kernel(rr, z, alpha, xyz)

        dy = mp.diff(lambda y: varied(y, _coefficients), mp.zero)
        dt = -mp.diff(lambda a: _energy(dy, a, 'rhf'), t)/k
        der = mp.diff(lambda y: orbitals(*varied(y, _integrals), t+y*dt), mp.zero)
        return [dt, der[0], der[1], der[3]*base[2], der[3]]

    with mp.workdps(45):
        z, alpha, _ = MODELS[kind]
        r, alpha = number(radius), number(alpha)
        charges = [(number(q), number(x), mp.zero, number(d)) for q, x, d in probes]
        coeff = _coefficients(r, z, alpha, charges)
        t = _angle(coeff)
        k = mp.diff(lambda a: _energy(coeff, a, 'rhf'), t, 2)
        lam = -mp.diff(lambda a: _energy(coeff, a, 'singlet'), t)/k
        base = orbitals(*_integrals(r, z, alpha, charges), t)
        jac = np.array([axis(i) for i in range(1+3*len(probes))], float).T
        return dict(angle=float(t), energies=np.array(list(base)[:2], float),
                    multiplier=float(lam), jac=jac)


def directions(jac):
    """Unit vectors from the orbital Jacobian, in the order R, Q1 xyz, Q2 xyz."""
    system = jac[:3, 1:]
    if np.linalg.matrix_rank(system) != 3:
        raise ValueError('expected independently variable orbital angle and energies')

    def unit(p):
        # Fixed decimal precision makes the input decks reproducible.
        return np.round(p/np.linalg.norm(p), 11)

    result = {'bond': np.eye(len(jac[0]))[0]}
    for tag, metric in [('frame', 0.), ('occupied', -.5), ('virtual', .5)]:
        col = jac[:3, 0].copy()
        col[0] += metric*jac[3, 0]
        result[tag] = unit(np.r_[1., np.linalg.lstsq(system, -col, rcond=None)[0]])
    # Project Q1-x into the fixed-basis null space, avoiding trivial y motions.
    e = np.eye(len(system[0]))[0]
    result['fixed'] = unit(np.r_[0., e - np.linalg.lstsq(system, system @ e, rcond=None)[0]])
    return result


def inputs():
    for name, kind, r, probes in cases():
        p = deck(kind, r, 'EnGrad').rsplit('\nH 0 0 ', 1)[0]
        xyz = np.array([r]+[v for q, x, z in probes for v in (x, 0., z)])

        def placed(a):
            rows = [p, f'H 0 0 {a[0]:.14f}']
            for (q, *_), (x, y, z) in zip(probes, a[1:].reshape(-1, 3)):
                rows.append(f'Q {q} {x:.14f} {y:.14f} {z:.14f}')
            return '\n'.join(rows)+'\n*\n'

        yield name+'-center', placed(xyz)
        for path, vec in directions(tangents(kind, r, probes)['jac']).items():
            for step in STEPS:
                for n in (-step, step):
                    yield f'{name}-{path}-{n}', placed(xyz+.001*n*vec)



def read(folder, text):
    """Confirm both the Cartesian calculation and the two-orbital export."""
    row = _read(folder, text)
    data = json.loads((folder/'calc.json').read_text())['Molecule']
    atoms = data['Atoms']
    a, b, p, q = atoms
    td, = data['TD-DFT']
    mos = data['MolecularOrbitals']
    if (data['HFTyp'] != 'RHF' or data['CoordinateUnits'] != 'Bohrs' or mos['EnergyUnit'] != 'Eh'
            or [mo['Occupancy'] for mo in mos['MOs']] != [2., 0.]
            or td['OrbWin'] != [0, 0, 1, 1] or td['TDA'] != 'ON' or td['Multiplicity'] != 1
            or td['IRoot'] != 1 or abs(abs(td['X'][1][0])-1.) > 1.e-11
            or p['Basis'] or q['Basis']):
        raise ValueError(f'unexpected orbitals or state in {folder}')
    lines = text.split('* xyz')[1].splitlines()[1:-1]
    xyz = [[float(x) for x in line.split()[2 if line.startswith('Q ') else 1:][:3]] for line in lines]
    np.testing.assert_allclose([x['Coords'] for x in atoms], xyz, rtol=0., atol=1.e-12)
    kind = folder.name.split('-')[0]
    z, alpha, _ = MODELS[kind]
    np.testing.assert_allclose([x['NuclearCharge'] for x in atoms],
                               [z, 1, *[float(y.split()[1]) for y in lines[2:]]])
    aa, bb = [x['Basis'][0]['Exponents'][0] for x in (a, b)]
    if aa != alpha or bb != .8:
        raise ValueError(f'unexpected basis in {folder}')
    s = (2*np.sqrt(aa*bb)/(aa+bb))**1.5*np.exp(-aa*bb/(aa+bb)*b['Coords'][2]**2)
    c = np.array([mo['MOCoefficients'] for mo in mos['MOs']]).T
    np.testing.assert_allclose(c.T @ [[1., s], [s, 1.]] @ c, np.eye(2), atol=1.e-10, rtol=0.)
    g = (c[0, 0]+c[1, 0])*np.sqrt((1+s)/2)
    u = (c[0, 0]-c[1, 0])*np.sqrt((1-s)/2)
    angle = np.arctan2(u*np.sign(g), abs(g))
    return dict(**row, angle=float(angle), energies=[mo['OrbitalEnergy'] for mo in mos['MOs']])


def differences(rows, name, path, vector):
    """Central differences and two Richardson extrapolations, coarse to fine."""
    def extract(row):
        return np.r_[row['angle'], row['energies'], vector @ np.array(row['gradient'][5:])]

    vals = []
    e = rows[name+'-center']['energy']
    for step in STEPS:
        h = .001*step
        a, b = [rows[f'{name}-{path}-{sign*step}'] for sign in (-1, 1)]
        slope = (extract(b)-extract(a))/(2*h)
        curvature = (b['energy']-2*e+a['energy'])/h**2
        vals.append(np.r_[slope, curvature])
    vals.extend([(4*b-a)/3 for a, b in zip(vals, vals[1:])])
    return np.array(vals)


def comparisons(rows):
    from .cis_single_channel_reference import independent
    previous = json.loads(ORIGINAL.read_text())
    for name, kind, r, qs in cases():
        z, alpha, _ = MODELS[kind]
        base = tangents(kind, r, qs)
        jac = base['jac']
        h = matrix(previous, name+'-freq')[5:, 5:]
        scf = matrix(previous, name+'-scf')[5:, 5:]
        center = rows[name+'-center']
        for path, vec in directions(jac).items():
            direct = independent(z, alpha, r, probes=qs, direction=vec)
            ref = direct['singlet']['curvature']
            dtheta, deo, dev, metric, ds = jac @ vec
            observed = differences(rows, name, path, vec)
            delta = np.max(abs(observed[:, :3] - [dtheta, deo, dev]), axis=1)
            residual = vec @ h @ vec-ref
            pred = -2*base['multiplier']*(dev-deo)*np.array(
                [dtheta, dtheta-.5*metric, dtheta+.5*metric])
            yield dict(name=name, path=path, vector=vec.tolist(), derivative=(jac @ vec).tolist(),
                       orbitals=float(max(abs(center['angle']-base['angle']),
                                          np.max(abs(center['energies']-base['energies'])))),
                       orbital_error=delta.tolist(), measured=observed.tolist(),
                       angle_error=float(abs(dtheta-direct['dtheta'])),
                       gradient_error=(observed[:, 3]-ref).tolist(),
                       energy_error=(observed[:, 4]-ref).tolist(), exact=ref,
                       scf_error=float(vec @ scf @ vec-direct['rhf']['curvature']),
                       freq=float(vec @ h @ vec), residual=float(residual), predicted=pred.tolist())


def collect(root):
    return {name: read(root/name, text) for name, text in inputs()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument('--inputs', type=Path)
    opt.add_argument('--collect', type=Path)
    opt.add_argument('--audit', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for name, text in inputs():
            folder = args.inputs/name
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'calc.inp').write_text(text)
    else:
        if args.collect:
            DATA.write_text(json.dumps(collect(args.collect), indent=2, allow_nan=False)+'\n')
        rows = json.loads(DATA.read_text())
        if args.audit:
            fresh = collect(args.audit)
            if fresh.keys() != rows.keys():
                raise ValueError('ORCA job list changed')
            for key in rows:
                for field, value in fresh[key].items():
                    np.testing.assert_allclose(value, rows[key][field], atol=1.e-11, rtol=0.)
        for record in comparisons(rows):
            print(json.dumps(record, allow_nan=False))
