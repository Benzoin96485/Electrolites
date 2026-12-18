"""Analytic TDA Hessians, Cartesian differences and ORCA 7 frequency controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.hessian.thermo import harmonic_analysis

from .excited_ic import _lih, minimum
from .triplet_grad import solve
from electrolites import nonradiative, tda_hessian, triplet_grad
from electrolites._td_response import solve as response

DATA = json.loads(Path(__file__).with_name('data').joinpath('tda_hessian_orca7.json').read_text())
CASES = DATA['cases']


def reference(name, level=1, mol=None):
    row = CASES[name]
    if mol is None:
        atoms = row['input'].split('* xyz 0 1')[1].split('*')[0]
        mol = gto.M(atom=atoms, basis='def2-svp', verbose=0)
    return solve(mol, row['xc'], True, level=level, polish=True, dense=True, singlet=row['singlet'])


def flat(h):
    return h.transpose(0, 2, 1, 3).reshape(3*len(h), -1)


def _max(a):
    return float(abs(a).max())


def _match(td, moved, state, follow):
    """Compare the chosen root with its neighbors before taking a difference."""
    tr = nonradiative.ic_transport(td, moved, 1, (2, 3), etf=False)
    overlaps = abs(tr['overlap'][state-1])
    selected = int(overlaps.argmax())+1
    if overlaps[selected-1] < .95:
        raise RuntimeError('ambiguous overlap, reduce the displacement')
    if state != selected and not follow:
        raise RuntimeError('root order changed, reduce the displacement or inspect with --follow')
    return selected, overlaps


def differences(name, td, level, steps=(.001, .0005), follow=False):
    """Differentiate gradients and also check the diagonal against total energies."""
    state = CASES[name]['state']
    mol = td.mol
    e = td._scf.e_tot + td.e[state-1]
    directions = np.eye(3*mol.natm).reshape(-1, mol.natm, 3)
    overlap = 1.
    derivatives, diagonal, changes = [], [], []
    for h in steps:
        gradients, energies = [], []
        for axis, d in enumerate(directions):
            g, en = [], []
            for sign in (1, -1):
                x = mol.atom_coords()+sign*h*d
                moved = reference(name, level, mol.set_geom_(x, unit='Bohr', inplace=False))
                selected, values = _match(td, moved, state, follow)
                overlap = min(overlap, float(values[selected-1]))
                if selected != state:
                    changes.append(dict(axis=axis, step=sign*h, selected=selected,
                                        overlaps=values.tolist()))
                if td.singlet and CASES[name]['xc'] == 'rhf':
                    driver = moved.Gradients()
                    driver.cphf_conv_tol = 1.e-12
                    driver.cphf_max_cycle = 80
                    grad = driver.kernel(state=selected)
                else:
                    grad = triplet_grad._contract(moved, response(moved, selected, tol=1.e-12))[0]
                g.append(grad.ravel())
                en.append(moved._scf.e_tot + moved.e[selected-1])
            gradients.append((g[0]-g[1])/(2*h))
            energies.append(((en[0]-e)+(en[1]-e))/h**2)
        derivatives.append(np.asarray(gradients))
        diagonal.append(np.asarray(energies))
    ratio = (steps[0]/steps[1])**2
    for a in (derivatives, diagonal):
        a.append((ratio*a[1]-a[0])/(ratio-1))
    return derivatives, diagonal, overlap, changes


def check(name, level=1, fd=False, steps=(.001, .0005), follow=False):
    row = CASES[name]
    td = reference(name, level)
    result = tda_hessian.analyze(td, row['state'])
    h = flat(result.pop('hessian'))
    g = result.pop('gradient')
    xyz = td.mol.atom_coords()
    rot = max(_max(h @ np.cross(axis, xyz).ravel()-np.cross(axis, g).ravel())
              for axis in np.eye(3))
    result.update(case=name, grid=level, hessian=h.tolist(), gradient=g.tolist(),
                  translation=_max(h.reshape(td.mol.natm, 3, -1).sum(axis=0)), rotation=rot,
                  orca=_max(h-row['hessian']), energy_error=abs(result['energy']-row['energy']))
    if 'numerical' in row:
        c, f = np.array(row['numerical'])
        ref = (4*f-c)/3
        result.update(numerical=_max(h-ref), orca_numerical=_max(row['hessian']-ref))
    if fd:
        if not steps[0] > steps[1] > 0.:
            raise ValueError('use two decreasing positive displacement steps in bohr')
        derivatives, diagonal, overlap, changes = differences(name, td, level, steps, follow)
        result.update(fd=[_max(d-h) for d in derivatives], overlap=overlap,
                      steps=steps, changes=changes, diagonal=[_max(d-h.diagonal()) for d in diagonal])
    return result


def stationary():
    """Use two independent CIS minima and feed their full Hessians to IC."""
    td, surfaces, results = [], [], []
    for state in (1, 4):
        row = minimum(state)
        root = _lih(row['bohr'])
        r = tda_hessian.analyze(root, state)
        h = r['hessian']
        freq = harmonic_analysis(root.mol, h)['freq_wavenumber']
        row.update(analytic=float(h[1, 1, 2, 2]), gradient=_max(r['gradient']),
                   frequency=float(freq[0].real))
        td.append(root)
        surfaces.append(h)
        results.append(row)
    ic = nonradiative.ic_from_td(td[0], 4, final=1, initial_mol=td[1].mol,
                                  initial_hessian=surfaces[1], hessian=surfaces[0],
                                  adiabatic_energy=results[1]['hartree']-results[0]['hartree'],
                                  temperature=400., gamma=100., sigma=60.)
    return dict(surfaces=results, rate=ic['rate'], e00=ic['e00'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['all', 'stationary', *CASES])
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--follow', action='store_true', help='inspect a change in energy ordering')
    parser.add_argument('--steps', nargs=2, type=float, default=(.001, .0005))
    args = parser.parse_args()
    for name in CASES if args.case == 'all' else [args.case]:
        result = stationary() if name == 'stationary' else check(name, args.level, args.fd, args.steps, args.follow)
        print(json.dumps(result, allow_nan=False), flush=True)
