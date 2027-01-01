"""Independent tblite 0.8.0 charge and directional derivatives for native CEH.

The external executable is used only with --generate. Replay reads saved,
unrounded charges for each displaced geometry, including the centre.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.draco_open_ceh import MOLECULES, _slope, _tblite

REFERENCE = Path(__file__).with_name('data')/'draco_native_ceh.json'
OFFSETS = (-4, -2, -1, 0, 1, 2, 4)


def cases():
    """Exercise d-d couplings, all parameter rows, ions and degenerate orbitals."""
    x = np.array([[.36, -.81, 3.91], [0., 0., 0.], [1.83, .86, -1.03], [-.3, 1.78, -3.6]])
    for k in range(1, 87):
        # Use two lanthanides and a singlet to keep total and f-in-core
        # valence electron counts even.
        z = np.array([k, 16, 8, k] if 57 <= k <= 71 else [k, 16, 1])
        yield f'z{k:02}', z, x[:len(z)], 0, int(z.sum() % 2)
    systems = dict(MOLECULES, hcl=(0, 1, 'H .1 .1 .2; Cl .02 .1 1.4'),
                   socl=(0, 2, 'S .2 -.3 0; O .03 .1 1.48; Cl 1.8 .21 -.2'),
                   fecl2=(0, 5, 'Fe 0 0 0; Cl .04 0 2.14; Cl 0 -.1 -2.21'))
    for name, (q, m, atoms) in systems.items():
        mol = gto.M(atom=atoms, charge=q, spin=m-1, basis=[[0, [1., 1.]]], verbose=0)
        yield name, mol.atom_charges(), mol.atom_coords(), q, m-1


def generate(executable, path):
    rng = np.random.default_rng(7219)
    rows = {}
    step = .002
    for name, z, x, charge, spin in cases():
        u = rng.normal(size=x.shape)
        u /= np.linalg.norm(u)
        q = [_tblite(executable, z, x+k*step*u, charge, spin, 4000).tolist() for k in OFFSETS]
        rows[name] = dict(z=z.tolist(), x=x.tolist(), direction=u.tolist(), spin=spin,
                          charge=charge, q=q)
    result = dict(reference='tblite 0.8.0 guess --method ceh --etemp-guess 4000',
                  units='bohr, e', step=step, offsets=OFFSETS, cases=rows)
    path.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')).replace(
        ']]},', ']]},\n')+'\n')


def compare(row, step):
    from electrolites import ceh

    u = np.ravel(row['direction'])
    points = dict(zip(OFFSETS, np.array(row['q'])))
    z, x, charge, spin = row['z'], row['x'], row['charge'], row['spin']
    q, jac, hess = ceh.derivatives(z, x, charge, spin=spin)
    value, pullback = ceh.charges(z, x, charge, spin=-spin)
    adj = np.array([pullback(v).ravel() for v in np.eye(len(z))])
    errors = dict(charges=abs(q-points[0]).max(), spin=abs(value-q).max(),
                  adjoint=abs(jac-adj).max(), symmetry=abs(hess-hess.transpose(0, 2, 1)).max(),
                  total=max(abs(q.sum()-charge), abs(jac.sum(0)).max(), abs(hess.sum(0)).max()),
                  translation=abs(hess.reshape(len(z), len(u), -1, 3).sum(2)).max())
    for k in (1, 2):
        p, m, pp, mm = [points[i]-points[0] for i in (k, -k, 2*k, -2*k)]
        second = (16*(p+m)-pp-mm)/(12*(step*k)**2)
        errors[f'slope{k}'] = abs(jac@u-_slope(points, k, step)).max()
        errors[f'curvature{k}'] = abs(u@hess@u-second).max()
    return errors


def replay(path=REFERENCE):
    data = json.loads(path.read_text())
    if data['offsets'] != list(OFFSETS) or data['units'] != 'bohr, e':
        raise ValueError('unexpected CEH stencil or units')
    return {name: compare(row, data['step']) for name, row in data['cases'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', type=Path, metavar='TBLITE')
    parser.add_argument('--data', type=Path, default=REFERENCE)
    args = parser.parse_args()
    if args.generate:
        generate(args.generate.resolve(), args.data)
    results = replay(args.data)
    for key in next(iter(results.values())):
        error, name = max((row[key], name) for name, row in results.items())
        print(key, name, error)


if __name__ == '__main__':
    main()
