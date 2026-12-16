"""Displaced total energies for G02 gradients and one-body response densities."""
import argparse
import json

import numpy as np
from pyscf import gto

from benchmarks.triplet_grad import CASES, DATA, molecule, solve
from electrolites import triplet_grad
from electrolites._population import host


def _orbitals(td):
    mf = td._scf
    occ, c = host(mf.mo_occ), host(mf.mo_coeff)
    return c[:, occ > 0], c[:, occ == 0]


def _plus(x, y):
    p = host(x)+host(y)
    return p/np.linalg.norm(p)


def _match(td, state, other):
    """Absolute transition-density overlaps across the two AO metrics."""
    o, v = _orbitals(td)
    u, w = _orbitals(other)
    s = gto.intor_cross('int1e_ovlp', td._scf.mol, other._scf.mol)
    p = (u.T @ s.T @ o) @ _plus(*td.xy[state-1]) @ (v.T @ s @ w)
    scores = np.array([abs(np.sum(p*_plus(*xy))) for xy in other.xy])
    k = int(scores.argmax())
    if scores[k] < .99 or np.any(np.delete(scores, k) > .5) or not host(other.converged)[k]:
        raise ValueError(f'unresolved triplet root, overlaps {scores}')
    return k, float(scores[k])


def check(mol, xc, tda, state=1, *, gpu=False, level=1, coord=(0, 2), dense=None,
          steps=(2e-4, 1e-4), field_steps=None, singlet=False):
    """Rebuild SCF and response at each displacement. All steps in atomic units."""
    def calc(m, dh=None):
        return solve(m, xc, tda, gpu, level, perturbation=dh, dense=dense, polish=True,
                     singlet=singlet)

    td = calc(mol)
    if singlet:
        from electrolites import excited_population
        result = excited_population.densities(td, state, relaxed=True)
        d = host(result['relaxed']).sum(axis=0)
        expected, translation = {}, None
    else:
        result = triplet_grad.analyze(td, state)
        g = result['gradient']
        d = host(result['density'])
        expected = dict(geometry=float(g[coord]))
        translation = float(abs(g.sum(axis=0)).max())
    # Probe the spin-summed density with a fixed AO dipole integral.
    op = mol.intor_symmetric('int1e_r', comp=3)[2]
    expected['field'] = float(np.sum(op*d))
    rows = []
    for probe, analytical in expected.items():
        for h in (field_steps if probe == 'field' and field_steps is not None else steps):
            energies, indices, overlaps = [], [], []
            for sign in (-1, 1):
                if probe == 'geometry':
                    xyz = mol.atom_coords()
                    xyz[coord] += sign*h
                    new = calc(mol.set_geom_(xyz, unit='Bohr', inplace=False))
                else:
                    new = calc(mol, sign*h*op)
                k, overlap = _match(td, state, new)
                overlaps.append(overlap)
                indices.append(k+1)
                energies.append(float(new._scf.e_tot)+float(new.e[k]))
            fd = (energies[1]-energies[0])/(2*h)
            rows.append(dict(probe=probe, step=h, analytic=analytical, fd=fd,
                             error=abs(fd-analytical), overlap=min(overlaps), states=indices))
    return dict(backend=result['backend'], xc=xc, tda=tda, state=state, coord=coord,
                level=level, singlet=singlet, translation=translation, checks=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--singlet-density', action='store_true')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    for name in args.names or (DATA['singlets'] if args.singlet_density else CASES):
        geom, xc, approx = name.split('-')
        # The low-lying formaldehyde TDHF state has strong field curvature.
        h = {'h2co-rhf-rpa': 8e-6, 'h2s-rhf-tda': 5e-5, 'h2s-rhf-rpa': 5e-5}.get(name, 2e-4)
        r = check(molecule(name), xc, approx == 'tda', CASES[name]['state'],
                  gpu=args.gpu, level=args.level, coord=(0, 1) if geom == 'h2s' else (0, 2),
                  steps=(h, h/2), singlet=args.singlet_density,
                  field_steps=(1e-5, 5e-6) if geom == 'tiocl2' else None)
        print('RESULT', json.dumps(dict(name=name, **r), allow_nan=False), flush=True)
