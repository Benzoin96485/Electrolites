"""Central differences of phase-aligned transition dipoles in ground normal modes."""
from copy import copy

import numpy as np
from pyscf import gto
from pyscf.data import nist

from ._population import host
from .excited_population import densities


def _normalized(td, state, metric):
    # Use the directed spin blocks, including Y, so that dark transitions
    # can be tracked even where the transition dipole passes through zero.
    density = host(densities(td, state)['transition'])
    norm2 = np.sum(density*(metric @ density @ metric))
    if norm2 <= 0:
        raise ValueError('zero transition-density norm')
    return density/np.sqrt(norm2)


def match_root(ref, mol, trial):
    s = gto.intor_cross('int1e_ovlp', mol, trial.mol)
    projected = s.T @ ref @ s
    metric = trial.mol.intor_symmetric('int1e_ovlp')
    scores = np.array([np.sum(projected*_normalized(trial, j+1, metric))
                       for j in range(len(trial.xy))])
    rank = np.argsort(abs(scores))
    if (not len(rank) or abs(scores[rank[-1]]) < .7 or
            (len(rank) > 1 and abs(scores[rank[-1]])-abs(scores[rank[-2]]) < .05)):
        raise RuntimeError('ambiguous transition-density overlap at displaced geometry')
    j = rank[-1]
    energies = host(trial.e)
    if np.any(abs(np.delete(energies, j)-energies[j]) < 1e-9):
        raise RuntimeError('degenerate transition at displaced geometry')
    return j+1, scores[j]


def _match(ref, mol, trial, moment=None):
    root, score = match_root(ref, mol, trial)
    mu = host(trial.transition_dipole()[root-1]) if moment is None else moment(trial, root)
    return np.sign(score)*mu, root, score


def displaced_scf(reference, mol, dm):
    mf = reference.copy()
    mf.chkfile = None
    mf.scf_summary = {}
    # SCF.reset can replace integration grids and backend caches in place.
    for key in ('grids', 'nlcgrids', 'cphf_grids', '_numint'):
        if getattr(mf, key, None) is not None:
            setattr(mf, key, copy(getattr(mf, key)))
    mf.reset(mol)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('unconverged SCF at displaced geometry')
    return mf


def _displaced(td, mol, dm):
    mf = displaced_scf(td._scf, mol, dm)
    trial = copy(td)
    trial._scf = mf
    trial.mol = mol
    trial.chkfile = None
    trial.kernel(nstates=len(td.xy))
    if len(trial.xy) != len(td.xy) or not np.all(host(trial.converged)):
        raise RuntimeError('incomplete TD root window at displaced geometry')
    return trial


def normal_displacements(frequency, modes):
    """Cartesian increments in bohr for one dimensionless normal coordinate."""
    return modes * np.sqrt(nist.HARTREE2WAVENUMBER/(frequency*nist.AMU2AU))[:, None, None]


def normal_derivative(td, state, frequency, modes, step, center, *, moment=None):
    """Track a root once for all moment components, including complex ones."""
    if getattr(td._scf, 'with_df', None) is not None:
        raise NotImplementedError('finite-difference transition dipoles require conventional integrals')
    mol = td._scf.mol
    ref = _normalized(td, state, mol.intor_symmetric('int1e_ovlp'))
    dm = td._scf.make_rdm1()
    displacement = normal_displacements(frequency, modes)
    coords = mol.atom_coords()
    info = {}
    if center is not None:
        coords += np.einsum('m,max->ax', center, displacement)
        moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
        mu, root, score = _match(ref, mol, _displaced(td, moved, dm), moment)
        info.update(ht_center_root=root, ht_center_overlap=score, ht_center_dipole=mu)
    roots = np.empty((len(frequency), 2), dtype=int)
    scores = np.empty(roots.shape)
    values = []
    for i, delta in enumerate(displacement):
        for j, sign in enumerate((-1, 1)):
            moved = mol.set_geom_(coords+sign*step*delta, unit='Bohr', inplace=False)
            trial = _displaced(td, moved, dm)
            mu, roots[i, j], scores[i, j] = _match(ref, mol, trial, moment)
            values.append(mu)
    values = np.stack(values).reshape(len(frequency), 2, -1)
    return (values[:, 1]-values[:, 0])/(2*step), dict(info, ht_roots=roots, ht_overlaps=scores)
