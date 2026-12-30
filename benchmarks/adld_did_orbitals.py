"""Read ORCA 7 LED AO densities and test orbital conventions on the DID controls.

The AO permutation below is restricted to the def2-SVP H/He/O decks of
adld_did.py. The density trace and the Fock-block tests use ORCA data only.
"""
import json
import shutil
import subprocess

import numpy as np


def export(root, name, exe):
    """Run in the new ORCA reference directory, after orca and orca_plot."""
    config = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S'],
              'Densities': ['all']}
    (root/f'{name}.json.conf').write_text(json.dumps(config)+'\n')
    files = [name]
    for key in ('loc', 'qro'):
        src = root/f'{name}.{key}'
        if src.exists():
            files.append(f'{name}-{key}')
            shutil.copyfile(src, root/(files[-1]+'.gbw'))
    for tag in files:
        with (root/f'{tag}-json.txt').open('w') as stream:
            subprocess.run([exe, tag+'.gbw'], cwd=root, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)


def _data(root, tag):
    return json.loads((root/f'{tag}.json').read_text())['Molecule']


def _mos(data):
    m = data['MolecularOrbitals']['MOs']
    return np.array([v['MOCoefficients'] for v in m]).T, np.array([v['OrbitalEnergy'] for v in m])


def _projection(root, name):
    data = _data(root, name)
    s, d = np.asarray(data['S-Matrix']), np.asarray(data['Densities']['ded21'])
    c, _ = _mos(_data(root, name+'-loc'))
    np.testing.assert_allclose(c.T @ s @ c, np.eye(len(c)), atol=1e-10, rtol=0)
    return data, c, s, d, c.T @ s @ d @ s @ c


def _offdiag(matrix):
    return matrix - np.diag(np.diag(matrix))


def summary(root, name):
    data, _, s, d, energy = _projection(root, name)
    out = dict(trace=float(np.trace(s @ d)), offdiag_max=float(abs(_offdiag(energy)).max()))
    if data['Multiplicity'] != 1:
        qro = _data(root, name+'-qro')
        q, eps = _mos(qro)
        occ = np.array([v['Occupancy'] for v in qro['MolecularOrbitals']['MOs']])
        # The GBW contains converged UHF spin orbitals and eigenvalues.
        # Project each Fock matrix into the actual exported QRO basis.
        c, w = _mos(data)
        b = q.T @ s @ c
        fa, fb = [(x*v) @ x.T for x, v in zip(np.hsplit(b, 2), np.split(w, 2))]
        for block, keep in (('domo', occ > 1.5), ('virtual', occ < .5)):
            for spin, f in (('alpha', fa), ('beta', fb), ('average', .5*(fa+fb))):
                mat = f[np.ix_(keep, keep)]
                out[f'{block}_{spin}_offdiag'] = float(np.linalg.norm(_offdiag(mat)))
                out[f'{block}_{spin}_energy'] = float(np.max(abs(np.diag(mat)-eps[keep])))
    return out


def _order(mol, labels):
    # ORCA pz,px,py and d0,d+1,d-1,d+2,d-2 -> PySCF real spherical AOs.
    if len(labels) == 2*mol.nao and labels[:mol.nao] == labels[mol.nao:]:
        labels = labels[:mol.nao]  # UHF export repeats each spin's AO list
    if mol.cart or mol._bas[:, 1].max() > 2 or mol.nao != len(labels):
        raise ValueError('expected the spherical s/p/d basis of the DID decks')
    order = np.arange(len(labels))
    for i, label in enumerate(labels):
        if label.endswith('pz'):
            order[i:i+3] = i + np.array([1, 2, 0])
        if label.endswith('dz2'):
            order[i:i+5] = i + np.array([4, 2, 0, 1, 3])
    return order


def diagnose(root, name, solver, e, cube, values):
    """Hold energy weights fixed while replacing orbital shapes, then hold both fixed."""
    mol = solver.mol
    data, c, s, _, energy = _projection(root, name)
    p = _order(mol, data['MolecularOrbitals']['OrbitalLabels'])
    np.testing.assert_allclose(s[np.ix_(p, p)], solver.orb.S, atol=1e-8, rtol=0)
    our = solver.orb.C_lmo
    overlap = our.T @ s[np.ix_(p, p)] @ c[p]
    match = np.argmax(abs(overlap), axis=1)
    if len(set(match)) != len(match) or np.min(abs(overlap).max(axis=1)) < .99:
        raise ValueError('cannot uniquely align occupied LMOs for the orbital control')
    nc = mol.nelec[0]-solver.n
    out = dict(core_overlap=float(np.linalg.norm(overlap[:, :nc])),
               virtual_overlap=float(np.linalg.norm(overlap[:, mol.nelec[0]:])),
               max_delta_lmo_energy=float(np.max(abs(e-np.diag(energy)[match]))))
    # ORCA 7.0.0 orca_plot defaults for these controls. Check the prediction
    # against the printed (six decimal) cube header before using extra digits.
    coords = mol.atom_coords()
    start, end = coords.min(axis=0)-7., coords.max(axis=0)+7.
    step = (end-start)/(np.array(cube['shape'])-1)
    np.testing.assert_allclose(start, cube['origin'], atol=5.1e-7, rtol=0)
    np.testing.assert_allclose(np.diag(step), cube['step'], atol=5.1e-7, rtol=0)
    ijk = np.array(np.unravel_index(np.arange(len(values)), cube['shape'])).T
    xy = start + step*ijk
    err = np.zeros(3)
    for i in range(0, len(xy), 8192):
        block = slice(i, i+8192)
        ao = mol.eval_gto('GTOval', xy[block])
        z = (ao @ c[p])**2
        err += [np.sum((v-values[block])**2) for v in
                ((ao @ our)**2 @ e, z[:, match] @ e, z @ np.diag(energy))]
    out.update(dict(zip(('unrounded', 'matched_lmos', 'orca_reconstructed'),
                        (np.sqrt(err)/np.linalg.norm(values)).tolist())))
    return out
