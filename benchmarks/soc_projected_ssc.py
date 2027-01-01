"""Dipolar projected-TDA state interaction versus all-M, SCF and ORCA controls.

python -m benchmarks.soc_projected_ssc
python -m benchmarks.soc_projected_ssc --timing
python -m benchmarks.soc_projected_ssc --windows cpu
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.data import nist
from scipy.linalg import block_diag

from benchmarks.soc_magnetism import CHOICE, RADICAL, direct, reference, response
from benchmarks.soc_multiplets import Determinants
from benchmarks.soc_projection import _pairs, _project
from electrolites import _soc_multiplets as sm
from electrolites import epr_response, soc_response, spin_spin
from electrolites._population import host

DATA = Path(__file__).resolve().parent/'data'
CM = nist.HARTREE2WAVENUMBER


def explicit(space, out):
    """Explicit all-M components via spectral projection and Pauli spin matrices."""
    mol = space._mol
    c = block_diag(*map(host, space._coeff))
    det = Determinants(mol.nelec, mol.nao)
    overlap = mol.intor_symmetric('int1e_ovlp')
    minus = det.one(c.T @ np.kron([[0., 0.], [1., 0.]], overlap) @ c)
    highest = _project(det, space, out, minus) @ out.transform
    states = []
    for (change, _), v in zip(out.roots, highest.T):
        states.append(v)
        spin = .5*mol.spin+change
        for j in range(int(2*spin)):
            v = minus @ v/sqrt((j+1)*(2*spin-j))
            states.append(v)
    w = np.stack(states, axis=1)
    n = len(c)
    pauli = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])
    coef = c.reshape(2, mol.nao, n)
    products = np.einsum('axy,xmp,ynq->apqmn', .5*pauli, coef, coef).reshape(3, n*n, -1)
    # Independent out-of-core AO integral transform, nine Cartesian components.
    v = spin_spin.integrals(mol, np.eye(mol.nao), g_factor=out.metadata['ssc_g_factor'])
    v = v.reshape(3, 3, mol.nao**2, -1)
    g = sum(products[a] @ v[a, b] @ products[b].T for a, b in np.ndindex(3, 3))
    g = g.reshape((n,)*4)
    remove, (p, q) = _pairs(det)
    pair = g[p[:, None], p, q[:, None], q]-g[p[:, None], q, q[:, None], p]
    d = remove @ w
    matrix = d.T @ (pair @ d.reshape(-1, len(p), len(states))).reshape(d.shape)
    if out.metadata['spin_spin'] == 'same_spin':
        spin = np.array([s for _, s, _ in out.labels])
        matrix *= spin[:, None] == spin
    return matrix


def compare(space, out, temperature=3.1, field=(1.1, -.33, .81)):
    """Compare full Cartesian interaction, finite field and thermal response."""
    origin = out.origin+np.array([.55, -.11, .7])
    h, spin, orbital, _ = direct(space, out, origin)
    ssc = explicit(space, out)
    h += ssc
    e, f, m, chi = response(h, orbital+nist.G_ELECTRON*spin, temperature, field)
    obs = out.magnetic_response(temperature, field, origin)
    return dict(ssc=abs(ssc-out.ssc).max(), h=abs(h-out.hamiltonian).max(),
                levels=abs(e-obs.levels_eh).max(), free=abs(f-obs.free_energy_eh),
                moment=abs(m-obs.moment_mu_b).max(),
                chi=abs(chi-obs.susceptibility_cm3_mol).max())


def matched(name, device='cpu', memory=256.):
    """One pure determinant in archived ORCA ROHF orbitals, no TDA fit.

    The parallel-spin CAS(n,n) highest weight is unique. Use the archived
    core and active columns directly in this reference-only control.
    """
    base = json.loads((DATA/'qdpt_orca7.json').read_text())[name]
    ref = json.loads((DATA/'ssc_orca7.json').read_text())[name]
    mol = gto.M(atom=base['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=base['spin'], verbose=0)
    spin = .5*mol.spin
    c = np.array(base['orbitals'])
    alpha, beta = mol.nelec
    n = c.shape[1]
    overlap = c.T @ mol.intor_symmetric('int1e_ovlp') @ c
    np.testing.assert_allclose(overlap, np.eye(n), rtol=0, atol=1.e-7)
    dm = c[:, beta:alpha] @ c[:, beta:alpha].T
    direct_d = epr_response._spin_spin(mol, dm, spin, nist.G_ELECTRON)*CM
    direct_d -= np.eye(3)*np.trace(direct_d)/3
    xp = np
    if device == 'gpu':
        import cupy as xp
    info = dict(reference_spin=spin, backend=device)
    plus = sm._operator(None, None, xp.eye(n)[None], mol.nelec)
    space = sm.MultipletSpace({}, spin*(spin+1), info, mol, (xp.asarray(c),)*2, plus)
    out = space.project(method='1e', spin_spin='full', ssc_memory_mb=memory)
    fit = out.spin_spin_zfs()
    return fit, ref['ssc'], direct_d, out.metadata


def scf_ch2():
    """Compare spin densities for the two native UHF controls and projected root."""
    mf = reference(basis='def2-svp')
    projected = soc_response.projected_multiplets(mf, spin_spin='full', method='1e')
    return dict(direct=epr_response.zfs(mf, spin_spin='direct', soc=None),
                uno=epr_response.zfs(mf, spin_spin='uno', soc=None),
                projected=projected.spin_spin_zfs())


def report():
    for radical, roots in ((False, CHOICE), (True, RADICAL)):
        space = soc_response.multiplet_space(reference(radical))
        for model in ('tda', 'projected_hf'):
            out = space.project(**roots, energy_model=model, spin_spin='full',
                                magnetic=True, somf_device='cpu')
            print('H2O+' if radical else 'CH2', model, len(out.labels), 'levels', compare(space, out))
            if not radical:
                print('first-order D', out.spin_spin_zfs().D_cm)
                for mode in ('soc', 'ssc', 'both'):
                    r = out.with_interactions(mode)
                    obs = r.magnetic_response(1., [0., 1., 0.])
                    print(mode, 'D, E', r.zfs().D_cm, r.zfs().E_cm, 'cm^-1',
                          'My', obs.moment_mu_b[1], 'chi_yy', obs.susceptibility_cm3_mol[1, 1])
    for name, tensor in scf_ch2().items():
        print('CH2 def2-SVP', name, tensor.D_cm, tensor.E_cm, tensor.tensor_cm)
    for name in ('ch2', 'h2cn'):
        fit, ref, scf_d, info = matched(name)
        print(name, 'ORCA D', ref['D_cm'], 'computed', fit.D_cm, 'SCF error',
              abs(fit.tensor_cm-scf_d).max(), 'ORCA tensor error',
              abs(fit.tensor_cm-ref['tensor_cm']).max(), 'tiles', info['ssc_tiles'])


def windows(device):
    """Vary all three generator windows at a fixed geometry and basis."""
    mf = reference(basis='def2-svp')
    space = soc_response.multiplet_space(mf.to_gpu() if device == 'gpu' else mf)
    sizes = tuple(len(space.sectors[k].energy) for k in (0, -1, 1))
    for a, b, c in [(2, 3, 1), (8, 8, 4), (20, 20, 6), (48, 48, 14), sizes]:
        out = space.project(range(1, a+1), lower=range(1, b+1), higher=range(1, c+1),
                            energy_model='projected_hf', drop_linear=True, magnetic=True,
                            spin_spin='full', somf_device='cpu')
        print(device, a, b, c, 'transform', out.transform.shape, 'levels', len(out.labels),
              'reference shift Eh', out.metadata['reference_shift'],
              'discarded', [x['discarded'] for x in out.metadata['sectors'].values()])
        print('first-order', out.spin_spin_zfs().D_cm, out.spin_spin_zfs().E_cm)
        for mode in ('soc', 'ssc', 'both'):
            r = out.with_interactions(mode)
            obs = r.magnetic_response(1., [0., 1., 0.])
            fit = r.zfs()
            print(mode, 'weight', fit.min_weight, 'D, E', fit.D_cm, fit.E_cm, 'My',
                  obs.moment_mu_b[1], 'chi_yy', obs.susceptibility_cm3_mol[1, 1])


def timing():
    """Synchronized timings from solved spectra, with identical UHF orbitals."""
    from time import perf_counter
    import cupy as cp

    def run(space, kw):
        cp.cuda.Device().synchronize()
        start = perf_counter()
        out = space.project(**kw)
        cp.cuda.Device().synchronize()
        return out, perf_counter()-start

    for basis, n in [('sto-3g', 2), ('def2-svp', 40), ('def2-tzvp', 80)]:
        mf = reference(basis=basis)
        print(basis, mf.mol.nao, 'AOs', n+1, 'triplet roots')
        for tag, parent in (('CPU', mf), ('A100', mf.to_gpu())):
            space = soc_response.multiplet_space(parent, changes=[0])
            kw = dict(states=range(1, n+1), method='1e', magnetic=True, weight_tol=.01)
            _, base = run(space, kw)
            kw.update(spin_spin='full')
            _, cold = run(space, kw)
            out, warm = run(space, kw)
            print(tag, 'SOC', base, 'SOC + SSC first', cold, 'warm', warm, 'tiles',
                  out.metadata['ssc_tiles'], 'estimated workspace MB', out.metadata['ssc_workspace_mb'])
            if tag == 'CPU':
                ref = out
            else:
                print('maximum differences', 'level cm^-1', abs(out.levels_cm-ref.levels_cm).max(),
                      'SSC modulus Eh', abs(abs(out.ssc)-abs(ref.ssc)).max(),
                      'direct D cm^-1', abs(out.spin_spin_zfs().D_cm-ref.spin_spin_zfs().D_cm))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--timing', action='store_true')
    group.add_argument('--windows', choices=['cpu', 'gpu'])
    options = parser.parse_args()
    if options.timing:
        timing()
    elif options.windows:
        windows(options.windows)
    else:
        report()
