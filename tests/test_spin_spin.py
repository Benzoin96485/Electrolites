"""Dipolar SSC for CAS multiplets. Run from the repository root, optionally with gpu."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from electrolites import qdpt, spin_spin
from electrolites.isc.soc import SpinState, _des

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks'
BASE = json.loads((ROOT / 'data/qdpt_orca7.json').read_text())
DATA = json.loads((ROOT / 'data/ssc_orca7.json').read_text())
CM = nist.HARTREE2WAVENUMBER


def close(a, b, tol=1e-12):
    assert_allclose(a, b, rtol=0, atol=tol)


def explicit(states, v):
    """Independent all-M Pauli spin-orbital contraction, no reduced tensors.

    In each N-2 electron sector store every ordered pair a_{r,b} a_{p,a}
    for every state. Count pairs with factor 1/2. Small test cases only.
    """
    n = states[0].norb
    components = [c for st in states for c in st.components]
    m = len(components)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    w = np.einsum('xypqrs,xac,ybd->abprcdqs', v, pauli, pauli) / 8
    w = w.reshape(4*n*n, -1)
    sectors = {}
    for j, (_, ci, ne) in enumerate(components):
        for a, b in np.ndindex(2, 2):
            rem = ne[0] - 2 + a + b, ne[1] - a - b
            if min(rem) < 0:
                continue
            after = ne[0] - 1 + a, ne[1] - a
            for p in range(n):
                one = _des(ci, n, ne, p, a)
                for r in range(n):
                    two = _des(one, n, after, r, b)
                    if rem not in sectors:
                        sectors[rem] = np.zeros((2, 2, n, n, two.size, m), complex)
                    sectors[rem][a, b, p, r, :, j] = two.ravel()
    h = np.zeros((m, m), complex)
    for pair in sectors.values():
        x = pair.reshape(4*n*n, -1, m)
        y = (w @ x.reshape(4*n*n, -1)).reshape(x.shape)
        h += x.reshape(-1, m).conj().T @ y.reshape(-1, m)
    return h


def check_full(r, v):
    full = spin_spin._matrix(r.states, v)
    error = abs(full - explicit(r.states, v)).max()
    assert error < 1e-13
    spins = np.array([s for _, s, _ in r.labels])
    same = spins[:, None] == spins
    close(r.ssc, np.where(same, full, 0.))
    close(full, full.conj().T)
    # Independent phases, root reordering, and forbidden transitions.
    phases = np.exp(.47j*np.arange(len(r.states)))
    states = [SpinState(st.s, st.highest*z, st.nelec, st.norb, st.energy)
              for st, z in zip(r.states, phases, strict=True)]
    z = np.array([phases[i] for i, _, _ in r.labels])
    close(spin_spin._matrix(states, v), z.conj()[:, None]*full*z)
    perm = np.concatenate([np.where(np.array([j for j, _, _ in r.labels]) == i)[0]
                           for i in reversed(range(len(states)))])
    close(spin_spin._matrix(r.states[::-1], v), full[np.ix_(perm, perm)])
    # Rotate the spatial tensor and spin-orbit vector in the same frame.
    # Compare the full mixed spectrum and the lab-frame first-order tensor.
    u = Rotation.from_rotvec([.31, -.75, .22]).as_matrix()
    turned = np.einsum('ai,bj,ijpqrs->abpqrs', u, u, v, optimize=True)
    rot = qdpt.state_interaction(r.states, np.einsum('ij,jpq->ipq', u, r.z_act))
    hss = spin_spin._matrix(r.states, turned)
    close(np.linalg.eigvalsh(rot.hamiltonian+hss), np.linalg.eigvalsh(r.hamiltonian-r.ssc+full))
    d = replace(rot, ssc=hss).spin_spin_zfs()
    close(d.tensor_cm, u @ r.spin_spin_zfs().tensor_cm @ u.T, 1e-9)
    delta = abs(spins[:, None]-spins)
    close(full[(delta > 2) | (spins[:, None]+spins < 2)], 0.)
    if max(spins) >= 2 and min(spins) <= max(spins)-2:
        assert np.max(abs(full[delta == 2])) > 1e-12
    return error, full


def check_example(name, expanded, gpu):
    base, info = BASE[name], DATA[name]
    n = base['spin']
    mol = gto.M(atom=base['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
    mo = np.array(base['orbitals'])
    if expanded:
        mo = np.column_stack([mo, info['extra_mo']])
        roots = {2: 1, 1: 3, 0: 2} if n == 2 else {2.5: 1, 1.5: 2, .5: 3}
        ref, direct = info['ssmulti'], info['sscorr']
        parent = 1
    else:
        roots = {n/2: 1, n/2-1: 3}
        ref, direct = info['both'], info['ssc']
        parent = 0
    nc = n + 2*expanded
    soc = qdpt.casci(scf.ROHF(mol), nc, nc, roots, mo_coeff=mo)
    v = spin_spin.integrals(mol, soc.active)
    close(v.trace(axis1=0, axis2=1), 0.)
    close(v, v.swapaxes(2, 3))
    close(v, v.swapaxes(4, 5))
    # Exercise the public default independently of the explicit contraction.
    r = soc.with_spin_spin()
    assert soc.ssc is None and 'ssc_backend' not in soc.metadata
    assert r.metadata['ssc_coupling'] == 'same_spin'
    close(r.hamiltonian - soc.hamiltonian, r.ssc)
    close(r.transform(r.hamiltonian), np.diag(r.relative_energies))
    close([s.energy for s in r.states], ref['energies'], 1e-8)
    close(r.states[parent].energy, direct['energy'], 1e-8)
    d = r.spin_spin_zfs(parent)
    close(d.tensor_cm, direct['tensor_cm'], 5.1e-7)
    close(d.D_cm, direct['D_cm'], 5.1e-7)
    assert d.residual_cm < 1e-10
    if n == 2:
        assert r.zfs(parent).min_weight > .99
        close(soc.zfs(parent).D_cm, ref['D_soc_cm'], 5.1e-7)
        close(r.zfs(parent).D_cm, ref['D_both_cm'], 5.1e-7)
    else:
        close(r.relative_energies[::2], r.relative_energies[1::2])
    err, full = check_full(r, v)

    def index(x):
        block, root, spin, ms = x
        return r.labels.index((sum(list(roots.values())[:block])+root, spin, ms))

    el = ref['elements_cm']
    assert len(el) == ((34 if n == 2 else 102) if expanded else (5 if n == 2 else 34))
    h = (r.soc + r.ssc) * CM
    dh = max(abs(abs(h[index(i), index(j)]) - abs(complex(re, im))) for i, j, re, im in el)
    dl = max(abs(r.levels_cm - ref['levels_cm']))
    print(f'{name} CAS({nc},{nc})  Dss={d.D_cm:.9f}  explicit all-M={err:.2e} Eh'
          f'  ORCA |SOC+SSC|={dh:.2e}  levels={dl:.2e} cm^-1')
    assert dh < 7.1e-4 and dl < 1e-4
    if expanded:
        assert np.max(abs(full - r.ssc)) > 1e-10
        assert np.max(abs(r.ssc[nc+1:nc+1+n+1, nc+1+n+1:])) > 1e-10
    if not expanded and n == 2:
        dirac = soc.with_spin_spin(g_factor=2.)
        close(dirac.ssc * (nist.G_ELECTRON/2)**2, r.ssc)
        close(dirac.spin_spin_zfs().D_cm, .763281137218, 1e-9)
        assert_raises(ValueError, r.with_spin_spin)
        assert_raises(ValueError, soc.spin_spin_zfs)
        assert_raises(ValueError, r.spin_spin_zfs, 1)
        assert_raises(ValueError, soc.with_spin_spin, coupling='bad')
        assert_raises(ValueError, replace(soc, mol=None).with_spin_spin)
        assert_raises(ValueError, soc.with_spin_spin, backend='bad')
        assert_raises(ValueError, soc.with_spin_spin, g_factor=np.nan)
        assert_raises(ValueError, spin_spin.integrals, mol, soc.active+1j)
    if gpu and expanded:
        dev = soc.with_spin_spin(backend='gpu', coupling='full')
        close(dev.ssc, full, 1e-13)
        close(dev.relative_energies, np.linalg.eigvalsh(soc.hamiltonian+full))
        assert dev.metadata['ssc_backend'] == 'gpu'
        print('  max GPU full SSC error (Eh)', abs(dev.ssc-full).max())


def check_fe(gpu):
    mol = gto.M(atom=str(ROOT / 'molecules/tmc_fecl4.xyz'), basis='def2-svp',
                spin=5, charge=-1, verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-10)
    assert uhf.converged
    mf = scf.ROHF(mol).run(dm0=uhf.make_rdm1(), conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(mf.mo_coeff, mf.mo_occ)
    assert mf.converged
    close(mf.e_tot, -3099.9858456090, 1e-8)
    soc = qdpt.casci(mf, 5, 5, {2.5: 1, 1.5: 4, .5: 3})
    v = spin_spin.integrals(mol, soc.active)
    r = soc.with_spin_spin(backend='gpu' if gpu else 'cpu')
    err, full = check_full(r, v)
    assert np.max(abs(full-r.ssc)) > 1e-10
    close(r.relative_energies[::2], r.relative_energies[1::2])
    close(r.spin_spin_zfs().residual_cm, 0., 1e-10)
    print(f'FeCl4-  explicit all-M={err:.2e} Eh  D(SOC)={soc.zfs().D_cm:.8f}'
          f'  D(SSC)={r.spin_spin_zfs().D_cm:.8f}  D(both)={r.zfs().D_cm:.8f} cm^-1')
    if gpu:
        vg = spin_spin.integrals(mol, soc.active, backend='gpu')
        close(vg, v, 1e-13)
        print('  max GPU integral error (Eh)', abs(v-vg).max())


if __name__ == '__main__':
    gpu = sys.argv[1:] == ['gpu']
    if sys.argv[1:] and not gpu:
        raise SystemExit('usage: python tests/test_spin_spin.py [gpu]')
    for name in BASE:
        for expanded in (False, True):
            check_example(name, expanded, gpu)
    check_fe(gpu)
    print('all passed')
