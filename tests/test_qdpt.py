"""Multistate CASCI + SOC. Run from the repository root, optionally with gpu.

The ORCA 7.0.0 references include the input decks and only the core and
active MO columns. The tests do not require ORCA. See docs/M2_CAS_QDPT.md.
"""
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from electrolites import qdpt, somf
from electrolites.isc import soc

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'benchmarks/data/qdpt_orca7.json').read_text())
CM = nist.HARTREE2WAVENUMBER


def close(x, y, tol=1e-11):
    assert_allclose(x, y, rtol=0, atol=tol)


def check_model():
    # One electron in three orbitals. Independent spin-orbital Hamiltonian.
    rng = np.random.default_rng(7481)
    roots = [soc.SpinState(.5, c, (1, 0), 3, .01*i)
             for i, c in enumerate(np.eye(3))]
    z = rng.normal(scale=1e-3, size=(3, 3, 3))
    z -= z.transpose(0, 2, 1).copy()
    r = qdpt.state_interaction(roots, z)
    xx = np.array([[0, 1], [1, 0]])
    yy = np.array([[0, -1j], [1j, 0]])
    zz = np.diag([1, -1])
    exact = sum(np.kron(1j*a, b/2) for a, b in zip(z, [xx, yy, zz]))
    close(r.soc, exact)
    time_reverse = np.kron(np.eye(3), 1j*yy)
    close(time_reverse @ r.hamiltonian.conj() @ time_reverse.T, r.hamiltonian)
    close(r.one_body(z), r.transform(np.stack([np.kron(a, np.eye(2)) for a in z])))
    close(r.weights.sum(axis=0), 1)
    close(r.weights.sum(axis=1), 2)
    close(r.relative_energies[::2], r.relative_energies[1::2])
    shift = np.array([.04, -.003, -.017])
    shifted = qdpt.state_interaction(roots, z, shifts=shift)
    close(shifted.soc, r.soc)
    close(shifted.energies, np.linalg.eigvalsh(r.hamiltonian + np.diag(shift.repeat(2))))
    zero = qdpt.state_interaction(roots, z*0, shifts=shift)
    close(zero.energies, np.sort(np.arange(3)*.01 + shift).repeat(2))
    assert_raises(ValueError, qdpt.state_interaction, roots, z+1)
    assert_raises(ValueError, qdpt.state_interaction, roots, z, shifts=[.2])
    assert_raises(ValueError, qdpt.state_interaction, roots*2, z)
    assert_raises(ValueError, qdpt.state_interaction, [], z)
    assert_raises(ValueError, soc.SpinState, .5, np.zeros(3), (1, 0), 3)
    assert_raises(ValueError, r.dipole)
    assert_raises(ValueError, r.zfs)
    assert_raises(ValueError, r.kramers_g, first=1)
    assert_raises(ValueError, r.one_body, np.eye(2))
    assert_raises(ValueError, r.transform, np.eye(2))
    impure = soc.SpinState(0, [[0, 1], [0, 0]], (1, 1), 2, 0.)
    assert_raises(ValueError, qdpt.state_interaction, [impure], z[:, :2, :2])
    # A rhombic, negative-D tensor in an arbitrary frame.
    u = Rotation.from_rotvec([.6, -.4, .1]).as_matrix()
    d = u @ np.diag([.2, .4, -.6]) @ u.T
    spin = qdpt._spin(2)
    heff = sum(d[i, j] * spin[i] @ spin[j] for i in range(3) for j in range(3))
    fit = qdpt._fit_zfs(spin, heff, 1.)
    close(fit.tensor_cm, d)
    close([fit.D_cm, fit.E_cm, fit.residual_cm], [-.9, -.1, 0])
    close(fit.axes.T @ d @ fit.axes, np.diag([.2, .4, -.6]))
    for field in (0., 2., -7.):
        temperature = 4.
        moment = nist.G_ELECTRON / 2
        kt = nist.BOLTZMANN * temperature
        scale = nist.BOHR_MAGNETON / kt
        x = moment * scale * field
        resp = qdpt._magnetic_response(np.zeros(2), nist.G_ELECTRON*qdpt._spin(.5),
                                       temperature, [0, 0, field])
        close(resp.moment_mu_b, [0, 0, moment*np.tanh(x)])
        close(resp.free_energy_eh, -kt * np.log(2*np.cosh(x)) / nist.HARTREE2J)
        expected = .1*nist.AVOGADRO*nist.BOHR_MAGNETON*scale*moment**2/np.cosh(x)**2
        close(resp.susceptibility_cm3_mol[2, 2], expected)
    print('ok  Pauli Hamiltonian, time reversal, shifts, tensor fit and invalid inputs')


def check_matrix(r):
    # All M components from explicit S- applications, including both triangles.
    ref = np.block([[soc.soc_matrix(a, b, r.z_act) for b in r.states] for a in r.states])
    ds = np.max(abs(r.soc*CM - ref))
    close(r.soc*CM, ref, 2e-8)
    close(r.soc, r.soc.conj().T)
    close(r.vectors.conj().T @ r.vectors, np.eye(len(r.labels)))
    close(r.transform(r.hamiltonian), np.diag(r.relative_energies))
    close(r.weights.sum(axis=0), 1)
    close(r.one_body(np.eye(r.active.shape[1])),
          sum(r.states[0].nelec)*np.eye(len(r.labels)))
    # Changing the origin of a total electric dipole shifts the diagonal by -Q a.
    a = np.array([.3, -.2, .9])
    close(r.dipole(a) - r.dipole(np.zeros(3)),
          -r.mol.charge * a[:, None, None] * np.eye(len(r.labels)), 1e-9)
    for op in (r.dipole(), r.zeeman()):
        close(op, op.conj().transpose(0, 2, 1))
    for i, (_, s, _) in enumerate(r.labels):
        for j, (_, t, _) in enumerate(r.labels):
            if abs(s-t) > 1:
                assert r.soc[i, j] == 0
    if r.states[0].s % 1:
        close(r.relative_energies[::2], r.relative_energies[1::2])
    return ds


def check_phase(r):
    phases = np.exp(1j*np.arange(len(r.states))*.51)
    roots = [soc.SpinState(st.s, st.highest*p, st.nelec, st.norb, st.energy)
             for st, p in zip(r.states, phases)]
    a = qdpt.state_interaction(roots, r.z_act)
    v = np.array([phases[i] for i, _, _ in r.labels])
    close(a.soc, v.conj()[:, None]*r.soc*v)
    close(a.relative_energies, r.relative_energies)
    close(a.transition_dm, r.transition_dm * (phases.conj()[:, None]*phases)[:, :, None, None])
    b = qdpt.state_interaction(roots[::-1], r.z_act)
    close(b.relative_energies, r.relative_energies)
    rot = Rotation.from_rotvec([.4, .8, -.3]).as_matrix()
    b = qdpt.state_interaction(r.states, np.einsum('ij,jpq->ipq', rot, r.z_act))
    close(b.relative_energies, r.relative_energies)
    if r.states[0].s == 1:
        close(b.zfs().tensor_cm, rot @ r.zfs().tensor_cm @ rot.T, 1e-9)


def check_thermo(r, sample):
    # Compare the printed 4 K moments. ORCA's free-energy finite differences
    # for chi*T are step sensitive. Independently differentiate the moment.
    moments = np.array([r.powder_moment(4., b) for b in range(8)])
    dm = max(abs(moments - sample['moment_4K_mu_b']))
    chit = np.array([t*r.magnetic_response(t).isotropic_cm3_mol
                     for t in (1., 150.5, 300.)])
    dc = max(abs(chit - sample['chiT_cm3_K_mol']))
    print(f'  ORCA 7 max differences  M={dm:.2e} mu_B  chi*T={dc:.2e} cm^3 K/mol')
    assert dm < 2e-6
    # Field steps in the ORCA input are in G. The 500 G run is more
    # stable at high T, the 20 G run at low T.
    close(chit[0], sample['chiT_20G'][0], 2e-5)
    close(chit[1:], sample['chiT_500G'][1:], 2e-5)
    for field in (np.zeros(3), np.array([.17, -.01, .11])):
        resp = r.magnetic_response(4., field)
        close(resp.populations.sum(), 1.)
        close(resp.susceptibility_cm3_mol, resp.susceptibility_cm3_mol.T)
        for h in (2e-4, 1e-4):
            def moment(b):
                return r.magnetic_response(4., b).moment_mu_b
            fd = np.array([(moment(field+v)-moment(field-v))/(2*h) for v in h*np.eye(3)])
            close(.1*nist.AVOGADRO*nist.BOHR_MAGNETON*fd, resp.susceptibility_cm3_mol, 1e-7)
    assert_raises(ValueError, r.magnetic_response, 0)
    assert_raises(ValueError, r.magnetic_response, 4., [1, 2])
    assert_raises(ValueError, r.powder_moment, 4., 2., order=2)


def check_pt2(mf, c, sample, reference, backend):
    from pyscf.mrpt import nevpt2
    # The external space is canonicalized afresh for each root. Complete
    # the orthogonal complement without changing any stored MO column.
    u = np.linalg.cholesky(mf.mol.intor_symmetric('int1e_ovlp')).T
    q = np.linalg.qr(u @ c, mode='complete')[0]
    mo = np.column_stack([c, np.linalg.solve(u, q[:, c.shape[1]:])])
    n = sample['spin']
    args = (mf, n, n, {n/2: 1, n/2-1: 3})
    opts = dict(mo_coeff=mo, backend=backend, pt2='sc-nevpt2')
    orig = nevpt2.Sr, nevpt2.Si, nevpt2.NUMERICAL_ZERO
    r = qdpt.casci(*args, pt2_single_cutoff=1e-6, **opts)
    assert orig == (nevpt2.Sr, nevpt2.Si, nevpt2.NUMERICAL_ZERO)
    assert r.metadata['pt2'] == 'sc-nevpt2' and r.metadata['pt2_single_cutoff'] == 1e-6
    de = max(abs(r.shifts - sample['nev_shifts_eh']))
    dl = max(abs(r.levels_cm - sample['nev_levels_cm']))
    print(f'  diagonal SC-NEVPT2  screened dE={de:.2e} Eh  levels={dl:.2e} cm^-1')
    assert de < 1e-8 and dl < 1e-4
    close(abs(r.soc), abs(reference.soc), 1e-10)
    close(r.density, reference.density, 1e-9)
    plain = qdpt.casci(*args, **opts)
    assert plain.metadata['pt2_single_cutoff'] is None
    print(f'  default vs screened max shift change {max(abs(plain.shifts-r.shifts)):.2e} Eh')
    assert max(abs(plain.shifts-r.shifts)) > 1e-8
    # Separate root-by-root PySCF calculations on the original CI vectors.
    from pyscf import fci, mcscf
    for st, shift in zip(reference.states, plain.shifts, strict=True):
        mc = mcscf.CASCI(mf, n, st.nelec)
        mc.fcisolver = fci.direct_spin1.FCI(mf.mol)
        mc.fcisolver.spin = int(2*st.s)
        mc.mo_coeff, mc.ci = mo.copy(), st.highest.copy()
        close(shift, nevpt2.NEVPT(mc, density_fit=False).kernel(), 1e-8)
    assert_raises(ValueError, qdpt.casci, *args, mo_coeff=c, pt2='sc-nevpt2')
    assert_raises(ValueError, qdpt.casci, *args, shifts=np.zeros(4), **opts)
    assert_raises(NotImplementedError, qdpt.casci, *args, density_fit=True, **opts)


def check_pt2_space(backend):
    """Two holes of a triplet are an antisymmetric matrix. In an odd number of
    orbitals it has a null vector, which is an orbital of occupation 2."""
    from pyscf import fci, mcscf
    from pyscf.mrpt import nevpt2
    mol = gto.M(atom='N 0 0 0; H 1.02 .1 .2; H -.3 .95 .25; H -.35 -.8 .5',
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    r = qdpt.casci(mf, 3, 4, {1: 3, 0: 1}, backend=backend, pt2='sc-nevpt2')
    mixed = []
    for st, shift in zip(r.states, r.shifts, strict=True):
        mc = mcscf.CASCI(mf, 3, st.nelec)
        mc.fcisolver = fci.direct_spin1.FCI(mol)
        mc.fcisolver.spin = int(2*st.s)
        mc.mo_coeff, mc.ci = mf.mo_coeff.copy(), st.highest.copy()
        pt = nevpt2.NEVPT(mc, density_fit=False)
        # Canonical core and virtual orbitals from the Fock matrix of the root
        f = mf.mo_coeff.T @ mc.get_fock(casdm1=mc.fcisolver.make_rdm1(
            mc.ci, 3, st.nelec)) @ mf.mo_coeff
        u, e = np.eye(len(f)), f.diagonal().copy()
        for part in (slice(0, 3), slice(6, None)):
            e[part], u[part, part] = np.linalg.eigh(f[part, part])
        pt.mo_coeff, pt.mo_energy, pt.canonicalized = mf.mo_coeff @ u, e, True
        close(shift, pt.kernel(), 1e-9)
        mixed.append(nevpt2.NEVPT(mc, density_fit=False).kernel())
    change = max(abs(np.array(mixed) - r.shifts))
    assert change > 1e-5
    print(f'ok  common active space in PT2, PySCF default differs by {change:.1e} Eh')


def check_orca(name, backend):
    sample = DATA[name]
    n = sample['spin']
    mol = gto.M(atom=sample['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
    mf = scf.ROHF(mol)
    mo = np.asarray(sample['orbitals'])
    r = qdpt.casci(mf, n, n, {n/2: 1, n/2-1: 3}, mo_coeff=mo,
                   backend=backend, somf_device=backend)
    assert r.metadata['somf_device'] == backend and r.metadata['backend'] == backend
    ds = check_matrix(r)
    check_phase(r)
    check_thermo(r, sample)
    de = max(abs(np.array([st.energy for st in r.states]) - sample['energies']))
    dl = max(abs(r.levels_cm - sample['levels_cm']))

    def idx(label):
        block, root, spin, ms = label
        return r.labels.index((block + root, spin, ms))  # block 0 has one root

    elements = sample['elements_cm']
    assert len(elements) == (4 if n == 2 else 30)
    dh = max(abs(abs(r.soc[idx(i), idx(j)])*CM - abs(complex(re, im)))
             for i, j, re, im in elements)
    print(f'{backend} {name} ORCA 7 max errors  E={de:.2e} Eh  SOC={dh:.2e} cm^-1'
          f'  levels={dl:.2e} cm^-1  explicit M={ds:.2e} cm^-1')
    assert de < 1e-8 and dh < 7.1e-4 and dl < 1e-4
    check_pt2(mf, mo, sample, r, backend)
    if n == 2:
        d = r.zfs()
        close(d.D_cm, sample['D_cm'], 5e-7)
        close(d.E_cm, 0, 1e-9)
        close(abs(d.axes[:, 2]), [0, 1, 0], 1e-8)
        assert d.residual_cm < 1e-9 and d.min_weight > .99999
        assert_raises(ValueError, r.kramers_g)
        assert_raises(ValueError, r.zfs, first=2)
        print(f'  SOC D={d.D_cm:.9f} cm^-1  E={d.E_cm:.3e} cm^-1')
    else:
        g, axes = r.kramers_g()
        ref = np.array(sample['g_e']) + sample['g_oz_soc']
        close(g, ref, 1e-7)
        # Slopes from the full field-dependent Hamiltonian, in units of mu_B B.
        for h in (2e-7, 1e-7):
            for val, axis in zip(g, axes.T):
                field = np.einsum('a,aij->ij', axis, r.zeeman())
                e = np.linalg.eigvalsh(np.diag(r.relative_energies) + h*field)
                close((e[1]-e[0])/h, val, 1e-8)
        u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2.)
        r.vectors[:, :2] = r.vectors[:, :2] @ u
        close(r.kramers_g()[0], g)
        print('  effective g', g, '  max difference', max(abs(ref-g)))
    return r


def check_controls(backend):
    m = gto.M(atom='O 0 0 0; H 0 .78 .59; H 0 -.75 .61', basis='sto-3g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-12)
    opts = dict(backend=backend, somf_device=backend)
    ref = qdpt.casci(mf, 2, 2, {0: 2, 1: 1}, density='scf', **opts)
    check_matrix(ref)
    close(ref.density, mf.make_rdm1())
    r = qdpt.casci(mf, 2, 2, {0: 2, 1: 1}, density=[.5*ref.density]*2,
                   shifts=[.01, .02, .03], **opts)
    close(abs(ref.soc), abs(r.soc))
    assert r.metadata['diagonal_shifts']
    for method in ('1e', 'ri1x'):
        r = qdpt.casci(mf, 2, 2, {0: 2, 1: 1}, method=method, weights=[0., 0., 1.],
                       density_fit=True, **opts)
        assert r.metadata['density_fit'] and r.metadata['somf_device'] == 'cpu'
        close(r.density, 2*r.core @ r.core.T + r.active @ r.active.T)
        z = soc.somf_integrals(m, r.density, method=method)
        close(r.z_act, r.active.T @ z @ r.active)
    for kwargs in [dict(weights=[.1]), dict(weights=[-.1, 1.1]), dict(method='bad'),
                   dict(density='scf', weights=[.5, .5]), dict(density=ref.density*0),
                   dict(mo_coeff=2*mf.mo_coeff), dict(somf_device='bad'), dict(conv_tol=0)]:
        assert_raises(ValueError, qdpt.casci, mf, 2, 2, {1: 1, 0: 1}, **kwargs)
    for roots in ({.5: 1}, {2: 1}, {1: 2}, {0: 4}, {0: 0}, {}):
        assert_raises(ValueError, qdpt.casci, mf, 2, 2, roots)
    assert_raises(ValueError, somf.somf_integrals, m, ref.density+1j)
    assert_raises(ValueError, somf.somf_integrals, m, np.triu(ref.density))
    print('ok  density choices, DF, SOMF variants and refusals')
    return np.array([s.energy for s in r.states])


def check_fe(gpu):
    mol = gto.M(atom=str(ROOT / 'benchmarks/molecules/tmc_fecl4.xyz'), basis='def2-svp',
                charge=-1, spin=5, verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-10)
    assert uhf.converged
    mf = scf.ROHF(mol).run(dm0=uhf.make_rdm1(), conv_tol=1e-11)
    if not mf.converged:
        mf = mf.newton().run(mf.mo_coeff, mf.mo_occ)
    assert mf.converged
    close(mf.e_tot, -3099.9858456090, 1e-8)
    for backend in (['cpu', 'gpu'] if gpu else ['cpu']):
        r = qdpt.casci(mf, 5, 5, {2.5: 1, 1.5: 4, .5: 3}, backend=backend, somf_device=backend)
        assert len(r.labels) == 28
        ds = check_matrix(r)
        g, _ = r.kramers_g()
        d = r.zfs()
        print(f'{backend} FeCl4-  explicit M={ds:.2e} cm^-1  lowest pairs',
              r.levels_cm[:6:2], 'g', g, 'D, E, residual', d.D_cm, d.E_cm, d.residual_cm)
        if backend == 'cpu':
            ref = r
        else:
            close(r.energies, ref.energies, 1e-8)
            close(r.levels_cm, ref.levels_cm, 1e-6)
            close(r.z_act, ref.z_act, 1e-10)
            close(r.zfs().tensor_cm, ref.zfs().tensor_cm, 1e-7)
            close(g, ref.kramers_g()[0], 1e-6)


if __name__ == '__main__':
    gpu = sys.argv[1:] == ['gpu']
    if sys.argv[1:] and not gpu:
        raise SystemExit('usage: python tests/test_qdpt.py [gpu]')
    if gpu:
        from electrolites import fci_gpu
        before = fci_gpu.STATS.copy()
    check_model()
    for name in DATA:
        ref = check_orca(name, 'cpu')
        if gpu:
            dev = check_orca(name, 'gpu')
            close(dev.energies, ref.energies, 1e-8)
            close(dev.z_act, ref.z_act, 1e-10)
    check_pt2_space('cpu')
    if gpu:
        check_pt2_space('gpu')
    df_ref = check_controls('cpu')
    if gpu:
        close(check_controls('gpu'), df_ref, 1e-8)
    check_fe(gpu)
    if gpu:
        assert fci_gpu.STATS['sigma'] > before['sigma']
        assert fci_gpu.STATS['sigma_cpu'] == before['sigma_cpu']
        print('FCI GPU sigma calls', fci_gpu.STATS['sigma'] - before['sigma'])
    print('all passed')
