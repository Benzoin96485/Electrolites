"""Independent spin-orbital checks for open-shell TDA state interaction."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf
from scipy.linalg import block_diag

from benchmarks.soc_multiplets import Determinants, compare, pure_model
from electrolites import _soc_multiplets as sm
from electrolites import soc_response


CH2 = 'C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174'
PAIR = (1, 2)


@pytest.mark.parametrize('method', ['1e', 'exact'])
def test_all_m_determinants(method):
    space = pure_model()
    out = space.mix(PAIR, lower=PAIR, higher=PAIR, method=method, somf_device='cpu')
    err = compare(space, out)
    assert max(err.values()) < 2.e-13
    assert len(out.energies) == 3*3+2+2*5
    assert out.roots[0] == (0, 0)
    assert out.labels[:3] == ((0, 1., 1.), (0, 1., 0.), (0, 1., -1.))
    assert out.spin_free.min() < 0
    assert_allclose(out.soc, out.soc.conj().T, atol=1.e-15)
    assert_allclose(out.levels_cm.min(), 0.)
    assert_allclose(out.vectors.conj().T @ out.vectors, np.eye(len(out.soc)), atol=1.e-13)
    assert_allclose(out.vectors.conj().T @ (np.diag(out.spin_free)+out.soc) @ out.vectors,
                    np.diag(out.energies), atol=1.e-13)
    # Rank one SOC can connect neighbouring spins, while the spin-free
    # electric dipole requires both S and M to agree.
    labels = np.array(out.labels)
    ds = abs(np.subtract.outer(labels[:, 1], labels[:, 1]))
    dm = abs(np.subtract.outer(labels[:, 2], labels[:, 2]))
    assert_allclose(out.soc[(ds > 1) | (dm > 1)], 0., atol=1.e-16)
    assert_allclose(out.unmixed_dipoles[:, (ds != 0) | (dm != 0)], 0.)
    assert np.max(abs(out.soc[9:11, :9])) > 1.e-7
    assert np.max(abs(out.soc[11:, :9])) > 1.e-7
    assert np.max(abs(out.unmixed_dipoles)) > .1
    assert_allclose(out.socc_cm[3:5, 5:], 0.)
    assert_allclose(out.socc_cm, out.socc_cm.T, atol=1.e-13)


def test_arbitrary_raising_gram():
    """Include non-highest weights, contaminated orbitals and the reference."""
    rng = np.random.default_rng(117)
    n, nelec = 5, (3, 1)
    det = Determinants(nelec, n)
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    z = np.zeros_like(u)
    op = np.block([[z, u], [z, z]])
    up = det.one(op)
    plus = sm._operator(None, None, u[None], nelec)
    for change, size in ((0, 10), (1, 2), (-1, 12)):
        amps = rng.normal(size=(4, size))
        c0 = rng.normal(size=len(amps)) if not change else np.zeros(len(amps))
        v = np.array([det.state(change, row) for row in amps])
        v[:, det.ref] += c0
        exact = v @ up.T
        x = sm._pack(amps, change, nelec, n)
        gram = sm._ladder(x, c0, plus)
        assert_allclose(gram, exact @ exact.T, atol=8.e-14)
        assert_allclose(sm._ladder(x, c0, plus, True), np.diag(gram), atol=4.e-14)


def test_degenerate_rotations_and_phase():
    space = pure_model()
    out = space.mix(PAIR, lower=PAIR, higher=PAIR, method='1e')
    with pytest.raises(ValueError, match='splits a degenerate root'):
        space.mix(higher=1)
    rng = np.random.default_rng(961)
    # Include a reflection, an independent root sign, and a generic rotation.
    matrices = [np.linalg.qr(rng.normal(size=(2, 2)))[0], -np.eye(2), np.diag([-1., 1.])]
    rotated = {}
    for k, u in zip((0, -1, 1), matrices):
        sec = space.sectors[k]
        rotated[k] = replace(sec, _x=u @ sec._x)
    new = replace(space, sectors=rotated).mix(PAIR, lower=PAIR, higher=PAIR, method='1e')
    trans = block_diag(np.eye(3), *(np.kron(u, np.eye(m)) for u, m in zip(matrices, (3, 1, 5))))
    assert_allclose(new.soc, trans @ out.soc @ trans.T, atol=3.e-17)
    assert_allclose(new.unmixed_dipoles, trans @ out.unmixed_dipoles @ trans.T, atol=2.e-14)
    assert_allclose(new.energies, out.energies, atol=2.e-15)
    assert_allclose(new.oscillator_strengths(2).sum(), out.oscillator_strengths(2).sum(), atol=1.e-15)
    with pytest.raises(ValueError, match='degenerate group'):
        out.oscillator_strengths(1)


def test_coherent_contamination():
    """Each column passes a diagonal test, their normalized sum fails."""
    space = pure_model()
    sec = space.sectors[-1]
    x = sec._x.copy()
    # The normalized lowered reference has S=1 at M=0. Add it coherently
    # to two orthogonal singlets. Keep the difference a pure singlet.
    mol = space._mol
    ca, cb = space._coeff
    u = ca.T @ mol.intor_symmetric('int1e_ovlp') @ cb
    bad = u[:3, 1:].ravel()/np.sqrt(2.)
    mix = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
    states = mix @ x
    states[0] = np.sqrt(.96)*states[0]+.2*bad
    x = mix @ states
    assert_allclose(x @ x.T, np.eye(2), atol=1.e-14)
    gram = sm._ladder(sm._pack(x, -1, mol.nelec, mol.nao), np.zeros(2), space._plus)
    assert_allclose(gram, .04*np.ones((2, 2)), atol=2.e-14)
    altered = replace(space, sectors={-1: replace(sec, _x=x, s2=np.diag(gram))})
    with pytest.raises(ValueError, match='largest squared raising norm'):
        altered.mix(lower=PAIR)


def test_input_guards():
    space = pure_model()
    for roots in (0, -1, 3, [1, 1], 1., False, [[1]], np.nan):
        with pytest.raises(ValueError, match='one-based'):
            space.mix(lower=roots)
    for tol in (-1., 0., .051, np.nan, True):
        with pytest.raises(ValueError, match='s2_tol'):
            space.mix(lower=PAIR, s2_tol=tol)
    with pytest.raises(ValueError, match='reference spin'):
        replace(space, reference_s2=2.06).mix(lower=PAIR)
    with pytest.raises(ValueError, match='at least one'):
        space.mix()
    with pytest.raises(ValueError, match='not solved'):
        replace(space, sectors={}).mix(higher=PAIR)
    with pytest.raises(ValueError, match='positive energy'):
        sec = replace(space.sectors[0], energy=np.array([-1., -1.]))
        replace(space, sectors={0: sec}).mix(PAIR)
    with pytest.raises(ValueError, match='degeneracy_tol'):
        space.mix(lower=PAIR, degeneracy_tol=0)


def ch2(xc=None, basis='sto-3g'):
    mol = gto.M(atom=CH2, basis=basis, spin=2, verbose=0)
    if xc:
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = 0
    else:
        mf = scf.UHF(mol)
    return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=100)


@pytest.fixture(scope='module')
def methylene():
    return ch2()


@pytest.mark.parametrize('xc', [None, 'pbe0', 'cam-b3lyp', 'pbe'])
def test_collinear_four_index(xc):
    """Bare Coulomb and erf integrals, no exchange action or vind."""
    mf = ch2(xc)
    mol = mf.mol
    data = soc_response.multiplet_space(mf, [-1, 1])
    eri = mol.intor('int2e')
    if xc:
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(xc, spin=mol.spin)
        eri *= hyb
        if omega:
            with mol.with_range_coulomb(omega):
                eri += (alpha-hyb)*mol.intor('int2e')
    for k, (i, a) in [(-1, (0, 1)), (1, (1, 0))]:
        o, v = mol.nelec[i], mol.nelec[a]
        ci, ca = mf.mo_coeff[i][:, :o], mf.mo_coeff[a][:, v:]
        gap = mf.mo_energy[a][v:]-mf.mo_energy[i][:o, None]
        kex = np.einsum('pi,qj,ra,sb,pqrs->iajb', ci, ci, ca, ca, eri, optimize=True)
        matrix = np.diag(gap.ravel())-kex.reshape(gap.size, gap.size)
        sec = data.sectors[k]
        assert_allclose(sec._x.T @ (sec.energy[:, None]*sec._x), matrix, atol=1.e-11)
        assert sec.residual.max() < 1.e-12


def test_ch2_physical_guards(methylene):
    space = soc_response.multiplet_space(methylene)
    assert space.sectors[-1].s2[0] > 2.
    assert space.sectors[-1].s2[1] < .05
    with pytest.raises(ValueError, match='spin contamination'):
        space.mix(lower=1)
    with pytest.raises(ValueError, match='spin contamination'):
        space.mix(lower=5)
    out = space.mix(2, lower=2, higher=1, method='1e')
    assert out.roots == ((0, 0), (0, 2), (-1, 2), (1, 1))
    assert len(out.energies) == 12
    assert out.socc_cm[0, 2] > 15.
    assert out.socc_cm[0, 3] > 10.
    assert out.socc_cm[2, 3] == 0.
    assert np.all(out.oscillator_strengths() >= 0)
    assert_allclose(out.s2, [2.0188647, 2.012869, .019253, 6.], atol=2.e-6)
    with pytest.raises(ValueError, match='residual'):
        soc_response.multiplet_space(methylene, [-1], root_tol=1.e-19)


def test_odd_reference_kramers_and_old_path():
    mf = scf.UHF(gto.M(atom='Li 0 0 0', basis='sto-3g', spin=1, verbose=0)).run(conv_tol=1.e-12)
    with pytest.raises(ValueError, match='nonnegative'):
        soc_response.multiplet_space(mf, [-1])
    roots = [1, 2, 3]
    new = soc_response.multiplets(mf, roots, higher=roots, method='1e')
    assert new.metadata['max_raising_norm2'][1] < 1.e-14
    assert_allclose(new.energies[::2], new.energies[1::2], atol=1.e-13)
    assert_allclose(new.oscillator_strengths(), new.oscillator_strengths(2))
    with pytest.raises(ValueError, match='degenerate group'):
        new.oscillator_strengths(1)
    with pytest.raises(ValueError, match='degenerate root group'):
        soc_response.multiplets(mf, higher=[2, 3])
    with pytest.raises(ValueError, match='degenerate root group'):
        soc_response.multiplets(mf, [1, 2])
    mf = scf.UHF(gto.M(atom='Li 0 0 0', basis='6-31g', spin=1, verbose=0)).run(
        conv_tol=1.e-12, conv_tol_grad=1.e-8)
    td = mf.TDA().set(nstates=3, conv_tol=1.e-9)
    td.kernel()
    old = soc_response.open_shell(td, method='1e')
    same = soc_response.multiplets(mf, roots, method='1e')
    assert_allclose(same.energies, old.energies, atol=5.e-12)
    assert_allclose(same.s2, old.s2, atol=2.e-11)
    assert_allclose(same.oscillator_strengths().sum(), old.oscillator_strengths().sum(), atol=1.e-10)


def test_signed_energies():
    mf = scf.UHF(gto.M(atom='Be 0 0 0', basis='6-31g', spin=2, verbose=0)).run(conv_tol=1.e-12)
    out = soc_response.multiplets(mf, lower=1, method='1e')
    assert out.spin_free[-1] < -.07
    assert out.energies[0] < -.07
    assert len(out.oscillator_strengths()) == 3


def test_reference_guards(methylene):
    for kwargs in [dict(changes=[]), dict(changes=[1, 1]), dict(changes=[True]),
                   dict(changes=[2]), dict(samples=0), dict(collinear='ncol')]:
        with pytest.raises(ValueError):
            soc_response.multiplet_space(methylene, **kwargs)
    mf = methylene.copy()
    mf.mo_coeff = methylene.mo_coeff.copy()
    mf.mo_coeff[1, :, 0] *= .9
    with pytest.raises(ValueError, match='orthonormal'):
        soc_response.multiplet_space(mf)
    mf.converged = False
    with pytest.raises(ValueError, match='converged'):
        soc_response.multiplet_space(mf)
    with pytest.raises(NotImplementedError, match='vacuum'):
        soc_response.multiplet_space(methylene.PCM())


def test_mo_signs_and_canonicality(methylene):
    mf = methylene.copy()
    signs = np.random.default_rng(8641).choice([-1., 1.], size=mf.mo_occ.shape)
    mf.mo_coeff = mf.mo_coeff*signs[:, None, :]
    options = dict(states=2, higher=1, lower=2, method='1e')
    first = soc_response.multiplets(methylene, **options)
    second = soc_response.multiplets(mf, **options)
    assert_allclose(second.energies, first.energies, atol=1.e-13)
    assert_allclose(second.socc_cm, first.socc_cm, atol=2.e-10)
    assert_allclose(second.oscillator_strengths(3).sum(),
                    first.oscillator_strengths(3).sum(), atol=1.e-13)
    mf.mo_energy = mf.mo_energy.copy()
    mf.mo_energy[0, 0] += .01
    with pytest.raises(ValueError, match='canonical'):
        soc_response.multiplet_space(mf, [1])


def test_transverse_lda_divided_difference():
    """LDA integral of the longitudinal Hessian is a potential difference."""
    mf = ch2('lda,vwn')
    # For spin densities differing appreciably the endpoint quotient is
    # independent of the multicollinear quadrature and the spin Hessian.
    fxc = sm._transverse(mf, 80)[0, 0]
    ni = mf._numint
    ao = ni.eval_ao(mf.mol, mf.grids.coords)
    rho = np.stack([ni.eval_rho2(mf.mol, ao, c, occ) for c, occ in zip(mf.mo_coeff, mf.mo_occ)])
    va, vb = ni.eval_xc_eff(mf.xc, rho, deriv=1, spin=1)[1][:, 0]
    diff = rho[0]-rho[1]
    selected = (abs(diff) > .001) & (rho.min(axis=0) > .05*rho.max(axis=0))
    assert selected.sum() > 20
    assert_allclose(fxc[selected]*diff[selected], (va-vb)[selected], atol=2.e-11, rtol=1.e-10)


def test_transverse_gga_convergence():
    mf = ch2('pbe0')
    def energy(samples):
        data = soc_response.multiplet_space(mf, [-1], collinear='mcol', samples=samples)
        return data.sectors[-1].energy[:4]
    e4, e20, e60 = map(energy, (4, 20, 60))
    assert abs(e20-e60).max() < .3*abs(e4-e60).max()
    assert abs(e20-e60).max() < 1.e-4


@pytest.mark.skipif(not sm.somf._have_gpu(), reason='needs a GPU')
@pytest.mark.parametrize('xc,scheme,lower', [(None, 'col', 2), ('pbe0', 'col', 1), ('pbe0', 'mcol', 2)])
def test_gpu_signed_sectors(xc, scheme, lower):
    mf = ch2(xc)
    cpu = soc_response.multiplet_space(mf, collinear=scheme)
    gpu = soc_response.multiplet_space(mf.to_gpu(), collinear=scheme)
    assert gpu.metadata['backend'] == 'gpu'
    for k, sec in cpu.sectors.items():
        other = gpu.sectors[k]
        assert hasattr(other._x, '__cuda_array_interface__')
        assert_allclose(sec.energy, other.energy, atol=2.e-7, rtol=0.)
        assert_allclose(sec.s2[:4], other.s2[:4], atol=3.e-6, rtol=0.)
    opts = dict(states=2, lower=lower, higher=1)
    a = cpu.mix(**opts, somf_device='cpu')
    b = gpu.mix(**opts, somf_device='gpu')
    assert b.metadata['somf_device'] == 'gpu'
    phases = [1.]*int(2*cpu.metadata['reference_spin']+1)
    for k, root in a.roots[1:]:
        left = cpu.sectors[k]._x[root-1]
        right = gpu.sectors[k]._x[root-1].get()
        ab = left @ right
        assert abs(ab) > .999999
        phases.extend([np.sign(ab)]*int(2*cpu.sectors[k].spin+1))
    signs = np.outer(phases, phases)
    assert_allclose(a.soc, b.soc*signs, atol=1.e-10)
    assert_allclose(a.unmixed_dipoles, b.unmixed_dipoles*signs, atol=1.e-6)
    assert_allclose(a.energies, b.energies, atol=2.e-7, rtol=0.)
    assert_allclose(a.oscillator_strengths(3).sum(), b.oscillator_strengths(3).sum(), atol=2.e-7)


def test_molecular_rotation(methylene):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([.57, -.19, 1.01]).as_matrix()
    mol = methylene.mol
    transformed = mol.atom_coords() @ rot.T + np.array([.8, -.3, 1.1])
    new = mol.set_geom_(transformed, unit='Bohr', inplace=False)
    rotated = scf.UHF(new).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    opts = dict(states=2, lower=[2, 3], higher=1, method='exact', somf_device='cpu')
    a = soc_response.multiplets(methylene, **opts)
    b = soc_response.multiplets(rotated, **opts)
    assert_allclose(a.energies, b.energies, atol=2.e-8, rtol=0.)
    assert_allclose(a.socc_cm, b.socc_cm, atol=1.e-5, rtol=0.)
    assert_allclose(a.oscillator_strengths(3).sum(), b.oscillator_strengths(3).sum(), atol=1.e-8)


def test_snapshot_survives_scf_restart(methylene):
    mf = methylene.copy()
    data = soc_response.multiplet_space(mf, changes=[1])
    args = dict(higher=1, method='1e')
    first = data.mix(**args)
    mf.mo_coeff = None
    mf.mo_energy = None
    second = data.mix(**args)
    assert_allclose(first.soc, second.soc, atol=2.e-16)
    assert_allclose(first.unmixed_dipoles, second.unmixed_dipoles, atol=2.e-16)


def test_orca7_signed_vectors_and_windows():
    """Use native orbitals and CI columns in addition to a fresh SCF."""
    import json
    from benchmarks import soc_multiplets_orca as ref
    with np.load(ref.DATA) as archive:
        records = json.loads(str(archive['records']))
    assert {k: v['input'] for k, v in records.items()} == dict(ref.inputs())
    assert records['auto']['dimension'] == 84
    for name in ('ch2-hf', 'nofrozen', 'explicit', 'ch2-hf-nocis'):
        assert records[name]['dimension'] == 105
        assert_allclose(records[name]['energy'], records['ch2-hf']['energy'], atol=1.e-10)
    for name in ref.EXPORTS:
        modes = records[name]['export']
        statuses = tuple(modes[k]['status'] for k in ('native', 'bare', 'restored'))
        assert statuses == ((0, 0, 0) if name == 'ch2-rhf' else (92, 0, 92))
        assert modes['native']['sha256'] == modes['restored']['sha256']
        assert modes['native']['sha256']['gbw'] == modes['bare']['sha256']['gbw']
    for name, metrics in ref.replay().items():
        assert metrics['energy_Eh'] < 5.e-7
        assert metrics['matched_Eh'] < (1.e-9 if name in ref.TIGHT else 3.e-8)
        assert metrics['matched_s2'] < 5.2e-7
        assert metrics['overlap_defect'] < 2.e-8
        assert metrics['print_error'] < 7.e-13
        assert metrics['residual_Eh'] > 1.e-6
