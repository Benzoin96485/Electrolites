"""Spin-resolved Hermitian QD and MS operators with independent column controls."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.multistate_pt2_spin import check, cutoff, references, solve
from electrolites import mrpt2_spin as single
from electrolites import multistate_pt2_spin as spin
from electrolites.mrpt2_multistate import MSCASPT2


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _compare(name, fit, model, backend, options=None):
    solvers, out, so, z, errors = check(name, fit, model, backend, probe=True, options=options)
    assert np.max(errors) < 1.e-9, errors
    assert so.soc.shape == (8, 8) and np.max(abs(so.soc)) > 1.e-6
    assert np.max(abs(so.soc[:2, 2:])) > 1.e-6
    assert np.max(abs(so.soc[2:5, 5:])) > 1.e-6
    t = out['full']
    assert so.metadata['contracted_spin_tensors'] and so.metadata['multistate_roots'] == t.labels
    assert t.labels == ((0., 0), (0., 1), (1., 0), (1., 1))
    assert_allclose(t.gram[:2, 2:], 0., atol=1.e-13)
    assert_allclose(np.diag(so.hamiltonian)+so.offset,
                    np.repeat(t.e_tot, [1, 1, 3, 3]), atol=1.e-12, rtol=0.)
    assert_allclose(out['expanded'].gram, t.gram, atol=1.e-12)
    assert out['reference'].gram is out['first'].gram is None
    assert_allclose(t.transition(0, 2).one_body(1j*z, ao_repr=True, spin=True),
                    so.soc[0, 2], atol=1.e-12, rtol=0.)
    for k, p in enumerate(solvers):
        scalar = p.state_densities('full')
        sl = slice(2*k, 2*k+2)
        assert_allclose(t.gram[sl, sl], scalar.gram, atol=1.e-10, rtol=0.)
        for i, j in np.ndindex(2, 2):
            pair = t.transition(2*k+i, 2*k+j)
            assert_allclose(pair.make_rdm1(True), scalar.dm1_ao[i, j].T, atol=1.e-9, rtol=0.)
    with pytest.raises(ValueError, match='index'):
        t.transition(-1, 0)
    if name == 'lih':
        assert abs(t.gram[0, 1]) > 1.e-4
    if model == 'xms':
        with pytest.raises(ValueError, match='Fock'):
            single.transition(*solvers[0].pts)


@pytest.mark.parametrize('name, fit, model, options', [
    ('lih', False, 'qd-sc', None), ('water', True, 'qd-fic', None),
    ('beh2', True, 'ms', dict(shift=.2, coupled=False)),
    ('lih', False, 'xms', None),
    ('beh2', True, 'xdw', dict(shift=.2, imag_shift=.12)),
    ('water', False, 'rms', dict(shift=.2, ipea=.25, ipea_density='fock')),
    ('water', False, 'ms-k', None),
])
def test_mixed_spin(name, fit, model, options):
    _compare(name, fit, model, 'cpu', options)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, model', [
    ('beh2', True, 'qd-sc'), ('water', False, 'qd-fic'), ('water', True, 'xms'),
    ('lih', False, 'ms-k'),
])
def test_gpu(name, fit, model):
    _compare(name, fit, model, 'gpu')


def test_metric_truncation_axes():
    initial, canonical, all_rows, truncated, old, new = cutoff()
    assert 0. < initial < 1.e-6 and 0. < canonical < 1.e-6
    assert all_rows < 1.e-10 and truncated > 1.e-3
    assert old > 1.e-10 and new < 1.e-11


def test_root_order_and_phase():
    refs, nf = references('lih', False)
    singlet, triplet = [solve(r, nf, 'xms', 'cpu', dict(shift=.2)) for r in refs]
    t = spin.spin_tensors([singlet, triplet])
    signed = copy(singlet)
    signed.si = signed.si.copy()
    signed.si[:, 0] *= -1
    u = spin.spin_tensors([triplet, signed])
    assert_allclose(u.transition(2, 0).spin_blocks(True), -t.transition(0, 2).spin_blocks(True),
                    atol=1.e-10, rtol=0.)
    assert_allclose(u.transition(3, 0).spin_blocks(True), t.transition(1, 2).spin_blocks(True),
                    atol=1.e-10, rtol=0.)
    assert_allclose(u.e_tot, t.e_tot[[2, 3, 0, 1]], atol=1.e-13)
    a = spin.spin_tensors(singlet)
    assert_allclose(a.transition(0, 1).spin_blocks(), t.transition(0, 1).spin_blocks(),
                    atol=1.e-11, rtol=0.)
    z = np.zeros((3, singlet.mol.nao, singlet.mol.nao))
    shifts = np.array([.01, -.005])
    so = spin.state_interaction([singlet], z, shifts=shifts)
    assert_allclose(so.energies, np.sort(singlet.e_tot+shifts), atol=1.e-11, rtol=0.)


def test_limits():
    refs, nf = references('water', False)
    a, t = [solve(r, nf, 'qd-sc', 'cpu') for r in refs]
    b = solve(refs[1], nf, 'qd-fic', 'cpu')
    x = MSCASPT2(refs[0], nfrozen=nf, xms=True, h_class='blocks', backend='cpu', shift=.2)
    run = spin.spin_tensors
    with pytest.raises(ValueError, match='at least'):
        run([])
    with pytest.raises(ValueError, match='converge'):
        run(x)
    x.kernel()
    with pytest.raises(ValueError, match='store'):
        run(x)
    assert run(x, order='reference').gram is None
    with pytest.raises(ValueError, match='model'):
        run([x, t], order='reference')
    with pytest.raises(ValueError, match='contraction'):
        run([a, b])
    with pytest.raises(ValueError, match='per spin'):
        run([a, a])
    with pytest.raises(ValueError, match='order'):
        run(a, order='bad')
    with pytest.raises(MemoryError, match='max_memory'):
        run(a, max_memory=1.e-5)
    bad = copy(t)
    bad.si = bad.si[:, ::-1]
    with pytest.raises(ValueError, match='Hermitian'):
        run([a, bad])
    split = solve(refs[0], nf, 'qd-sc', 'cpu', dict(core_orbitals='state'))
    assert np.isfinite(split.state_densities('full').dm1).all()
    with pytest.raises(ValueError, match='frozen'):
        run(split)
    x.msmr = True
    with pytest.raises(NotImplementedError, match='MS-MR'):
        run(x)
