"""Real device conductor, COSMOSPACE solve and infinite-dilution projections."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import cosmors

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)

pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('x', [[.21, .28, .51], [0., 0., 1.]])
@pytest.mark.parametrize('reference', ['pure', 'conductor'])
def test_implicit_response(x, reference, monkeypatch):
    from test_cosmors_response import real_mixture

    ms = real_mixture()
    cpu = cosmors.activity_response(ms, x, 317., reference=reference)
    solves = []
    original = cp.linalg.solve

    def record(a, b):
        assert isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray)
        solves.append(b.shape)
        return original(a, b)

    monkeypatch.setattr(cp.linalg, 'solve', record)
    gpu = cosmors.activity_response(ms, cp.asarray(x), 317., reference=reference, backend='gpu')
    assert len(solves) == 1 and solves[0][1] == len(ms)+2
    for key, value in cpu.items():
        np.testing.assert_allclose(gpu[key], value, atol=2e-10, rtol=0.)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('dft_reference', [False, True])
def test_gas_and_conductor(spin, dft_reference):
    xyz = ('N 0 0 .1; H .1 .8 -.52; H 0 -.82 -.5' if spin
           else 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46')
    mol = gto.M(atom=xyz, basis='6-31g', spin=spin, verbose=0)
    if dft_reference:
        cls = dft.UKS if spin else dft.RKS
        mf = cls(mol, xc=cosmors.XC).density_fit(auxbasis='def2-universal-jfit')
        mf.grids.atom_grid = (75, 302)
        mf.grids.prune = None
    else:
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.conv_tol = 1e-11
    cpu, gpu = [cosmors.segments(driver) for driver in (mf, mf.to_gpu())]
    assert isinstance(gpu.scf['gas'].mo_coeff, cp.ndarray)
    assert isinstance(gpu.scf['conductor'].with_solvent._matrix, cp.ndarray)
    assert gpu.e_diel == pytest.approx(cpu.e_diel, abs=1e-7)
    for m in (gpu, cpu):
        assert m.e_conductor == pytest.approx(m.scf['gas'].e_tot+m.e_diel, abs=1e-10)
    assert gpu.charge == pytest.approx(cpu.charge, abs=2e-7)
    assert gpu.charge.sum() == pytest.approx(0., abs=1e-13)
    assert gpu.volume == pytest.approx(cpu.volume, abs=1e-10)
    assert gpu.sigma == pytest.approx(cpu.sigma, abs=2e-7)


@pytest.mark.parametrize('x', [[.2, .5, .3], [0., 0., 1.]])
def test_conformer_response(x):
    from test_cosmors_conformers import profiles

    groups, settings = profiles()
    cpu = cosmors.conformer_response(groups, x, **settings)
    gpu = cosmors.conformer_response(groups, cp.asarray(x), backend='gpu', **settings)
    for key in cpu:
        if key == 'iterations':
            continue
        if isinstance(cpu[key], tuple):
            for reference, value in zip(cpu[key], gpu[key]):
                np.testing.assert_allclose(value, reference, atol=3.e-10, rtol=0.)
        else:
            np.testing.assert_allclose(gpu[key], cpu[key], atol=3.e-10, rtol=0.)


def test_oh_same_pi_occupation():
    """Start from the same member of OH's degenerate gas-phase doublet Pi."""
    mol = gto.M(atom='O 0 0 0; H 0 .05 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    cpu, gpu = [cosmors.segments(driver) for driver in (mf, mf.to_gpu())]
    assert gpu.e_diel == pytest.approx(cpu.e_diel, abs=1e-8)
    assert gpu.charge == pytest.approx(cpu.charge, abs=1e-7)


@pytest.mark.parametrize('step', [None, .001])
def test_cosmospace(step):
    rng = np.random.default_rng(82)

    def molecule(n):
        return cosmors.Segments(rng.normal(size=(n, 3)), rng.uniform(.2, .4, n),
                                rng.normal(scale=.0021, size=n), np.arange(n) % 2,
                                [1, 8], .1*n, -.01)

    a, b, c = [molecule(n) for n in (53, 71, 122)]
    for reference in ('pure', 'conductor'):
        for x in ([.3, .2, .5], [0., 1., 0.]):
            cpu, gpu = [cosmors.ln_gamma([a, b, c], x, 333., step=step, reference=reference,
                                         backend=dev) for dev in ('cpu', 'gpu')]
            assert gpu == pytest.approx(cpu, abs=1e-11)
    cpu, gpu = [cosmors.gsolv(a, c, step=step, backend=dev) for dev in ('cpu', 'gpu')]
    assert gpu == pytest.approx(cpu, abs=1e-11)
    high = cosmors.Segments([[0., 0., 0.]], [1.], [.5], [0], [8], 1.)
    got = [cosmors.ln_gamma([high], [1.], reference='conductor', backend=dev)
           for dev in ('cpu', 'gpu')]
    assert np.isfinite(got).all() and got[0] == pytest.approx(got[1], abs=1e-9)
