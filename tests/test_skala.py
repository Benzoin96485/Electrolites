"""Full-grid derivative checks and opt-in Skala 1.1 checkpoint tests."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import _skala, skala

ARCHIVE = Path(__file__).parents[1]/'benchmarks/data'
DATA = json.loads((ARCHIVE/'skala_microsoft.json').read_text())


def molecule(spin=0):
    atom = 'N 0 0 0; H 1.02 .03 0; H -.285 .996 .055' if spin else 'O 0 0 0; H .961 0 .015; H -.251 .927 -.06'
    return gto.M(atom=atom, spin=spin, verbose=0)


class _Probe:
    """Double-precision nonlocal test functional with every input derivative active."""
    def get_exc(self, f):
        start = f['coarse_0_atomic_coords'][1]
        x = (f['grid_coords'] - start).square().sum(1)
        rho = f['density']
        grad2 = f['grad'].square().sum(1)
        tau = f['kin']
        w = f['grid_weights']
        assert f['atomic_grid_sizes'].sum() == len(x)
        assert f['atomic_grid_size_bound_shape'].shape == (f['atomic_grid_sizes'].max(), 0)
        assert f['atomic_grid_weights'].shape == w.shape
        # A nonlinear global reduction detects an accidental model call per AO block.
        s = (w * (rho[0] + .84*rho[1]) * (-.35*x).exp()).sum()
        return -.013*s**2 + .001*(w * (.2*rho**2 + .01*grad2 + .4*tau)).sum()


@pytest.fixture
def probe(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(_skala, 'load', lambda checkpoint, device: (_Probe(), torch.device('cpu')))


@pytest.mark.parametrize('spin', [0, 1])
def test_feature_pullbacks(probe, spin):
    m = molecule(spin)
    mf = skala.ks(m, None, level=0, with_d3=False, block_size=512)
    dm = mf.get_init_guess()
    rng = np.random.default_rng(46+spin)
    t = rng.normal(size=dm.shape)
    t = (t+t.swapaxes(-1, -2))*.5
    e, v = mf.xc_energy(dm)
    h = 2.e-5
    de = (mf.xc_energy(dm+h*t)[0] - mf.xc_energy(dm-h*t)[0])/(2*h)
    assert abs(de - np.sum(v*t)) < 1.e-9
    _, grad = mf.xc_energy(dm, nuclear=True)
    np.testing.assert_allclose(grad.sum(0), 0., atol=5.e-12)
    delta = rng.normal(size=grad.shape)
    energies = []
    for step in (h, -h):
        x = m.set_geom_(m.atom_coords()+step*delta, unit='Bohr', inplace=False)
        energies.append(mf.reset(x).xc_energy(dm)[0])
    assert abs((energies[0]-energies[1])/(2*h)-np.sum(grad*delta)) < 1e-8
    whole = skala.ks(m, None, level=0, with_d3=False, block_size=10000)
    e2, v2 = whole.xc_energy(dm)
    assert abs(e-e2) < 1e-12
    np.testing.assert_allclose(v, v2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(grad, whole.xc_energy(dm, nuclear=True)[1], atol=1e-12, rtol=0)


@pytest.mark.parametrize('spin', [0, 1])
def test_ks_scanner_stationarity(probe, spin):
    # Use a gapped doublet for the synthetic functional. Its lack of
    # exchange leaves the NH2 open shell unstable at self-consistency.
    m = gto.M(atom='H 0 0 0; He 1.1 .5 .2', spin=1, verbose=0) if spin else molecule()
    mf = skala.ks(m, None, level=0, with_d3=False, block_size=768)
    mf.conv_tol = 1.e-12
    mf.conv_tol_grad = 1.e-8
    mf.kernel()
    assert mf.converged
    g = mf.nuc_grad_method().kernel()
    np.testing.assert_allclose(g.sum(0), 0., atol=1.e-9)
    scan = mf.as_scanner()
    step = .0001
    h = np.zeros((m.natm, 3))
    h[1, 0] = step
    ep, em = [scan(m.set_geom_(m.atom_coords()+dr, unit='Bohr', inplace=False)) for dr in (h, -h)]
    assert scan.converged and abs((ep-em)/(2*step) - g[1, 0]) < 1.e-6
    mf.reset(m.set_geom_(m.atom_coords()+h, unit='Bohr', inplace=False))
    with pytest.raises(RuntimeError, match='converged'):
        mf.nuc_grad_method().kernel()


def test_skala_scalar_ecp_support(probe):
    from pyscf.data.elements import ELEMENTS
    for z in range(37, 55):
        atom = ELEMENTS[z]
        mol = gto.M(atom=f'{atom}1 0 0 0', spin=z % 2, basis='def2-svp',
                    ecp={atom: 'def2-tzvp'}, verbose=0)
        mf = skala.ks(mol, None, with_d3=False)
        assert mf.init_guess == 'atom'
        assert mol.atom_charge(0) == z-28
    # Reject another core, including modified coefficients at unchanged core size.
    ecp = gto.basis.load_ecp('def2-svp', 'I')
    ecp[1][0][1][2][0][1] += .001
    for atom, potential in [('I', ecp), ('Au', 'def2-svp'), ('Cl', 'lanl2dz')]:
        bad = gto.M(atom=f'{atom} 0 0 0', spin=1, basis='def2-svp',
                    ecp={atom: potential}, verbose=0)
        with pytest.raises(ValueError, match='def2-ECP'):
            skala.ks(bad, None)
        with pytest.raises(ValueError, match='def2-ECP'):
            mf.reset(bad)
    ghost = gto.M(atom='Ghost-H 0 0 0; H 1 0 0', spin=1, verbose=0)
    with pytest.raises(ValueError, match='ghost'):
        skala.ks(ghost, None)


@pytest.mark.parametrize('atom,spin', [('Cd 0 0 0; H 1.85 .12 -.07', 1),
                                       ('Ag 0 0 0; H 1.68 .06 .13', 0)])
def test_ecp_xc_pullback(probe, atom, spin):
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp',
                ecp={atom.split()[0]: 'def2-svp'}, verbose=0)
    mf = skala.ks(mol, None, with_d3=False, level=0)
    q = mol.atom_charges()
    dm = mf.get_init_guess(key=mf.init_guess)
    total = dm.sum(0) if spin else dm
    assert abs(np.sum(total*mf.get_ovlp()) - mol.nelectron) < 1.e-10
    _, grad = mf.xc_energy(dm, nuclear=True)
    np.testing.assert_array_equal(mol.atom_charges(), q)
    np.testing.assert_array_equal(mf.grids.mol.atom_charges(), q)
    np.testing.assert_allclose(grad.sum(0), 0., atol=2.e-12)
    step = 2.e-5
    dr = np.zeros((2, 3))
    dr[1, 0] = step
    ep, em = [mf.reset(mol.set_geom_(mol.atom_coords()+v, unit='Bohr', inplace=False))
              .xc_energy(dm)[0] for v in (dr, -dr)]
    assert abs((ep-em)/(2*step) - grad[1, 0]) < 2.e-8


def test_input_checks(probe):
    m = molecule()
    for options in (dict(block_size=0), dict(level=1.5), dict(with_d3=1)):
        with pytest.raises(ValueError):
            skala.ks(m, None, **options)
    with pytest.raises(ValueError):
        skala.ks(molecule(1), None, unrestricted=False)
    mf = skala.ks(m, None, level=0, with_d3=False)
    with pytest.raises(RuntimeError, match='converged'):
        mf.nuc_grad_method().kernel()
    with pytest.raises(RuntimeError, match='converged'):
        mf.gen_response()
    with pytest.raises(RuntimeError, match='converged'):
        mf.TDA()
    with pytest.raises(RuntimeError, match='converged'):
        mf.TDDFT()
    with pytest.raises(RuntimeError, match='converged'):
        mf.Hessian()
    with pytest.raises(NotImplementedError):
        mf.density_fit()
    with pytest.raises(ValueError):
        mf.xc_energy(np.zeros(3))
    dm = scf.RHF(m).get_init_guess()
    with pytest.raises(ValueError):
        mf.xc_energy(dm.astype(complex))
    with pytest.raises(ValueError):
        mf.get_veff(dm=np.triu(dm))
    with pytest.raises(ValueError):
        mf.reset(molecule(1))
    mf.grids.build(sort_grids=False)
    mf.grids.coords = mf.grids.coords[::-1]
    with pytest.raises(ValueError, match='atom-major'):
        mf.xc_energy(dm)


def test_checkpoint_before_load(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.jit, 'load', lambda *a, **kw: pytest.fail('unverified checkpoint'))
    p = tmp_path/'skala.fun'
    p.write_bytes(b'not the model')
    for device in ('cpu', 'cuda'):
        with pytest.raises(ValueError, match='checkpoint'):
            skala.ks(molecule(), p, device=device)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name', sorted(DATA['cases']))
def test_official_skala(name, device):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip(f'set ELECTROLITES_SKALA_{device.upper()} to the 1.1 checkpoint')
    ref = DATA['cases'][name]
    m = gto.M(atom=ref['atom'], basis=DATA['basis'], spin=ref['spin'], verbose=0)
    mf = skala.ks(m, checkpoint, level=ref['level'], device=device)
    dm = mf.get_init_guess()
    v = mf.get_veff(m, dm)
    assert mf.grids.size == ref['ngrid']
    assert abs(v.exc-ref['initial_exc']) < 3.e-7
    assert abs(np.linalg.norm(v)-ref['initial_v_norm']) < 3.e-7
    assert abs(mf.get_dispersion()-ref['e_d3']) < 2.e-11
    energy = mf.kernel(dm0=dm)
    assert mf.converged
    assert abs(energy-ref['energy']) < 3.e-7
    gradient = mf.nuc_grad_method().kernel()
    np.testing.assert_allclose(gradient, ref['gradient'], atol=1.e-6, rtol=0)
    np.testing.assert_allclose(gradient.sum(0), 0., atol=2.e-8)
    np.testing.assert_allclose(mf.nuc_grad_method().kernel(atmlst=[2, 0]),
                               gradient[[2, 0]], atol=1.e-7, rtol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_recorded_microsoft_comparison(device):
    """The numerical controls can be replayed without distributing a model."""
    archive = json.loads((ARCHIVE/f'skala_{device}.json').read_text())
    assert not archive['reference'] and DATA['reference']
    assert archive['basis'] == DATA['basis'] == 'def2-svp'
    assert archive['device'] == device
    assert set(archive['cases']) == set(DATA['cases']) == {
        f'{name}-{level}' for name in ('water', 'amidogen') for level in range(4)}
    for name, row in archive['cases'].items():
        ref = DATA['cases'][name]
        for key in ('atom', 'spin', 'ngrid', 'level'):
            assert row[key] == ref[key]
        assert abs(row['e_d3']-ref['e_d3']) < 2.e-11
        for key in ('initial_exc', 'initial_v_norm', 'energy'):
            assert abs(row[key]-ref[key]) < 1.e-7
        np.testing.assert_allclose(row['gradient'], ref['gradient'], atol=2.e-7, rtol=0)
        delta = np.array(row['direction'])
        assert abs(np.linalg.norm(delta)-1) < 1.e-12
        derivative = np.sum(delta * row['gradient'])
        assert abs(row['analytic']-derivative) < 1.e-12
        h, em, ep = np.array(row['central']).T
        np.testing.assert_array_equal(h, [.004, .002, .001])
        np.testing.assert_allclose((ep-em)/(2*h), derivative, atol=2.5e-5, rtol=0)


def test_recorded_orca_quadrature_check():
    def check(suffix, cutoff):
        data = json.loads((ARCHIVE/f'skala_orca7{suffix}.json').read_text())
        assert data['orca'] == '7.0.0' and data['weight_cut'] == cutoff
        assert set(data['cases']) == {f'{name}-{n}' for name in ('water', 'amidogen') for n in (2, 3)}
        errors = {}
        for name, row in data['cases'].items():
            g = row['gradient'][1][0]
            h, em, ep = np.array(row['h1_x']).T
            np.testing.assert_array_equal(h, [.004, .002, .001])
            gm, gp = np.array(row['displaced_h1_x_grad']).T
            x = np.r_[-h, 0., h[::-1]]
            e = np.r_[em, row['energy'], ep[::-1]]
            slope = np.r_[gm, g, gp[::-1]]
            residual = np.diff(e)/np.diff(x) - (slope[:-1]+slope[1:])*.5
            errors[name] = g - (ep-em)/(2*h)
            assert np.isfinite(errors[name]).all()
            if name == 'water-2' and cutoff:
                assert row['displaced_ngrid'] == [[12749, 12748]]*3
                assert 1.7e-3 < residual[2] < 1.8e-3
                assert np.max(abs(np.delete(residual, 2))) < 9.e-6
            if name == 'water-2' and not cutoff:
                assert row['displaced_ngrid'] == [[12781, 12781]]*3
                assert np.max(abs(residual)) < 2.5e-5
        return errors

    default = check('', 1.e-14)
    uncut = check('_uncut', 0.)
    np.testing.assert_allclose(default['water-2'], [-.000213438, -.000432156, -.000865854],
                               atol=1.e-9, rtol=0)
    assert np.max(abs(uncut['water-2'])) < 6.4e-6
    # The same intervention does not repair the DefGrid3 case.
    assert abs(uncut['water-3'][-1]) > 6.e-4
