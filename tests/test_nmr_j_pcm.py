"""Nuclear moments in a dielectric, including induced charge in a radical."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.special import erf
from test_nmr_response import NH2, WATER, Perturbed, _check_coupling
from test_nmr_pcm import wet

from benchmarks import nmr_j_pcm, nmr_pcm
from electrolites import nmr, td_point_potential


class Solvated(Perturbed):
    """Rebuild surface charges at every complex UHF/UKS iteration."""

    def __init__(self, mf, point):
        super().__init__(mf.undo_solvent())
        pcm = mf.with_solvent
        xyz = pcm.surface['grid_coords']
        xi = pcm.surface['charge_exp']
        r = np.linalg.norm(xyz[:, None]-mf.mol.atom_coords(), axis=-1)
        self.vn = ((1. if point else erf(xi[:, None]*r))/r) @ mf.mol.atom_charges()
        values = []
        for i, pos in enumerate(xyz):
            with mf.mol.with_rinv_origin(pos), mf.mol.with_rinv_zeta(0. if point else xi[i]**2):
                values.append(mf.mol.intor('int1e_rinv'))
        self.esp = np.stack(values)
        data = pcm._intermediates
        self.solute = np.linalg.solve(data['K'], data['R'])
        np.testing.assert_allclose(self.potential(self.dm0), pcm.v, atol=1.e-9, rtol=0.)

    def potential(self, dm):
        v = self.vn-np.einsum('pij,ji->p', self.esp, dm.real.sum(axis=0))
        q = self.solute @ v
        return -np.einsum('pij,p->ij', self.esp, q)

    def hamiltonian(self, field, operator):
        assert not np.any(field)
        s, gas = super().hamiltonian(field, operator)
        return s, lambda dm: gas(dm) + self.potential(dm)


@pytest.mark.parametrize('spin, xc, point', [
    (0, 'camb3lyp', False), (1, None, True), (1, 'camb3lyp', False), (1, 'tpssh', True)])
def test_finite_moments(spin, xc, point, monkeypatch):
    mol = gto.M(atom=NH2 if spin else WATER, unit='bohr', spin=spin, basis='sto-3g', verbose=0)
    if xc:
        base = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        base.grids.atom_grid, base.grids.prune = (20, 50), None
    else:
        base = scf.UHF(mol)
    kw = dict(eps=7., lebedev_order=11)
    if point:
        mf = td_point_potential.attach(base, **kw)
    else:
        mf = base.PCM()
        mf.with_solvent.set(**kw)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert mf.converged
    pcm = mf.with_solvent
    q0 = pcm._intermediates['q_sym'].copy()
    j, fc = _check_coupling(mf, Solvated(mf, point))
    np.testing.assert_array_equal(pcm._intermediates['q_sym'], q0)
    # Keep the equilibrium orbitals and energies and drop only the
    # dependence of the electrostatic potential on the perturbed density.
    monkeypatch.setattr(pcm, '_B_dot_x', np.zeros_like)
    fixed = nmr.spin_spin(mf, [(0, 1)], terms=('fc',), tol=1.e-11)['K_iso']['fc'][0]
    exact = j['K_iso']['fc'][0]
    print('K(FC), finite moment, fixed charges', exact, fc, fixed)
    if spin:
        assert abs(fixed-fc) > 10*abs(exact-fc)
    else:
        assert abs(fixed-exact) < 1.e-8


@pytest.mark.parametrize('spin, point', [(0, True), (1, False)])
def test_limit_and_batch(spin, point):
    mf = wet(spin, None, point, eps=1.)
    j = nmr.spin_spin(mf, [(0, 1)], max_rhs=2)
    dry = nmr.spin_spin(mf.undo_solvent(), [(1, 0)])
    for k, term in j['K'].items():
        np.testing.assert_allclose(term, dry['K'][k].swapaxes(1, 2), atol=2.e-7, rtol=0.)
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError):
        nmr.spin_spin(mf, [(0, 1)])


def test_native_pairs_and_induced_potential():
    native = json.loads(nmr_j_pcm.DATA.read_text())['cases']
    other = json.loads(nmr_pcm.DATA.read_text())['cases']
    assert set(native) == set(nmr_j_pcm.NAMES) and len(native) == 18
    for name, row in native.items():
        assert row['input'] == nmr_j_pcm.deck(name)
        assert len(row['K']) == 3
        assert {tuple(sorted(x['pair'])) for x in row['K']} == {(0, 1), (0, 2), (1, 2)}
        for key in ('points', 'energy', 'dielectric', 'dia', 'para'):
            assert row[key] == other[name][key]
    for name in ('water-hf', 'nh2-hf'):
        error = nmr_j_pcm.compare(name, native[name], diagnose=True)
        for k in ('dso', 'pso', 'sd', 'fc'):
            assert error['K_'+k] < 6.e-5
        assert error['K_fc_sd+2*ORCA'] < 1.1e-4
        if name.startswith('nh2'):
            assert error['fc_fixed_error'] > .01 and error['sd_fixed_error'] > .07
        else:
            assert error['fc_response'] < 1.e-8 and error['sd_response'] < 1.e-8
