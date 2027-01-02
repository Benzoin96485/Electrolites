"""GIAO response and curvature from independent complex fitted SCF energies."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

from benchmarks.magnetizability_ri import check, mag, nmr
from benchmarks.mp2_london_magnetizability import _basis, _coeff, _fit
from electrolites import _london_df_curvature
from tests.test_magnetizability import Field, H3, H4, N


def solve(only, xc=None, spin=0, pcm='vacuum', *, gpu=False, atom=None):
    m = gto.M(atom=atom or (H3 if spin else H4), basis='6-31g', spin=spin, verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(m, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (25, 50), None
    else:
        mf = (scf.UHF if spin else scf.RHF)(m)
    mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-8, max_cycle=150)
    assert mf.converged
    if pcm == 'vacuum':
        return mf
    kw = dict(eps=12., lebedev_order=9, surface_discretization_method='ISWIG')
    assert pcm == 'gaussian'
    env = mf.PCM()
    env.with_solvent.set(**kw)
    env.run(mf.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-8, max_cycle=150)
    assert env.converged
    return env


class FittedField(Field):
    """Only the fitted interaction uses the Cartesian phase expansion.

    The remaining s-shell integrals use closed-form complex Gaussians.
    """
    def kernel(self, dm):
        mf = self.mf
        m = mf.mol
        aug = _basis(m)
        coeff = _coeff(m, aug, self.field)

        def fit(w=0.):
            return _fit(m, aug, mf.with_df.auxbasis, w)(coeff)

        self.g = fit()
        if not mf.only_dfj:
            w, al, hyb = dft.numint.NumInt().rsh_and_hybrid_coeff(self.xc, spin=m.spin)
            self.gk = hyb*self.g
            if w:
                self.gk += (al-hyb)*fit(w)
        return super().kernel(dm)


CASES = [(None, 0, 'vacuum'), (None, 1, 'vacuum'), ('pbe', 1, 'vacuum'),
         ('camb3lyp', 0, 'vacuum'), ('tpssh', 1, 'vacuum'),
         ('camb3lyp', 0, 'gaussian'), ('tpss', 1, 'gaussian'), (None, 0, 'gaussian')]


def finite(only, xc, spin, pcm):
    mf = solve(only, xc, spin, pcm)
    if pcm != 'vacuum':
        surface = mf.with_solvent._intermediates['q_sym'].copy()
    q = mag.magnetizability(mf)
    spin_rot = mag.spin_rotation(mf, atoms=[1, 0])
    rotational = mag.rotational_g(mf)
    assert_allclose(rotational['magnetizability'], q['total'], atol=1.e-8, rtol=0.)
    other = nmr.shielding(mf, [1, 0])
    assert_allclose(spin_rot['shielding'], other['total'].transpose(0, 2, 1),
                    atol=1.e-6, rtol=0.)
    if pcm != 'vacuum':
        np.testing.assert_array_equal(surface, mf.with_solvent._intermediates['q_sym'])
    e0 = FittedField(mf, np.zeros(3), True).e
    assert abs(e0-mf.e_tot+mf.energy_nuc()) < 1.e-8
    a, b = (2*(FittedField(mf, N*t, True).e-e0)/t**2 for t in (.005, .0025))
    return float(abs(N @ q['total'] @ N+(4*b-a)/3))


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin,pcm', CASES)
def test_finite(only, xc, spin, pcm):
    assert finite(only, xc, spin, pcm) < 2.e-6


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label', ['water', 'nh2', 'h3'])
def test_oblique(only, label):
    r = check(only, label=label)
    for key in ('total', 'response', 'explicit', 'rotational', 'shielding'):
        assert r[key] < 1.e-6


@pytest.mark.parametrize('only', [False, True])
def test_shell_blocks_and_translation(monkeypatch, only):
    mf = solve(only, 'camb3lyp', 1)
    a = mag.magnetizability(mf)
    with monkeypatch.context() as p:
        p.setattr(_london_df_curvature, '_WORDS', 1)
        b = mag.magnetizability(mf)
    assert_allclose(b['explicit'], a['explicit'], atol=1.e-11, rtol=0.)
    atom = [('H', r+[1.2, -1.5, 2.3]) for r in mf.mol.atom_coords(unit='Angstrom')]
    translated = solve(only, 'camb3lyp', 1, atom=atom)
    c = mag.magnetizability(translated)
    assert abs(a['explicit']-c['explicit']).max() > 1.e-3
    assert_allclose(a['total'], c['total'], atol=2.e-6, rtol=0.)
    assert_allclose(mag.spin_rotation(mf)['total'], mag.spin_rotation(translated)['total'],
                    atol=1.e-4, rtol=0.)


def test_shared_reference_guard():
    # Callers without fitted response must explicitly enable the path.
    mf = solve(False)
    with pytest.raises(NotImplementedError, match='density fitting'):
        mag._reference(mf, 1.e-10, 80)
