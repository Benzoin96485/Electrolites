"""Independent ADC(2) beta tensors from determinants, tables and responsefun.

python -m benchmarks.adc_hyperpolarizability
python -m benchmarks.adc_hyperpolarizability --water
python -m benchmarks.adc_hyperpolarizability --author
python -m benchmarks.adc_hyperpolarizability --complex
python -m benchmarks.adc_hyperpolarizability --archive h2o_sto3g_adc2.zarr
"""
import argparse
import importlib
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import adc_hyperpolarizability as hp
from . import adc_df, adc_polarizability as ap, adc_two_photon as tpa
from .adc_polarizability import _max
from .ccsd_quadratic_water import basis

WATER = 'O 0 0 .115082; H 0 .767545 -.460329; H 0 -.767545 -.460329'
RUBY = .0656
PAIRS = [(0., 0.), (RUBY, -RUBY), (RUBY, 0.), (RUBY, RUBY)]


def water(double=False):
    """Coordinates from Papapostolou et al., supporting information, Figure 1."""
    mol = gto.M(atom=WATER, basis=basis() if double else 'aug-cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    assert mf.converged
    return mf


def table(gpu=False, frozen=None):
    """Compare water SHG with supporting information Table 1, X = D."""
    mf = water(double=True)
    omega = 1.e7/np.array([np.inf, 1064., 694.3])/nist.HARTREE2WAVENUMBER
    r = hp.run(mf, np.column_stack((omega, omega)), frozen=frozen, gpu=gpu)
    expected = [-24.2, -26.8, -31.1]
    if frozen is None:
        assert_allclose(r.parallel, expected, atol=.05, rtol=0.)
    return dict(name='d-aug-cc-pVDZ', gpu=gpu, frozen=frozen, dimension=r.metadata['dimension'],
                scf=mf.e_tot, omega=omega.tolist(), parallel=r.parallel.real.tolist(),
                published=expected, residual=_max(r.residual))


def _package():
    adcc, respondo = ap.author_modules()
    op = importlib.import_module('adcc.OneParticleOperator')
    if not hasattr(op, 'product_trace'):
        from adcc.NParticleOperator import product_trace
        with patch.object(op, 'product_trace', product_trace, create=True):
            import responsefun
    else:
        import responsefun
    return adcc, respondo, responsefun


def author(damped=False, gpu=False):
    """Evaluate the authors' symbolic real or damped SOS on the same ADC matrix."""
    adcc, respondo, rf = _package()
    from responsefun import symbols_and_labels as sym
    mf = ap.molecule('water')[0] if damped else water()
    state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=5,
                         conv_tol=1.e-9, output=None)
    mu = [sym.mu_a, sym.mu_b, sym.mu_c]
    legs = [-sym.w_o, sym.w_1, sym.w_2]

    def path(i, j, k):
        numerator = (rf.TransitionMoment(sym.O, mu[i], sym.n)
                     * rf.TransitionMoment(sym.n, mu[j], sym.p, shifted=True)
                     * rf.TransitionMoment(sym.p, mu[k], sym.O))
        z = 1j*sym.gamma if damped else 0
        return numerator/((sym.w_n+legs[i]+(-z if i == 0 else z))
                          * (sym.w_p-legs[k]+(z if k == 0 else -z)))

    expression = path(0, 1, 2)
    pairs = list(zip(mu, legs, strict=True))
    extra = {}
    frequencies = PAIRS
    if damped:
        expression += path(1, 0, 2)+path(1, 2, 0)
        pairs = pairs[1:]
        extra = dict(damping=.01)
        frequencies = [(.5, .5)]
    refs = []
    for u, v in frequencies:
        ref = rf.evaluate_property_isr(
            state, expression, [sym.n, sym.p], excluded_states=sym.O,
            perm_pairs=pairs, freqs_in=[(sym.w_1, u), (sym.w_2, v)],
            freqs_out=(sym.w_o, sym.w_1+sym.w_2), conv_tol=1.e-9,
            callback=lambda *args, **kwargs: None, **extra)
        refs.append(ref)
    r = hp.run(mf, frequencies, gpu=gpu, **extra)
    ref_dip = state.ground_state.dipole_moment(state.method.level)
    assert_allclose(r.dipole, ref_dip, atol=1.e-8, rtol=0.)
    assert_allclose(r.beta, refs, atol=1.e-7, rtol=0.)
    projection = sum(np.einsum(key, ref_dip, refs) for key in
                     ('i,nijj->n', 'i,njij->n', 'i,njji->n'))/(5.*np.linalg.norm(ref_dip))
    assert_allclose(r.parallel, projection, atol=1.e-7, rtol=0.)
    return dict(name='responsefun', adcc=adcc.__version__, respondo=respondo.__version__,
                version=rf.__version__, gpu=gpu, damped=damped, scf=mf.e_tot,
                parallel=r.parallel.real.tolist(), imag=r.parallel.imag.tolist(),
                author_parallel=projection.real.tolist(), author_imag=projection.imag.tolist(),
                dipole=_max(r.dipole-ref_dip), error=_max(r.beta-refs), residual=_max(r.residual))


def explicit(energy, dipole, difference, u, v, damping):
    """All Cartesian components and time orderings by two complete sums."""
    def right(f):
        return dipole/(energy-f-1j*damping)[:, None]

    def left(f):
        return dipole/(energy+f+1j*damping)[:, None]

    a = right(u+v)
    b, c = left(u), left(v)
    x = left(u+v)
    y, z = right(u), right(v)
    return np.array([
        np.einsum('na,nmb,mc->abc', a, difference, z),
        np.einsum('na,nmc,mb->abc', a, difference, y),
        np.einsum('nb,nma,mc->abc', b, difference, z),
        np.einsum('nb,nmc,ma->abc', b, difference, x),
        np.einsum('nc,nma,mb->abc', c, difference, y),
        np.einsum('nc,nmb,ma->abc', c, difference, x),
    ])


def finite(energy, dipole, difference):
    """Static second field derivatives of the permanent dipole."""
    h = np.diag(np.r_[0., energy])
    mu = np.zeros(h.shape+(3,))
    mu[1:, 0] = mu[0, 1:] = dipole
    mu[1:, 1:] = difference

    def induced(field):
        u = np.linalg.eigh(h-mu @ field)[1][:, 0]
        return np.einsum('i,ija,j->a', u, mu, u)

    def estimate(step):
        b = np.empty((3, 3, 3))
        for j, x in enumerate(np.eye(3)*step):
            for k, y in enumerate(np.eye(3)*step):
                b[:, j, k] = (induced(x+y)-induced(x-y)-induced(y-x)+induced(-x-y))/(4*step**2)
        return b

    return (4.*estimate(5.e-5)-estimate(1.e-4))/3.


def controls(mf, levels, frozen, fit, gpu):
    points = [(0., 0.), (.045, .045), (-.013, .063), (.04, -.04),
              (.02j, .04j), (.031+.018j, -.04+.011j)]
    samples = [(points, 0.), ([(.6*levels[0][0], .4*levels[0][0]), (.11, -.02)], .014)]
    tensor = ordered = residual = 0.
    for freq, damping in samples:
        r = hp.run(mf, freq, frozen=frozen, auxbasis=adc_df.RI if fit else None,
                   gpu=gpu, damping=damping, origin=[.71, -1.2, .3],
                   block_size=1, batch_size=2)
        raw = np.array([explicit(*levels, u, v, damping) for u, v in freq])
        ordered = max(ordered, _max(raw-r.terms))
        tensor = max(tensor, _max(raw.sum(axis=1)-r.beta))
        residual = max(residual, _max(r.residual))
        if not damping:
            field = _max(finite(*levels)-r.beta[0])
    assert max(tensor, ordered) < 1.e-8 and residual < 1.e-9, (ordered, tensor, residual)
    assert field < 2.e-6, field
    return dict(gpu=gpu, n=len(levels[0]), ordered=ordered, tensor=tensor,
                residual=residual, field=field)


def determinants(name, fit=False, gpu=False):
    mf, frozen = ap.molecule(name)
    o = mf.mol.nelec[0]
    no = o-sum(k < o for k in frozen)
    h = no*(len(mf.mo_occ)-len(frozen)-no)
    levels = tpa._columns(mf, frozen, h+h*(h+1)//2, fit)
    return dict(name=name, fit=fit, **controls(mf, levels, frozen, fit, gpu))


def archive(path, gpu=False):
    """The full author archive in both intermediate sums."""
    import zarr
    adcc, _ = ap.author_modules()
    mf = tpa._water(adcc)
    dataset = zarr.open_group(path, mode='r')
    assert abs(mf.e_tot-dataset['reference_state/energy_scf'][()]) < 1.e-11
    ex = dataset['excitation']
    levels = (ex['excitation_energy_uncorrected'][:], ex['transition_dipole_moment'][:],
              ex['transition_dipole_moment_s2s'][:])
    assert len(levels[0]) == 65
    return dict(name='h2o_sto3g_adc2', **controls(mf, levels, (), False, gpu))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--water', action='store_true')
    mode.add_argument('--author', action='store_true')
    mode.add_argument('--complex', action='store_true')
    mode.add_argument('--archive')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.author or args.complex:
        print(json.dumps(author(args.complex, args.gpu)))
    elif args.water:
        for f in (None, 1):
            print(json.dumps(table(args.gpu, f)))
    elif args.archive:
        print(json.dumps(archive(args.archive, args.gpu)))
    else:
        for name in tpa.CASES:
            for fit in (False, True):
                print(json.dumps(determinants(name, fit, args.gpu)))


if __name__ == '__main__':
    main()
