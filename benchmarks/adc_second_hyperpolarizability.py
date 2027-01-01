"""Three-intermediate ADC(2) sums and comparisons to responsefun.

python -m benchmarks.adc_second_hyperpolarizability
python -m benchmarks.adc_second_hyperpolarizability --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_second_hyperpolarizability --author
python -m benchmarks.adc_second_hyperpolarizability --water
"""
from itertools import permutations
import argparse
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data import nist

from . import adc_df, adc_hyperpolarizability as beta, adc_polarizability as ap
from . import adc_two_photon as tpa
from .adc_polarizability import _max

W = beta.RUBY
PROCESSES = dict(static=(0., 0., 0.), dcOR=(W, -W, 0.), EOKE=(W, 0., 0.),
                 IDRI=(W, -W, W), ESHG=(W, W, 0.), THG=(W, W, W))


def original(mf):
    """Run the two symbolic responsefun expressions in third_order_nlo.py."""
    adcc, respondo, rf = beta._package()
    from responsefun import symbols_and_labels as sym
    state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=5,
                         conv_tol=1.e-9, output=None)
    tm = rf.TransitionMoment
    a, b, c, d = sym.mu_a, sym.mu_b, sym.mu_c, sym.mu_d
    g, n, m, p = sym.O, sym.n, sym.m, sym.p
    f1, f2, f3 = sym.w_1, sym.w_2, sym.w_3
    first = tm(g, a, n)
    chain = (first*tm(n, b, m, shifted=True)*tm(m, c, p, shifted=True)*tm(p, d, g)
             / ((sym.w_n-sym.w_o)*(sym.w_m-f2-f3)*(sym.w_p-f3)))
    product = (first*tm(n, b, g)*tm(g, c, m)*tm(m, d, g)
               / ((sym.w_n-sym.w_o)*(sym.w_m-f3)*(sym.w_m+f2)))
    for name, freq in PROCESSES.items():
        opts = dict(perm_pairs=[(a, -sym.w_o), (b, f1), (c, f2), (d, f3)],
                    excluded_states=g, freqs_in=list(zip((f1, f2, f3), freq, strict=True)),
                    freqs_out=(sym.w_o, f1+f2+f3), conv_tol=1.e-9,
                    callback=lambda *args, **kwargs: None)
        direct = rf.evaluate_property_isr(state, chain, [n, m, p], **opts)
        extra = rf.evaluate_property_isr(state, product, [n, m], **opts)
        yield name, direct, extra, dict(adcc=adcc.__version__, respondo=respondo.__version__,
                                        responsefun=rf.__version__)


def explicit(energy, dipole, difference, freq):
    """All three intermediate sums using the complete determinant spectrum."""
    z = [-sum(freq), *freq]
    direct, norm = [], []
    for i, j, k, last in permutations(range(4)):
        a = dipole/(energy+z[i])[:, None]
        d = dipole/(energy-z[last])[:, None]
        # Contract over both ends before summing the middle state.
        left = np.einsum('na,nmb->mab', a, difference)
        right = np.einsum('mpc,pd->mcd', difference, d)
        chain = np.einsum('mab,mcd,m->abcd', left, right, 1./(energy+z[i]+z[j]))
        product = np.einsum('ab,cd->abcd', a.T @ dipole,
                            (dipole/(energy+z[k])[:, None]).T @ d)
        axes = [(i, j, k, last).index(q) for q in range(4)]
        direct.append(chain.transpose(axes))
        norm.append(product.transpose(axes))
    return np.asarray(direct), np.asarray(norm)


def finite(energy, dipole, difference, direction):
    """Third derivative of the induced dipole in the complete ISR matrix."""
    h = np.diag(np.r_[0., energy])
    mu = np.zeros(h.shape+(3,))
    mu[1:, 0] = mu[0, 1:] = dipole
    mu[1:, 1:] = difference

    def induced(strength):
        u = np.linalg.eigh(h-strength*(mu @ direction))[1][:, 0]
        return np.einsum('i,ija,j->a', u, mu, u)

    table = []
    step = .02*min(.8, energy[0])
    for k in range(4):
        f = step/2**k
        diff = induced(2*f)-induced(-2*f)-2*(induced(f)-induced(-f))
        table.append(diff/(2.*f**3))
    for power in (4., 16., 64.):
        table = [(power*b-a)/(power-1.) for a, b in zip(table, table[1:])]
    return table[0]


def controls(mf, levels, frozen, fit, gpu):
    from electrolites import adc_second_hyperpolarizability as hp
    points = [(0., 0., 0.), (.01, .013, -.021), (.024, -.024, .024),
              (.016, .016, .016), (.015j, .013j, .009j),
              (.031+.018j, -.04+.011j, .017-.02j)]
    r = hp.run(mf, points, frozen=frozen, auxbasis=adc_df.RI if fit else None,
               gpu=gpu, origin=[.71, -1.2, .3], block_size=1, batch_size=2)
    a, b = np.array([explicit(*levels, point) for point in points]).swapaxes(0, 1)
    ordered = max(_max(a-r.connected), _max(b-r.normalization))
    tensor = _max((a-b).sum(axis=1)-r.gamma)
    direction = np.array([1., -2., 3.])/np.sqrt(14.)
    derivative = finite(*levels, direction)
    projected = np.einsum('abcd,b,c,d->a', r.gamma[0], direction, direction, direction)
    field = _max(derivative-projected)
    relative = tensor/max(1., _max(r.gamma))
    assert ordered < 1.e-7 and relative < 1.e-9, (ordered, tensor, relative)
    assert _max(r.residual) < 1.e-9
    assert field < 1.e-7*max(1., _max(derivative)), (field, derivative)
    return dict(gpu=gpu, n=len(levels[0]), ordered=ordered, tensor=tensor,
                relative=relative, residual=_max(r.residual), field=field,
                field_relative=field/max(1., _max(derivative)), static=r.average[0].real)


def determinants(name, fit=False, gpu=False):
    mf, frozen = ap.molecule(name)
    o = mf.mol.nelec[0]
    no = o-sum(k < o for k in frozen)
    h = no*(len(mf.mo_occ)-len(frozen)-no)
    levels = tpa._columns(mf, frozen, h+h*(h+1)//2, fit)
    return dict(name=name, fit=fit, **controls(mf, levels, frozen, fit, gpu))


def archive(path, gpu=False):
    """Original Gator water archive for all three intermediate sums."""
    import zarr
    adcc, _ = ap.author_modules()
    mf = tpa._water(adcc)
    dataset = zarr.open_group(path, mode='r')
    assert abs(mf.e_tot-dataset['reference_state/energy_scf'][()]) < 1.e-11
    ex = dataset['excitation']
    assert ex.attrs['kind'] == 'singlet' and ex.attrs['property_method'] == 'adc2'
    levels = (ex['excitation_energy_uncorrected'][:], ex['transition_dipole_moment'][:],
              ex['transition_dipole_moment_s2s'][:])
    assert len(levels[0]) == 65
    return dict(name='h2o_sto3g_adc2', **controls(mf, levels, (), False, gpu))


def table(gpu=False, frozen=None):
    """Water ESHG, frequencies and basis from supporting information Table 1."""
    from electrolites import adc_second_hyperpolarizability as hp
    mf = beta.water(double=True)
    omega = 1.e7/np.array([np.inf, 1064., 694.3])/nist.HARTREE2WAVENUMBER
    # Compare literal wavelengths and the four-decimal convention of the
    # authors' ruby example separately. The SI gives wavelengths only.
    omega = np.r_[omega, np.round(omega[1:], 4)]
    points = np.column_stack((omega, omega, np.zeros_like(omega)))
    r = hp.run(mf, points, gpu=gpu, frozen=frozen)
    expected = [1947., 2242., 2776.]
    if frozen is None:
        assert_allclose(r.average[:3], expected, atol=1., rtol=0.)
        assert_allclose(r.average[[0, 3, 4]], expected, atol=.5, rtol=0.)
    return dict(name='d-aug-cc-pVDZ', gpu=gpu, frozen=frozen, dimension=r.metadata['dimension'],
                scf=mf.e_tot, omega=omega.tolist(), average=r.average.real.tolist(),
                published=expected, residual=_max(r.residual))


def compare(r, rows):
    """Check both terms separately and their difference for each process."""
    for i, (name, direct, extra, versions) in enumerate(rows):
        assert name == tuple(PROCESSES)[i]
        reference = direct-extra
        observed = sum(np.einsum(key, reference) for key in ('iijj', 'ijij', 'ijji'))/15.
        errors = dict(connected=_max(direct-r.connected[i].sum(axis=0)),
                      normalization=_max(extra-r.normalization[i].sum(axis=0)),
                      gamma=_max(reference-r.gamma[i]))
        assert max(errors.values()) < 1.e-5, errors
        assert_allclose(r.average[i], observed, atol=1.e-5, rtol=0.)
        yield dict(name=name, gpu=r.backend == 'gpu', **versions, **errors,
                   average=r.average[i].real, reference=observed.real,
                   residual=_max(r.residual[i]))


def author(gpu=False):
    from electrolites import adc_second_hyperpolarizability as hp
    mf = beta.water()
    r = hp.run(mf, list(PROCESSES.values()), gpu=gpu)
    yield from compare(r, original(mf))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--archive')
    g.add_argument('--author', action='store_true')
    g.add_argument('--water', action='store_true')
    args = p.parse_args()
    if args.archive:
        print(json.dumps(archive(args.archive, args.gpu)))
    elif args.author:
        for row in author(args.gpu):
            print(json.dumps(row))
    elif args.water:
        for frozen in (None, 1):
            print(json.dumps(table(args.gpu, frozen)))
    else:
        for name in tpa.CASES:
            for fit in (False, True):
                print(json.dumps(determinants(name, fit, args.gpu)))


if __name__ == '__main__':
    main()
