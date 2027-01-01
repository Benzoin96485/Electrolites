"""Complete KHD sums and independent author controls for electronic scattering.

python -m benchmarks.adc_light_scattering
python -m benchmarks.adc_light_scattering --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_light_scattering --respondo
python -m benchmarks.adc_light_scattering --hydrogen
"""
import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV
from scipy import constants

from electrolites import adc_ee, adc_light_scattering as light
from . import adc_df, adc_polarizability as ap, adc_soc as soc, adc_two_photon as tpa, radc_cvs
from .adc_polarizability import _max


def _ground(mf, frozen, fit):
    """Independent permanent dipole from explicit determinant MP amplitudes."""
    eri = adc_df.ao_fit(mf.mol) if fit else None
    _, d = soc.determinants(mf, frozen, 1, 1, eri)
    c = mf.mo_coeff[:, [k for k in range(len(mf.mo_occ)) if k not in frozen]]
    core = mf.mo_coeff[:, [k for k in frozen if mf.mo_occ[k]]]
    dm = c @ (d[0, 0, 0, 0]+d[0, 0, 1, 1]) @ c.T+2.*core @ core.T
    return (mf.mol.atom_charges() @ mf.mol.atom_coords()
            - np.einsum('aij,ji->a', mf.mol.intor_symmetric('int1e_r', comp=3), dm))


def explicit(energies, transition, difference, permanent, incoming, gamma):
    """Build both KHD sums using absolute dipoles and the ground intermediate."""
    levels = np.r_[0., energies]
    final = np.r_[0., energies[:len(difference)]]
    left = np.zeros((len(final), len(levels), 3))
    left[0, 0] = permanent
    left[0, 1:] = transition
    left[1:, 0] = transition[:len(difference)]
    left[1:, 1:] = difference
    ix = np.arange(1, len(final))
    left[ix, ix] += permanent
    a = np.zeros((len(incoming), len(final), 3, 3), complex)
    b = np.zeros_like(a)
    for i, x in enumerate(incoming):
        for j, ef in enumerate(final):
            if x > ef:
                a[i, j] = left[j].T @ (left[0]/(levels-x-1j*gamma)[:, None])
                b[i, j] = (left[j].T @ (left[0]/(levels+x-ef+1j*gamma)[:, None])).T
    return a, b


def _distance(r, a, b):
    """Align each final group once, jointly across frequencies and orderings."""
    delta = 0.
    start = 0
    for group in r.final_groups:
        n = len(group)
        sl = slice(start, start+n)

        def block(x, y):
            return np.stack((x[:, sl], y[:, sl]), axis=2).swapaxes(0, 1).reshape(n, -1)

        ref = block(a, b)
        got = block(r.forward, r.reverse)
        u, _, v = np.linalg.svd((ref @ got.conj().T).real)
        rot = u @ v if start else np.eye(1)
        delta = max(delta, _max(ref-rot @ got))
        start += n
    return delta


def determinants(name, fit=False, gpu=False):
    mf, frozen = ap.molecule(name)
    nf = tpa.CASES[name]
    levels = tpa._columns(mf, frozen, nf, fit)
    ground = _ground(mf, frozen, fit)
    adc = adc_ee.solve(mf, nf, frozen=frozen, gpu=gpu, auxbasis=adc_df.RI if fit else None)
    x = np.array([levels[0][0]*.6, levels[0][nf-1]+.02, levels[0][0]+.014, 2.4])
    gamma = .007
    r = light.analyze(adc, x*HARTREE2EV, gamma_ev=2.*gamma*HARTREE2EV,
                      origin=(.7, -.2, 1.1), block_size=1, batch_size=3)
    assert_allclose(r.final_ev[1:], levels[0][:nf]*HARTREE2EV, rtol=0., atol=1.e-8)
    assert_allclose(r.dipole[0], ground, atol=1.e-9, rtol=0.)
    assert_allclose((2./3.)*adc.E*np.sum(r.dipole[1:]**2, axis=1), adc.P, atol=1.e-9)
    a, b = explicit(*levels, ground, x, gamma)
    delta = _distance(r, a, b)
    forward = r.lines(elastic=True)
    expected = (abs(a+b)**2).sum(axis=(2, 3))
    scale = np.maximum(1., expected)
    groups = np.cumsum([0]+list(map(len, r.final_groups[:-1])))
    strength = _max(np.add.reduceat(forward['strength']-expected, groups, axis=1)
                    / np.add.reduceat(scale, groups, axis=1))
    assert delta < 2.e-7 and strength < 1.e-7, (delta, strength)
    return dict(name=name, gpu=gpu, fit=fit, dimension=r.metadata['dimension'],
                final=nf, error=delta, strength=strength, residual=_max(r.residual))


def archive(path, gpu=False):
    """Original Gator 65-state archive and their rotating-wave evaluator."""
    import zarr
    adcc, respondo = ap.author_modules()
    from respondo.sos import sos_rixs_amplitude
    raw = zarr.open_group(path, mode='r')
    ex = raw['excitation']
    assert ex.attrs['kind'] == 'singlet' and ex.attrs['property_method'] == 'adc2'
    mf = tpa._water(adcc)
    assert abs(mf.e_tot-raw['reference_state/energy_scf'][()]) < 1.e-11
    ground = raw['ground_state/dipole_moment/2'][:]
    state = SimpleNamespace(
        excitation_energy=ex['excitation_energy'][:], property_method='adc2',
        excitation_energy_uncorrected=ex['excitation_energy_uncorrected'][:],
        transition_dipole_moment=ex['transition_dipole_moment'][:],
        transition_dipole_moment_s2s=ex['transition_dipole_moment_s2s'][:],
        ground_state=SimpleNamespace(dipole_moment={'2': ground}))
    e = state.excitation_energy_uncorrected
    assert len(e) == 65
    nf = 5
    x, gamma = np.array([15., 1., .9]), .0001
    adc = adc_ee.solve(mf, nf, gpu=gpu)
    assert_allclose(adc.E, e[:nf], atol=1.e-9, rtol=0.)
    r = light.analyze(adc, x*HARTREE2EV, gamma_ev=2.*gamma*HARTREE2EV)
    a, b = explicit(e, state.transition_dipole_moment,
                    state.transition_dipole_moment_s2s[:, :nf].transpose(1, 0, 2),
                    ground, x, gamma)
    raw = np.array([[sos_rixs_amplitude(state, f, w, gamma) for f in range(nf)] for w in x])
    assert_allclose(a[:, 1:], raw, atol=1.e-10, rtol=0.)
    error = _distance(r, a, b)
    rwa = tpa._signed_error(r.forward[:, 1:].swapaxes(0, 1), raw.swapaxes(0, 1))
    assert max(error, rwa) < 1.e-7, (error, rwa)
    return dict(name='h2o_sto3g_adc2', gpu=gpu, respondo=respondo.__version__,
                n=len(e), error=error, rwa=rwa)


def _author_strength(f, omega, emitted):
    """Reproduce the respondo scalar at its default angle from three invariants."""
    norm = np.sum(abs(f)**2)
    exchange = (f*f.T.conj()).sum().real
    return emitted/omega*(1.5*norm+.75*(exchange+abs(f.trace())**2))/15.


def author(gpu=False):
    adcc, respondo = ap.author_modules()
    mf = tpa._water(adcc)
    state = adcc.run_adc(mf, method='adc2', n_singlets=5, conv_tol=1.e-10, output=None)
    adc = adc_ee.solve(mf, 5, gpu=gpu)
    assert_allclose(adc.E, state.excitation_energy_uncorrected, atol=1.e-9, rtol=0.)
    cls = type(state.matrix.reference_state.operators)
    getter = cls.electric_dipole.fget
    # adcc 0.17 returns tuples. The original solver expects a list.
    with patch.object(cls, 'electric_dipole', property(lambda op: list(getter(op)))):
        for w, g in ((15., .0001), (.9, .01)):
            for rwa in (True, False):
                r = light.analyze(adc, w*HARTREE2EV, gamma_ev=2.*g*HARTREE2EV,
                                  rotating_wave=rwa)
                for folded in (False, True):
                    rows = [respondo.rixs(root, omega=w, gamma=g, rotating_wave=rwa,
                                          solver='cpp', fold_doubles=folded,
                                          conv_tol=1.e-10, callback=lambda *a, **k: None)
                            for root in state.excitations]
                    strengths, amplitudes = zip(*rows, strict=True)
                    delta = tpa._signed_error(r.tensor[0, 1:], amplitudes)
                    values = [_author_strength(f, w, w-e)
                              for f, e in zip(r.tensor[0, 1:], adc.E, strict=True)]
                    strength = _max(values-np.array(strengths))
                    assert delta < 1.e-7 and strength < 1.e-7, (delta, strength)
                    yield dict(name='respondo', version=respondo.__version__,
                               adcc=adcc.__version__, gpu=gpu, frequency=w, gamma=g,
                               rwa=rwa, folded=folded, error=delta, strength=strength)


def hydrogen(basis, gpu=False):
    """Fixed-nuclei H2 cross sections at the measured wavelengths of Table 1."""
    mf = radc_cvs.reference(ap.H2, basis)
    nm = np.array([355., 532.])
    x = constants.h*constants.c/(nm*1.e-9*constants.e)
    r = light.rayleigh(mf, x, gamma_ev=0., gpu=gpu, block_size=16, batch_size=2)
    p = np.eye(3)[0]
    lines = r.lines(polarization=(p, p), orientational_average=True)
    bohr = constants.physical_constants['Bohr radius'][0]
    values = lines['cross_section'][:, 0]*bohr**2
    # For a linear molecule (oriented on z in the SCF), the parallel
    # analyzer measures the average of |a_perp + cos(theta)^2 * delta|^2.
    az = r.tensor[:, 0, 2, 2]
    ax = r.tensor[:, 0, 0, 0]
    strength = abs((2.*ax+az)/3.)**2 + 4./45.*abs(az-ax)**2
    expected = (2.*np.pi*bohr/(nm*1.e-9))**4*strength*bohr**2
    assert_allclose(values, expected, rtol=1.e-7, atol=0.)
    observed = np.array([7.21, 1.333])*1.e-32
    return dict(name='H2', basis=basis, gpu=gpu, dimension=r.metadata['dimension'],
                wavelength_nm=nm.tolist(), incident_ev=x.tolist(), parallel_m2_sr=values.tolist(),
                measured=observed.tolist(), uncertainty=[.11e-32, .017e-32],
                percent=(100.*(values/observed-1.)).tolist(), residual=_max(r.residual))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--archive')
    g.add_argument('--respondo', action='store_true')
    g.add_argument('--hydrogen', action='store_true')
    args = p.parse_args()
    if args.respondo:
        for row in author(args.gpu):
            print(json.dumps(row))
    elif args.archive:
        print(json.dumps(archive(args.archive, args.gpu)))
    elif args.hydrogen:
        for basis in ('aug-cc-pvdz', 'aug-cc-pvtz', 'aug-cc-pvqz'):
            print(json.dumps(hydrogen(basis, args.gpu)))
    else:
        for name in tpa.CASES:
            for fit in (False, True):
                print(json.dumps(determinants(name, fit, args.gpu)))


if __name__ == '__main__':
    main()
