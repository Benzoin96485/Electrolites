"""Independent ADC(2) two-photon checks. See docs/M3_ADC_TWO_PHOTON.md.

python -m benchmarks.adc_two_photon --determinants
python -m benchmarks.adc_two_photon --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_two_photon --respondo
python -m benchmarks.adc_two_photon --augmented
"""
import argparse
from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

from electrolites import adc_ee, adc_two_photon as tp
from . import adc_df, adc_polarizability as ap, radc_cvs, uadc_xas

CASES = {'water': 5, 'lih': 3, 'h2': 2, 'frozen': 4}
COLOURS = ((.5, 0.), (.31, .014))


def _max(x):
    return float(np.max(np.abs(x)))


def _columns(mf, frozen, nf, fit):
    """Spin-adapt all singles and doubles and apply one-body operators explicitly."""
    o = mf.mol.nelec[0]
    occ = tuple(i for i in range(o) if i not in frozen)
    n = len(occ)*(len(mf.mo_occ)-len(frozen)-len(occ))
    dim = n+n*(n+1)//2
    pairs = [(f, k) for f in range(nf) for k in range(dim) if k != f]
    d = uadc_xas.determinants(
        mf.to_uhf(), (occ, occ), nroots=None, frozen=(frozen, frozen),
        correlate_core=True, include_double_core=True, spin_basis=radc_cvs._highest_weight,
        ao_eri=adc_df.ao_fit(mf.mol) if fit else None, state_pairs=pairs)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    moments = np.empty((nf, dim, 3))
    moments[tuple(np.array(pairs).T)] = -np.einsum('snij,xij->nx', d.state_pairs, r)
    # The intermediate state equal to the final state contributes its
    # difference dipole in the ground-subtracted representation.
    f = np.arange(nf)
    moments[f, f] = -np.einsum('snij,xij->nx', d.isr_diagonal[:, :nf], r)
    return d.energy, d.mu, moments


def ordered(energy, ground, excited, fraction, damping):
    """Both time orderings, explicitly summing every intermediate state."""
    def part(weight):
        denominator = energy[None, :]-weight*energy[:len(excited), None]-1j*damping
        return np.einsum('ka,fkb,fk->fab', ground, excited, 1./denominator)
    return part(fraction), part(1.-fraction).swapaxes(1, 2)


def _distance(first, second, actual):
    """Compare the joint complex amplitudes up to each real eigenspace rotation."""
    ref = np.stack((first, second), axis=1).reshape(-1, 18)
    got = np.stack((actual.first, actual.second), axis=1).reshape(-1, 18)
    gram = tensor = 0.
    for group in actual.groups:
        a, b = ref[list(group)], got[list(group)]
        q, _, v = np.linalg.svd((a @ b.conj().T).real)
        tensor = max(tensor, _max(a-q @ v @ b))
        gram = max(gram, _max(a.conj().T @ a-b.conj().T @ b)/(1.+_max(a.conj().T @ a)))
    return tensor, gram


def determinants(name, fit=False, gpu=False):
    """Compare a short final window to the complete determinant sum."""
    mf, frozen = ap.molecule(name)
    nf = CASES[name]
    levels = _columns(mf, frozen, nf, fit)
    adc = adc_ee.solve(mf, nf, frozen=frozen, auxbasis=adc_df.RI if fit else None, gpu=gpu)
    assert_allclose(adc.E, levels[0][:nf], atol=2.e-10, rtol=0.)
    tensor = gram = residual = 0.
    for fraction, damping in COLOURS:
        r = tp.analyze(adc, fraction=fraction, damping=damping, origin=[.7, -.45, 1.2],
                       block_size=1, batch_size=3)
        a, b = _distance(*ordered(*levels, fraction, damping), r)
        tensor, gram = max(tensor, a), max(gram, b)
        residual = max(residual, _max(r.residual), _max(r.final_residual))
    assert tensor < 1.e-7 and gram < 1.e-8 and residual < 1.e-8, (tensor, gram, residual)
    return dict(name=name, gpu=gpu, fit=fit, final=nf, intermediate=len(levels[0]),
                tensor=tensor, relative_gram=gram, residual=residual)


def _water(adcc):
    """Exactly the SCF call in respondo/testdata/dump_full_diagonalization.py."""
    from respondo.testdata.static_data import xyz
    return adcc.backends.run_hf('pyscf', xyz=xyz['h2o'], basis='sto3g')


def _signed_error(actual, reference):
    return max(min(_max(a-b), _max(a+b)) for a, b in zip(actual, reference, strict=True))


def archive(path, gpu=False):
    """The authors' complete 65-state water archive and SOS evaluator."""
    import zarr
    adcc, respondo = ap.author_modules()
    from respondo.sos import sos_tpa_matrix_resonant
    source = zarr.open_group(path, mode='r')
    exci = source['excitation']
    assert exci.attrs['kind'] == 'singlet' and exci.attrs['property_method'] == 'adc2'
    keys = ('excitation_energy', 'excitation_energy_uncorrected',
            'transition_dipole_moment', 'transition_dipole_moment_s2s')
    state = SimpleNamespace(**{k: exci[k][:] for k in keys})
    mf = _water(adcc)
    assert abs(mf.e_tot-source['reference_state/energy_scf'][()]) < 1.e-11
    energies = state.excitation_energy_uncorrected
    assert len(energies) == 65
    adc = adc_ee.solve(mf, len(energies), gpu=gpu)
    error = _max(energies-adc.E)
    assert error < 1.e-9, error
    raw = np.stack([sos_tpa_matrix_resonant(state, f) for f in range(len(energies))])
    r = tp.analyze(adc)
    delta = _signed_error(r.tensor, raw)
    assert delta < 1.e-6, delta
    levels = energies, state.transition_dipole_moment, state.transition_dipole_moment_s2s.transpose(1, 0, 2)
    pair = tp.analyze(adc, fraction=.31, damping=.014)
    mixed, gram = _distance(*ordered(*levels, .31, .014), pair)
    assert mixed < 1.e-6 and gram < 1.e-6, (mixed, gram)
    return dict(name='h2o_sto3g_adc2', gpu=gpu, final=len(energies), scf=mf.e_tot, energy=error,
                tensor=delta, two_colour=mixed, relative_gram=gram, respondo=respondo.__version__,
                first_five=r.parallel[:5].tolist())


def _augmented():
    """An independently optimized MP2/6-31G* geometry, no frozen orbitals."""
    x, z = 1.4423173579990758, 1.1268654692037816
    xyz = [('O', (0., 0., 0.)), ('H', (x, 0., z)), ('H', (-x, 0., z))]
    mol = gto.M(atom=xyz, basis='aug-cc-pvdz', unit='Bohr', verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)


def author(augmented=False, gpu=False):
    """Gator's original resonant transition tensor and powder strength."""
    adcc, respondo = ap.author_modules()
    if augmented:
        mf, nf = _augmented(), 6
        state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=nf,
                             conv_tol=2.e-9, output=None)
    else:
        mf, nf = _water(adcc), 5
        state = adcc.run_adc(mf, method='adc2', n_singlets=nf, conv_tol=1.e-10, output=None)
    r = tp.analyze(adc_ee.solve(mf, nf, gpu=gpu))
    errors = dict(energy=_max(r.energy-state.excitation_energy_uncorrected))
    assert errors['energy'] < 1.e-9
    cls = type(state.matrix.reference_state.operators)
    getter = cls.electric_dipole.fget
    # adcc 0.17 returns a tuple. The authors' original routine tests
    # isinstance(ops, list) to distinguish a sequence from one operator.
    with patch.object(cls, 'electric_dipole', property(lambda op: list(getter(op)))):
        for folded in ((True,) if augmented else (False, True)):
            rows = [respondo.tpa_resonant(e, conv_tol=1.e-10 if augmented else 1.e-11,
                                          callback=lambda *a, **k: None, fold_doubles=folded)
                    for e in state.excitations]
            delta, tensor = zip(*rows, strict=True)
            key = 'folded' if folded else 'full'
            errors[key+'_tensor'] = _signed_error(r.tensor, tensor)
            errors[key+'_strength'] = _max(r.parallel-delta)
    assert max(errors.values()) < (1.e-5 if augmented else 1.e-8), errors
    return dict(name='water', basis=mf.mol.basis, gpu=gpu, scf=mf.e_tot, final=nf,
                adcc=adcc.__version__, respondo=respondo.__version__,
                parallel=r.parallel.tolist(), **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for key in ('determinants', 'respondo', 'augmented'):
        modes.add_argument('--'+key, action='store_true')
    modes.add_argument('--archive', metavar='ZARR_PATH')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.determinants:
        rows = (determinants(name, fit, args.gpu) for name, fit in product(CASES, (False, True)))
    elif args.archive:
        rows = [archive(args.archive, args.gpu)]
    else:
        rows = [author(args.augmented, args.gpu)]
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
