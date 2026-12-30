"""Independent spin, operator and energy controls for triplet EE-ADC(2).

python -m benchmarks.radc_triplet water --determinants --adcc --gpu
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import df, gto, scf
from pyscf.adc import uadc_ee

from electrolites import radc_triplet
from .uadc_xas import _excite, determinants, device_results, errors

ATOMS = {
    'water': 'O 0 0 0; H 0 .75 .49; H 0 -.8 .52',
    'hydrogen': 'H 0 0 0; H 0 0 .74',
    'lih': 'Li 0 0 0; H 0 0 1.6',
    'hf': 'H 0 0 0; F 0 0 .917',
    'ammonia': 'N 0 0 0; H .94 0 -.34; H -.47 .8140638796 -.34; H -.47 -.8140638796 -.34',
    'methylene': 'C 0 0 0; H 0 .94 -.56; H 0 -.88 -.60',
    'formaldehyde': 'C 0 0 0; O 0 0 1.212; H 0 .94 -.562; H 0 -.94 -.562',
}


def reference(name='water', basis='sto-3g', *, atom=None):
    mol = gto.M(atom=ATOMS[name] if atom is None else atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    return mf


def _spin_one(orbitals, determinants):
    """S² = S−S+ at M_S=0. Build all raising matrix elements by bit operations."""
    row = {}
    pairs = [(k, orbitals.index((0, j))) for k, (s, j) in enumerate(orbitals) if s]
    for col, det in enumerate(determinants):
        assert 2*sum((det >> b) & 1 for b, _ in pairs) == det.bit_count()
        for b, a in pairs:
            if (det >> b) & 1 and not (det >> a) & 1:
                out, phase = _excite(det, [b], [a])
                row.setdefault(out, np.zeros(len(determinants)))[col] = phase
    plus = np.array(list(row.values()))
    w, v = np.linalg.eigh(plus.T @ plus)
    np.testing.assert_allclose(np.min(abs(w[:, None]-[0., 2., 6.]), axis=1), 0., atol=1.e-11)
    return v[:, abs(w-2.) < 1.e-11]


def independent(mf, frozen=(), nroots=None, eri=None, **kwargs):
    """Full Fock-space determinant control in tiny bases, including double excitations."""
    if isinstance(frozen, int):
        frozen = tuple(range(frozen))
    core = tuple(i for i in np.flatnonzero(mf.mo_occ) if i not in frozen)
    return determinants(mf.to_uhf(), (core, core), nroots=nroots, spin_basis=_spin_one,
                        correlate_core=True, include_double_core=True,
                        frozen=(frozen, frozen), ao_eri=eri, **kwargs)


def result(adc):
    if getattr(adc, 'device', None) == 'gpu':
        return device_results(adc)
    es = adc._adc_es
    dm = np.stack([uadc_ee.make_rdm1_eigenvectors(es, v, v) for v in es.U.T], axis=1)
    dm -= np.array(adc.make_ref_rdm1(with_frozen=False))[:, None]
    td = np.array(es.X).swapaxes(2, 3)

    def ao(x):
        return np.array([c @ part @ c.T for c, part in zip(es.mo_coeff, x)])

    return SimpleNamespace(energy=es.E, transition=ao(td), difference=ao(dm),
                           f=es.P, mp2=adc.e_corr)


def external(mf, nroots, frozen=0, eri=None, *, core=0):
    from .radc_cvs import external_states
    ad = external_states(mf, core, nroots, eri, triplet=True, frozen=frozen)

    def ao(ops):
        return np.array([[a.to_ndarray() for a in op.to_ao_basis()]
                         for op in ops]).swapaxes(0, 1)

    ref = SimpleNamespace(energy=ad.excitation_energy, f=ad.oscillator_strength,
                          transition=ao(ad.transition_dm), difference=ao(ad.state_diffdm))
    # Test the difference-density convention independently, without
    # changing the raw comparison. The subtracted ground MP2 contribution
    # in adcc 0.17.0 carries the weight of the singles component.
    p0 = ad.matrix.intermediates.cvs_p0 if core else ad.ground_state.mp2_diffdm
    corr = np.array([a.to_ndarray() for a in p0.to_ao_basis(ad.reference_state)])
    weight = np.array([np.sum(v.pphh.to_ndarray()**2) for v in ad.excitation_vector])
    ref.doubles_correction = corr[:, None] * weight[None, :, None, None]
    return ref


def benchmark(name='water', basis='sto-3g', frozen=0, nroots=4, gpu=False,
              auxbasis=None, explicit=False, adcc=False):
    mf = reference(name, basis)
    adc = radc_triplet.solve(mf, nroots, frozen=frozen, gpu=gpu, tol_residual=1.e-9,
                             auxbasis=auxbasis)
    actual = result(adc)
    info = dict(name=name, basis=basis, frozen=frozen, nroots=nroots,
                gpu=gpu, auxbasis=auxbasis, energies=adc.E.tolist(),
                mp2=float(adc.e_corr), full_residual=float(max(adc.residual)),
                cancellation=float(abs(actual.transition.sum(axis=0)).max()),
                oscillator=float(abs(adc.P).max()))
    eri = None
    if auxbasis is not None and (explicit or adcc):
        b = df.incore.cholesky_eri(mf.mol, auxbasis=auxbasis, aosym='s1')
        eri = (b.T @ b).reshape((mf.mol.nao,) * 4)
    if explicit:
        info['determinants'] = errors(independent(mf, frozen, nroots, eri), actual)
    if adcc:
        ref = external(mf, nroots, frozen, eri)
        info['external'] = errors(ref, actual)
        info['external_energy'] = ref.energy.tolist()
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=ATOMS)
    p.add_argument('--basis', default='sto-3g')
    p.add_argument('--nroots', type=int, default=4)
    p.add_argument('--frozen', type=int, default=0)
    p.add_argument('--auxbasis')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--determinants', dest='explicit', action='store_true')
    p.add_argument('--adcc', action='store_true')
    print(json.dumps(benchmark(**vars(p.parse_args())), allow_nan=False))
