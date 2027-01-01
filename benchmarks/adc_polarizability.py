"""Independent controls for electric-dipole EE-ADC(2) response and C6.

python -m benchmarks.adc_polarizability --determinants [--gpu]
python -m benchmarks.adc_polarizability --dispersion [--gpu]
python -m benchmarks.adc_polarizability --table [--gpu]
python -m benchmarks.adc_polarizability --respondo [--gpu]
"""
import argparse
from copy import copy
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from scipy import constants

from electrolites import adc_polarizability as ap
from . import adc_df, radc_cvs

# Author files and coordinate axes are identified in M3_ADC_POLARIZABILITY.md.
WATER = 'O 0 0 0; H 0 0 1.795239827225189; H 1.693194615993441 0 -0.599043184453037'
H2CO = ('C 0 0 .5325493576; H .93437 0 1.1138904967; '
        'H -.93437 0 1.1138904967; O 0 0 -.6778846424')
H2 = 'H 0 0 0; H 0 0 .742'
LIH = 'Li 0 0 0; H 0 0 1.6'
TABLE = np.array([17.9368, 12.8822, 24.8984])


def _max(delta):
    return float(np.max(np.abs(delta)))


def molecule(name):
    if name == 'water':
        mf = scf.RHF(gto.M(atom=WATER, unit='Bohr', basis='sto-3g', verbose=0))
        return mf.run(conv_tol=1.e-13), ()
    if name == 'formaldehyde':
        return radc_cvs.reference(H2CO, 'aug-cc-pvdz'), ()
    if name == 'frozen':
        return radc_cvs.reference(), (0, 6)
    if name == 'h2':
        return radc_cvs.reference(H2), ()
    if name == 'lih':
        return radc_cvs.reference(LIH), ()
    raise ValueError(name)


def determinant_states(mf, frozen, fit):
    """Full singlet determinant basis with a separately constructed AO fit."""
    occupied = tuple(i for i in range(mf.mol.nelec[0]) if i not in frozen)
    data = radc_cvs.independent(mf, 'ee', occupied, frozen, correlate_core=True,
                                include_double_core=True,
                                eri=adc_df.ao_fit(mf.mol) if fit else None)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    return data.energy, np.einsum('nqp,xpq->nx', data.x, r)


def sos(states, freq):
    """Explicit sum over both time orderings of every intermediate state."""
    w, mu = states
    residue = np.einsum('na,nb->nab', mu, mu)
    positive = np.array([np.einsum('n,nab->ab', 1./(w-z), residue) for z in freq])
    negative = np.array([np.einsum('n,nba->ab', 1./(w+z), residue) for z in freq])
    return positive, negative


def determinants(name, fit, gpu=False):
    mf, frozen = molecule(name)
    states = determinant_states(mf, frozen, fit)
    w, moment = states
    first = w[np.argmax(np.linalg.norm(moment, axis=1) > 1.e-4)]
    freq = np.array([0., .072, .8j, .127+.014j, -.127+.014j, first+.001j])
    r = ap.run(mf, freq, frozen=frozen, auxbasis=adc_df.RI if fit else None,
               gpu=gpu, origin=[.73, -.54, 1.23], block_size=1, batch_size=3)
    assert len(w) == r.metadata['dimension']
    plus, minus = sos(states, freq)
    errors = dict(positive=_max(plus-r.positive), negative=_max(minus-r.negative),
                  tensor=_max(plus+minus-r.tensor), residual=_max(r.residual))
    assert max(errors.values()) < 2.e-7, errors
    return dict(name=name, fit=fit, gpu=gpu, dimension=len(w), frequencies=len(freq), **errors)


def pair_sum(a, b):
    """Exact imaginary-axis integral by partial fractions."""
    wa, da = a
    wb, db = b
    q = (da*da).sum(axis=1)[:, None]*(db*db).sum(axis=1)
    return 2./3.*np.sum(q/(wa[:, None]+wb))


def dispersion(first, second, fit=False, gpu=False):
    mf, frozen = molecule(first)
    partner, spectators = molecule(second) if second else (None, None)
    a = determinant_states(mf, frozen, fit)
    b = determinant_states(partner, spectators, False) if second else a
    expected = float(pair_sum(a, b))
    error = []
    for npoints in (12, 48):
        value = ap.c6(mf, partner, npoints=npoints, frozen=frozen, partner_frozen=spectators,
                      auxbasis=adc_df.RI if fit else None, gpu=gpu)
        error.append(abs(value.coefficient-expected))
    assert error[-1] < 1.e-8, error
    return dict(first=first, second=second, fit=fit, gpu=gpu, exact=expected,
                result=value.coefficient, err12=error[0], err48=error[-1])


def table(gpu=False):
    """Scheurer et al. ground-state ADC(2) data, raw Cartesian components."""
    mf, _ = molecule('formaldehyde')
    assert abs(mf.e_tot+113.88485256) < 5.e-9 and mf.mol.nao == 64
    r = ap.run(mf, gpu=gpu, block_size=24)
    diag = r.tensor[0].real.diagonal()
    assert_allclose(r.tensor[0], np.diag(TABLE), atol=5.e-5, rtol=0.)
    frozen = ap.run(mf, frozen=2, gpu=gpu, block_size=24)
    other = frozen.tensor[0].real.diagonal()
    assert _max(other-TABLE) > .01
    return dict(name='formaldehyde', gpu=gpu, scf=mf.e_tot, dimension=r.metadata['dimension'],
                singles=r.metadata['singles'], result=diag.tolist(), table=TABLE.tolist(),
                difference=_max(diag-TABLE), frozen=other.tolist(), residual=_max(r.residual))


def author_modules():
    """Use Gator's response package, with a temporary adcc 0.17 import alias."""
    import importlib
    from unittest.mock import patch
    import adcc
    adcc.set_n_threads(1)
    op = importlib.import_module('adcc.OneParticleOperator')
    if not hasattr(op, 'product_trace'):
        from adcc.NParticleOperator import product_trace
        with patch.object(op, 'product_trace', product_trace, create=True):
            import respondo
    else:
        import respondo
    if not hasattr(respondo, 'complex_polarizability'):
        raise ImportError('use gator-program/respondo, see docs/M3_ADC_POLARIZABILITY.md')
    return adcc, respondo


def author_matrix(mf, adcc):
    # Keep the converged orbitals. adcc uses this value as an import
    # tolerance for symmetry after the AO to MO transformation.
    reference = copy(mf)
    reference.conv_tol = 1.e-10
    return adcc.AdcMatrix('adc2', adcc.ReferenceState(reference))


def author(name, *, gpu=False):
    adcc, respondo = author_modules()
    mf, _ = molecule(name)
    matrix = author_matrix(mf, adcc)
    kw = dict(conv_tol=1.e-10, callback=lambda *args, **kwargs: None, fold_doubles=True)
    static = respondo.static_polarizability(matrix, **kw)
    errors = dict(static=_max(ap.run(mf, gpu=gpu).tensor[0]-static))
    if name == 'water':
        real = respondo.real_polarizability(matrix, omega=.0428, **kw)
        errors['real'] = _max(ap.run(mf, .0428, gpu=gpu).tensor[0]-real)
        kw['solver'] = 'cpp'
        freq = np.array([.59, .60, .61])+.001j
        tensor = np.array([respondo.complex_polarizability(
            matrix, omega=float(z.real), gamma=float(z.imag), **kw) for z in freq])
        r = ap.run(mf, freq, gpu=gpu)
        errors['damped'] = _max(r.tensor-tensor)
        # The author's reference uses c=137 in atomic units.
        raw = respondo.one_photon_absorption_cross_section(tensor, freq.real)
        errors['cross_section'] = _max(r.cross_section()/(137*constants.alpha)-raw)
        # Pass Python scalar damping to the authors' complex solver.
        # This avoids NumPy scalar dispatch to libadcc.Tensor.
        x, weights = np.polynomial.legendre.leggauss(12)
        alpha = [respondo.complex_polarizability(matrix, gamma=float(t), **kw)
                 for t in .3*(1.-x)/(1.+x)]
        iso = np.trace(np.array(alpha).real, axis1=1, axis2=2)/3.
        ref = 3/np.pi * np.dot(weights*.6/(1.+x)**2, iso**2)
        errors['c6'] = abs(ap.c6(mf, gpu=gpu, npoints=12).coefficient-ref)
    assert max(errors.values()) < 1.e-6, errors
    return dict(name=name, gpu=gpu, adcc=adcc.__version__, respondo=respondo.__version__, **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for key in ('determinants', 'dispersion', 'table', 'respondo'):
        modes.add_argument('--'+key, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.determinants:
        grid = product(('water', 'lih', 'h2', 'frozen'), (False, True))
        rows = (determinants(name, fit, args.gpu) for name, fit in grid)
    elif args.dispersion:
        grid = product([('water', None), ('water', 'lih'), ('frozen', 'h2')], (False, True))
        rows = (dispersion(*pair, fit=fit, gpu=args.gpu) for pair, fit in grid)
    elif args.table:
        rows = [table(args.gpu)]
    else:
        rows = (author(name, gpu=args.gpu) for name in ('water', 'formaldehyde'))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
