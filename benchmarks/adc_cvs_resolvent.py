"""Full CVS propagator checks and fixed-frequency truncation studies.

python -m benchmarks.adc_cvs_resolvent [--gpu] [--adcc | --window]
"""
import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_cvs_resolvent, adc_ee, adc_rixs
from .adc_core_valence import adcc_states
from .adc_ops import reference as peroxide
from .adc_soc import _error, _fit, determinants
from .radc_triplet import reference


def _tensor_error(actual, expected):
    """One real sign per final state for every frequency and Cartesian pair."""
    signs = np.sign(np.einsum('ifxy,ifxy->f', actual.conj(), expected).real)
    signs[signs == 0.] = 1.
    signs[0] = 1.  # No elastic sign freedom.
    delta = actual*signs[None, :, None, None]-expected
    scale = abs(expected).max(axis=(0, 2, 3))
    relative = abs(delta).max(axis=(0, 2, 3))/np.maximum(scale, 1.e-7)
    if not relative.max() < 1.e-7:
        raise AssertionError(f'complex tensor relative errors by final state {relative}')
    return dict(elastic=float(relative[0]), inelastic=float(relative[1:].max()))


def occupation(mf, frozen, core, both, fit, gpu, nvalence=2):
    """Complete physical singlet spectrum on independent occupation bit strings."""
    no = mf.mol.nelec[0]
    v = len(mf.mo_occ)-no-sum(i >= no for i in frozen)
    nval = no-len(core)-sum(i < no for i in frozen)
    singles = len(core)*v
    nc = singles*(1+nval*v)+(singles*(singles+1)//2 if both else 0)
    e, d = determinants(mf, frozen, nc, 0, _fit(mf.mol, fit), core_orbitals=core,
                        include_double_core=both, valence_roots=(nvalence, 0))
    c = mf.mo_coeff[:, [i for i in range(len(mf.mo_occ)) if i not in frozen]]
    r = c.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ c
    first = 1+nvalence
    vertices = np.einsum('xpq,fcqp->fcx', r, d[:first, first:, 0, 0]+d[:first, first:, 1, 1])
    poles = e[first:]
    # Include a two-hole diagonal pole, the highest excitation, and
    # both sides of the first pole. The positive width keeps all finite.
    other = next(i for i in range(no) if i not in core and i not in frozen)
    virtual = next(i for i in range(no, len(mf.mo_occ)) if i not in frozen)
    double = 2*mf.mo_energy[virtual]-mf.mo_energy[core[0]]-mf.mo_energy[other]
    x = np.r_[poles[0]+np.array([-.02, 0., .02]), double, poles[-1]]*HARTREE2EV
    width = .32
    z = (x+.5j*width)/HARTREE2EV
    result = adc_cvs_resolvent.run(mf, x, gamma_ev=width, core_orbitals=core, frozen=frozen,
                                    gpu=gpu, nvalence=nvalence, include_double_core=both,
                                    auxbasis='cc-pvdz-ri' if fit else None, block_size=1)
    if result.metadata['dimension'] != nc:
        raise AssertionError('wrong physical dimension')
    y = vertices[0][None]/(poles-z[:, None])[:, :, None]
    tensor = np.einsum('fcy,icx->ifyx', vertices, y)
    errors = _tensor_error(result.tensor, tensor)
    errors['loss_ev'] = _error(result.final_ev, e[:first]*HARTREE2EV, 1.e-8)
    rhs = np.einsum('icy,icx->iyx', y.conj(), y)*z.imag[:, None, None]
    errors['causality'] = _error(result.tensor[:, 0].imag, rhs.real, 1.e-8)
    lor = .5*width/np.pi/((x[:, None]-poles*HARTREE2EV)**2+(.5*width)**2)
    expected = lor @ (2./3.*poles*(vertices[0]**2).sum(axis=1))
    errors['xas'] = _error(result.xas(), expected, 1.e-9)
    p = np.array([1., 1j, 2.])/np.sqrt(6.)
    projected = lor @ (2.*poles*abs(vertices[0] @ p)**2)
    errors['xas_polarized'] = _error(result.xas(p), projected, 1.e-9)
    return dict(source='determinants', gpu=gpu, core=core, frozen=frozen, fit=fit, nvalence=nvalence,
                both=both, dimension=nc, residual=float(result.residual.max()), errors=errors)


def controls(gpu):
    mf = reference()
    # The interleaved (1, 3) holes leave only the first valence state
    # below the intermediate spectrum.
    for frozen, core, nvalence in (((), (0,), 2), ((0, 6), (1, 2), 2), ((0, 6), (1, 3), 1)):
        for fit in (False, True):
            for both in (False, True):
                yield occupation(mf, frozen, core, both, fit, gpu, nvalence)


def _adcc_reference(mf, fit):
    """Solve adcc's small full spin-orbital matrix at complex frequencies."""
    import adcc
    from adcc.adc_pp.modified_transition_moments import modified_transition_moments
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    from adcc.backends.pyscf import import_scf
    from adcc.projection import transfer_cvs_to_full

    opts = dict(core_orbitals=(0,), include_double_core=False,
                valence_energy=range(2), core_energy=range(2))
    val, core, valence, _, mp = adcc_states(mf, opts, eri=_fit(mf.mol, fit))
    matrix = core.matrix
    moment = modified_transition_moments('cvs-adc2', core.ground_state)
    basis = [(name, matrix.dense_basis(name)) for name in ('ph', 'pphh')]

    def flat(u):
        return np.array([sum(w*u[b][idx] for idx, w in terms)
                         for b, block in basis for terms in block])

    def expand(coeff):
        # Restore the antisymmetric virtual pairs and verify that all
        # response vectors lie in the physical singlet subspace.
        u = adcc.guess_zero(matrix, spin_change=0, spin_block_symmetrisation='symmetric')
        k = 0
        for name, block in basis:
            data = np.zeros(u[name].shape)
            for terms in block:
                for idx, weight in terms:
                    data[idx] = weight*coeff[k]
                k += 1
            u[name].set_from_ndarray(data, 1.e-9)
        return u

    h = matrix.to_ndarray()
    g = np.column_stack([flat(m) for m in moment])
    _error(h, h.T, 1.e-11)
    _error(h @ g, np.column_stack([flat(matrix @ m) for m in moment]), 1.e-10)
    x = core.excitation_energy[0]*HARTREE2EV+np.array([-.08, .11, 2.5, 22.])
    full = adcc.AdcMatrix('adc2', import_scf(mf))
    r = mf.mol.intor_symmetric('int1e_r', comp=3)

    def emit(u, y):
        dm = state2state_transition_dm('adc2', mp, u, y)
        # adcc uses the electronic dipole (-r) on the incoming leg.
        return -np.einsum('xpq,qp->x', r, sum(a.to_ndarray() for a in dm.to_ao_basis()))

    def tensor(incident=x, final=valence):
        ref = []
        for z in (incident+.2j)/HARTREE2EV:
            y = np.linalg.solve(h-z*np.eye(len(h)), g)
            vectors = [expand(a) for a in np.column_stack((y.real, y.imag)).T]
            ordered = transfer_cvs_to_full(core, full, vector=vectors)
            b = np.array([[emit(u, w) for w in ordered] for u in final])
            ref.append(np.concatenate([(g.T @ y)[None], (b[:, :3]+1j*b[:, 3:]).transpose(0, 2, 1)]))
        return np.asarray(ref)

    return SimpleNamespace(x=x, val=val, core=core, loss=val.excitation_energy*HARTREE2EV,
                           tensor=tensor, size=len(h), version=adcc.__version__)


def _external(mf, fit, gpu):
    ref = _adcc_reference(mf, fit)
    response = adc_cvs_resolvent.run(mf, ref.x, gamma_ev=.4, ncvs=1, nvalence=2, gpu=gpu,
                                      auxbasis='cc-pvdz-ri' if fit else None)
    errors = _tensor_error(response.tensor, ref.tensor())
    errors['loss_ev'] = _error(response.final_ev[1:], ref.loss, 1.e-8)
    return dict(source='adcc', version=ref.version, gpu=gpu, fit=fit, dense_size=ref.size,
                dimension=response.metadata['dimension'], errors=errors)


def external(gpu):
    mf = reference()
    for fit in (False, True):
        yield _external(mf, fit, gpu)


def window(gpu):
    """Repeat adc_rixs.window with the full intermediate space as reference."""
    mf = peroxide(basis='cc-pvdz')
    core = (0, 1)
    v = adc_ee.solve(mf, 6, gpu=gpu, frozen=core)
    c = adc_ee.solve(mf, 6, gpu=gpu, core_orbitals=core)
    poles = np.asarray(c.E)*HARTREE2EV
    x = np.r_[poles[0], .5*(poles[1]+poles[2]), poles[2], poles[4]]
    y = np.linspace(0., 30., 6001)
    width = .4
    start = perf_counter()
    response = adc_cvs_resolvent.analyze(v, core, x, gamma_ev=width)
    seconds = perf_counter()-start
    signal = response.spectrum(y, fwhm_ev=.5)['total']
    reference_area = np.trapezoid(signal, y, axis=1)
    xas = response.xas()
    yield dict(source='peroxide', gpu=gpu, core_count=response.metadata['dimension'],
               singles=response.metadata['singles'], seconds=seconds,
               workspace_mb=response.metadata['workspace_mb'],
               residual=float(response.residual.max()), incident_ev=x.tolist(),
               poles_ev=poles.tolist(), total=reference_area.tolist(), xas=xas.tolist())
    for count in (1, 2, 4, 6):
        data = adc_rixs.analyze(v, c, core_indices=range(count))
        approx = adc_rixs.amplitudes(data, x, gamma_ev=width)['tensor']
        difference = abs(approx-response.tensor[:, 1:]).max(axis=(1, 2, 3))
        peak = abs(response.tensor[:, 1:]).max(axis=(1, 2, 3))
        result = adc_rixs.spectrum(data, x, y, gamma_ev=width, fwhm_ev=.5)
        area = np.trapezoid(result['total'], y, axis=1)
        lines = .5*width/np.pi/((x[:, None]-poles[:count])**2+(.5*width)**2)
        selected = lines @ c.P[:count]
        yield dict(source='peroxide', gpu=gpu, core_count=count, total=area.tolist(),
                   area_error=(area/reference_area-1.).tolist(),
                   tensor_error=(difference/peak).tolist(), xas=selected.tolist(),
                   xas_error=(selected/xas-1.).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--adcc', action='store_true')
    mode.add_argument('--window', action='store_true')
    args = parser.parse_args()
    study = external if args.adcc else window if args.window else controls
    for row in study(args.gpu):
        print(json.dumps(row, allow_nan=False), flush=True)
