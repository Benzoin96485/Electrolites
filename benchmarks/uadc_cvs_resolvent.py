"""Independent doublet controls for the full spin-conserving CVS response.

python -m benchmarks.uadc_cvs_resolvent [--gpu] [--adcc | --window]
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf.data.nist import HARTREE2EV

from electrolites import uadc_cvs_resolvent as response
from electrolites import adc_ee, adc_ops, adc_rixs, uadc_count
from .adc_core_valence import adcc_states
from .adc_df import RI, ao_fit
from .adc_soc import _error
from .uadc import reference
from .uadc_xas import determinants, packed_rows

PREFIX = ((0,), (0,))
EMPTY = ((), ())


def _compare(actual, expected):
    """Fix one real phase per inelastic final, shared by all four spin pairs."""
    overlap = (actual.conj()*expected).sum(axis=(0, 2, 3, 4, 5)).real
    phase = np.where(overlap < 0., -1., 1.)
    phase[0] = 1.
    delta = abs(actual*phase[None, :, None, None, None, None]-expected)
    peak = abs(expected).max(axis=(0, 2, 3, 4, 5))
    relative = delta.max(axis=(0, 2, 3, 4, 5))/np.maximum(peak, 1.e-7)
    if not relative.max() < 1.e-7:
        raise AssertionError(f'spin-resolved relative errors per final {relative}')
    return dict(elastic=float(relative[0]), inelastic=float(relative[1:].max()))


def occupancy(mf, frozen, core, both, fit, gpu, nvalence=2):
    """All spin-conserving occupation determinants for both sides of the KHD sum."""
    nc = len(packed_rows(mf, core, frozen, both))
    pairs = [(i, j+nvalence) for i in range(nvalence) for j in range(nc)]
    ref = determinants(mf, core, nc, frozen=frozen, include_double_core=both,
                       ao_eri=ao_fit(mf.mol) if fit else None,
                       state_pairs=pairs, mixed_valence_roots=nvalence)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    absorb = np.einsum('xpq,scqp->scx', r, ref.transition[:, nvalence:])
    emit = np.einsum('xpq,skqp->skx', r, ref.state_pairs).reshape(2, nvalence, nc, 3)
    emit = np.concatenate((absorb[:, None], emit), axis=1)
    poles = ref.energy[nvalence:]
    x = np.r_[poles[0], poles[0]+.01, poles[len(poles)//2], poles[-1]]*HARTREE2EV
    width = .35
    z = (x+.5j*width)/HARTREE2EV
    result = response.run(mf, x, gamma_ev=width, core_orbitals=core, frozen=frozen,
                          include_double_core=both, gpu=gpu, nvalence=nvalence,
                          auxbasis=RI if fit else None, block_size=1)
    assert result.metadata['dimension'] == nc
    y = absorb[None]/(poles-z[:, None])[:, None, :, None]
    expected = np.einsum('pfcy,iqcx->ifpqyx', emit, y)
    errors = _compare(result.spin_tensor, expected)
    errors['loss_ev'] = _error(result.final_ev[1:], ref.energy[:nvalence]*HARTREE2EV, 1.e-8)
    rhs = np.einsum('ipcy,iqcx->ipqyx', y.conj(), y)*z.imag[:, None, None, None, None]
    errors['causality'] = _error(result.spin_tensor[:, 0].imag, rhs.real, 1.e-8)
    lines = .5*width/np.pi/((x[:, None]-poles*HARTREE2EV)**2+(.5*width)**2)
    sticks = 2./3.*np.einsum('pcx,qcx,c->cpq', absorb, absorb, poles)
    errors['spin_xas'] = _error(result.spin_xas(), np.einsum('ic,cpq->ipq', lines, sticks), 1.e-9)
    errors['xas'] = _error(result.xas(), lines @ ref.f[nvalence:], 1.e-9)
    p = np.array([1., 1j, 2.])/np.sqrt(6.)
    signed = 2.*np.einsum('pc,qc,c->cpq', (absorb @ p).conj(), absorb @ p, poles).real
    errors['polarized'] = _error(result.spin_xas(p), np.einsum('ic,cpq->ipq', lines, signed), 1.e-9)
    return dict(source='determinants', gpu=gpu, core=core, frozen=frozen, both=both,
                fit=fit, dimension=nc, residual=float(result.residual.max()), errors=errors)


def controls(gpu):
    mf = reference()
    for core, frozen, nv in ((PREFIX, EMPTY, 2),
                             (((0,), (0, 1)), ((6,), (5,)), 2),
                             (((1, 3), (1,)), ((0, 6), (0, 5, 6)), 1)):
        for fit in (False, True):
            for both in (False, True):
                yield occupancy(mf, frozen, core, both, fit, gpu, nv)


def _adcc_reference(mf, fit):
    """Direct complex solves in adcc's uncompressed-spin CVS representation."""
    import adcc
    from adcc.adc_pp.modified_transition_moments import modified_transition_moments
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    from adcc.backends.pyscf import import_scf
    from adcc.projection import transfer_cvs_to_full

    opts = dict(core_orbitals=PREFIX, include_double_core=False,
                valence_energy=range(2), core_energy=range(2))
    val, core, v, _, mp = adcc_states(mf, opts, eri=ao_fit(mf.mol) if fit else None)
    matrix = core.matrix
    moments = modified_transition_moments('cvs-adc2', core.ground_state)
    basis = [(name, matrix.dense_basis(name)) for name in ('ph', 'pphh')]

    def flat(u):
        return np.array([sum(w*u[name][idx] for idx, w in terms)
                         for name, block in basis for terms in block])

    def expand(coeff):
        u = adcc.guess_zero(matrix, spin_change=0)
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
    raw = np.column_stack([flat(op) for op in moments])
    _error(h, h.T, 1.e-11)
    _error(h @ raw, np.column_stack([flat(matrix @ m) for m in moments]), 1.e-10)
    # Each CVS configuration contains exactly one selected hole. Its
    # spin identifies the incoming dipole in this core-frozen projection.
    ms = matrix.mospaces
    assert list(ms.core_orbitals) == [0, len(mf.mo_occ[0])]
    labels = []
    for name, block in basis:
        axis = list(moments[0][name].subspaces).index('o2')
        for terms in block:
            label, = {idx[axis] for idx, _ in terms}
            labels.append(label)
    g = np.concatenate([raw*(np.array(labels) == p)[:, None] for p in (0, 1)], axis=1)
    x = core.excitation_energy[0]*HARTREE2EV+np.array([-.08, .11, 2.5, 22.])
    full = adcc.AdcMatrix('adc2', import_scf(mf))
    r = mf.mol.intor_symmetric('int1e_r', comp=3)

    def emit(u, y):
        dm = state2state_transition_dm('adc2', mp, u, y)
        return -np.array([np.einsum('xpq,qp->x', r, a.to_ndarray()) for a in dm.to_ao_basis()])

    def tensor(incident=x, final=v):
        expected = []
        for z in (incident+.2j)/HARTREE2EV:
            y = np.linalg.solve(h-z*np.eye(len(h)), g)
            vectors = [expand(a) for a in np.column_stack((y.real, y.imag)).T]
            ordered = transfer_cvs_to_full(core, full, vector=vectors)
            b = np.array([[emit(u, w) for w in ordered] for u in final])
            d = (b[:, :6]+1j*b[:, 6:]).reshape(len(final), 6, 6).transpose(0, 2, 1)
            expected.append(np.concatenate([(g.T @ y)[None], d]))
        return np.array(expected).reshape(len(incident), 1+len(final), 2, 3, 2, 3).swapaxes(3, 4)

    return SimpleNamespace(x=x, val=val, core=core, loss=val.excitation_energy*HARTREE2EV,
                           tensor=tensor, size=len(h), version=adcc.__version__)


def _external(mf, gpu, fit):
    ref = _adcc_reference(mf, fit)
    result = response.run(mf, ref.x, gamma_ev=.4, ncvs=1, nvalence=2, gpu=gpu,
                          auxbasis=RI if fit else None)
    errors = _compare(result.spin_tensor, ref.tensor())
    errors['loss_ev'] = _error(result.final_ev[1:], ref.loss, 1.e-8)
    return dict(source='adcc', version=ref.version, gpu=gpu, fit=fit, dense_size=ref.size,
                dimension=result.metadata['dimension'], errors=errors)


def external(gpu):
    mf = reference()
    for fit in (False, True):
        yield _external(mf, gpu, fit)


def window(gpu):
    """Amidogen nitrogen K edge with six finite poles and the complete propagator."""
    mf = reference(basis='cc-pvdz')
    v = adc_ee.solve(mf, 4, gpu=gpu, frozen=1, auxbasis=RI)
    attempts = []
    for size in (6, 12, 20):
        c = adc_ops.core_states(v, PREFIX, nroots=size)
        report = uadc_count.audit(c, nroots=6)
        attempts.append(dict(size=size, observed=report['observed'].tolist()))
        if report['complete'] and len(report['order']) == 6:
            break
    else:
        raise ArithmeticError(f'incomplete six-pole comparison {attempts}')
    poles = np.asarray(c.E[:6])*HARTREE2EV
    x = np.r_[poles[0], .5*(poles[0]+poles[1]), poles[1], poles[3]]
    y = np.linspace(0., 20., 4001)
    width = .4
    full = response.analyze(v, PREFIX, x, gamma_ev=width)
    areas = np.trapezoid(full.spectrum(y, fwhm_ev=.25)['total'], y, axis=1)
    spin_xas = full.spin_xas()
    yield dict(source='amidogen', gpu=gpu, count=full.metadata['dimension'],
               singles=full.metadata['singles'], reference_s2=float(mf.spin_square()[0]),
               residual=float(full.residual.max()), incident_ev=x.tolist(),
               poles_ev=poles.tolist(), attempts=attempts, loss_ev=full.final_ev[1:].tolist(),
               total=areas.tolist(), xas=full.xas().tolist(), spin_xas=spin_xas.tolist())
    for count in (2, 4, 6):
        data = adc_rixs.analyze(v, c, core_indices=range(count))
        tensor = adc_rixs.amplitudes(data, x, gamma_ev=width)['tensor']
        expected = full.tensor[:, 1:]
        error = abs(tensor-expected).max(axis=(1, 2, 3))/abs(expected).max(axis=(1, 2, 3))
        profile = adc_rixs.spectrum(data, x, y, gamma_ev=width, fwhm_ev=.25)
        area = np.trapezoid(profile['total'], y, axis=1)
        yield dict(source='amidogen', gpu=gpu, count=count, total=area.tolist(),
                   area_error=(area/areas-1.).tolist(), tensor_error=error.tolist())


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
