"""Check the spin-resolved UADC RIXS map with both electronic spaces complete.

python -m benchmarks.uadc_rixs_final_resolvent [--gpu] [--adcc | --window]
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from electrolites import adc_ee, uadc_count, uadc_cvs_resolvent
from electrolites import uadc_rixs_final_resolvent as response
from .adc_core_valence import adcc_embed
from .adc_df import RI, ao_fit
from .adc_rixs_final_resolvent import _error
from .uadc import reference
from .uadc_cvs_resolvent import EMPTY, PREFIX, _adcc_reference
from .uadc_xas import determinants, packed_rows


def _adcc_valence(mf, ref):
    """Select the complete spin-conserving adcc subspace by native orbital labels."""
    import adcc

    matrix = ref.val.matrix
    h = matrix.to_ndarray()
    pad, c, _ = adcc_embed(mf, ref.val, ref.core)
    u = adcc.guess_zero(matrix, spin_change=0)
    take, vectors = [], []
    for name in ('ph', 'pphh'):
        spaces = list(u[name].subspaces)
        ns = [matrix.mospaces.n_orbs_alpha(space) for space in spaces]
        signs = [1 if space == 'o1' else -1 for space in spaces]
        for terms in matrix.dense_basis(name):
            delta, = {sum(s for i, n, s in zip(idx, ns, signs, strict=True) if i >= n)
                      for idx, _ in terms}
            take.append(delta == 0)
            if delta != 0:
                continue
            row = np.zeros(u[name].shape)
            for idx, weight in terms:
                row[idx] = weight
            u[name].set_from_ndarray(row, 1.e-10)
            vectors.append(adcc.AmplitudeVector(ph=pad(c[0].ph, u.ph),
                                                pphh=pad(c[0].pphh, u.pphh)))
        u[name].set_from_ndarray(np.zeros(u[name].shape), 1.e-10)
    ids = np.asarray(take)
    np.testing.assert_allclose(h[ids][:, ~ids], 0., atol=1.e-12)
    sub = h[ids][:, ids]
    np.testing.assert_allclose(sub, sub.T, atol=1.e-11)
    np.testing.assert_allclose(np.linalg.eigvalsh(sub)[:2]*HARTREE2EV, ref.loss, atol=1.e-7, rtol=0.)
    return sub, vectors, len(h)


def external(gpu):
    """Native ordered UHF transition operators and the full final vector norm."""
    mf = reference()
    for fit in (False, True):
        ref = _adcc_reference(mf, fit)
        h, vectors, size = _adcc_valence(mf, ref)
        x = ref.x[:1]
        tensor = ref.tensor(x, vectors)
        f = tensor[0, 1:].reshape(len(h), 36)
        loss = np.r_[ref.loss, 10., 20., 40., 80.]
        width = .32
        y = np.stack([np.linalg.solve(h-w*np.eye(len(h)), f)
                      for w in (loss+.5j*width)/HARTREE2EV])
        density = (.5*width/np.pi/HARTREE2EV**2)*(y.conj().transpose(0, 2, 1) @ y)
        result = response.run(mf, x, loss, ncvs=1, gpu=gpu, auxbasis=RI if fit else None,
                              gamma_ev=.4, fwhm_ev=width)
        if result.metadata['final_dimension'] != len(h):
            raise AssertionError('wrong spin-conserving dimension')
        errors = dict(elastic=_error(result.spin_elastic_tensor, tensor[:, 0]),
                      moment0=_error(result.spin_zeroth_moment[0], f.conj().T @ f),
                      moment1=_error(result.spin_first_moment_ev[0], HARTREE2EV*f.conj().T @ h @ f),
                      density=_error(result.spin_density[0], density))
        yield dict(source='adcc', version=ref.version, gpu=gpu, fit=fit, core_size=ref.size,
                   valence_size=size, final_dimension=len(h), loss_ev=loss.tolist(), errors=errors)


def occupation(mf, core, frozen, both, fit, gpu):
    """Full two-sector diagonalization on explicitly excited spin occupations."""
    nc = len(packed_rows(mf, core, frozen, both))
    excluded = tuple(a+b for a, b in zip(core, frozen))
    active = tuple(tuple(i for i in range(n) if i not in omit)
                   for n, omit in zip(mf.nelec, excluded))
    nf = len(packed_rows(mf, active, excluded, True))
    pairs = [(i, j+nf) for i in range(nf) for j in range(nc)]
    ref = determinants(mf, core, nc, frozen=frozen, include_double_core=both,
                       ao_eri=ao_fit(mf.mol) if fit else None,
                       state_pairs=pairs, mixed_valence_roots=nf)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    absorb = np.einsum('xpq,scqp->scx', r, ref.transition[:, nf:])
    emit = np.einsum('xpq,skqp->skx', r, ref.state_pairs).reshape(2, nf, nc, 3)
    emit = np.concatenate((absorb[:, None], emit), axis=1)
    poles = ref.energy[nf:]
    final = np.r_[0., ref.energy[:nf]]*HARTREE2EV
    x = np.r_[poles[0], poles[0]+.01, poles[nc//2], poles[-1]]*HARTREE2EV
    loss = np.r_[final, .5*(final[0]+final[1]), x.max()+1.]
    gamma, width = .35, .27
    result = response.run(mf, x, loss, gamma_ev=gamma, fwhm_ev=width, core_orbitals=core,
                          frozen=frozen, include_double_core=both, gpu=gpu,
                          auxbasis=RI if fit else None, block_size=1, incident_block_size=3)
    if (result.metadata['core_dimension'], result.metadata['final_dimension']) != (nc, nf):
        raise AssertionError('wrong projected dimensions')
    z = (x+.5j*gamma)/HARTREE2EV
    y = absorb[None]/(poles-z[:, None])[:, None, :, None]
    tensor = np.einsum('pfcy,iqcx->ifpqyx', emit, y)
    a = tensor[:, 1:].reshape(len(x), nf, 36)
    residues = a.conj()[..., :, None]*a[..., None, :]
    lor = (.5*width/np.pi)/((loss[:, None]-final)**2+(.5*width)**2)
    density = np.einsum('jf,ifab->ijab', lor[:, 1:], residues, optimize=True)
    m1 = np.einsum('f,ifab->iab', final[1:], residues)
    pol = np.array([[1., 1j, 2.], [2j, 1., -1.]])/np.sqrt(6.)
    projected = (pol[1].conj() @ tensor @ pol[0]).reshape(len(x), nf+1, 4)
    phase = (ALPHA/HARTREE2EV)**4*x[:, None]*np.maximum(x[:, None]-loss, 0.)**3
    spin = phase[..., None, None]*np.einsum('jf,ifp,ifq->ijpq', lor, projected.conj(), projected)
    out = result.spin_spectrum(elastic=True, polarization=pol)
    total = (8*np.pi/9)*phase*((abs(tensor[:, 1:].sum(axis=(2, 3)))**2).sum(axis=(2, 3))
                                 @ lor[:, 1:].T)
    errors = dict(elastic=_error(result.spin_elastic_tensor, tensor[:, 0]),
                  density=_error(result.spin_density, density),
                  moment0=_error(result.spin_zeroth_moment, residues.sum(axis=1)),
                  moment1=_error(result.spin_first_moment_ev, m1),
                  total=_error(result.spectrum()['total'], total),
                  spin=_error(out['spin'], spin),
                  polarized=_error(out['total'], spin.sum(axis=(2, 3)).real))
    return dict(source='determinants', core=core, frozen=frozen, both=both, fit=fit, gpu=gpu,
                core_dimension=nc, final_dimension=nf, overlapping=bool(final[-1] >= poles[0]*HARTREE2EV),
                residual=float(max(result.core_residual.max(), result.final_residual.max())),
                errors=errors)


def controls(gpu):
    mf = reference()
    for core, frozen in ((PREFIX, EMPTY),
                         (((0,), (0, 1)), ((6,), (5,))),
                         (((1, 3), (1,)), ((0, 6), (0, 5, 6)))):
        for fit in (False, True):
            for both in (False, True):
                yield occupation(mf, core, frozen, both, fit, gpu)


def window(gpu):
    """Amidogen at fixed N-edge incident energies from the core window study."""
    mf = reference(basis='cc-pvdz')
    v = adc_ee.solve(mf, 4, gpu=gpu, frozen=1, auxbasis=RI)
    ranks = uadc_count.audit(v, nroots=4)
    if (not ranks['complete'] or not np.array_equal(ranks['order'], np.arange(4))
            or len(ranks['observed']) != 4):
        raise AssertionError(f'incomplete four-state window {ranks["observed"]}')
    x = np.array([397.7327509, 402.1960092, 406.6592674, 408.2729033])
    loss = np.sort(np.r_[np.asarray(v.E[:4])*HARTREE2EV, 3., 5., 10., 12., 15., 20., 25.])
    gamma, width = .4, .25
    start = perf_counter()
    full = response.run(mf, x, loss, ncvs=1, gamma_ev=gamma, fwhm_ev=width,
                        auxbasis=RI, gpu=gpu, incident_block_size=4)
    seconds = perf_counter()-start
    info = full.metadata
    m0 = np.trace(full.zeroth_moment, axis1=1, axis2=2).real
    m1 = np.trace(full.first_moment_ev, axis1=1, axis2=2).real
    incoherent = np.trace(full.spin_zeroth_moment, axis1=1, axis2=2).real
    spec = full.spin_spectrum()
    signal = spec['total']
    np.testing.assert_allclose(signal, spec['spin'].real.sum(axis=(2, 3)), atol=1.e-14, rtol=1.e-9)
    yield dict(source='amidogen', gpu=gpu, count=info['final_dimension'],
               core_count=info['core_dimension'], core_singles=info['core_singles'],
               final_singles=info['final_singles'], sizes=info['final_sizes'],
               reference_s2=float(mf.spin_square()[0]), seconds=seconds,
               workspace_mb=info['workspace_mb'], core_residual=float(full.core_residual.max()),
               final_residual=float(full.final_residual.max()), ranks=ranks['observed'].tolist(),
               incident_ev=x.tolist(), loss_ev=loss.tolist(), total=signal.tolist(),
               moment0=m0.tolist(), mean_loss_ev=(m1/m0).tolist(), xas=full.xas().tolist(),
               incoherent_error=(incoherent/m0-1.).tolist(),
               spectral_error=(spec['diagonal']/signal-1.).tolist())
    prev = np.zeros_like(signal)
    for k in (1, 2, 4):
        cut = uadc_cvs_resolvent.analyze(v, PREFIX, x, gamma_ev=gamma, valence_indices=range(k))
        approx = cut.spectrum(loss, fwhm_ev=width)['total']
        fraction = (abs(cut.tensor[:, 1:])**2).sum(axis=(1, 2, 3))/m0
        if (np.any(approx < prev-1.e-12*signal) or np.any(approx > signal*(1.+1.e-7))
                or np.any(fraction > 1.+1.e-8)):
            raise AssertionError('partial sums violate positivity or closure')
        _error(cut.spin_tensor[:, 0], full.spin_elastic_tensor)
        prev = approx
        yield dict(source='amidogen', gpu=gpu, count=k, total=approx.tolist(),
                   moment_fraction=fraction.tolist(), signal_fraction=(approx/signal).tolist())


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
