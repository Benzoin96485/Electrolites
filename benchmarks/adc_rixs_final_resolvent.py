"""Two propagators against all occupation strings, adcc residues and final truncation.

python -m benchmarks.adc_rixs_final_resolvent [--gpu] [--adcc | --window]
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from electrolites import adc_cvs_resolvent, adc_ee, adc_rixs_final_resolvent, radc_count
from .adc_core_valence import adcc_embed
from .adc_cvs_resolvent import _adcc_reference
from .adc_ops import reference as peroxide
from .adc_soc import _fit, determinants
from .radc_triplet import reference


def _error(actual, expected, tol=2.e-8):
    """Compare against the peak in one observable, including all dark channels."""
    scale = abs(expected).max()
    if not scale > 0.:
        raise AssertionError('empty reference signal')
    value = float(abs(actual-expected).max()/scale)
    if not value < tol:
        raise AssertionError(f'relative peak error {value} exceeds {tol}')
    return value


def _occupation(mf, frozen, core, both, fit, gpu):
    """All singlets of each projected ADC matrix in a common determinant basis."""
    no = mf.mol.nelec[0]
    v = len(mf.mo_occ)-no-sum(i >= no for i in frozen)
    ns = (no-len(core)-sum(i < no for i in frozen))*v
    cs = len(core)*v
    nc = cs*(1+ns)+(cs*(cs+1)//2 if both else 0)
    nf = ns+ns*(ns+1)//2
    e, d = determinants(mf, frozen, nc, 0, _fit(mf.mol, fit), core_orbitals=core,
                        include_double_core=both, valence_roots=(nf, 0))
    c = mf.mo_coeff[:, [i for i in range(len(mf.mo_occ)) if i not in frozen]]
    r = c.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ c
    first = nf+1
    vertices = np.einsum('xpq,fcqp->fcx', r, d[:first, first:, 0, 0]+d[:first, first:, 1, 1])
    poles, final = e[first:], e[:first]*HARTREE2EV
    # Sample both kinds of pole, including all final degeneracies and
    # a loss larger than the incident energy. No ordering between sectors.
    x = np.r_[poles[0], poles[1], .5*(poles[0]+poles[1]), poles[-1]]*HARTREE2EV
    loss = np.r_[final, .5*(final[1]+final[2]), x.max()+1.]
    gamma, width = .32, .23
    response = adc_rixs_final_resolvent.run(
        mf, x, loss, core_orbitals=core, frozen=frozen, gpu=gpu, include_double_core=both,
        auxbasis='cc-pvdz-ri' if fit else None, gamma_ev=gamma, fwhm_ev=width,
        block_size=1, incident_block_size=3, frequency_block_size=7)
    if (response.metadata['core_dimension'], response.metadata['final_dimension']) != (nc, nf):
        raise AssertionError('wrong physical dimensions')
    z = (x+.5j*gamma)/HARTREE2EV
    y = vertices[0][None]/(poles-z[:, None])[:, :, None]
    tensor = np.einsum('fcy,icx->ifyx', vertices, y)
    lor = (.5*width/np.pi)/((loss[:, None]-final)**2+(.5*width)**2)
    a = tensor[:, 1:].reshape(len(x), nf, 9)
    residues = a.conj()[:, :, :, None]*a[:, :, None, :]
    density = np.einsum('jf,ifab->ijab', lor[:, 1:], residues)
    m0 = residues.sum(axis=1)
    m1 = np.einsum('f,ifab->iab', final[1:], residues)
    photon = (ALPHA/HARTREE2EV)**4*x[:, None]*np.maximum(x[:, None]-loss, 0.)**3
    pol = np.array([[1., 1j, 2.], [2j, 1., -1.]])/np.sqrt(6.)
    projected = abs(pol[1].conj() @ tensor @ pol[0])**2
    polarized = photon*(projected @ lor.T)
    total = (8*np.pi/9)*photon*((abs(a)**2).sum(axis=2) @ lor[:, 1:].T)
    errors = dict(elastic=_error(response.elastic_tensor, tensor[:, 0]),
                  density=_error(response.density, density),
                  moment0=_error(response.zeroth_moment, m0),
                  moment1=_error(response.first_moment_ev, m1),
                  total=_error(response.spectrum()['total'], total),
                  polarized=_error(response.spectrum(elastic=True, polarization=pol)['total'], polarized))
    return dict(source='determinants', gpu=gpu, core=core, frozen=frozen, fit=fit,
                both=both, core_dimension=nc, final_dimension=nf,
                overlapping=bool(final[-1] >= poles[0]*HARTREE2EV),
                degenerate=bool(np.min(np.diff(final)) < 1.e-7),
                residual=float(max(response.core_residual.max(), response.final_residual.max())),
                errors=errors)


def controls(gpu):
    for name, frozen, core in (('water', (), (0,)), ('water', (0, 6), (1, 3)),
                               ('lih', (), (0,))):
        mf = reference(name)
        for fit in (False, True):
            for both in (False, True):
                yield dict(molecule=name, **_occupation(mf, frozen, core, both, fit, gpu))


def _singlets(mf, ref):
    """Build a complete native adcc singlet basis from spin-summed excitations."""
    import adcc

    matrix = ref.val.matrix
    pad, c, _ = adcc_embed(mf, ref.val, ref.core)
    t = adcc.guess_zero(matrix, spin_change=0, spin_block_symmetrisation='symmetric')
    no, nv = (n//2 for n in t.ph.shape)
    s = np.zeros((no*nv, 2*no, 2*nv))
    for i, a in np.ndindex(no, nv):
        s[i*nv+a, i, a] = s[i*nv+a, i+no, a+nv] = 1.
    # Products of two scalar excitation operators, with explicit
    # fermion antisymmetry in both occupied and virtual indices.
    d = []
    for i, a in enumerate(s):
        for b in s[:i+1]:
            x = np.einsum('ia,jb->ijab', a, b)
            x -= x.swapaxes(0, 1).copy()
            d.append((x-x.swapaxes(2, 3)).ravel())
    q, r = np.linalg.qr(np.stack(d, axis=1))
    if min(abs(np.diag(r))) < 1.e-9:
        raise AssertionError('incomplete singlet basis')
    singles = np.zeros((len(s)+len(d), *t.ph.shape))
    doubles = np.zeros((len(s)+len(d), *t.pphh.shape))
    singles[:len(s)] = s/np.sqrt(2.)
    doubles[len(s):] = q.T.reshape(len(d), *t.pphh.shape)
    vectors, applied = [], []
    for ph, pphh in zip(singles, doubles, strict=True):
        t.ph.set_from_ndarray(ph, 1.e-9)
        t.pphh.set_from_ndarray(pphh, 1.e-9)
        u = matrix @ t
        applied.append(np.r_[u.ph.to_ndarray().ravel(), u.pphh.to_ndarray().ravel()])
        vectors.append(adcc.AmplitudeVector(ph=pad(c[0].ph, t.ph), pphh=pad(c[0].pphh, t.pphh)))
    basis = np.column_stack((singles.reshape(len(vectors), -1), doubles.reshape(len(vectors), -1)))
    h = basis @ np.asarray(applied).T
    np.testing.assert_allclose(basis @ basis.T, np.eye(len(h)), atol=1.e-12)
    np.testing.assert_allclose(h, h.T, atol=1.e-11)
    np.testing.assert_allclose(basis.T @ h, np.asarray(applied).T, atol=1.e-10)
    np.testing.assert_allclose(np.linalg.eigvalsh(h)[:2]*HARTREE2EV, ref.loss, atol=1.e-8, rtol=0.)
    return h, vectors


def _adcc_full(mf, ref, fit, gpu):
    """Second native resolvent, using the norm identity for its spectral density."""
    h, vectors = _singlets(mf, ref)
    x = ref.x[:1]
    f = ref.tensor(x, vectors)[0, 1:].reshape(len(h), 9)
    loss = np.r_[ref.loss, 20., 30., 50., 80.]
    width = .32
    y = np.stack([np.linalg.solve(h-w*np.eye(len(h)), f)
                  for w in (loss+.5j*width)/HARTREE2EV])
    density = (.5*width/np.pi/HARTREE2EV**2)*(y.conj().transpose(0, 2, 1) @ y)
    result = adc_rixs_final_resolvent.run(
        mf, x, loss, ncvs=1, gpu=gpu, auxbasis='cc-pvdz-ri' if fit else None,
        gamma_ev=.4, fwhm_ev=width)
    if result.metadata['final_dimension'] != len(h):
        raise AssertionError('incorrect singlet count')
    return dict(moment0=_error(result.zeroth_moment[0], f.conj().T @ f),
                moment1=_error(result.first_moment_ev[0], HARTREE2EV*f.conj().T @ h @ f),
                density=_error(result.density[0], density))


def external(gpu):
    """Check the whole native adcc singlet space and two isolated residues."""
    mf = reference()
    for fit in (False, True):
        native = _adcc_reference(mf, fit)
        x, loss, tensor = native.x, native.loss, native.tensor()
        errors = _adcc_full(mf, native, fit, gpu)
        a = tensor[:, 1:].reshape(len(x), len(loss), 9)
        ref = a[:, :, :, None].conj()*a[:, :, None, :]
        history = []
        for width in (.02, .002, .0002):
            result = adc_rixs_final_resolvent.run(
                mf, x, loss, ncvs=1, gpu=gpu, auxbasis='cc-pvdz-ri' if fit else None,
                gamma_ev=.4, fwhm_ev=width)
            residue = (.5*np.pi*width)*result.density
            history.append([_error(residue[:, j], ref[:, j], tol=.1) for j in range(len(loss))])
        errors.update(elastic=_error(result.elastic_tensor, tensor[:, 0]), residue=max(history[-1]))
        ratios = np.array(history[1:])/history[:-1]
        # At an isolated pole the other Lorentzian tails give O(width**2)
        # contamination. Check the reduction at each step on both lines.
        if errors['residue'] > 1.e-7 or np.max(abs(ratios-.01)) > .001:
            raise AssertionError(f'isolated line residues did not converge {history}')
        yield dict(source='adcc', version=native.version, gpu=gpu, fit=fit,
                   dense_size=native.size, final_dimension=result.metadata['final_dimension'],
                   loss_ev=loss.tolist(), convergence=history, errors=errors)


def window(gpu):
    """Keep the full intermediate space fixed and add peroxide valence roots."""
    mf = peroxide(basis='cc-pvdz')
    core = (0, 1)
    v = adc_ee.solve(mf, 6, gpu=gpu, frozen=core)
    ranks = radc_count.audit(v, nroots=6)
    if (not ranks['complete'] or not np.array_equal(ranks['order'], np.arange(6))
            or len(ranks['observed']) != 6):
        raise AssertionError(f'incomplete six-state window {ranks["observed"]}')
    # Three fixed incident points near low O edge resonances from
    # benchmarks.adc_cvs_resolvent --window.
    x = np.array([538.2904001, 539.1066593, 539.9091158])
    y = np.sort(np.r_[np.asarray(v.E[:6])*HARTREE2EV, 5., 8., 12., 18., 25.])
    gamma, width = .4, .5
    start = perf_counter()
    response = adc_rixs_final_resolvent.run(
        mf, x, y, gamma_ev=gamma, fwhm_ev=width, core_orbitals=core, gpu=gpu)
    elapsed = perf_counter()-start
    meta = response.metadata
    m0 = np.trace(response.zeroth_moment, axis1=1, axis2=2).real
    m1 = np.trace(response.first_moment_ev, axis1=1, axis2=2).real
    signal = response.spectrum()['total']
    yield dict(source='peroxide', gpu=gpu, count=meta['final_dimension'],
               core_count=meta['core_dimension'], final_singles=meta['final_singles'],
               core_singles=meta['core_singles'], seconds=elapsed,
               workspace_mb=meta['workspace_mb'], core_residual=float(response.core_residual.max()),
               final_residual=float(response.final_residual.max()), incident_ev=x.tolist(),
               ranks=ranks['observed'].tolist(), loss_ev=y.tolist(), total=signal.tolist(),
               moment0=m0.tolist(),
               mean_loss_ev=(m1/m0).tolist(), xas=response.xas().tolist())
    prev = np.zeros_like(signal)
    for k in (1, 2, 4, 6):
        cut = adc_cvs_resolvent.analyze(v, core, x, gamma_ev=gamma, valence_indices=range(k))
        approx = cut.spectrum(y, fwhm_ev=width)['total']
        fraction = (abs(cut.tensor[:, 1:])**2).sum(axis=(1, 2, 3))/m0
        if (np.any(approx < prev-1.e-12*signal) or np.any(approx > signal*(1.+1.e-7))
                or np.any(fraction > 1.+1.e-8)):
            raise AssertionError('partial sums violate positivity or closure')
        _error(cut.tensor[:, 0], response.elastic_tensor)
        prev = approx
        yield dict(source='peroxide', gpu=gpu, count=k, total=approx.tolist(),
                   moment_fraction=fraction.tolist(),
                   signal_fraction=(approx/signal).tolist())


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
