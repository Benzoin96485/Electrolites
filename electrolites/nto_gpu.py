"""Natural transition orbitals and ground-to-excited transition densities on
the GPU (roadmap M1, first queue item 2).

GPU4PySCF's ``TDA/TDHF/TDDFT.get_nto`` converts the TD object *and its SCF*
to PySCF and runs on the host.  :func:`get_nto` is the same analysis (Martin,
JCP 118, 4775) on the device arrays, for RHF/RKS and UHF/UKS references:

* ``amplitude='x'`` (default, PySCF's choice): the excitation part ``X``,
  renormalised to one, is SVD'd -- ``X = O diag(sqrt(lambda)) V^T``;
* ``amplitude='x+y'``: the NTOs of the transition density ``X + Y`` (the
  part that carries every one-electron transition moment), renormalised to
  one.  For TDA ``Y = 0`` and both choices coincide.

Weights sum to one, over both spins for UHF/UKS.  (PySCF's UHF ``get_nto``
divides the amplitudes by ``|X_a|^2 + |X_b|^2`` instead of its square root,
so for full TDDFT its weights sum to ``1/(|X_a|^2+|X_b|^2) < 1``; for TDA
the two agree.  PySCF's RHF ``get_nto`` also rescales ``tdobj.xy`` in
place; here nothing on ``tdobj`` is modified.)

:func:`transition_dm` is the AO transition density ``gamma`` with
``<0|O|n> = sum_{mu nu} gamma_{mu nu} O_{mu nu}`` for any spin-free
one-electron operator, in GPU4PySCF's amplitude normalisation, so
``einsum('xpq,pq->x', r_ints, gamma)`` reproduces
``tdobj.transition_dipole()[n-1]``.  :func:`nto_transition_dm` rebuilds the
normalised ``X`` (or ``X+Y``) transition density from the NTOs and weights,
which is the reconstruction check of the roadmap.

    from electrolites import nto_gpu
    td = mf.TDA().run(nstates=5)
    weights, nto = nto_gpu.get_nto(td, state=1)
"""
import numpy as np
import cupy as cp

from pyscf.lib import logger
from pyscf.data import nist

OUTPUT_THRESHOLD = 0.3

__all__ = ['get_nto', 'transition_dm', 'nto_transition_dm', 'analyze']


def _state_index(tdobj, state):
    if state == 0:
        logger.warn(tdobj, 'Excited state starts from 1. '
                    'Set state=1 for first excited state.')
        return 0
    return state if state < 0 else state - 1


def _check(tdobj):
    if getattr(tdobj, 'frozen', None) not in (None, 0):
        raise NotImplementedError('get_nto on the GPU: frozen orbitals')
    if tdobj.xy is None:
        raise RuntimeError('run the TD calculation before get_nto')
    if any(c.__name__.startswith('SpinFlip') for c in type(tdobj).__mro__):
        raise NotImplementedError('get_nto on the GPU: spin-flip TD states '
                                  '(alpha/beta-crossing amplitudes)')


def _restricted(tdobj):
    return cp.asarray(tdobj._scf.mo_coeff).ndim == 2


def _blocks(tdobj, state_id, amplitude):
    """Occupied, virtual MO blocks and the (unnormalised) amplitude per spin."""
    mf = tdobj._scf
    mo, occ = cp.asarray(mf.mo_coeff), cp.asarray(mf.mo_occ)
    x, y = tdobj.xy[state_id]
    use_y = amplitude == 'x+y' and not np.isscalar(y) and y is not None
    if amplitude not in ('x', 'x+y'):
        raise ValueError(f"amplitude must be 'x' or 'x+y', not {amplitude!r}")
    if mo.ndim == 2:
        t = cp.asarray(x) + (cp.asarray(y) if use_y else 0)
        return [(mo[:, occ == 2], mo[:, occ == 0], t)]
    out = []
    for s in range(2):
        t = cp.asarray(x[s]) + (cp.asarray(y[s]) if use_y else 0)
        out.append((mo[s][:, occ[s] == 1], mo[s][:, occ[s] == 0], t))
    return out


def _set_phase(c):
    """PySCF's convention: largest |component| of each column positive."""
    idx = cp.argmax(abs(c.real), axis=0)
    sign = cp.where(c[idx, cp.arange(c.shape[1])].real < 0, -1., 1.)
    return c * sign


def get_nto(tdobj, state=1, threshold=OUTPUT_THRESHOLD, verbose=None,
            amplitude='x'):
    """NTO weights and orbitals of excited state ``state`` (1-based).

    Returns ``(weights, nto_coeff)`` in PySCF's layout: for RHF/RKS
    ``weights`` is the host array of ``min(nocc, nvir)`` weights in
    descending order and ``nto_coeff`` the device ``(nao, nmo)`` matrix with
    the occupied NTOs first; for UHF/UKS both are ``(alpha, beta)`` tuples.
    """
    _check(tdobj)
    sid = _state_index(tdobj, state)
    blocks = _blocks(tdobj, sid, amplitude)
    norm = float(cp.sqrt(sum(cp.linalg.norm(t)**2 for _, _, t in blocks)))
    weights, coeffs, leading = [], [], []
    for orbo, orbv, t in blocks:
        u, w, vh = cp.linalg.svd(t / norm, full_matrices=True)
        v = vh.conj().T
        # occupied NTOs follow PySCF's phase rule (largest component
        # positive); each paired virtual NTO takes the same sign so that
        # sum_k sqrt(w_k) o_k v_k^T stays the amplitude (PySCF fixes the two
        # sets independently, which can break that pairing)
        k = w.size
        idx = cp.argmax(abs(u.real), axis=0)
        su = cp.where(u[idx, cp.arange(u.shape[1])].real < 0, -1., 1.)
        u = u * su
        v[:, :k] *= su[:k]
        if v.shape[1] > k:
            v[:, k:] = _set_phase(v[:, k:])
        weights.append(cp.asnumpy(w**2))
        coeffs.append(cp.hstack((orbo @ u, orbv @ v)))
        leading.append((cp.asnumpy(u[:, 0]), cp.asnumpy(v[:, 0])))
    log = logger.new_logger(tdobj, verbose)
    if log.verbose >= logger.INFO:
        e = float(cp.asnumpy(cp.asarray(tdobj.e))[sid]) * nist.HARTREE2EV
        log.info('State %d: %g eV  NTO largest component %s', sid + 1, e,
                 sum(w[0] for w in weights if w.size))
        fmt = '%10.6f (MO #%d)'
        for lab, (o, v), (orbo, _, _) in zip(
                ('', ) if len(blocks) == 1 else ('alpha ', 'beta '),
                leading, blocks):
            nocc = orbo.shape[1]
            log.info(f'    {lab}occ-NTO: ' + ' + '.join(
                fmt % (o[i], i + 1) for i in np.where(abs(o) > threshold)[0]))
            log.info(f'    {lab}vir-NTO: ' + ' + '.join(
                fmt % (v[i], i + 1 + nocc)
                for i in np.where(abs(v) > threshold)[0]))
    if len(blocks) == 1:
        return weights[0], coeffs[0]
    return tuple(weights), tuple(coeffs)


def transition_dm(tdobj, state=1):
    """AO ground-to-excited transition density of state ``state`` (device),
    normalised so that ``sum(gamma * O)`` is ``<0|O|n>`` for a spin-free
    one-electron operator ``O`` (the same as ``tdobj.transition_dipole``)."""
    _check(tdobj)
    sid = _state_index(tdobj, state)
    if _restricted(tdobj) and not getattr(tdobj, 'singlet', True):
        return cp.zeros((tdobj.mol.nao, tdobj.mol.nao))
    blocks = _blocks(tdobj, sid, 'x+y')
    # RHF singlet: alpha amplitudes are normalised to 1/2 and both spins
    # contribute (GPU4PySCF's factor 2 in _contract_multipole)
    fac = 2. if len(blocks) == 1 else 1.
    return sum(fac * orbo @ t @ orbv.conj().T for orbo, orbv, t in blocks)


def nto_transition_dm(weights, nto_coeff, nocc):
    """``sum_k sqrt(w_k) o_k v_k^T`` -- the normalised amplitude in the AO
    basis rebuilt from NTOs; equals ``C_o T C_v^T / |T|`` from the MOs.
    ``nocc`` is an int (RHF) or ``(nocc_a, nocc_b)`` (UHF), and the result a
    matrix or an (alpha, beta) pair."""
    if isinstance(nto_coeff, tuple):
        return tuple(nto_transition_dm(w, c, n)
                     for w, c, n in zip(weights, nto_coeff, nocc))
    k = len(weights)
    o = nto_coeff[:, :k]
    v = nto_coeff[:, nocc:nocc + k]
    return (o * cp.sqrt(cp.asarray(weights))) @ v.conj().T


def analyze(tdobj, states=None, verbose=None, amplitude='x'):
    """Leading NTO weight and participation ratio ``1/sum(w^2)`` per state.

    Returns a list of dicts (state, energy in eV, weights, PR)."""
    nst = len(tdobj.e) if states is None else None
    states = range(1, nst + 1) if states is None else states
    out = []
    log = logger.new_logger(tdobj, verbose)
    for n in states:
        w, _ = get_nto(tdobj, n, verbose=0, amplitude=amplitude)
        ws = np.sort(np.concatenate(w if isinstance(w, tuple) else (w,)))[::-1]
        e = float(cp.asnumpy(cp.asarray(tdobj.e))[n - 1]) * nist.HARTREE2EV
        pr = 1. / float((ws**2).sum())
        out.append(dict(state=n, energy_ev=e, weights=ws, participation=pr))
        log.note('state %3d  %10.4f eV  w1 %.4f  w2 %.4f  PR %.3f', n, e,
                 ws[0], ws[1] if ws.size > 1 else 0., pr)
    return out
