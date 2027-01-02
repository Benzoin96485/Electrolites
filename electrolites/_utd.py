"""Conventional unrestricted, spin-conserving molecular response for spectroscopy."""
from numbers import Integral
from typing import NamedTuple

import numpy as np

from ._frozen_td import _Window, _project_action
from ._population import array_module, host
from .soc_td import _action_ab, _diagonalize


class Channel(NamedTuple):
    """Active MO coefficients, normalized singles and physical moments."""

    ci: object
    ca: object
    unit: object
    plus: object
    minus: object


class States(NamedTuple):
    channels: tuple
    energy: np.ndarray
    tda: bool
    residual: np.ndarray


def reference(td, *, allow_casida=False, scalar_ecp=False):
    mf, mol = td._scf, td.mol
    if not mf.converged:
        raise ValueError('the reference must be converged')
    occ = host(mf.mo_occ)
    if (occ.ndim != 2 or len(occ) != 2 or not np.isin(occ, (0., 1.)).all()
            or not np.array_equal(occ.sum(axis=1), mol.nelec)
            or any(c.shape != (mol.nao, occ.shape[1]) or c.dtype.kind != 'f' for c in mf.mo_coeff)
            or (np.diff(occ, axis=1) > 0).any()):
        raise NotImplementedError('requires real UHF/UKS with occupied MOs before virtuals')
    if not all(0 < n < occ.shape[1] for n in mol.nelec):
        raise ValueError('need occupied and virtual orbitals of both spins')
    if ((mol.has_ecp() and not scalar_ecp) or getattr(mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'with_solvent', None) is not None or getattr(td, 'wfnsym', None) is not None):
        raise NotImplementedError('requires all-electron UHF/UKS in vacuum without symmetry selection')
    if array_module(mf.mo_coeff[0]) is np:
        from pyscf.tdscf import uhf, uks
    else:
        from gpu4pyscf.tdscf import uhf, uks
    # A squared-frequency solver returns X and Y, but gen_vind acts on
    # one reduced vector. Only the full-density ESA route rebuilds A,B.
    casida = isinstance(td, uks.CasidaTDDFT)
    if (casida and not allow_casida) or not isinstance(td, (uhf.TDA, uhf.TDHF)):
        raise NotImplementedError('use spin-conserving UHF/UKS TDA or the full X,Y response')
    frozen = getattr(td, 'frozen', None)
    if frozen is not None and not (isinstance(frozen, Integral) and frozen == 0):
        raise NotImplementedError('pass an unfrozen response and use explicit spin windows')
    return mol.nelec, occ.shape[1], not casida and isinstance(td, uhf.TDA)


def _all_windows(mf):
    return [_Window(no, len(occ)-no, slice(0, no), slice(0, len(occ)-no))
            for no, occ in zip(mf.mol.nelec, mf.mo_occ)]


def _existing(td, windows, tda, xp):
    """Pack PySCF spin blocks in the order expected by gen_vind."""
    if td.xy is None or td.e is None or not len(td.xy):
        raise ValueError('run the response calculation before analysis')
    e, flags = host(td.e), host(td.converged)
    if (e.shape != (td.nstates,) or len(td.xy) != len(e)
            or flags.size != len(e) or not flags.all()):
        raise ValueError('each response root must be present and converged')
    if np.iscomplexobj(e) or not np.all(np.isfinite(e)) or np.any(e <= 0):
        raise ValueError('expected positive real excitation energies')

    def pack(pair):
        if (pair is None or np.isscalar(pair) or len(pair) != 2
                or any(getattr(a, 'shape', None) != w.shape for a, w in zip(pair, windows))):
            raise ValueError('expected alpha and beta occupied-by-virtual amplitudes')
        return xp.concatenate([xp.asarray(a).ravel() for a in pair])

    x = xp.stack([pack(a) for a, b in td.xy])
    if tda:
        if any(not np.isscalar(v) or v != 0 for _, pair in td.xy for v in pair):
            raise ValueError('unexpected Y amplitudes in TDA')
        y = None
    else:
        y = xp.stack([pack(b) for a, b in td.xy])
    if x.dtype.kind == 'c' or (y is not None and y.dtype.kind == 'c'):
        raise NotImplementedError('real X,Y amplitudes are required')
    return e, x, y


def read(td, tda, root_tol, windows=None):
    """Read all-orbital roots, or solve a projected problem on the SCF device."""
    mf = td._scf
    xp = array_module(mf.mo_coeff[0])
    if windows is None:
        windows = _all_windows(mf)
        e, x, y = _existing(td, windows, tda, xp)
        action, _ = td.gen_vind()
    else:
        if td.xy is not None:
            raise ValueError('pass a fresh response for spin windows')
        size = sum(w.size for w in windows)
        if (not isinstance(td.nstates, Integral) or isinstance(td.nstates, bool)
                or not 1 <= td.nstates <= size):
            raise ValueError('choose a valid active root count')
        if not np.isfinite(td.conv_tol) or td.conv_tol <= 0:
            raise ValueError('conv_tol must be finite and positive')
        action = _project_action(td.gen_vind()[0], windows, tda, xp)
        a, b = _action_ab(action, size, tda, xp)
        energy, x, y = _diagonalize(a, b, tda, td.nstates, xp, td.conv_tol)
        e, x, y = host(energy), x.T, None if tda else y.T
        del a, b

    metric = x @ x.T
    if not tda:
        metric -= y @ y.T
    if not bool(xp.allclose(metric, xp.eye(len(e)), atol=1e-6, rtol=0)):
        raise ValueError('alpha and beta amplitudes violate the joint X,Y normalization')
    z = x if tda else xp.hstack((x, y))
    err = host(abs(action(z)-xp.asarray(e)[:, None]*z).max(axis=1))
    if not np.isfinite(err).all() or err.max() > root_tol:
        raise ValueError('projected eigenvector residual exceeds root_tol')
    plus, minus = (x, x) if tda else (x+y, x-y)
    norm = xp.linalg.norm(plus, axis=1)
    if not bool(xp.all(xp.isfinite(norm) & (norm > 1e-12))):
        raise ValueError('invalid X+Y projection')
    channels = []
    start = 0
    for c, w in zip(mf.mo_coeff, windows):
        sl = slice(start, start+w.size)
        shape = (len(e),)+w.shape
        p = plus[:, sl].reshape(shape)
        channels.append(Channel(*w.orbitals(c), p/norm[:, None, None], p, minus[:, sl].reshape(shape)))
        start += w.size
    return States(tuple(channels), e, tda, err)


def spin_square(mf, states):
    """S² from the reference and from each spin-conserving CIS wavefunction."""
    alpha, beta = states.channels
    xp = array_module(alpha.ci)
    s = xp.asarray(mf.get_ovlp())
    oa, ob = [c[:, :n] for c, n in zip(mf.mo_coeff, mf.mol.nelec)]
    ref = mf.mol.spin**2/4 + mf.mol.nelectron/2 - float(((oa.T @ s @ ob)**2).sum())
    if not states.tda:
        return dict(reference_s2=ref)

    def change(ch, opposite):
        # Particle and hole changes in exchange with all opposite-spin
        # occupied orbitals, including those outside the active window.
        a = ch.unit
        particle = a @ (ch.ca.T @ s @ opposite)
        hole = a.transpose(0, 2, 1) @ (ch.ci.T @ s @ opposite)
        return (hole**2).sum(axis=(1, 2)) - (particle**2).sum(axis=(1, 2))

    oo = alpha.ci.T @ s @ beta.ci
    vv = alpha.ca.T @ s @ beta.ca
    cross = ((alpha.unit @ vv)*(oo @ beta.unit)).sum(axis=(1, 2))
    return dict(reference_s2=ref, s2=host(ref+change(alpha, ob)+change(beta, oa)-2*cross))
