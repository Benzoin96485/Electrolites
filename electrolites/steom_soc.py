"""Spin-orbit coupling between STEOM-CCSD or IH-FSMR-CCSD states.

State interaction of the reference, singlets and triplets with the SOMF
operators of somf.py. The matrix elements use the right vectors C only, as
spin-adapted single excitations. See docs/M3_STEOM_SOC.md for the equations,
the validity of this approximation and the validation.
"""
from time import perf_counter

import numpy as np

from . import somf
from ._population import host
from .soc_td import _assemble, _reference

__all__ = ['mix', 'run']

_TIED = 1e-7        # Eh, roots treated as one degenerate level


def _orthonormal_levels(e, c):
    """Unit vectors, orthonormal within each degenerate level (Loewdin).

    Eigenvectors of a nonsymmetric matrix are not orthogonal. Within a tied
    level their choice is arbitrary, so the results must depend on the span only.
    """
    c = c / np.linalg.norm(c.reshape(len(c), -1), axis=1)[:, None, None]
    first = 0
    for k in range(1, len(e) + 1):
        if k == len(e) or e[k] - e[k-1] > _TIED:
            x = c[first:k].reshape(k - first, -1)
            w, u = np.linalg.eigh(x @ x.T)
            if w[0] < 1e-6:
                raise RuntimeError('linearly dependent vectors in a degenerate level')
            c[first:k] = ((u / np.sqrt(w)) @ u.T @ x).reshape(c[first:k].shape)
            first = k
    return c


def _overlap(c):
    """Largest overlap between different vectors of one spin."""
    x = c.reshape(len(c), -1)
    return float(abs(x @ x.T - np.eye(len(x))).max())


def mix(model, singlets, triplets, *, method='exact', somf_device='auto',
        auxbasis='def2-universal-jfit', origin=None, zeff=None, scale=1.):
    """Mix the reference, singlets and all triplet components of one STEOM model.

    singlets and triplets are results of model.solve with the same method.
    method, somf_device, auxbasis and zeff select the SOMF operator, built from
    the density of the SCF reference. scale multiplies the operator. Returns a
    soc_td.Spectrum. Its reference state is the CCSD ground state at zero energy
    and its dipoles are those of the right vectors (CIS-like). Frozen orbitals
    contribute to the mean field only.
    """
    start = perf_counter()
    if singlets.triplet or not triplets.triplet:
        raise ValueError('give singlets and triplets, in that order')
    if singlets.method != triplets.method or singlets.valence != triplets.valence:
        raise ValueError('singlets and triplets must come from the same method')
    if method not in somf.PRESETS:
        raise ValueError('unknown SOMF method')
    if not np.isfinite(scale):
        raise ValueError('scale must be finite')
    cc = model._cc
    no, nv = cc.t1.shape
    for x in (singlets, triplets):
        if x.vectors.shape[1:] != (no, nv):
            raise ValueError('the results belong to another reference')
        if np.any(x.energies <= 0):
            raise ValueError('expected positive excitation energies')
    mf = cc._scf
    mol, _, _ = _reference(mf, solvent=True)
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must be a finite Cartesian vector in bohr')
    device = somf.resolve_device(mol, somf_device) if method == 'exact' else 'cpu'
    begin = perf_counter()
    zao = scale * somf.somf_integrals(mol, host(mf.make_rdm1()), method, auxbasis,
                                      device=device, zeff=zeff)
    end = perf_counter()
    with mol.with_common_orig(origin):
        rao = mol.intor_symmetric('int1e_r', comp=3)
    c = host(cc.mo_coeff)[:, host(cc.get_frozen_mask())]
    z, r = (np.einsum('pi,xpq,qj->xij', c, a, c, optimize=True) for a in (zao, rao))
    s, t = (_orthonormal_levels(x.energies, x.vectors) for x in (singlets, triplets))
    out = _assemble(singlets.energies, triplets.energies, s, t, s, z, r, np)
    out.metadata.update(
        excited_state=singlets.method, method=method, somf_device=device, scale=scale,
        overlap=max(_overlap(s), _overlap(t)), somf_s=end - begin,
        total_s=perf_counter() - start)
    return out


def run(model, nroots=5, *, excited_state='steom', valence=False, conv_tol=1e-8, **options):
    """Solve nroots roots per spin of a prepared STEOM model and mix them."""
    kw = dict(method=excited_state, valence=valence, conv_tol=conv_tol)
    return mix(model, model.solve(nroots, **kw), model.solve(nroots, triplet=True, **kw),
               **options)
