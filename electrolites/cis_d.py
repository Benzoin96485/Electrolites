"""RI doubles corrections to closed-shell RHF CIS roots.

The four channels are T(ss), T(os), U(ss), U(os) in ORCA 7 order.
See docs/M3_CIS_D.md for the spin adaptation and numerical controls.
"""
from numbers import Integral

import numpy as np

from ._frozen_td import core_count, solve_frozen
from ._population import array_module, host
from .soc_td import _read_active, _reference

__all__ = ['analyze', 'rescale', 'solve_frozen']

_CHANNELS = ('CTss', 'CTos', 'CUss', 'CUos')


def _scale(scaling):
    values = np.asarray(scaling)
    if values.shape != (4,) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
        raise ValueError('specify four finite real coefficients in CTss, CTos, CUss, CUos order')
    return values.astype(float)


def rescale(result, scaling):
    """Reweight a completed calculation without any new integrals or TD solves."""
    scale = _scale(scaling)
    shift = result['components'] @ scale
    return dict(result, scaling=scale, correction=shift, excitation=result['cis']+shift)


def _factors(mol, c, auxbasis, xp, rs=None):
    """(P,p,q) MO factors. The metric is always full Coulomb.

    Only the optional ORCA 7 NoRI convention mixes the three-centre
    integrals, with rs = (omega, short-range HF fraction).
    """
    from pyscf import df
    if xp is np:
        from pyscf import lib
        if rs is None:
            eri = df.incore.cholesky_eri(mol, auxbasis=auxbasis)
        else:
            from scipy.linalg import solve_triangular
            omega, hf = rs
            aux = df.make_auxmol(mol, auxbasis)
            raw = hf*df.incore.aux_e2(mol, aux, aosym='s2ij')
            with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
                raw += (1-hf)*df.incore.aux_e2(mol, aux, aosym='s2ij')
            metric = aux.intor('int2c2e')
            try:
                low = np.linalg.cholesky(metric)
            except np.linalg.LinAlgError:
                eri = df.incore._eig_decompose(mol, metric) @ raw.T
            else:
                eri = solve_triangular(low, raw.T, lower=True)
            eri = np.ascontiguousarray(eri)
        return c.T @ lib.unpack_tril(eri) @ c
    from .dfmp2_grad import _RI
    ri = _RI(mol, df.make_auxmol(mol, auxbasis))
    raw = ri.raw(c, c)
    if rs is not None:
        omega, hf = rs
        raw *= hf
        # The bdiv evaluator reads omega from the sorted orbital basis.
        with ri.opt.mol.with_range_coulomb(omega):
            raw += (1-hf)*ri.raw(c, c)
    b, _ = ri.fit(raw)
    return xp.ascontiguousarray(b.transpose(2, 0, 1))


def _pair_terms(factors, gap, omega, b, sign, xp, block, denom_tol):
    """Accumulate in strips of occupied pairs, using spatial singles vector b."""
    no, nv = gap.shape
    ov = factors[:, :no, no:]
    # Rotate the OV factor on each side of the Coulomb integral. The
    # second rotation changes sign for opposite-spin triplet pairs.
    d = b @ factors[:, no:, no:] - factors[:, :no, :no] @ b
    ov = xp.ascontiguousarray(ov.reshape(len(ov), -1).T)
    d = xp.ascontiguousarray(d.reshape(len(d), -1).T)
    external, internal = b.T @ b, b @ b.T
    values = xp.zeros((4, 2))
    min_gap = xp.asarray(xp.inf)
    for begin in range(0, no, block):
        end = min(no, begin+block)
        pairs = slice(begin*nv, end*nv)

        def coulomb(x, y):
            return (x[pairs] @ y.T).reshape(end-begin, nv, no, nv).transpose(0, 2, 1, 3)

        den = gap[begin:end, None, :, None]+gap[None, :, None, :]
        shifted = den-omega
        min_gap = xp.minimum(min_gap, abs(shifted).min())
        if float(min_gap) <= denom_tol:
            raise ValueError('CIS(D) pole in a shifted doubles denominator')
        left = coulomb(d, ov)
        right = coulomb(ov, d)
        even = left+right
        same = even-even.swapaxes(2, 3)
        opposite = even if sign == 1 else left-right
        values[3, 0] -= .25*xp.sum(same*same/shifted)
        values[3, 1] -= .5*xp.sum(opposite*opposite/shifted)
        del left, right, even, same, opposite, shifted

        # The indirect term uses *unshifted* MP2 denominators. The
        # pair index shared with the CIS amplitudes is the second one.
        g = coulomb(ov, ov)
        anti = g-g.swapaxes(2, 3)
        for s, (integral, partner) in enumerate(((anti, anti+sign*g), (g, g+sign*anti))):
            t = -integral/den
            vv = -(t.reshape(-1, nv).T @ g.reshape(-1, nv))
            oo = -xp.einsum('kiab,kjab->ij', t, g)
            leg = xp.einsum('kjab,jb->ka', t, b)
            other = xp.einsum('kjab,jb->ka', partner, b)
            values[0, s] += xp.sum(vv*external)
            values[1, s] += xp.sum(oo*internal)
            values[2, s] += xp.sum(leg*other)
    return values, min_gap


def analyze(td, *, auxbasis=None, scaling=(1., 1., 1., 1.), block_size=4,
            denom_tol=1e-8, root_tol=1e-6):
    """Correct all real RHF CIS roots in their original order, in hartree.

    The input is converged RHF TDA with td.singlet True or False. A leading
    frozen core must be excluded from the response solve as well. Use
    solve_frozen for either backend. The response uses SCF integrals. Only the
    doubles correction is RI fitted (default MP2 fitting basis). Both
    ordinary and spin-scaled results use the full CIS shift (lambda=1).
    Components and energies are small NumPy arrays. No SCF or TD mutation.
    """
    scale = _scale(scaling)
    result = _evaluate(td, auxbasis, block_size, denom_tol, root_tol, ks=False)
    result['cis'] = result.pop('uncorrected')
    return rescale(result, scale)


def _evaluate(td, auxbasis, block_size, denom_tol, root_tol, *, ks, projection='x+y', rs=None):
    """Unscaled RI terms for RHF CIS or a checked double-hybrid parent."""
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or not np.isfinite(denom_tol) or denom_tol < 0
            or not np.isfinite(root_tol) or root_tol <= 0):
        raise ValueError('invalid occupied block size or denominator/root threshold')
    mf = td._scf
    mol, occ, no = _reference(mf)
    if (hasattr(mf, 'xc') != ks or not isinstance(getattr(td, 'singlet', None), (bool, np.bool_))
            or (not ks and getattr(mf, 'with_df', None) is not None)
            or getattr(td, 'with_solvent', None) is not None
            or hasattr(mol, 'lattice_vectors') or mol.cart or np.any(mol.atom_charges() == 0)
            or getattr(mf, 'mm_mol', None) is not None):
        method = 'RKS' if ks else 'RHF CIS'
        raise NotImplementedError(f'requires conventional molecular {method} in a spherical basis')
    xp = array_module(mf.mo_coeff)
    nv = len(occ)-no
    ncore = core_count(getattr(td, 'frozen', None), occ, no)
    if ncore and td.xy and td.xy[0][0].shape != (no-ncore, nv):
        raise NotImplementedError('solve the response in the frozen space before applying doubles')
    no -= ncore
    energies, _, b, tda = _read_active(td, no, nv, xp)
    if not ks and not tda:
        raise NotImplementedError('only real CIS (TDA) amplitudes are supported')
    if b.dtype.kind == 'c':
        raise NotImplementedError('only real response amplitudes are supported')
    # Always test both response equations on [X,Y], including when the
    # doubles step only needs the forward amplitudes.
    if tda:
        flat = b.reshape(len(b), -1)
    else:
        xy = np.sqrt(2.)*xp.stack([xp.stack((x, y)) for x, y in td.xy])
        flat = xy.reshape(len(b), -1)
        if projection == 'x':
            b = xy[:, 0]
    vind, _ = td.gen_vind()
    error = host(abs(vind(flat)-xp.asarray(energies)[:, None]*flat).max(axis=1))
    if not np.isfinite(error).all() or error.max() > root_tol:
        raise ValueError('response eigenvector residual exceeds root_tol')
    order = np.argsort(-occ, kind='stable')[ncore:]
    eps = xp.asarray(mf.mo_energy)[order]
    gap = eps[None, no:]-eps[:no, None]
    if not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('a positive reference orbital gap is required')
    if auxbasis is None:
        from pyscf import df
        auxbasis = df.make_auxbasis(mol, mp2fit=True)
    factors = _factors(mol, mf.mo_coeff[:, order], auxbasis, xp, rs)
    values, minimum = [], []
    for w, a in zip(energies, b):
        terms, closest = _pair_terms(factors, gap, w, a, 1 if td.singlet else -1,
                                     xp, block_size, denom_tol)
        values.append(terms)
        minimum.append(closest)
    terms = host(xp.stack(values))
    if not np.isfinite(terms).all():
        raise RuntimeError('nonfinite RI-CIS(D) correction')
    components = np.column_stack((terms[:, :3].sum(axis=1), terms[:, 3]))
    return dict(uncorrected=energies.copy(), components=components, channels=_CHANNELS,
                external=terms[:, 0], internal=terms[:, 1], v3=terms[:, 2],
                direct=terms[:, 3], min_abs_denominator=host(xp.stack(minimum)),
                backend='cpu' if xp is np else 'gpu', root_residual=error, tda=tda,
                singlet=bool(td.singlet), naux=len(factors), auxbasis=auxbasis, ncore=ncore)
