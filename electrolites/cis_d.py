"""RI doubles corrections to RHF and UHF CIS roots.

The four channels are T(ss), T(os), U(ss), U(os) in ORCA 7 order.
See docs/M3_CIS_D.md for the spin adaptation and numerical controls.
"""
from copy import copy, deepcopy
from numbers import Integral

import numpy as np

from ._doubles_parent import build_parent, parent_info
from ._doubles_window import _SelectedResponse, solve_window
from ._frozen_td import core_count, solve_frozen
from ._population import array_module, host
from .soc_td import _read_active, _reference

__all__ = ['reference', 'analyze', 'rescale', 'solve_frozen', 'solve_window']

_CHANNELS = ('CTss', 'CTos', 'CUss', 'CUos')


def reference(mol, *, gpu=False, jfit=None, jkfit=None):
    """Build an unrun RHF parent, or UHF for nonzero mol.spin.

    Set jfit for RI-J with exact exchange, or jkfit to fit both J and K.
    Each option takes a parent auxiliary basis. The doubles fit is set
    separately in analyze().
    """
    from pyscf import scf
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    return build_parent(mf, gpu=gpu, jfit=jfit, jkfit=jkfit)


def _scale(scaling):
    values = np.asarray(scaling)
    if values.shape != (4,) or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
        raise ValueError('specify four finite real coefficients in CTss, CTos, CUss, CUos order')
    return values.astype(float)


def rescale(result, scaling):
    """Reweight a completed calculation without any new integrals or TD solves."""
    if 'ground_energy' in result:
        raise ValueError('recompute RI-CIS(D) derivatives for new spin factors')
    scale = _scale(scaling)
    shift = result['components'] @ scale
    return dict(result, scaling=scale, correction=shift, excitation=result['cis']+shift)


def _doubles_basis(mol, auxbasis):
    if auxbasis is None:
        from pyscf import df
        return df.make_auxbasis(mol, mp2fit=True)
    # make_auxmol can expand 'autoaux' entries in the supplied dictionary.
    return deepcopy(auxbasis)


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
    """Correct all real RHF or UHF CIS roots in their original order, in hartree.

    The input is converged RHF TDA with td.singlet True or False, or
    spin-conserving UHF TDA. A leading frozen core must be excluded from the
    response solve as well. Use solve_frozen for leading cores or solve_window
    for explicit occupied and virtual indices on either backend. A
    solve_window pair_mask restricts only the singles. The doubles
    intermediates and pole checks include the full orbital lists.
    On CPU, PySCF's integer td.frozen is accepted too. The response uses
    the SCF integral choice (conventional, RI-J or RI-JK). The doubles
    use an independent RI fit (default MP2 fitting basis). Both ordinary
    and spin-scaled results use the full CIS shift (lambda=1). Components
    and energies are small NumPy arrays. No SCF or TD mutation.
    """
    scale = _scale(scaling)
    if host(td._scf.mo_occ).ndim == 2:
        result = _unrestricted(td, auxbasis, block_size, denom_tol, root_tol, ks=False)
    else:
        result = _evaluate(td, auxbasis, block_size, denom_tol, root_tol, ks=False)
    result['cis'] = result.pop('uncorrected')
    if isinstance(td, _SelectedResponse):
        result.update(occupied=td.occupied, virtual=td.virtual,
                      pair_mask=td.pair_mask, pair_count=td.pair_count)
    return rescale(result, scale)


def _check_controls(block_size, denom_tol, root_tol):
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or not np.isfinite(denom_tol) or denom_tol < 0
            or not np.isfinite(root_tol) or root_tol <= 0):
        raise ValueError('invalid occupied block size or denominator/root threshold')


def _strips(n, block):
    for begin in range(0, n, block):
        yield slice(begin, min(n, begin+block))


def _pairs(x, y, rows, nv, ny, my):
    """(i, k, a, c) = sum_P x[P,i,a] y[P,k,c] for i in rows, from (o*v, P) layouts."""
    ni = rows.stop-rows.start
    return (x[rows.start*nv:rows.stop*nv] @ y.T).reshape(ni, nv, ny, my).transpose(0, 2, 1, 3)


def _spin_terms(factors, gaps, energies, vectors, xp, block, denom_tol):
    """Spin-orbital RI-CIS(D) terms of unrestricted roots, by spin block.

    factors[s] are (P,p,q) MO factors of spin s with its occupied orbitals
    first, gaps[s] the (o_s, v_s) orbital gaps and vectors[s] the spin blocks
    of the singles vectors, (root, o_s, v_s), with unit norm for CIS. Returns (root, XE/XI/V3/U,
    same/opposite spin), classified by the spin of the pair, and the closest
    shifted denominator of each root.
    """
    shape = [g.shape for g in gaps]
    nroot = len(energies)
    ov = [f[:, :o, o:] for f, (o, _) in zip(factors, shape)]
    flat = [xp.ascontiguousarray(m.reshape(len(m), -1).T) for m in ov]
    # B-matrix action sum_jb <jk||bc> b_jb, for kc of either spin.
    coulomb = sum(xp.einsum('pia,ria->rp', m, b) for m, b in zip(ov, vectors))
    other = [xp.einsum('rp,pkc->rkc', coulomb, m)
             - xp.stack([(m @ x.T @ m).sum(axis=0) for x in b]) for m, b in zip(ov, vectors)]
    external = [xp.einsum('ria,rib->rab', b, b) for b in vectors]
    internal = [xp.einsum('ria,rja->rij', b, b) for b in vectors]
    values = xp.zeros((nroot, 4, 2))
    # The indirect term uses unshifted MP2 amplitudes and does not depend
    # on the root, except through the final contractions.
    for s, (o, v) in enumerate(shape):
        vv, oo = xp.zeros((v, v)), xp.zeros((o, o))
        for rows in _strips(o, block):
            g = _pairs(flat[s], flat[s], rows, v, o, v)
            anti = g-g.swapaxes(2, 3)
            t = -anti/(gaps[s][rows, None, :, None]+gaps[s][None, :, None, :])
            vv -= .5*(anti.reshape(-1, v).T @ t.reshape(-1, v))
            # The strip index plays k in sum_kbc <kj||cb> t_ki^cb.
            oo -= .5*(t.transpose(1, 0, 2, 3).reshape(o, -1)
                      @ anti.transpose(1, 0, 2, 3).reshape(o, -1).T)
            leg = vectors[s][:, rows].reshape(nroot, -1) @ t.transpose(0, 2, 1, 3).reshape(-1, o*v)
            values[:, 2, 0] += xp.sum(leg*other[s].reshape(nroot, -1), axis=1)
            del g, anti, t, leg
        values[:, 0, 0] += xp.einsum('rab,ba->r', external[s], vv)
        values[:, 1, 0] += xp.einsum('rij,ij->r', internal[s], oo)
    (oa, va), (ob, vb) = shape
    vva, vvb, oob = xp.zeros((va, va)), xp.zeros((vb, vb)), xp.zeros((ob, ob))
    for rows in _strips(oa, block):
        g = _pairs(flat[0], flat[1], rows, va, ob, vb)
        t = -g/(gaps[0][rows, None, :, None]+gaps[1][None, :, None, :])
        vva -= g.transpose(0, 1, 3, 2).reshape(-1, va).T @ t.transpose(0, 1, 3, 2).reshape(-1, va)
        vvb -= g.reshape(-1, vb).T @ t.reshape(-1, vb)
        oob -= t.transpose(1, 0, 2, 3).reshape(ob, -1) @ g.transpose(1, 0, 2, 3).reshape(ob, -1).T
        t = t.transpose(0, 2, 1, 3).reshape(-1, ob*vb)
        for left, right in ((vectors[0], other[1]), (other[0], vectors[1])):
            leg = left[:, rows].reshape(nroot, -1) @ t
            values[:, 2, 1] += xp.sum(leg*right.reshape(nroot, -1), axis=1)
        del g, t, leg
    # The alpha occupied block needs every alpha index, so strip over beta.
    ooa = xp.zeros((oa, oa))
    for rows in _strips(ob, block):
        g = _pairs(flat[1], flat[0], rows, vb, oa, va)
        t = -g/(gaps[1][rows, None, :, None]+gaps[0][None, :, None, :])
        ooa -= t.transpose(1, 0, 2, 3).reshape(oa, -1) @ g.transpose(1, 0, 2, 3).reshape(oa, -1).T
        del g, t
    values[:, 0, 1] += (xp.einsum('rab,ba->r', external[0], vva)
                        + xp.einsum('rab,ba->r', external[1], vvb))
    values[:, 1, 1] += (xp.einsum('rij,ij->r', internal[0], ooa)
                        + xp.einsum('rij,ij->r', internal[1], oob))

    closest = []
    for r, w in enumerate(host(energies)):
        rotated = [b[r] @ f[:, o:, o:]-f[:, :o, :o] @ b[r]
                   for f, b, (o, _) in zip(factors, vectors, shape)]
        rotated = [xp.ascontiguousarray(d.reshape(len(d), -1).T) for d in rotated]
        nearest = xp.asarray(xp.inf)
        blocks = [(0, 0, rows) for rows in _strips(oa, block)]
        blocks += [(1, 1, rows) for rows in _strips(ob, block)]
        blocks += [(0, 1, rows) for rows in _strips(oa, block)]
        for s, q, rows in blocks:
            (o, v), (n, m) = shape[s], shape[q]
            shifted = gaps[s][rows, None, :, None]+gaps[q][None, :, None, :]-w
            nearest = xp.minimum(nearest, abs(shifted).min())
            if float(nearest) <= denom_tol:
                raise ValueError('CIS(D) pole in a shifted doubles denominator')
            u = (_pairs(rotated[s], flat[q], rows, v, n, m)
                 + _pairs(flat[s], rotated[q], rows, v, n, m))
            if s == q:
                u = u-u.swapaxes(2, 3)
                values[r, 3, 0] -= .25*xp.sum(u*u/shifted)
            else:
                values[r, 3, 1] -= xp.sum(u*u/shifted)
            del u, shifted
        closest.append(nearest)
    return values, xp.stack(closest)


def _unrestricted(td, auxbasis, block_size, denom_tol, root_tol, *, ks, projection='x+y', rs=None):
    """Unscaled RI terms for UHF CIS or a checked UKS double-hybrid parent."""
    from . import _utd
    from ._frozen_td import _Window, _project_action, core_windows
    _check_controls(block_size, denom_tol, root_tol)
    mf, mol = td._scf, td.mol
    if (hasattr(mf, 'xc') != ks
            or getattr(td, 'with_solvent', None) is not None
            or hasattr(mol, 'lattice_vectors') or mol.cart or np.any(mol.atom_charges() == 0)
            or getattr(mf, 'mm_mol', None) is not None):
        method = 'UKS' if ks else 'UHF CIS'
        raise NotImplementedError(f'requires molecular {method} in a spherical basis')
    frozen = getattr(td, 'frozen', None)
    # A GPU window response keeps the all-orbital object that it projects.
    plain = copy(getattr(td, '_td', td))
    plain.frozen = None
    nelec, nmo, tda = _utd.reference(plain)
    if not ks and not tda:
        raise NotImplementedError('only real CIS (TDA) amplitudes are supported')
    parent = parent_info(mf)
    xp = array_module(mf.mo_coeff[0])
    occ = host(mf.mo_occ)
    if isinstance(td, _SelectedResponse):
        ncore, windows = None, td._windows
        orders = [w.occupied + w.virtual for w in windows]
    else:
        ncore = core_count(frozen, occ[0]+occ[1], min(nelec))
        windows = [_Window(n-ncore, nmo-n, slice(0, n-ncore), slice(0, nmo-n)) for n in nelec]
        orders = [slice(ncore, None)] * 2
    energies, x, y = _utd._existing(td, windows, tda, xp)
    metric = x @ x.T if tda else x @ x.T-y @ y.T
    if not bool(xp.allclose(metric, xp.eye(len(energies)), atol=1e-6, rtol=0)):
        raise ValueError('alpha and beta amplitudes violate the joint X,Y normalization')
    # Test both response equations even if the doubles use X alone.
    flat = x if tda else xp.hstack((x, y))
    if isinstance(td, _SelectedResponse):
        flat = td.pack(flat)
        action = td.gen_vind()[0]
    else:
        action = plain.gen_vind()[0]
    if ncore:
        action = _project_action(action, core_windows(ncore, nelec, nmo), tda, xp)
    error = host(abs(action(flat)-xp.asarray(energies)[:, None]*flat).max(axis=1))
    if not np.isfinite(error).all() or error.max() > root_tol:
        raise ValueError('response eigenvector residual exceeds root_tol')
    if not tda and projection == 'x+y':
        x = x+y
    vectors, channels, start = [], [], 0
    gaps, coefficients = [], []
    for w, c, e, order in zip(windows, mf.mo_coeff, mf.mo_energy, orders):
        block = x[:, start:start+w.size].reshape((len(energies),)+w.shape)
        start += w.size
        vectors.append(block)
        active = c[:, order]
        eps = xp.asarray(e)[order] if isinstance(order, slice) else xp.asarray(e)[list(order)]
        n = w.shape[0]
        channels.append(_utd.Channel(active[:, :n], active[:, n:], block, block, block))
        gaps.append(eps[None, n:]-eps[:n, None])
        coefficients.append(active)
    if not all(bool(xp.all(xp.isfinite(g) & (g > 0))) for g in gaps):
        raise ValueError('a positive reference orbital gap is required')
    auxbasis = _doubles_basis(mol, auxbasis)
    factors = [_factors(mol, c, auxbasis, xp, rs) for c in coefficients]
    terms, closest = _spin_terms(factors, gaps, energies, vectors, xp, block_size, denom_tol)
    terms = host(terms)
    if not np.isfinite(terms).all():
        raise RuntimeError('nonfinite RI-CIS(D) correction')
    # No excited-state <S^2> is assigned to a full response vector.
    s2 = _utd.spin_square(mf, _utd.States(tuple(channels), energies, tda, error))
    components = np.column_stack((terms[:, :3].sum(axis=1), terms[:, 3]))
    return dict(uncorrected=np.array(energies, dtype=float), components=components,
                channels=_CHANNELS, external=terms[:, 0], internal=terms[:, 1], v3=terms[:, 2],
                direct=terms[:, 3], min_abs_denominator=host(closest),
                backend='cpu' if xp is np else 'gpu', root_residual=error, tda=tda,
                singlet=None, reference='UKS' if ks else 'UHF', s2=s2.get('s2'), reference_s2=s2['reference_s2'],
                naux=len(factors[0]), auxbasis=auxbasis, ncore=ncore, **parent)


def _evaluate(td, auxbasis, block_size, denom_tol, root_tol, *, ks, projection='x+y', rs=None):
    """Unscaled RI terms for RHF CIS or a checked double-hybrid parent."""
    _check_controls(block_size, denom_tol, root_tol)
    mf = td._scf
    mol, occ, no = _reference(mf)
    if (hasattr(mf, 'xc') != ks or not isinstance(getattr(td, 'singlet', None), (bool, np.bool_))
            or getattr(td, 'with_solvent', None) is not None
            or hasattr(mol, 'lattice_vectors') or mol.cart or np.any(mol.atom_charges() == 0)
            or getattr(mf, 'mm_mol', None) is not None):
        method = 'RKS' if ks else 'RHF CIS'
        raise NotImplementedError(f'requires molecular {method} in a spherical basis')
    parent = parent_info(mf)
    xp = array_module(mf.mo_coeff)
    nv = len(occ)-no
    if isinstance(td, _SelectedResponse):
        ncore = None
        no, nv = td._windows[0].shape
        order = np.asarray(td.occupied + td.virtual)
    else:
        ncore = core_count(getattr(td, 'frozen', None), occ, no)
        if ncore and td.xy and td.xy[0][0].shape != (no-ncore, nv):
            raise NotImplementedError('solve the response in the frozen space before applying doubles')
        no -= ncore
        order = np.argsort(-occ, kind='stable')[ncore:]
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
    if isinstance(td, _SelectedResponse):
        flat = td.pack(flat)
    vind, _ = td.gen_vind()
    error = host(abs(vind(flat)-xp.asarray(energies)[:, None]*flat).max(axis=1))
    if not np.isfinite(error).all() or error.max() > root_tol:
        raise ValueError('response eigenvector residual exceeds root_tol')
    eps = xp.asarray(mf.mo_energy)[order]
    gap = eps[None, no:]-eps[:no, None]
    if not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('a positive reference orbital gap is required')
    auxbasis = _doubles_basis(mol, auxbasis)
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
                singlet=bool(td.singlet), reference='RKS' if ks else 'RHF', naux=len(factors), auxbasis=auxbasis,
                ncore=ncore, **parent)
