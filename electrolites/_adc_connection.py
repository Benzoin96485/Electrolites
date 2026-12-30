"""Local transport of the valence EE-ADC(2) configuration labels.

The connection acts separately on the active occupied and active virtual
indices. It contains no singles/doubles mixing from orbital rotations or
derivative of the correlated ISR basis. See docs/M3_ADC_IC.md.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc

from . import (_adc_esa, _vibronic as vib, adc_vibration, radc_count,
               radc_grad, uadc_count, uadc_grad, uadc_population, vibrations)
from ._population import host


def _indices(roots, n):
    if isinstance(roots, Integral):
        roots = (roots,)
    if (not isinstance(roots, (tuple, list, np.ndarray)) or np.ndim(roots) != 1 or not len(roots)
            or any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < n
                   for i in roots) or len(set(roots)) != len(roots)):
        raise ValueError('choose distinct zero-based EE-ADC root indices')
    return tuple(map(int, roots))


def _threshold(value, name):
    x = vibrations._positive(value, name)
    if x > 1.:
        raise ValueError(f'{name} must be at most one')
    return x


def _separation(energies, roots, dimension, min_gap, residual):
    """Check only the external boundary. Internal degeneracies are allowed."""
    limit = max(1.e-7, 10.*residual, vib._nonnegative(min_gap, 'min_gap')/vib._WN)
    inside, outside = energies[list(roots)], np.delete(energies, roots)
    if len(energies) < dimension and inside.max() == energies.max():
        raise ValueError('include a buffer root above the selected EE-ADC manifold')
    gap = float(np.min(abs(inside[:, None]-outside), initial=np.inf))
    if gap <= limit:
        raise ValueError(f'EE-ADC group is not isolated (gap {gap*vib._WN:.6g} cm^-1). '
                         'Keep each degenerate group complete')
    return gap*vib._WN


def _fit(obj):
    fit = getattr(obj, 'with_df', None)
    return fit is not None, repr(getattr(fit, 'auxbasis', None))


@dataclass
class Frame:
    """Checked orthonormal columns and active orbital spaces of one ADC solve."""
    adc: object
    xp: object
    indices: tuple
    energies: np.ndarray
    dimension: int
    vectors: object
    shapes: tuple
    masks: tuple
    spin: str
    residual: float
    verify_count: bool
    evaluate: object

    @property
    def mf(self):
        return self.adc._scf

    @property
    def mol(self):
        return self.adc.mol

    @property
    def reference_energy(self):
        return float(self.adc.scf_energy + self.adc._adc_es.e_corr)

    @property
    def backend(self):
        return 'cpu' if self.xp is np else 'gpu'

    @property
    def singles(self):
        n = sum(i*a for i, a in self.shapes)
        return host(self.xp.sum(self.vectors[:n]**2, axis=0))

    @property
    def frozen(self):
        return tuple(tuple(np.flatnonzero(~m)) for m in self.masks)

    @property
    def coefficients(self):
        c = self.mf.mo_coeff
        return (c,) if self.spin == 'singlet' else tuple(c)


def _excited(adc):
    es = getattr(adc, '_adc_es', None)
    if (getattr(es, 'method_type', None) != 'ee' or getattr(es, 'method', None) != 'adc(2)'
            or hasattr(es, 'cvs_core_orbitals') or getattr(adc, 'ncvs', None) is not None):
        raise NotImplementedError('supply a completed valence EE-ADC(2) calculation')
    return es


def prepare(adc, roots, *, verify_count, root_tol, z_tol):
    """Recheck the specified columns. Use roots=None for all transport candidates."""
    if not isinstance(verify_count, (bool, np.bool_)):
        raise TypeError('verify_count must be boolean')
    root_tol = vibrations._positive(root_tol, 'root_tol')
    z_tol = vibrations._positive(z_tol, 'z_tol')
    es = _excited(adc)
    energies = host(es.E)
    if (energies.ndim != 1 or not energies.size or energies.dtype.kind != 'f'
            or not np.isfinite(energies).all() or np.any(np.diff(energies) < -1.e-10)
            or es.U.ndim != 2 or es.U.shape[1] != len(energies) or es.U.dtype.kind != 'f'):
        raise ValueError('expected ordered, finite, real EE-ADC eigenpairs')
    n = len(energies)
    indices = tuple(range(n)) if roots is None else _indices(roots, n)
    ids = np.array(indices)
    checked = min(n, int(ids.max()+2))
    if not np.all(energies > 1.e-7):
        raise ValueError('use positive excitation energies above the reference')
    if hasattr(es, 'conv') and not host(es.conv)[:checked].all():
        raise RuntimeError('unconverged EE-ADC roots')
    mf = adc._scf
    if (mf.mol.symmetry or not np.allclose(mf.get_hcore(), scf.hf.get_hcore(mf.mol),
                                           rtol=0., atol=1.e-10)):
        raise NotImplementedError('use the standard molecular Hamiltonian and disable spatial symmetry')
    mask = adc.get_frozen_mask()
    if isinstance(adc, radc.RADC):
        mod, counter = radc_grad, radc_count
        work, _, xp = mod._reference(adc)
        vectors, *args, residual = mod._validate(adc, es, xp, indices, root_tol)
        spin, masks = 'singlet', (mask,)
        shapes = ((es._nocc, es._nvir),)
        ns = es._nocc*es._nvir
        dimension = ns*(ns+3)//2
        numbers = [mf.mol.nelectron]
    else:
        mod, counter = uadc_grad, uadc_count
        xp, _, module, _ = uadc_population._backend(adc, energy_only=True)
        work = mod._reference(adc, es, xp, True)
        vectors, *args, residual = mod._vectors(adc, es, module, xp, ids, root_tol)
        spin = 'triplet' if hasattr(es, 'triplet_dimension') else 'uhf'
        dimension = getattr(es, 'triplet_dimension', es.U.shape[0])
        masks = tuple(mask)
        shapes = tuple(zip(es._nocc, es._nvir, strict=True))
        numbers = mf.nelec
    for m, e in zip(masks, np.atleast_2d(mf.mo_energy), strict=True):
        if not m.all() and np.min(abs(e[~m, None]-e[m])) <= 1.e-7:
            raise ValueError('a frozen boundary cuts a degenerate orbital group')
    if verify_count:
        # Include the upper buffer. A missing next root would overstate
        # the exterior gap even if every selected rank were correct.
        report = counter.audit(adc, nroots=checked, margin=max(1.e-6, 2*root_tol))
        if not report['complete']:
            raise RuntimeError('missing or incomplete EE-ADC roots, increase nroots')
    s = mf.mol.intor_symmetric('int1e_ovlp')

    def evaluate(vector=None, energy=0., skew=None):
        """Total gradient at fixed parallel labels, including MP2 and HF response."""
        dm, de, e, z, err = mod.response(
            adc, work, *args, None if vector is None else vector[:, None], True, z_tol, xp,
            None, expected_skew=skew)
        count = np.einsum('spq,pq->s', dm.reshape(-1, *s.shape), s)
        if (not abs(e-float(es.e_corr)-energy) <= 1.e-7
                or not np.allclose(count, numbers, atol=1.e-7, rtol=0.)):
            raise ArithmeticError('EE-ADC response fails energy or electron-count reconstruction')
        if not err <= max(1.e-7, 5*root_tol) or not np.isfinite(de).all():
            raise ArithmeticError(f'inconsistent orbital response (commutator error {err:.3g})')
        return de, z, err

    return Frame(adc, xp, indices, energies, dimension, vectors, shapes, masks, spin, residual,
                 bool(verify_count), evaluate)


def _transition(frame, i, j):
    """One-body blocks generating rotations among active holes or particles."""
    restricted = frame.spin == 'singlet'
    shapes = frame.shapes*2 if restricted else frame.shapes

    def root(k):
        return _adc_esa._unpack(frame.vectors[:, k], shapes, restricted, frame.xp)

    u, d = root(i)
    v, e = root(j)
    ss, dd = _adc_esa._singles(u, v), _adc_esa._doubles(d, e)
    pairs = tuple((s[0]+t[0], s[1]+t[1]) for s, t in zip(ss, dd, strict=True))
    if restricted:
        return (tuple(a+b for a, b in zip(*pairs, strict=True)),)
    return pairs


def _commutator(frame, i, j):
    """Skew of the orbital derivative for the normalized sum of roots i,j."""
    es = frame.energies[list(frame.indices)]
    delta = es[i]-es[j]
    result = []
    for mask, (oo, vv) in zip(frame.masks, _transition(frame, i, j), strict=True):
        active = np.flatnonzero(mask)
        split = len(oo)
        skew = frame.xp.zeros((len(mask), len(mask)))
        for block, part in ((oo, active[:split]), (vv, active[split:])):
            skew[np.ix_(part, part)] = delta*(block-block.T)
        result.append(skew)
    return result[0] if frame.spin == 'singlet' else result


def _ao_term(frame, skew, bra):
    """Commutator with the antisymmetric ket AO connection at fixed labels."""
    gen = (skew,) if frame.spin == 'singlet' else skew
    ao = sum(c @ host(k) @ c.T for c, k in zip(frame.coefficients, gen, strict=True))
    return -.5*np.stack([np.einsum('xpq,pq->x', bra[:, :, p:q], ao[:, p:q])
                          for _, _, p, q in frame.mol.aoslice_by_atom()])


def gradients(frame, etf):
    """Polarize the symmetrically transported Rayleigh-quotient derivative."""
    if not isinstance(etf, (bool, np.bool_)):
        raise TypeError('etf must be boolean')
    ref, zmax, emax = frame.evaluate()
    omega = frame.energies[list(frame.indices)]
    n = len(omega)
    g = np.empty((n, n, *ref.shape))
    if not etf:
        bra = frame.mol.intor('int1e_ipovlp', comp=3)
    for i, x in enumerate(frame.vectors.T):
        for j in range(i, -1, -1):
            mixed = j != i
            vector = (x+frame.vectors[:, j])/np.sqrt(2.) if mixed else x
            skew = _commutator(frame, i, j) if mixed else None
            value, z, err = frame.evaluate(vector, .5*(omega[i]+omega[j]), skew)
            zmax, emax = max(zmax, z), max(emax, err)
            if mixed:
                value -= .5*(g[i, i]+g[j, j])
                if not etf:
                    value += _ao_term(frame, skew, bra)
            g[i, j] = g[j, i] = value
    return g, ref, zmax, emax


def _orbitals(a, b, etf, threshold):
    """Polar maps from the displaced active MO indices to the reference."""
    def key(frame):
        return (frame.spin, frame.frozen, adc_vibration._model(frame.mol), _fit(frame.adc),
                _fit(frame.mf), frame.shapes)

    if key(a) != key(b):
        raise ValueError('keep atoms, orbitals, basis, fit, charge and spin model fixed')
    if not isinstance(etf, (bool, np.bool_)):
        raise TypeError('etf must be boolean')
    cross = gto.intor_cross('int1e_ovlp', a.mol, b.mol)
    metric = .5*(a.mf.get_ovlp()+b.mf.get_ovlp()) if etf else cross
    maps = []
    floor = 1.
    for spin, (c, d, mask, (o, v)) in enumerate(zip(
            a.coefficients, b.coefficients, a.masks, a.shapes, strict=True)):
        overlap = c.T @ cross @ d
        active = np.flatnonzero(mask)
        frozen = np.flatnonzero(~mask)
        n = int(np.count_nonzero(np.atleast_2d(a.mf.mo_occ)[spin]))
        pair = []
        # Test physical overlaps even when the selected convention uses
        # the endpoint mean of AO metrics rather than their cross integral.
        for ids in (active[:o], active[o:], frozen[frozen < n], frozen[frozen >= n]):
            if not len(ids):
                continue
            physical = overlap[np.ix_(ids, ids)]
            floor = min(floor, float(np.linalg.svd(physical, compute_uv=False)[-1]))
            if mask[ids[0]]:
                u, s, vt = np.linalg.svd(c[:, ids].T @ metric @ d[:, ids] if etf else physical)
                if s[-1] <= 1.e-10:
                    raise ValueError('singular orbital transport map')
                pair.append(a.xp.asarray(u @ vt))
        maps.append(pair)
    if floor < threshold-1.e-12:
        raise ValueError(f'orbital space lost overlap (smallest cosine {floor:.6g})')
    return maps, floor


def _rotate(frame, vectors, maps):
    """Lift the active orbital maps to 1p1h and 2p2h label space, one ket at a time."""
    xp = frame.xp

    def four(d, first, second):
        a, v = maps[first]
        b, w = maps[second]
        # Cycle the leading axis to the end after each rotation. This
        # keeps every intermediate at the size of a doubles tensor.
        for block in (a, b, v, w):
            d = xp.tensordot(d, block, axes=(0, 1))
        return d

    for column in vectors.T:
        if frame.spin == 'singlet':
            o, v = frame.shapes[0]
            a, b = maps[0]
            single = a @ column[:o*v].reshape(o, v) @ b.T
            d = four(column[o*v:].reshape(o, o, v, v), 0, 0)
            # Apply the physical restricted metric on this side.
            yield xp.concatenate((single.ravel(), (d-.5*d.swapaxes(2, 3)).ravel()))
        else:
            u, d = _adc_esa._unpack(column, frame.shapes, False, xp)
            terms = [(a @ v @ b.T).ravel() for v, (a, b) in zip(u, maps, strict=True)]
            for tag, left, right in ((0, 0, 0), (1, 0, 1), (2, 1, 1)):
                tensor = four(d[tag], left, right)
                if left == right:
                    i, j = np.tril_indices(tensor.shape[0], -1)
                    a, b = np.tril_indices(tensor.shape[2], -1)
                    tensor = tensor[i[:, None], j[:, None], a, b]
                terms.append(tensor.ravel())
            yield xp.concatenate(terms)


def align(a, b, other_roots, *, etf, min_gap, min_overlap, orbital_threshold, ambiguity_tol):
    """Right rotation of a complete displaced group into the reference gauge."""
    threshold = _threshold(min_overlap, 'min_overlap')
    margin = vib._nonnegative(ambiguity_tol, 'ambiguity_tol')
    if len(b.energies) < len(a.indices):
        raise ValueError('not enough displaced roots to span the reference manifold')
    maps, score = _orbitals(a, b, etf, _threshold(orbital_threshold, 'orbital_threshold'))
    x = b.vectors if a.xp is b.xp else a.xp.asarray(host(b.vectors))
    overlap = host(a.xp.column_stack([a.vectors.T @ col for col in _rotate(a, x, maps)]))
    weights = np.linalg.norm(overlap, axis=0)
    n = len(a.indices)
    ids = (_indices(other_roots, len(b.energies)) if other_roots is not None
           else tuple(sorted(map(int, np.argsort(-weights, kind='stable')[:n]))))
    if len(ids) != n:
        raise ValueError('match electronic manifold dimensions at both geometries')
    gap = _separation(b.energies, ids, b.dimension, min_gap, b.residual)
    selected = overlap[:, ids]
    u, s, vt = np.linalg.svd(selected)
    if s[0] > 1.+1.e-7:
        raise ArithmeticError('transport is inconsistent with the ADC metric')
    if s[-1] < threshold-1.e-12:
        raise ValueError(f'EE-ADC manifold lost overlap (smallest cosine {s[-1]:.6g})')
    # Compare with the entire computed complement. This bound is unchanged
    # by rotations of excluded degenerate eigenvectors.
    rest = np.delete(overlap, ids, axis=1)
    competitor = float(np.linalg.norm(rest, ord=2)) if rest.size else 0.
    if s[-1]-competitor <= margin:
        raise ValueError('ambiguous EE-ADC transport, reduce the step or enlarge the manifold')
    rotation = vt.T @ u.T
    h = rotation.T @ (b.energies[list(ids), None]*rotation)
    return dict(roots=a.indices, other_roots=ids, overlap=selected, rotation=rotation,
                transported_overlap=selected @ rotation, singular_values=s,
                orbital_overlap=score, competitor=competitor, separation=gap,
                max_leakage=max(0., 1.-float(s[-1])**2), etf=bool(etf),
                hamiltonian=h*vib._WN, reference_energy=b.reference_energy,
                total_hamiltonian=h+np.eye(n)*b.reference_energy)
