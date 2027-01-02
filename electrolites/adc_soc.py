"""Spin-resolved EE-ADC(2) densities and molecular spin-orbit state interaction.

Use run(mf) with a canonical RHF reference or mix(singlets, triplets)
with two matched valence or CVS adc_ee.solve results. densities(...) exposes
the same spin tensors for ordered one-body densities and repeated mixes.
See docs/M3_ADC_SOC.md and docs/M3_ADC_CVS_SOC.md for phases, orders and limits.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from pyscf.adc import radc
from pyscf.data import nist

from . import (_adc_esa as isr, _adc_spin, adc_ee, adc_ops, adc_population,
               radc_count, soc_td, somf, uadc_count)
from ._adc_core_valence import _same_molecule
from ._population import array_module, host

__all__ = ['densities', 'mix', 'run', 'Transitions', 'Spectrum']


@dataclass
class Spectrum(soc_td.Spectrum):
    """Energies in hartree, dipoles relative to the spin-free ground state.

    The first state is the reference followed by all excited singlets,
    then each triplet in M = +1, 0, -1 order. After mixing the states
    are in ascending energy order. All results are host arrays.
    """
    unmixed_dipoles: np.ndarray

    @property
    def socc_cm(self):
        """Frobenius norm over all M,M' for each pair of spatial roots, cm^-1."""
        starts = [i for i, (_, s, m) in enumerate(self.labels) if m == s]
        a = np.add.reduceat(abs(self.soc)**2, starts, axis=0)
        return np.sqrt(np.add.reduceat(a, starts, axis=1))*nist.HARTREE2WAVENUMBER

    def grouped(self, tol=1.e-8):
        """Summed strengths and average parent weights within mixed bands.

        tol is an adjacent-gap tolerance in hartree. Gaps are reported
        at the arithmetic centroid. Strengths use the individual gaps.
        f_ss and f_tt resolve the two spin-conserving dipole blocks
        relative to the spin-free reference. Add f_interference for
        the observable f_length. Pass this result to adc_ops.spectrum
        or adc_ops.polarized with the length gauge.
        """
        if isinstance(tol, bool) or not isinstance(tol, Real) or not np.isfinite(tol) or tol < 0:
            raise ValueError('require a nonnegative finite energy tolerance')
        if self.energies[1]-self.energies[0] <= tol:
            raise ValueError('require a nondegenerate lowest mixed state')
        split = np.flatnonzero(np.diff(self.energies[1:]) > tol)+1
        starts = np.r_[0, split]
        sizes = np.diff(np.r_[starts, len(self.energies)-1])
        gaps = self.energies[1:]-self.energies[0]
        energy = np.add.reduceat(gaps, starts)/sizes
        mu = self.dipoles[:, 0, 1:].T
        tensor = 2*gaps[:, None, None]*(mu[:, :, None]*mu[:, None, :].conj()).real

        def path(block):
            v = self.vectors[block]
            return v[:, 0].conj() @ self.unmixed_dipoles[:, block, block] @ v[:, 1:]

        def strength(a, b):
            power = (a.conj()*b).real.sum(axis=0)
            return np.add.reduceat((2./3.)*gaps*power, starts)

        k = self.metadata['nsinglets']+1
        a, b = path(slice(k)), path(slice(k, None))
        return dict(groups=tuple(tuple(range(int(i)+1, int(i+n)+1))
                                 for i, n in zip(starts, sizes, strict=True)),
                    energy=energy, energy_ev=energy*nist.HARTREE2EV,
                    f_length=np.add.reduceat(self.oscillator_strengths, starts),
                    f_length_tensor=np.add.reduceat(tensor, starts, axis=0),
                    f_ss=strength(a, a), f_tt=strength(b, b), f_interference=2.*strength(a, b),
                    weights=np.add.reduceat(self.weights[:, 1:], starts, axis=1)/sizes)


@dataclass
class Transitions:
    """Reduced densities for a matched pair of ADC solves on the same device.

    labels gives (parent, S, M) and spin_free gives the excitation energy
    in hartree for each interaction-basis index. The total ground-state
    density is reference in the AO basis. Private blocks use creation
    rows, annihilation columns in the active singlet MO basis.
    """
    labels: tuple
    spin_free: np.ndarray
    mol: object
    metadata: dict
    _coeff: object = field(repr=False)
    _mp: object = field(repr=False)
    _core: object = field(repr=False)
    _ss: object = field(repr=False)
    _tt: object = field(repr=False)
    _ts_spin: object = field(repr=False)
    _tt_spin: object = field(repr=False)

    @property
    def reference(self):
        """Fixed-orbital spin-summed MP2 ground density including frozen core."""
        return host(self._core + self._coeff @ self._mp @ self._coeff.T)

    def density(self, bra, ket, *, ao_repr=True, relative=False):
        """Return D[t,s,q,p] = <bra|create(p,s) destroy(q,t)|ket>.

        Use zero-based positions in labels, including the ground state
        at position zero. The result is a host array in AO or active
        MO coordinates. On the diagonal relative=True subtracts the
        ground density. Spin order is alpha, beta.
        """
        if any(isinstance(i, bool) or not isinstance(i, Integral) or
               not 0 <= i < len(self.labels) for i in (bra, ket)):
            raise ValueError('use zero-based positions in labels')
        if not all(isinstance(v, (bool, np.bool_)) for v in (ao_repr, relative)):
            raise TypeError('ao_repr and relative must be booleans')
        if bra < ket:
            return self.density(ket, bra, ao_repr=ao_repr, relative=relative).transpose(1, 0, 3, 2)
        i, s, m = self.labels[bra]
        j, t, n = self.labels[ket]
        xp = array_module(self._ss)
        k = len(self._ss)
        d = xp.zeros((2, 2) + self._mp.shape)
        if s == t and m == n:
            a = self._ss[i, j] if not s else self._tt[i-k, j-k]
            d[0, 0] = d[1, 1] = .5*a.T
        if s:
            if t:
                # The vector operator between triplets is proportional to S.
                z = self._tt_spin[i-k, j-k].T
                if m == n:
                    d[0, 0] += m*z
                    d[1, 1] -= m*z
                elif abs(m-n) == 1:
                    d[int(m > n), int(n > m)] = np.sqrt(2.)*z
            else:
                z = self._ts_spin[i-k, j].T
                if m == 0:
                    d[0, 0], d[1, 1] = z, -z
                else:
                    d[int(m > 0), int(m < 0)] = -m*np.sqrt(2.)*z
        absolute = bra == ket and not relative
        if absolute:
            d[0, 0] += .5*self._mp
            d[1, 1] += .5*self._mp
        if ao_repr:
            d = self._coeff @ d @ self._coeff.T
            if absolute:
                d[0, 0] += .5*self._core
                d[1, 1] += .5*self._core
        return host(d)

    def mean_density(self, mean_field):
        """AO density for molecular SOMF, with one vote per spatial state in average."""
        if mean_field == 'mp2':
            return self.reference
        c = self._coeff
        if mean_field == 'scf':
            occupied = c[:, :self.metadata['nocc']]
            return host(self._core + 2.*occupied @ occupied.T)
        if mean_field == 'average':
            delta = self._ss.trace(axis1=0, axis2=1) + self._tt.trace(axis1=0, axis2=1)
            return host(self._core + c @ (self._mp + delta/(len(self._ss)+len(self._tt))) @ c.T)
        raise ValueError("mean_field must be 'scf', 'mp2' or 'average'")

    def _soc(self, z, *, with_reference=True):
        """Contract i z dot s. A CVS intermediate block excludes the reference."""
        xp = array_module(self._ss)
        c = self._coeff
        z = xp.asarray(z)
        if (z.shape != (3, self.mol.nao, self.mol.nao) or z.dtype.kind not in 'fiu'
                or not bool(xp.isfinite(z).all())
                or not bool(xp.allclose(z, -z.swapaxes(1, 2), atol=1.e-12, rtol=0.))):
            raise ValueError('expected three finite real antisymmetric AO matrices')
        z = c.T @ z @ c
        # soc_td._spin_matrix takes minus the M=0 triplet-singlet
        # longitudinal vector. Its triplet-triplet coefficient uses M=+1.
        ts = _contract(z, self._ts_spin)
        if not with_reference:
            ts = ts[:, :, 1:]
        so = host(soc_td._spin_matrix(-ts, _contract(z, self._tt_spin), xp))
        if not np.isfinite(so).all() or not np.allclose(so, so.conj().T, rtol=0., atol=1.e-11):
            raise ArithmeticError('nonfinite or non-Hermitian SOC matrix')
        return so

    def _scalar(self, ao):
        """Three spin-independent AO operators in the unmixed state basis."""
        xp = array_module(self._ss)
        c = self._coeff
        op = c.T @ xp.asarray(ao) @ c
        k = len(self._ss)
        mat = xp.zeros((3, len(self.labels), len(self.labels)), dtype=op.dtype)
        mat[:, :k, :k] = _contract(op, self._ss)
        mat[:, k:, k:] = xp.kron(_contract(op, self._tt), xp.eye(3))
        return host(mat)

    def interact(self, z, *, origin=None):
        """Use supplied real antisymmetric AO integrals z[3,nao,nao].

        The physical operator is i z dot s, in hartree, including
        the relativistic prefactor in z. origin is a point in bohr.
        """
        so = self._soc(z)
        origin = np.zeros(3) if origin is None else np.asarray(origin)
        if origin.shape != (3,) or origin.dtype.kind not in 'fiu' or not np.isfinite(origin).all():
            raise ValueError('origin must be a finite Cartesian point in bohr')
        with self.mol.with_common_orig(origin):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        mu = -self._scalar(r)
        if (not np.isfinite(mu).all()
                or not np.allclose(mu, mu.swapaxes(1, 2), rtol=0., atol=1.e-10)):
            raise ArithmeticError('nonfinite or non-Hermitian dipole matrix')
        e, u = np.linalg.eigh(np.diag(self.spin_free) + so)
        if e[1]-e[0] <= 1.e-10:
            raise ValueError('a unique mixed ground state is required for absorption')
        info = dict(self.metadata, method='supplied', origin=origin.copy())
        return Spectrum(self.labels, self.spin_free.copy(), so, e, u, u.conj().T @ mu @ u, info, mu)

    def mix(self, *, method='exact', somf_device='auto', mean_field='scf',
            somf_auxbasis='def2-universal-jfit', origin=None):
        """Assemble a Breit-Pauli one-electron or molecular SOMF interaction.

        The exact two-electron part supports explicit CPU and GPU devices.
        The nuclear integrals and auxiliary-basis fits are CPU operations.
        """
        z, info = _operator(self, method, somf_device, mean_field, somf_auxbasis)
        result = self.interact(z, origin=origin)
        result.metadata.update(info)
        return result


def _contract(op, dm):
    m, n = dm.shape[:2]
    return (op.reshape(3, -1) @ dm.reshape(m*n, -1).T).reshape(3, m, n)


def _operator(data, method, somf_device, mean_field, somf_auxbasis):
    if method not in ('1e', 'exact', 'ri', 'ri1x', 'rijk'):
        raise ValueError("use method='1e', 'exact', 'ri', 'ri1x' or 'rijk'")
    device = somf.resolve_device(data.mol, somf_device)
    if method not in ('exact', 'ri'):
        if somf_device == 'gpu':
            raise ValueError('GPU SOMF requires an exact Coulomb or exchange term')
        device = 'cpu'
    if method == '1e' and mean_field != 'scf':
        raise ValueError('a one-electron operator has no mean-field choice')
    z = somf.somf_integrals(data.mol, data.mean_density(mean_field), method,
                            auxbasis=somf_auxbasis, device=device)
    return z, dict(method=method, somf_device=device,
                   mean_field=None if method == '1e' else mean_field,
                   somf_auxbasis=somf_auxbasis if method.startswith('ri') else None)


def _close(xp, a, b, message, atol=1.e-8):
    if (a.shape != b.shape or a.dtype.kind != 'f' or not bool(xp.isfinite(a).all())
            or not bool(xp.allclose(a, b, atol=atol, rtol=0.))):
        raise ValueError(message)


def _projection(singlets, triplets):
    """Require the same selected holes, MP reference and double-hole policy."""
    a, b = singlets._adc_es, triplets._adc_es
    selected, both = radc_count._core(singlets, a)
    masks = uadc_count._core(triplets, b)
    if (selected is None) != (masks is None):
        raise ValueError('cannot mix CVS and valence states')
    if selected is None:
        return
    core = singlets.core_orbitals
    if (getattr(a, 'cvs_core_orbitals', None) != core
            or getattr(b, 'cvs_core_orbitals', None) != (core, core)
            or not all(np.array_equal(m, selected) for m in masks)
            or singlets.correlate_core != triplets.correlate_core
            or both != triplets.include_double_core):
        raise ValueError('use the same CVS holes, core correlation and double-core choice')
    eps = host(a.mo_energy)[:a._nocc]
    if not selected.all() and np.min(abs(eps[selected, None]-eps[~selected])) <= 1.e-7:
        raise ValueError('the CVS selection cuts a degenerate occupied group')


def _device_residual(adc, states):
    """Reapply the selected action on CUDA, including externally supplied windows."""
    xp, es = states.xp, states.es
    if states.restricted:
        eris = adc.transform_integrals() if adc.with_df is not None else adc._conventional(False)
        sigma = es.matvec(es.get_imds(eris), eris)
        space = adc._space.device()
    else:
        _, module, _ = uadc_count._parent(adc)
        eris = uadc_count._integrals(adc, es, adc._core_masks, xp)
        sigma = module.matvec(es, module.get_imds(es, eris), eris)
        rows = xp.asarray(adc.configuration_indices)
    for i, e in enumerate(es.E):
        v = xp.asarray(es.U[:, i])
        error = sigma(v.copy()) - e*v
        if states.restricted:
            error = space.projected_residual(v, error)
        else:
            # radc_triplet._check_vectors has checked all unselected rows.
            error = error[rows]
        if not float(xp.linalg.norm(error)) <= es.tol_residual*max(1., float(xp.linalg.norm(v))):
            raise RuntimeError('CVS root exceeds the residual tolerance')


def _validate(singlets, triplets, verify_count):
    """Match both physical root windows and the canonical orbital frames."""
    if not isinstance(verify_count, (bool, np.bool_)):
        raise TypeError('verify_count must be boolean')
    if (not isinstance(singlets, radc.RADC)
            or not hasattr(getattr(triplets, '_adc_es', None), 'triplet_dimension')):
        raise TypeError('use restricted singlets and projected RHF triplets, in that order')
    if any(getattr(adc, 'method_type', None) != 'ee' for adc in (singlets, triplets)):
        raise NotImplementedError('use neutral EE-ADC(2) states')
    if not _same_molecule(singlets.mol, triplets.mol):
        raise ValueError('require the same geometry and AO basis')
    a, b = singlets.with_df, triplets.with_df
    if a is not b and (a is None or b is None or a.auxmol is None or b.auxmol is None
                       or not _same_molecule(a.auxmol, b.auxmol)):
        raise ValueError('use the same ADC correlation fit for both spins')
    mask = host(singlets.get_frozen_mask())
    if not np.array_equal(host(triplets.get_frozen_mask()), np.stack((mask, mask))):
        raise ValueError('use identical frozen indices')
    mf = singlets._scf
    adc_ee._reference(mf, False, np.flatnonzero(~mask), False)
    eps, c = mf.mo_energy, mf.mo_coeff
    if not mask.all() and np.min(abs(eps[mask, None]-eps[~mask])) <= 1.e-7:
        raise ValueError('a frozen boundary cuts a degenerate orbital group')
    left, right = (adc_ops._states(adc, None, True, 1.e-8) for adc in (singlets, triplets))
    if left.xp is not right.xp:
        raise ValueError('singlet and triplet ADC must use the same backend')
    _projection(singlets, triplets)
    x, y = left.es, right.es
    _close(np, host(x.mo_coeff_hf), c, 'changed RHF orbitals')
    _close(np, host(x.mo_energy), eps[mask], 'changed RHF energies')
    ct = host(y.mo_coeff_hf)
    if ct.shape != (2,) + c.shape:
        raise ValueError('mismatched triplet orbital dimensions')
    signs = np.sign((c*ct[0]).sum(axis=0))
    _close(np, ct, np.stack((c*signs, c*signs)), 'use the same ordered RHF orbitals')
    for i, e in enumerate((y.mo_energy_a, y.mo_energy_b)):
        _close(np, host(e), eps[mask], 'mismatched canonical orbital energies')
        _close(np, host(y.mo_coeff[i]), ct[i][:, mask], 'changed triplet orbitals')
    for adc, states, counter in ((singlets, left, radc_count), (triplets, right, uadc_count)):
        es = states.es
        if states.xp is not np and hasattr(es, 'cvs_core_orbitals'):
            _device_residual(adc, states)
        e = host(es.E)
        if np.any(np.diff(e) < 0.):
            raise ValueError('use increasing ADC energies')
        if np.any(host(getattr(es, 'guard_energies', ())) <= e[-1]+1.e-8):
            raise ValueError('incomplete final ADC group, increase nroots')
        if verify_count and not counter.audit(adc, margin=max(1.e-6, 2*es.tol_residual))['complete']:
            raise ValueError('incomplete ADC spectrum, increase nroots or use adc_ee.solve')
    return left, right, signs[mask], c[:, ~mask & (mf.mo_occ > 0)]


def _common(left, right, signs):
    """Rotate the projected triplet into the singlet frame with real MO signs."""
    xp, x, y = left.xp, left.es, right.es
    _, s, t = isr._reference(x, xp, True, x.U.T)
    _, sy, ty = isr._reference(y, xp, False, y.U.T)
    t2 = isr._lift(xp.asarray(x.t2[1]))
    signs = xp.asarray(signs)
    phase = None
    if not bool(xp.all(signs == 1.)):
        phase = signs[:x._nocc, None]*signs[x._nocc:]

    def align(z):
        if phase is None:
            return z
        if z.ndim == 2:
            return z*phase
        return z*phase[:, None, :, None]*phase[None, :, None, :]

    for a, b in zip((*s, *t, *t2), (*sy, *ty, *y.t2[1]), strict=True):
        _close(xp, align(xp.asarray(b)), a, 'inconsistent closed-shell MP amplitudes', 1.e-9)
    shapes = (s[0].shape,)*2
    metric = isr._doubles(t, t)

    def root(i, restricted):
        es = x if restricted else y
        one, two = isr._unpack(xp.asarray(es.U[:, i]), shapes, restricted, xp)
        if not restricted and phase is not None:
            one, two = tuple(map(align, one)), tuple(map(align, two))
        return isr._root(one, two, t, metric, xp)

    def ground(i, restricted, r):
        alpha, beta = _adc_spin.ground(r, s, t2, xp)
        # A sign or rotation applied only to U or only to X would spoil
        # interference between borrowing through the initial and final state.
        message = 'ground moments disagree with the signed ADC eigenvectors'
        if restricted:
            _close(xp, xp.asarray(x.X[i]), np.sqrt(2.)*alpha, message)
            return alpha+beta
        for op, ref in zip(y.X, (alpha, beta), strict=True):
            _close(xp, signs[:, None]*xp.asarray(op[i])*signs, ref, message)
        return .5*(alpha-beta)

    def raised(r):
        return _adc_spin.raise_root(r, t, metric, xp)

    return root, ground, raised, (t, s, xp)


def _build(left, right, signs, frozen):
    xp, x, y = left.xp, left.es, right.es
    ns, nt = len(x.E), len(y.E)
    n = x._nocc + x._nvir
    root, ground, raised, args = _common(left, right, signs)
    ss = xp.zeros((ns+1, ns+1, n, n))
    tt = xp.empty((nt, nt, n, n))
    ts_spin = xp.empty((nt, ns+1, n, n))
    tt_spin = xp.empty_like(tt)
    weights = xp.empty(ns+nt)
    for i in range(ns):
        u = root(i, True)
        weights[i] = sum(xp.sum(amp**2) for amp in u.single)
        ss[0, i+1] = ground(i, True, u)
        ss[i+1, 0] = ss[0, i+1].T
        for j in range(i+1):
            v = u if j == i else root(j, True)
            a, b = isr._pair(u, v, *args)
            ss[i+1, j+1], ss[j+1, i+1] = a+b, (a+b).T
    for i in range(nt):
        u = root(i, False)
        weights[ns+i] = sum(xp.sum(amp**2) for amp in u.single)
        ts_spin[i, 0] = ground(i, False, u).T
        for j in range(ns):
            a, b = isr._pair(u, root(j, True), *args)
            ts_spin[i, j+1] = .5*(a-b)
        p = raised(u)
        for j in range(i+1):
            q = p if j == i else raised(root(j, False))
            a, b = _adc_spin.pair(p, q, *args)
            tt[i, j], tt[j, i] = a+b, (a+b).T
            tt_spin[i, j], tt_spin[j, i] = .5*(a-b), .5*(a-b).T
    for z in (ss, tt, ts_spin, tt_spin):
        target = xp.eye(nt) if z is tt_spin else xp.zeros(z.shape[:2])
        _close(xp, z.trace(axis1=2, axis2=3), target, 'invalid charge or spin trace')
        if not bool(xp.isfinite(z).all()):
            raise ArithmeticError('nonfinite ADC one-body density')
    levels, labels = soc_td._basis(host(x.E), host(y.E))
    mp = 2.*adc_population._reference(x, xp)
    core = xp.asarray(frozen)
    info = dict(backend='cpu' if xp is np else 'gpu', nocc=x._nocc, nsinglets=ns,
                ntriplets=nt, singles_weight=host(weights), fitted=x.with_df is not None)
    return Transitions(labels, levels, x.mol.copy(), info, xp.asarray(x.mo_coeff), mp,
                       2.*core @ core.T, ss, tt, ts_spin, tt_spin)


def densities(singlets, triplets, *, verify_count=True):
    """Compute all reduced one-particle matrices for matched ADC spectra.

    Use the same RHF orbitals, frozen selection, ADC fit and backend.
    CVS spectra require identical core orbitals and both CVS flags.
    By default check the physical counts of both input root windows.
    Both must contain complete spatial groups. Each projected triplet
    generates three sublevels in the returned interaction basis.
    """
    data = _build(*_validate(singlets, triplets, verify_count))
    data.metadata['verified_count'] = bool(verify_count)
    if hasattr(singlets._adc_es, 'cvs_core_orbitals'):
        data.metadata.update(core_orbitals=singlets.core_orbitals,
                             correlate_core=bool(singlets.correlate_core),
                             include_double_core=bool(singlets.include_double_core))
    return data


def mix(singlets, triplets, *, verify_count=True, **options):
    """Combine matched singlet and triplet spectra with Transitions.mix options."""
    return densities(singlets, triplets, verify_count=verify_count).mix(**options)


def run(mf, nroots=4, *, triplet_roots=None, gpu=False, frozen=None, auxbasis=None,
        verify_count=True, tol_residual=1.e-9, ncvs=None, core_orbitals=None,
        correlate_core=False, include_double_core=False, max_roots=None, **options):
    """Solve both spin sectors and mix the lowest complete spatial groups.

    nroots is the requested number of excited singlets. triplet_roots
    defaults to the same number. gpu selects ADC and ISR contractions,
    auxbasis the ADC fit. Pass Transitions.mix options for the separate
    SOMF method, auxiliary basis, density choice and device.

    Use ncvs or core_orbitals for CVS in both sectors, with the same
    choices as adc_ee.solve. The interaction basis then includes the
    reference and the selected neutral core states only. Converge the
    singlet and triplet windows independently.
    """
    if triplet_roots is None:
        triplet_roots = nroots
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    if not mf.istype('RHF') or mf.istype('KohnShamDFT') or mf.istype('ROHF'):
        raise TypeError('use a canonical RHF reference')
    settings = dict(frozen=frozen, auxbasis=auxbasis, gpu=gpu, tol_residual=tol_residual,
                    verify_count=verify_count, max_roots=max_roots,
                    ncvs=ncvs, core_orbitals=core_orbitals, correlate_core=correlate_core,
                    include_double_core=include_double_core)
    singlets = adc_ee.solve(mf, nroots, **settings)
    triplets = adc_ee.solve(mf, triplet_roots, triplet=True, **settings)
    # adc_ee.solve already counted and (when needed) extended both windows.
    data = densities(singlets, triplets, verify_count=False)
    data.metadata['verified_count'] = bool(verify_count)
    return data.mix(**options)
