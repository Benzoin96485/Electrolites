"""Independent state-interaction controls with spin-orbital determinants or adcc.

python -m benchmarks.adc_soc [--gpu] [--adcc]
python -m benchmarks.adc_soc --window [--gpu]
"""
import argparse
import json
from itertools import combinations
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from pyscf import df
from pyscf.data import nist

from electrolites import adc_ee, adc_soc, soc_td
from . import soc_td_bench
from .radc_cvs import external_states
from .radc_triplet import reference
from .uadc_xas import _bits, _excite, _interaction


def _ladder(x, up):
    """Act on Slater determinants with S+ or S-, including fermion signs."""
    out = {}
    for det, row in x.items():
        for q in _bits(det):
            p = q ^ 1
            if (q % 2 == up) and not (det >> p) & 1:
                bra, phase = _excite(det, [q], [p])
                out[bra] = out.get(bra, 0.) + phase*row
    return out


def _multiplets(y, ns):
    """Keep singlet columns and expand each M=0 triplet into three columns."""
    t = {k: row[ns:] for k, row in y.items()}
    up, down = _ladder(t, True), _ladder(t, False)
    out = {}
    for k in y.keys() | up.keys() | down.keys():
        row = np.zeros(ns+3*len(next(iter(t.values()))))
        if k in y:
            row[:ns], row[ns+1::3] = y[k][:ns], t[k]
        if k in up:
            row[ns::3] = up[k]/np.sqrt(2.)
        if k in down:
            row[ns+2::3] = down[k]/np.sqrt(2.)
        out[k] = row
    return out


def _density(left, right, n):
    """Explicit <l|create(p,s) destroy(q,t)|r> for all pairs of columns."""
    shape = (len(next(iter(left.values()))), len(next(iter(right.values()))))
    d = np.zeros(shape + (2, 2, n, n))
    for det, row in right.items():
        for q in _bits(det):
            for p in range(2*n):
                if p != q and (det >> p) & 1:
                    continue
                bra, sign = _excite(det, (q,), (p,))
                if bra in left:
                    d[:, :, q % 2, p % 2, q//2, p//2] += sign*np.outer(left[bra], row)
    return d


def _adjoint(x):
    return x.transpose(1, 0, 3, 2, 5, 4)


def _eigenpairs(h, order, ns, nt):
    """Project S² = S- S+ directly in the determinant basis at M=0."""
    identity = dict(zip(order, np.eye(len(order)), strict=True))
    raise_op = np.stack(list(_ladder(identity, True).values()))
    ss, q = np.linalg.eigh(raise_op.T @ raise_op)
    energies, columns = [], []
    for spin, count in ((0, ns), (1, nt)):
        sector = q[:, abs(ss-spin*(spin+1)) < 1.e-10]
        w, u = np.linalg.eigh(sector.T @ h @ sector)
        x = sector @ u[:, :count]
        np.testing.assert_allclose(h @ x, x*w[:count], rtol=0., atol=1.e-11)
        energies.append(w[:count])
        columns.append(x)
    return np.r_[0., energies[0], energies[1].repeat(3)], np.column_stack(columns)


def determinants(mf, frozen, ns, nt, eri=None, *, core_orbitals=(), correlate_core=False,
                 include_double_core=False, valence_roots=None):
    """Dense tiny-basis reference with explicit triples. Interleave alpha and beta."""
    ids = [i for i in range(len(mf.mo_occ)) if i not in frozen]
    n = len(ids)
    c = mf.mo_coeff[:, ids].repeat(2, axis=1)
    energy = mf.mo_energy[ids].repeat(2)
    no = int(mf.mo_occ[ids].sum())
    ref = (1 << no)-1
    if eri is None:
        eri = mf.mol.intor('int2e')
    g = np.einsum('pqrs,pi,rj,qk,sl->ijkl', eri, c, c, c, c, optimize=True)
    spin = np.arange(2*n) % 2
    same = spin[:, None] == spin[None, :]
    g *= same[:, None, :, None] & same[None, :, None, :]
    g -= g.swapaxes(2, 3).copy()

    def configurations(rank):
        for h in combinations(range(no), rank):
            for a in combinations(range(no, 2*n), rank):
                if sum(spin[i] for i in h) == sum(spin[i] for i in a):
                    det, sign = _excite(ref, h, a)
                    yield det, (h, a, sign), sum(energy[i] for i in a)-sum(energy[i] for i in h)

    def v(i, j):
        return _interaction(i, j, ref, g)

    one, two = list(configurations(1)), list(configurations(2))
    order, _, gaps = zip(*(one+two), strict=True)
    k = len(one)
    # Direct hole counts on bit strings, independent of all ADC row maps.
    mask = sum(3 << (2*ids.index(p)) for p in core_orbitals)
    holes = {i: (mask & ~i).bit_count() for i in order}
    t = {i: -v(i, ref)/gap if correlate_core or not holes[i] else 0. for i, _, gap in two}
    t2 = {i: (-sum(v(i, j)*u for j, u in t.items())/gap
              if correlate_core or not holes[i] else 0.) for i, _, gap in one+two}
    mp2 = sum(v(ref, i)*u for i, u in t.items())

    # Excite every available pair on each single. B maps singles onto
    # actual triples determinants. Its adjoint sets the Gram correction.
    tri = {}
    for col, (i, *_) in enumerate(one):
        for j, (h, a, phase), _ in two:
            if not ((i ^ ref) & (j ^ ref)):
                target, sign = _excite(i, h, a)
                tri.setdefault(target, np.zeros(k))[col] = sign*phase*t[j]
    b = np.array(list(tri.values())).reshape(-1, k)
    r = np.array([[v(i, j) for j in order[:k]] for i in tri]).reshape(-1, k)
    z = r.T @ b
    h = np.diag(gaps)
    h[:k, :k] += .5*(z+z.T)-np.eye(k)*mp2
    h[:k] += [[v(i, j) for j in order] for i in order[:k]]
    h[k:, :k] = h[:k, k:].T
    if valence_roots is not None and (not core_orbitals or correlate_core):
        raise ValueError('joint valence and CVS checks require frozen-core MP amplitudes')
    if core_orbitals:
        keep = [i for i, det in enumerate(order)
                if holes[det] == 1 or (include_double_core and holes[det] == 2)]
        levels, sub = _eigenpairs(h[np.ix_(keep, keep)], [order[i] for i in keep], ns, nt)
        # The operator still acts on the full reference and its MP corrections.
        vec = np.zeros((len(order), ns+nt))
        vec[keep] = sub
        if valence_roots is not None:
            # Diagonalize the complementary zero-core-hole block in the
            # very same determinant basis. Retain mutual transitions.
            vs, vt = valence_roots
            keep = [i for i, det in enumerate(order) if not holes[det]]
            e, sub = _eigenpairs(h[np.ix_(keep, keep)], [order[i] for i in keep], vs, vt)
            val = np.zeros((len(order), vs+vt))
            val[keep] = sub
            vec = np.column_stack((val[:, :vs], vec[:, :ns], val[:, vs:], vec[:, ns:]))
            levels = np.r_[e[:vs+1], levels[1:ns+1], e[vs+1:], levels[ns+1:]]
            ns += vs
    else:
        levels, vec = _eigenpairs(h, order, ns, nt)
    y = dict(zip(order, vec, strict=True))
    s = {i: y[i] for i in order[:k]}
    f = dict(zip(tri, b @ vec[:k], strict=True))
    z1 = {**f, ref: -sum(t[i]*y[i] for i in t)}
    z2 = dict(zip(order[:k], -.5*b.T @ b @ vec[:k], strict=True))
    z2[ref] = -sum(t2[i]*s[i] for i in s)
    g2 = {i: s[i]+z2[i] for i in s}
    g2[ref] = z1[ref]+z2[ref]
    for i, row in s.items():
        for j, (holes, particles, phase), _ in one:
            if not ((i ^ ref) & (j ^ ref)):
                det, sign = _excite(i, holes, particles)
                z2[det] = z2.get(det, 0.)+row*sign*phase*t2[j]

    def dm(x, y):
        return _density(x, y, n)

    t2[ref] = -.5*sum(u*u for u in t.values())
    zero = {ref: np.ones(1)}
    t, t2 = ({i: np.atleast_1d(u) for i, u in x.items()} for x in (t, t2))
    correction = dm(t, t) + dm(zero, t2) + dm(t2, zero)
    y, s, f, z1, z2, g2 = (_multiplets(x, ns) for x in (y, s, f, z1, z2, g2))
    d = np.empty((len(levels),)*2 + (2, 2, n, n))
    d[:1, :1] = dm(zero, zero)+correction
    d[:1, 1:] = dm(zero, g2) + dm(t, {**y, **f}) + dm(t2, s)
    d[1:, :1] = _adjoint(d[:1, 1:])
    cross = dm(y, z1)+dm(s, z2)
    second = dm(f, f) if f else 0.
    singles = np.stack(list(s.values()))
    weight = np.eye(len(levels)-1)-singles.T @ singles
    # The common MP correction in absolute densities is restored once
    # per state. Only the singles block reaches second order.
    d[1:, 1:] = (dm(y, y)+second+cross+_adjoint(cross)
                 + weight[:, :, None, None, None, None]*correction)
    return levels, d


def _integrals(mf, density):
    """Independent all-centre SOMF with explicit four-centre AO integrals."""
    mol = mf.mol
    z = np.zeros((3, mol.nao, mol.nao))
    for i in range(mol.natm):
        with mol.with_rinv_at_nucleus(i):
            z -= mol.atom_charge(i)*mol.intor('int1e_prinvxp', comp=3)
    if density is not None:
        g = mol.intor('int2e_p1vxp1', comp=3)
        z += np.einsum('cijkl,kl->cij', g, density)
        z -= 1.5*np.einsum('cijkl,jk->cil', g, density)
        z -= 1.5*np.einsum('cijkl,li->ckj', g, density)
    return .5*nist.ALPHA**2*z


def _interaction_matrices(mf, frozen, d, mean_field, ns):
    """Contract raw spin blocks with the Pauli matrices, including y phases."""
    ids = [i for i in range(len(mf.mo_occ)) if i not in frozen]
    c = mf.mo_coeff[:, ids]
    scalar = d[:, :, 0, 0]+d[:, :, 1, 1]
    dm = None
    if mean_field == 'scf':
        dm = mf.make_rdm1()
    elif mean_field:
        core = mf.mo_coeff[:, [i for i in frozen if mf.mo_occ[i]]]
        states = [0] if mean_field == 'mp2' else list(range(ns+1))+list(range(ns+1, len(d), 3))
        dm = 2.*core @ core.T + c @ scalar[states, states].mean(axis=0) @ c.T
    x, y, z = c.T @ _integrals(mf, dm) @ c
    pauli = .5*np.array([[1j*z, 1j*x+y], [1j*x-y, -1j*z]])
    so = np.einsum('stpq,ijtsqp->ij', pauli, d)
    r = c.T @ mf.mol.intor('int1e_r', comp=3) @ c
    mu = -np.einsum('cpq,ijqp->cij', r, scalar)
    mu -= mu[:, :1, :1].copy()*np.eye(len(d))
    return so, mu


def _fit(mol, fit):
    if fit:
        b = df.incore.cholesky_eri(mol, auxbasis='cc-pvdz-ri', aosym='s1')
        return (b.T @ b).reshape((mol.nao,)*4)


def _error(a, b, tol=2.e-8):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)
    return float(np.max(abs(a-b)))


def _phase(left, right):
    value = np.vdot(left, right)
    if abs(value) < 1.e-11:
        raise AssertionError('use isolated roots with nonzero ground transition densities')
    return np.sign(value)


def _align(d, measured, labels, levels):
    """One M=0 rotation per spatial eigenspace, repeated for all spin components."""
    rotation = np.eye(len(d))
    for spin in (0, 1):
        pos = np.array([i for i, (_, s, m) in enumerate(labels) if i and s == spin and not m])
        for block in np.split(pos, np.flatnonzero(np.diff(levels[pos]) > 1.e-8)+1):
            n = len(block)
            a = d[0, block].reshape(n, -1)
            b = measured[0, block].reshape(n, -1)
            u, w, vh = np.linalg.svd(a @ b.T)
            if w[-1] < 1.e-11:
                raise AssertionError('ground transition blocks cannot fix the spatial frame')
            for m in range(-spin, spin+1):
                rotation[np.ix_(block+m, block+m)] = u @ vh
    return np.einsum('ia,ij...,jb->ab...', rotation, d, rotation, optimize=True)


def explicit(mf, data, frozen, fit, **projection):
    """Align the spatial roots using just their M=0 ground transitions."""
    ns, nt = data.metadata['nsinglets'], data.metadata['ntriplets']
    levels, d = determinants(mf, frozen, ns, nt, _fit(mf.mol, fit), **projection)
    out = dict(energy=_error(levels, data.spin_free, 1.e-9))
    measured = np.array([[data.density(i, j, ao_repr=False) for j in range(len(d))]
                         for i in range(len(d))])
    d = _align(d, measured, data.labels, levels)
    out['density'] = _error(d, measured)
    for field in (None, 'scf', 'mp2', 'average'):
        method = 'exact' if field else '1e'
        k = field or method
        device = data.metadata['backend'] if field else 'cpu'
        result = data.mix(method=method, somf_device=device, mean_field=field or 'scf')
        so, mu = _interaction_matrices(mf, frozen, d, field, ns)
        e, u = np.linalg.eigh(np.diag(levels)+so)
        mixed = u.conj().T @ mu @ u
        f = (2./3.)*(e[1:]-e[0])*(abs(mixed[:, 0, 1:])**2).sum(axis=0)
        starts = np.r_[0, 1+np.flatnonzero(np.diff(e[1:]) > 1.e-8)]
        out[k] = dict(soc=_error(so, result.soc, 1.e-10),
                      dipole=_error(mu, result.unmixed_dipoles, 1.e-7),
                      levels=_error(e, result.energies, 1.e-9),
                      strength=_error(np.add.reduceat(f, starts), result.grouped()['f_length'],
                                      1.e-7))
    return out



def _spin_flip(mf, n, frozen, eri, ncvs=0):
    """Independent M=-1 diagonalization on the unrestricted closed-shell limit."""
    import adcc
    from adcc.backends.pyscf import import_scf
    source = import_scf(mf.to_uhf())
    reads = []
    if eri is not None:
        # As in radc_cvs.external_states the fitted two-electron operator
        # is supplied to this provider only. The SCF Fock stays unchanged.
        coefficients = source.eri_builder.coefficients

        def transform(blocks, spins):
            reads.append(tuple(blocks))
            c = [coefficients[b+s] for b, s in zip(blocks, spins, strict=True)]
            return np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, *c, optimize=True)

        source.eri_builder.compute_mo_eri = transform
    kw = dict(frozen_core=frozen) if frozen else {}
    if ncvs:
        kw['core_orbitals'] = ncvs
    solve = adcc.cvs_adc2 if ncvs else adcc.adc2
    state = solve(source, n_spin_flip=n, conv_tol=1.e-9, output=None, **kw)
    if not state.converged or state.spin_change != -1 or (eri is not None and not reads):
        raise AssertionError('invalid independent spin-flip solve')
    return state


def independent_adcc(mf, data, frozen, fit, *, ncvs=0):
    """Check the M=0 and M=-1 spin blocks of ordered pairs with adcc 0.17."""
    import adcc
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    adcc.set_n_threads(1)
    ns, nt = data.metadata['nsinglets'], data.metadata['ntriplets']
    eri = _fit(mf.mol, fit)
    singlet = external_states(mf, ncvs, ns, eri, frozen=frozen)
    triplet = external_states(mf, ncvs, nt, eri, triplet=True, frozen=frozen)
    pos = np.array([i for i, (_, _, m) in enumerate(data.labels) if not m and i])
    e = np.r_[singlet.excitation_energy, triplet.excitation_energy]
    out = dict(version=adcc.__version__, energy=_error(e, data.spin_free[pos], 1.e-8))
    if ncvs:
        from .adc_core_valence import adcc_embed
        val = external_states(mf, 0, 1, eri, frozen=ncvs)
        _, s, mp = adcc_embed(mf, val, singlet)
        _, t, _ = adcc_embed(mf, val, triplet)
        roots = [*s, *t]
    else:
        mp = singlet.ground_state
        roots = [*singlet.excitation_vector, *triplet.excitation_vector]

    def ao(x, ref):
        return np.array([block.to_ndarray() for block in x.to_ao_basis(ref)])

    def actual(i, j):
        d = data.density(i, j, relative=True)
        return d[[0, 1], [0, 1]]

    ground = np.array([ao(d, a.reference_state)
                       for a in (singlet, triplet) for d in a.transition_dm])
    result = np.array([actual(0, i) for i in pos])
    phase = np.array([_phase(x, y) for x, y in zip(ground, result, strict=True)])
    out['ground'] = _error(phase[:, None, None, None]*ground, result, 2.e-7)
    out.update(ss=0., ts=0., tt=0.)
    for i, u in enumerate(roots):
        for j in range(i+1):
            d = state2state_transition_dm('adc2', mp, u, roots[j])
            key = 'ss' if i < ns else 'ts' if j < ns else 'tt'
            val = _error(phase[i]*phase[j]*ao(d, mp.reference_state),
                         actual(pos[i], pos[j]), 2.e-7)
            out[key] = max(out[key], val)
    # Two M=0 triplets cannot test the vector operator. Solve for M=-1
    # separately, matching each overall sign by the lowered singles block.
    flip = _spin_flip(mf, nt, frozen, eri, ncvs)
    out['flip_energy'] = _error(flip.excitation_energy, triplet.excitation_energy, 1.e-8)
    out.update(flip_single=0., flip_density=0.)
    signs = []
    if ncvs:
        uhf = mf.to_uhf()
        val = external_states(uhf, 0, 1, eri, frozen=ncvs)
        _, trans, mp = adcc_embed(uhf, val, flip)
    else:
        trans, mp = flip.excitation_vector, flip.ground_state
    for i, v in enumerate(flip.excitation_vector):
        a = triplet.excitation_vector[i].ph.to_ndarray()
        o, w = np.array(a.shape)//2
        low = (a[:o, :w]-a[o:, w:])/np.sqrt(2.)
        b = v.ph.to_ndarray()[:o, w:]
        sign = _phase(low, b)
        out['flip_single'] = max(out['flip_single'], _error(low, sign*b, 2.e-7))
        signs.append(sign*phase[ns+i])
        for j in range(i+1):
            d = state2state_transition_dm('adc2', mp, trans[i], trans[j])
            value = _error(signs[i]*signs[j]*ao(d, mp.reference_state),
                           actual(pos[ns+i]+1, pos[ns+j]+1), 2.e-7)
            out['flip_density'] = max(out['flip_density'], value)
    return out


def controls(gpu=False, adcc=False):
    examples = [('water', None, 0, 3), ('water', None, 1, 3),
                ('formaldehyde', 'C 0 0 0; O 0 0 1.214; H .98 .1 -.54; H -.94 0 -.57', 3, 3),
                ('hydrogen', None, 0, 1)]
    if adcc:
        examples = examples[:1]+[('water', None, 1, 4), ('formaldehyde', None, 2, 3)]
    for name, atom, frozen, nr in examples:
        basis = 'cc-pvdz' if adcc and frozen else 'sto-3g'
        mf = reference(name, basis, atom=atom)
        for fit in (False, True):
            s, t = (adc_ee.solve(mf, nr, frozen=frozen, gpu=gpu, triplet=p,
                                 auxbasis='cc-pvdz-ri' if fit else None) for p in (False, True))
            d = adc_soc.densities(s, t)
            if adcc:
                errors = independent_adcc(mf, d, frozen, fit)
            else:
                errors = explicit(mf, d, tuple(range(frozen)), fit)
            yield dict(name=name, basis=basis, frozen=frozen, fit=fit, gpu=gpu,
                       roots=nr, doubles_max=float(1.-min(d.metadata['singles_weight'])),
                       errors=errors)


def window(gpu):
    """Characterize the effect of the truncated spin-free window on dark bands."""
    mf = reference('formaldehyde', 'cc-pvdz')
    for nr in (2, 4, 6, 8):
        start = perf_counter()
        s, t = (adc_ee.solve(mf, nr, frozen=2, gpu=gpu, triplet=p, auxbasis='cc-pvdz-ri')
                for p in (False, True))
        solved = perf_counter()
        d = adc_soc.densities(s, t, verify_count=False)  # both already audited
        device = 'gpu' if gpu else 'cpu'
        result = d.mix(somf_device=device)
        sec = perf_counter()-solved
        for method, mean_field in (('exact', 'scf'), ('exact', 'average'), ('1e', 'scf')):
            if method != 'exact' or mean_field != 'scf':
                result = d.mix(method=method, mean_field=mean_field,
                               somf_device=device if method == 'exact' else 'cpu')
            start_t = len(s.E)+1
            rows = np.argsort(result.weights[start_t])[-3:]
            if 0 in rows or min(result.weights[start_t, rows]) < .90:
                raise AssertionError('T1 parent is strongly mixed')
            lines = result.grouped(tol=0.)
            terms = {key: float(lines[key][rows-1].sum())
                     for key in ('f_ss', 'f_tt', 'f_interference')}
            strength = float(result.oscillator_strengths[rows-1].sum())
            _error(sum(terms.values()), strength, 1.e-14)
            yield dict(nroots=nr, gpu=gpu, method=method, mean_field=mean_field,
                       solve_s=solved-start, first_mix_s=sec, highest_double_weight=float(
                           1.-min(d.metadata['singles_weight'])),
                       T1_eV=t.E[0]*nist.HARTREE2EV, S1_eV=s.E[0]*nist.HARTREE2EV,
                       T1_max_ST_cm=float(result.socc_cm[:start_t, start_t].max()),
                       T1_max_TT_cm=float(result.socc_cm[start_t:, start_t].max()),
                       T1_strength=strength, **terms,
                       T1_spread_cm=float(np.ptp(result.levels_cm[rows])),
                       ground_shift_cm=result.energies[0]*nist.HARTREE2WAVENUMBER)


def cis_limit(gpu):
    """Set all pair and MP amplitudes to zero and inject true RHF-CIS roots.

    This is an operator-limit comparison to SOC-TDA in ORCA, outside
    the public API that requires genuine correlated ADC eigenvectors.
    """
    device = 'gpu' if gpu else 'cpu'
    xp = soc_td._xp(device)
    for name in ('h2o', 'h2co'):
        mf, tables = soc_td_bench.reference(name)
        ref = tables['tda']
        (s, t), _ = soc_td._solve_channels(mf, 4, True, 'dense', 1.e-9, 200, None)
        n, o = mf.mol.nao, mf.mol.nelec[0]
        v = n-o
        size = o*v
        singles = np.stack([x for x, _ in s.xy])*np.sqrt(2.)
        triplets = np.stack([x for x, _ in t.xy])
        sd = np.zeros((4, n, n))
        td = xp.zeros((4, n, n))
        sd[:, :o, o:] = singles
        td[:, :o, o:] = xp.asarray(triplets)
        su = np.zeros((size+size**2, 4))
        tu = xp.zeros((2*size+size**2+o*(o-1)*v*(v-1)//2, 4))
        su[:size] = singles.reshape(4, size).T
        tu[size:2*size] = td[:, :o, o:].reshape(4, size).T
        tu[:size] = -tu[size:2*size]
        a = xp.zeros((o, v))
        b = xp.zeros((o, o, v, v))
        x = SimpleNamespace(mol=mf.mol, _nocc=o, _nvir=v, mo_coeff=mf.mo_coeff,
                            E=s.e, U=su, X=sd, t1=(a,), t2=(b, b), with_df=None)
        y = SimpleNamespace(mo_coeff=(mf.mo_coeff,)*2, E=t.e, U=tu, X=(-td, td),
                            t1=((a, a),), t2=((b, b, b),)*2)
        data = adc_soc._build(SimpleNamespace(xp=xp, es=x), SimpleNamespace(es=y),
                              np.ones(n), np.zeros((n, 0)))
        result = data.mix(somf_device=device)
        native = soc_td.mix(s, t, somf_device='cpu')
        weak = result.weights[5:, 1:].sum(axis=0) > .5
        assert weak.sum() == 12
        yield dict(name=name, gpu=gpu, cis_soc=_error(result.soc, native.soc, 1.e-11),
                   cis_f=_error(result.oscillator_strengths, native.oscillator_strengths, 1.e-9),
                   orca_cm=_error(result.levels_cm, ref['levels_cm'], .009),
                   orca_f=_error(result.oscillator_strengths, ref['strengths'], 5.e-6),
                   orca_triplet_f=_error(result.oscillator_strengths[weak],
                                         np.array(ref['strengths'])[weak], 3.e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--adcc', action='store_true')
    task.add_argument('--window', action='store_true')
    task.add_argument('--cis', action='store_true')
    args = parser.parse_args()
    if args.cis:
        rows = cis_limit(args.gpu)
    elif args.window:
        rows = window(args.gpu)
    else:
        rows = controls(args.gpu, args.adcc)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
