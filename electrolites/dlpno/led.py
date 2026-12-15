"""Local energy decomposition of converged DLPNO-CCSD(T) states.

See docs/M2_LED.md for the partition, external comparisons and exclusions.
All energies are in hartree. Symmetric pair contributions are stored once,
in the upper triangle. The electron-nucleus and charge-transfer matrices
are directional.
"""
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


def _check(a, b, name, tol=1e-8):
    if not np.allclose(a, b, atol=tol, rtol=0):
        raise RuntimeError(f'LED {name} mismatch, max error {np.max(np.abs(a-b)):.3g}')


def _fold(x):
    return np.triu(x) + np.tril(x, -1).T


def _polish(r):
    """Optimize all rotations together when nearly equivalent PNOs mix slowly."""
    from scipy.optimize import minimize
    n = r.shape[1]
    i, j = np.tril_indices(n, -1)
    eye = np.eye(n)
    # The pairwise Boys curvature sets the relative scale of the search
    # directions. Close atomic centers can be orders of magnitude softer
    # than rotations between fragments. The floor only conditions the step.
    h = np.sum((r[:, i, i]-r[:, j, j])**2-4*r[:, i, j]**2, axis=0)
    scale = 1/np.sqrt(np.maximum(np.abs(h), 1e-5))

    def cayley(x):
        k = eye.copy()
        k[i, j], k[j, i] = -x*scale, x*scale
        return 2*np.linalg.solve(k, eye)-eye

    def evaluate(x):
        # For U = (I-X)^-1 (I+X), dU = (I+U) dX (I+U) / 2.
        u = cayley(x)
        ru = r @ u
        center = np.einsum('ij,aij->aj', u, ru)
        grad = -4*np.einsum('aij,aj->ij', ru, center)
        t = eye+u.T
        g = .5*t @ grad @ t
        return -np.sum(center**2), (g[i, j]-g[j, i])*scale

    result = minimize(evaluate, np.zeros(len(i)), jac=True, method='L-BFGS-B',
                      options=dict(ftol=1e-14, gtol=1e-8, maxiter=200))
    # The next explicit Jacobi sweep tests the actual gain, even if the
    # optimizer stopped in a flat direction or at an iteration limit.
    return cayley(result.x)


def _boys(dipoles, tol=1e-11, max_sweeps=96):
    """Jacobi maximization of the sum of squared orbital centroids."""
    return _joint_diagonalize(dipoles, tol, max_sweeps, 'Boys')


def _joint_diagonalize(operators, tol, max_sweeps, name):
    """Maximize the sum of squared diagonal elements of real symmetric matrices.

    One cyclic sweep visits each unordered pair once. Disjoint rotations
    commute, so a round of up to n/2 rotations is done simultaneously.
    """
    r = np.array(operators, dtype=float, copy=True)
    n = r.shape[1]
    u = np.eye(n)
    if n < 2:
        return u
    # Center the projected dipoles to keep the stopping criterion invariant
    # under translation and avoid subtracting two large objective values.
    ii = np.arange(n)
    r[:, ii, ii] -= r[:, ii, ii].mean(axis=1)[:, None]
    order = np.arange(n+n % 2)
    rounds = []
    for _ in range(len(order)-1):
        i, j = np.split(order, 2)
        j = j[::-1]
        take = (i < n) & (j < n)
        rounds.append((i[take], j[take]))
        order[1:] = np.roll(order[1:], 1)
    for sweep in range(max_sweeps):
        gain = 0.
        for i, j in rounds:
            d = r[:, i, i] - r[:, j, j]
            o = 2*r[:, i, j]
            a = np.sum(d*d-o*o, axis=0)
            b = 2*np.sum(d*o, axis=0)
            gain += .25*np.sum(np.hypot(a, b)-a)
            # At a negative real argument the two optimal +/- pi/4
            # rotations differ by a signed permutation. Give roundoff
            # on this branch cut a consistent sign, including -0.0.
            b[(a < 0.) & (np.abs(b) <= 64*np.finfo(float).eps*np.abs(a))] = 0.
            phi = .25*np.arctan2(b, a)
            c, s = np.cos(phi), np.sin(phi)
            for x in (u, r, r.swapaxes(1, 2)):
                xi, xj = x[..., i], x[..., j]
                x[..., i] = c*xi + s*xj
                x[..., j] = c*xj - s*xi
        if gain <= tol*max(1., np.sum(r[:, ii, ii]**2)):
            return u
        if sweep % 3 == 2 and sweep+1 < max_sweeps:
            v = _polish(r)
            u = u @ v
            r = v.T @ r @ v
    raise RuntimeError(f'{name} localization failed for {n} orbitals, last gain {gain:.3g}')


def _assign(c, overlap, bf_frag, nf):
    pop = np.zeros((nf, c.shape[1]))
    np.add.at(pop, bf_frag, c*(overlap @ c))
    _check(pop.sum(axis=0), np.ones(c.shape[1]), 'orbital populations', 2e-7)
    return pop.argmax(axis=0), pop


@dataclass
class Reference:
    """Decomposed determinant. attraction[A,B] uses electrons on A and nuclei on B."""
    kinetic: np.ndarray
    nuclear: np.ndarray
    attraction: np.ndarray
    coulomb: np.ndarray
    exchange: np.ndarray
    electrons: np.ndarray
    core_populations: np.ndarray

    @property
    def electrostatic(self):
        return self.nuclear + _fold(self.attraction) + self.coulomb

    @property
    def pairs(self):
        return np.diag(self.kinetic) + self.electrostatic + self.exchange

    @property
    def intra(self):
        return self.pairs.diagonal().copy()

    @property
    def energy(self):
        return float(self.pairs.sum())


def _validate(mf):
    from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT
    mol = mf.mol
    if not mf.converged:
        raise ValueError('LED requires a converged SCF reference')
    if (hasattr(mf, 'xc') or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or getattr(mf, 'with_solvent', None) is not None
            or getattr(mf, 'with_x2c', None) is not None or np.any(mol.atom_charges() <= 0)
            or np.any(mol._atm[:, NUC_MOD_OF] != NUC_POINT) or mf.mo_coeff.dtype.kind == 'c'):
        raise NotImplementedError('LED requires real all-electron HF with point nuclei in vacuum')


def _occupied(solver, dipoles):
    """Localize the frozen core and count both spins in each fragment."""
    s, mf, plan = solver, solver.mf, solver.fragment_plan
    mol, orb = s.mol, s.orb
    _validate(mf)
    nf = plan.nfrag
    atom = plan.atom_fragment
    nc = orb.ncore
    # The frozen space is outside the correlation LMO list. Localize it
    # separately to avoid assigning delocalized canonical core orbitals.
    c0 = s.C_ref if hasattr(s, 'C_ref') else mf.mo_coeff
    core = c0[:, :nc]
    core = core @ _boys(core.T @ dipoles @ core)
    fc, pop = _assign(core, orb.S, atom[s.bf_atom], nf)
    c = np.column_stack((core, orb.C_lmo))
    f = np.r_[fc, plan.lmo_fragments]
    nd = nc + getattr(s, 'nda', s.n)
    _check(c.T @ orb.S @ c, np.eye(c.shape[1]), 'occupied orthogonality')
    electrons = np.zeros((nf, 2), dtype=int)
    for spin, stop in enumerate((c.shape[1], nd)):
        electrons[:, spin] = np.bincount(f[:stop], minlength=nf)
        _check(c[:, :stop] @ c[:, :stop].T, c0[:, :stop] @ c0[:, :stop].T,
               'occupied subspace')
    _check(electrons.sum(axis=0), np.asarray(mol.nelec), 'electron counts')
    return c, f, nd, electrons, pop


def _reference(solver, dipoles, *, correlation_fit=False):
    """Spin-resolved HF energy of the same determinant as the correlation driver."""
    s, mf, plan = solver, solver.mf, solver.fragment_plan
    mol, nf, atom = s.mol, plan.nfrag, plan.atom_fragment
    c, f, nd, electrons, pop = _occupied(s, dipoles)
    dm = np.zeros((nf, 2, mol.nao, mol.nao))
    for spin, stop in enumerate((c.shape[1], nd)):
        for frag in range(nf):
            x = c[:, :stop][:, f[:stop] == frag]
            dm[frag, spin] = x @ x.T
    total = dm.sum(axis=1)
    kinetic = np.einsum('xij,ij->x', total, mol.intor_symmetric('int1e_kin'))
    nuclear = np.zeros((nf, nf))
    attraction = np.zeros_like(nuclear)
    z, xyz = mol.atom_charges(), mol.atom_coords()
    for k, (charge, pos) in enumerate(zip(z, xyz)):
        with mol.with_rinv_origin(pos):
            v = mol.intor_symmetric('int1e_rinv')
        attraction[:, atom[k]] -= charge*np.einsum('xij,ij->x', total, v)
        dist = np.linalg.norm(xyz[:k]-pos, axis=1)
        np.add.at(nuclear[atom[k]], atom[:k], charge*z[:k]/dist)
    if correlation_fit:
        from pyscf import scf
        # Analyze the existing determinant without changing its SCF orbitals.
        mf = scf.UHF(mol).density_fit(auxbasis=s.auxmol.basis)
    j, k = mf.get_jk(mol, dm.reshape(-1, mol.nao, mol.nao), hermi=1)
    j = np.asarray(j).reshape(dm.shape).sum(axis=1)
    k = np.asarray(k).reshape(dm.shape)
    coulomb = .5*np.einsum('fij,gij->fg', total, j)
    exchange = -.5*np.einsum('fsij,gsij->fg', dm, k)
    result = Reference(kinetic, _fold(nuclear), attraction, _fold(coulomb),
                       _fold(exchange), electrons, pop)
    if correlation_fit:
        expected = mf.energy_tot(dm=dm.sum(axis=0), vhf=j.sum(axis=0)-k.sum(axis=0))
    else:
        expected = getattr(s, 'e_ref', mf.e_tot)
    _check(result.energy, expected, 'reference energy')
    return result


def fitted_reference(driver):
    """Re-evaluate the reference with the correlation fitting basis (ORCA LED).

    For model comparisons only. The J/K approximation changes, so this does
    not replace the additive reference in driver.led or interaction().
    """
    if driver.led is None:
        raise ValueError('run the complex with led=True first')
    s = driver.solver
    with s.mol.with_common_orig(s.mol.atom_coords().mean(axis=0)):
        dipoles = s.mol.intor_symmetric('int1e_r', comp=3)
    return _reference(s, dipoles, correlation_fit=True)


@dataclass
class InterfragmentPair:
    """Excitations of one unordered occupied pair, with fragments A < B.

    The two charge-transfer fields name the *destination* fragment.
    Other terms contain at least one particle outside A and B.
    """
    fragments: tuple
    local_dipole: float = 0.
    cross: float = 0.
    to_a: float = 0.
    to_b: float = 0.
    other: float = 0.

    @property
    def dispersion(self):
        return self.local_dipole + self.cross

    @property
    def energy(self):
        return self.dispersion + self.to_a + self.to_b + self.other


@dataclass
class Excitations:
    """Strong pairs indexed by sorted occupied and sorted particle fragments.

    (A, B, C, D) contains all contributions from holes on A,B to particles
    on C,D, including disconnected singles products. Spin-orbital Fock
    singles are separate and assigned to the hole.
    """
    terms: dict
    singles: np.ndarray
    nspaces: int = 0
    min_population: float = 1.
    interfragment: dict = field(default_factory=dict)
    localizer: str = 'boys'

    def add(self, holes, left, right, energies, *, orbitals=None):
        a, b = sorted(holes)
        pair = None
        if a != b and orbitals is not None:
            key = tuple(sorted(orbitals))
            pair = self.interfragment.setdefault(key, InterfragmentPair((int(a), int(b))))
        # Reduce the two virtual axes separately. Only populated fragments
        # of this pair enter the temporary matrix.
        idx, x = np.unique(left, return_inverse=True)
        idy, y = np.unique(right, return_inverse=True)
        order = x[:, None]*len(idy) + y
        mat = np.bincount(order.ravel(), weights=energies.ravel(),
                          minlength=len(idx)*len(idy)).reshape(len(idx), len(idy))
        for (i, j), e in np.ndenumerate(mat):
            targets = int(idx[i]), int(idy[j])
            c, d = sorted(targets)
            key = (int(a), int(b), c, d)
            self.terms[key] = self.terms.get(key, 0.) + float(e)
            if pair is not None:
                # Resolve orientation before sorting the particle labels.
                if (c, d) == (a, b):
                    if targets == tuple(holes):
                        pair.local_dipole += float(e)
                    else:
                        pair.cross += float(e)
                elif c == d == a:
                    pair.to_a += float(e)
                elif c == d == b:
                    pair.to_b += float(e)
                else:
                    pair.other += float(e)

    def _pair_matrix(self, term):
        matrix = np.zeros((len(self.singles),)*2)
        for pair in self.interfragment.values():
            matrix[pair.fragments] += getattr(pair, term)
        return matrix

    @property
    def local_dipole(self):
        """Interfragment i(A) -> a(A), j(B) -> b(B), upper triangle."""
        return self._pair_matrix('local_dipole')

    @property
    def cross(self):
        """Interfragment i(A) -> a(B), j(B) -> b(A), upper triangle."""
        return self._pair_matrix('cross')

    @property
    def pairs(self):
        result = np.diag(self.singles)
        for (a, b, _, _), e in self.terms.items():
            result[a, b] += e
        return result

    @property
    def intra(self):
        return np.array([self.terms.get((a,)*4, 0.) for a in range(len(self.singles))])

    @property
    def dispersion(self):
        d = np.zeros((len(self.singles),)*2)
        for (a, b, c, e), value in self.terms.items():
            if a != b and (a, b) == (c, e):
                d[a, b] += value
        return d

    @property
    def transfers(self):
        """Net hole and particle multiset after cancelling spectators."""
        result = {}
        for (i, j, a, b), e in self.terms.items():
            holes, particles = Counter((i, j)), Counter((a, b))
            if holes != particles:
                key = (tuple((holes-particles).elements()), tuple((particles-holes).elements()))
                result[key] = result.get(key, 0.) + e
        return result

    @property
    def charge_transfer(self):
        """Directional CT involving exactly two fragments, including double CT."""
        mat = np.zeros((len(self.singles),)*2)
        for (i, j, a, b), e in self.terms.items():
            if (i, j) != (a, b) and len({i, j, a, b}) == 2:
                net = Counter((i, j))
                net.subtract((a, b))
                mat[max(net, key=net.get), min(net, key=net.get)] += e
        return mat

    @property
    def multicenter(self):
        """Excitations with at least three distinct fragment labels."""
        return {k: e for k, e in self.terms.items() if len(set(k)) > 2}


def _check_localizer(name):
    if name not in ('boys', 'boys_scdm', 'pipek_mezey'):
        raise ValueError("led_localizer must be 'boys', 'boys_scdm' or 'pipek_mezey'")
    return name


def _particle_orbitals(c, overlap, bf_frag, nf, dipoles, *, localizer='boys',
                       bf_atom=None, sqrt_s=None):
    """Skip rotations if every vector in the space has the same assignment."""
    if not c.shape[1]:
        return np.eye(0), *_assign(c, overlap, bf_frag, nf)
    # A gross population is a Rayleigh quotient of the symmetrized
    # fragment projector. Check the least favorable direction against
    # every other fragment, since signed populations may be negative.
    sc = overlap @ c
    labels = np.unique(bf_frag)

    def projector(f):
        select = bf_frag == f
        q = c[select].T @ sc[select]
        return .5*(q + q.T)

    f = labels[np.argmax([np.sum(c[bf_frag == a]*sc[bf_frag == a]) for a in labels])]
    q = projector(f)
    if all(np.linalg.eigvalsh(q-projector(a))[0] > 1e-10 for a in labels if a != f):
        return np.eye(c.shape[1]), *_assign(c, overlap, bf_frag, nf)
    if localizer == 'pipek_mezey':
        # A sum over atomic Mulliken projectors. Fragment populations are
        # used only for the final assignment, never as localization centers.
        projectors = []
        for atom in np.unique(bf_atom):
            mask = bf_atom == atom
            q = c[mask].T @ sc[mask]
            if np.any(q):
                projectors.append(.5*(q+q.T))
        matrices = np.asarray(projectors)
        u = _joint_diagonalize(matrices, 1e-13, 240, 'Pipek-Mezey')
        if c.shape[1] > 2:
            # The Jacobi sweep order can select a different local maximum.
            # Try both directions and compare the actual atomic populations.
            v = _joint_diagonalize(matrices[:, ::-1, ::-1], 1e-13, 240, 'Pipek-Mezey')[::-1]

            def objective(rotation):
                diagonal = np.einsum('ai,kai->ki', rotation, matrices @ rotation)
                return np.sum(diagonal**2)

            if objective(v) > objective(u) + 1e-12:
                u = v
    elif localizer == 'boys_scdm':
        from scipy.linalg import qr
        # QR with column pivoting in a symmetric orthogonal AO basis.
        # Select localized columns without forming the full pair projector.
        q, _, _ = qr((sqrt_s @ c).T, mode='economic', pivoting=True)
        v = c @ q
        u = q @ _boys(v.T @ dipoles @ v)
    else:
        u = _boys(c.T @ dipoles @ c)
    return u, *_assign(c @ u, overlap, bf_frag, nf)


def _virtual(s, p, dipoles, out, sqrt_s=None):
    """One spatial localization per unordered pair, preserving SOMO identity."""
    plan, orb = s.fragment_plan, s.orb
    pao = orb.C_pao[:, s.pao[p]]
    spin = hasattr(s, 'Xpno')
    c = pao @ (s.Xpno if spin else s.X)[p]
    u, f, pop = _particle_orbitals(c, orb.S, plan.atom_fragment[s.bf_atom], plan.nfrag, dipoles,
                                   localizer=out.localizer, bf_atom=s.bf_atom, sqrt_s=sqrt_s)
    v = c @ u
    out.nspaces += 1
    if len(f):
        out.min_population = min(out.min_population, float(pop.max(axis=0).min()))
    if not spin:
        return [(u, f)]
    n = len(s.pao[p])
    a = (pao @ s.Xa[p]).T @ orb.S @ v
    b = pao @ s.Xb[p][:n]
    b = np.column_stack((b.T @ orb.S @ v, s.Xb[p][n:].T))
    _check(a.T @ a, np.eye(len(a)), 'alpha PNO rotation', 2e-7)
    _check(b.T @ b, np.eye(len(b)), 'beta PNO rotation', 2e-7)
    return [(a, f), (b, np.r_[f, plan.lmo_fragments[s.nda:]])]


def _strong(s, dipoles, *, led_localizer='boys'):
    plan, pl = s.fragment_plan, s.pl
    frag = plan.lmo_fragments
    out = Excitations({}, np.zeros(plan.nfrag), localizer=_check_localizer(led_localizer))
    sqrt_s = None
    if led_localizer == 'boys_scdm':
        e, u = np.linalg.eigh(s.orb.S)
        sqrt_s = (u*np.sqrt(np.maximum(e, 0.))) @ u.T
    spin = hasattr(s, 'Xpno')
    if spin:
        for si, (i, _) in enumerate(s.so):
            p = pl.ij[i, i]
            out.singles[frag[i]] += float(s._f_ov(p, [si])[0] @ s.T1[si])
    for p, (i, j) in enumerate(pl.pairs):
        if i > j or not s.strong[p] or (hasattr(s, 'doubles_mask') and not s.doubles_mask[p]):
            continue
        space = _virtual(s, p, dipoles, out, sqrt_s)
        for q in ((p,) if i == j else (p, pl.ji[p])):
            x, y = pl.pairs[q]
            ix, iy = pl.ij[x, x], pl.ij[y, y]
            if not spin:
                u, f = space[0]
                ti, tj = s.S(q, ix) @ s.T1[x], s.S(q, iy) @ s.T1[y]
                tau = s.T[q] + np.outer(ti, tj)
                values = (u.T @ s.L_iajb[q] @ u)*(u.T @ tau @ u)
                out.add((frag[x], frag[y]), f, f, values, orbitals=(x, y))
                continue
            for si, sj in s.sop_of.get(q, ()):
                if si >= sj:
                    continue
                a, b = s.so[si][1], s.so[sj][1]
                sa, sb = s._vslice(q, a), s._vslice(q, b)
                u, f = space[a]
                v, g = space[b]
                ti = (s.S(q, ix) @ s.T1[si])[sa]
                tj = (s.S(q, iy) @ s.T1[sj])[sb]
                tau = s.T2[si, sj][sa, sb] + np.outer(ti, tj)
                if a == b:
                    tau -= np.outer(tj, ti)
                if hasattr(plan, 'led_integrals'):
                    integral = plan.led_integrals[si, sj]
                else:
                    block = s.cc[q]
                    b_ov, pos = block['Bov'], block['pos']
                    integral = b_ov[:, pos[si], sa].T @ b_ov[:, pos[sj], sb]
                # The same-spin amplitude is already antisymmetric. Using
                # half the antisymmetrized integral here would split its
                # energy equally across local and crossed excitations.
                values = (u.T @ integral @ v)*(u.T @ tau @ v)
                out.add((frag[x], frag[y]), f, g, values, orbitals=(x, y))
    _check(out.local_dipole + out.cross, out.dispersion, 'dispersion mechanisms', 1e-10)
    _check(out._pair_matrix('energy'), np.triu(out.pairs, 1), 'interfragment pairs', 1e-10)
    _check(out.pairs, plan.pair_terms['lccsd'], 'strong pairs', 1e-9)
    partition = (out.intra.sum() + out.dispersion.sum() + out.charge_transfer.sum()
                 + sum(out.multicenter.values()) + out.singles.sum())
    _check(partition, s.e['lccsd'], 'strong excitation classes', 1e-9)
    return out


@dataclass
class Decomposition:
    """Supermolecular LED in hartree. Use interaction() for monomer subtraction."""
    reference: Reference
    strong: Excitations
    weak: np.ndarray
    triples: dict
    timings: dict

    @property
    def dispersion(self):
        return self.strong.dispersion + np.triu(self.weak, 1)

    @property
    def nondispersion(self):
        return float(self.strong.intra.sum() + self.strong.singles.sum()
                     + sum(self.strong.transfers.values()) + np.trace(self.weak))

    @property
    def e_corr(self):
        return float(self.nondispersion + self.dispersion.sum() + sum(self.triples.values()))

    @property
    def e_tot(self):
        return self.reference.energy + self.e_corr


def _weak(plan):
    return sum(plan.pair_terms[k] for k in ('weak', 'sc_lmp2', 'dipole', 'pno_trunc'))


def decompose(solver, *, led_localizer='boys'):
    """Analyze a completed fragment CC calculation, checking each energy sum."""
    start = perf_counter()
    s, plan = solver, solver.fragment_plan
    if plan is None or plan.nfrag < 2 or 'ccsd' not in s.e:
        raise ValueError('LED needs at least two fragments and a converged CCSD calculation')
    with s.mol.with_common_orig(s.mol.atom_coords().mean(axis=0)):
        dipoles = s.mol.intor_symmetric('int1e_r', comp=3)
    ref = _reference(s, dipoles)
    t1 = perf_counter()
    strong = _strong(s, dipoles, led_localizer=led_localizer)
    weak = _weak(plan)
    triples = {}
    for terms in plan.triple_terms.values():
        for k, e in terms.items():
            triples[k] = triples.get(k, 0.) + e
    result = Decomposition(ref, strong, weak, triples,
                           dict(reference=t1-start, excitation_types=perf_counter()-t1))
    _check(sum(triples.values()), s.e.get('t', 0.), 'triples', 1e-10)
    _check(result.e_corr, s.e['corr'], 'correlation', 1e-9)
    _check(result.e_tot, s.e['tot'], 'total')
    return result


@dataclass
class Monomer:
    """A compact isolated calculation. Use monomer() to release its CC stores."""
    ref: float
    ccsd: float
    triples: float
    nelec: tuple
    coords: np.ndarray
    basis: tuple
    method: tuple

    @property
    def energy(self):
        return self.ref + self.ccsd + self.triples


def _basis(mol, atoms):
    """Exact per-atom basis records, including cartesian/spherical convention."""
    return tuple((mol.atom_charge(i), bool(mol.cart), tuple(
        (mol.bas_angular(b), mol.bas_exp(b).tobytes(), mol.bas_ctr_coeff(b).tobytes())
        for b in range(*mol.aoslice_by_atom()[i, :2]))) for i in atoms)


def _bases(s, atoms):
    from pyscf import df
    fit = getattr(s.mf, 'with_df', None)
    jk = None
    if fit is not None:
        aux = fit.auxmol or df.addons.make_auxmol(s.mol, fit.auxbasis)
        jk = _basis(aux, atoms)
    return _basis(s.mol, atoms), _basis(s.auxmol, atoms), jk


def _method(s, opt, triples, spin):
    # Convergence criteria can be tighter on the monomer. The model,
    # its truncation thresholds, and its localization convention must match.
    ignored = {'PNO', 'MAXITER', 'E_CONVERGENCE', 'R_CONVERGENCE',
               'R_CONVERGENCE_MAX', 'R_NORM', 'DIIS_MAX_VECS', 'LOCAL_CONVERGENCE'}
    cuts = {k: v for k, v in opt.items() if k not in ignored}
    localizer = 'boys' if s.localizer in ('fb', 'boys_checked') else s.localizer
    return (s.reference if spin else 'rhf', s.frozen_core, localizer,
            't1' if triples == 't' else triples, cuts)


def monomer(driver):
    """Snapshot a completed isolated DLPNO-CCSD or DLPNO-CCSD(T) calculation."""
    s = driver.solver
    if s is None or 'ccsd' not in driver.e or driver.e_tot is None or s.fragment_plan is not None:
        raise ValueError('supply a completed, unfragmented CC monomer')
    _validate(s.mf)
    ref = float(getattr(s, 'e_ref', s.mf.e_tot))
    m = Monomer(ref, float(driver.e['ccsd']), float(driver.e.get('t', 0.)),
                tuple(s.mol.nelec), s.mol.atom_coords(), _bases(s, range(s.mol.natm)),
                _method(s, s.opt, s.triples, s.mol.spin))
    _check(m.energy, driver.e_tot, 'monomer total', 1e-10)
    return m


def _fragment(s, f):
    plan = s.fragment_plan
    atoms = np.flatnonzero(plan.atom_fragment == f)
    opt = plan.options[plan.levels[f, f]]
    triples = None if f in plan.no_triples else s.triples
    return atoms, opt, triples


def _projected_lmos(s, f, mf, tol):
    """Start isolated Boys optimization in the complex's local orbital order.

    Polar alignment removes arbitrary rotations within nearly degenerate
    canonical shells. The resulting LMOs span only the *isolated* occupied
    subspaces. Their subsequent optimization is unconstrained within each.
    """
    from pyscf import gto
    from .setup import count_frozen_core
    mol = mf.mol
    c = mf.mo_coeff
    if c.ndim == 3:
        from .ref_uhf import qro
        c, _, _ = qro(mf)
    nc = count_frozen_core(mol) if s.frozen_core else 0
    na, nb = mol.nelec
    nd = getattr(s, 'nda', s.n)
    cross = gto.intor_cross('int1e_ovlp', mol, s.mol)
    with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
        dipoles = mol.intor_symmetric('int1e_r', comp=3)
    result = []
    for occ, block in ((c[:, nc:nb], slice(None, nd)), (c[:, nb:na], slice(nd, None))):
        on_site = s.fragment_plan.lmo_fragments[block] == f
        source = s.orb.C_lmo[:, block][:, on_site]
        if source.shape[1] != occ.shape[1]:
            raise ValueError(f'fragment {f} has a different active occupied space')
        if not occ.shape[1]:
            continue
        u, sigma, vt = np.linalg.svd(occ.T @ cross @ source, full_matrices=False)
        if sigma.min() < 1e-8:
            raise ValueError(f'fragment {f} occupied projection is singular, supply an explicit monomer')
        seed = occ @ (u @ vt)
        result.append(seed @ _boys(seed.T @ dipoles @ seed, tol=tol))
    return np.column_stack(result) if result else c[:, :0]


def _isolated_scf(s, atoms, charge, spin, threads):
    """Same-geometry, own-basis HF calculation for a fragment or subsystem."""
    from pyscf import gto, lib, scf

    mol = s.mol
    frag = gto.M(atom=[(mol.atom_symbol(i), mol.atom_coord(i)) for i in atoms],
                 unit='Bohr', basis=mol.basis, cart=mol.cart, charge=int(charge), spin=spin,
                 verbose=mol.verbose, max_memory=mol.max_memory)
    if spin:
        factory = scf.UHF if s.reference == 'qro' else scf.ROHF
    else:
        factory = scf.RHF
    mf = factory(frag)
    if getattr(s.mf, 'with_df', None) is not None:
        mf = mf.density_fit(auxbasis=s.mf.with_df.auxbasis)
    mf.max_cycle = max(s.mf.max_cycle, 150)
    mf.conv_tol = min(s.mf.conv_tol, 1e-12)
    mf.conv_tol_grad = s.mf.conv_tol_grad
    # Parallel SCF reductions can select different nearly degenerate minima.
    with lib.with_omp_threads(threads):
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'isolated fragment SCF did not converge for atoms {atoms}')
    return mf


def isolated(driver, charges, *, scf_threads=1):
    """Run isolated fragments at the complex geometry in their own basis.

    The user-specified integer charges must match the assigned determinant.
    Fragment spin is the number of alpha SOMOs. Use explicit monomers for
    non-default SCF initial guesses or more elaborate orbital selection.
    The isolated SCF defaults to serial OpenMP reductions. Pass None
    to inherit PySCF's current thread count.
    """
    from numbers import Integral

    s, r = driver.solver, driver.led
    if r is None:
        raise ValueError('run the complex with led=True first')
    if scf_threads is not None and (isinstance(scf_threads, bool)
                                    or not isinstance(scf_threads, Integral) or scf_threads < 1):
        raise ValueError('scf_threads must be a positive integer or None')
    mol, ne = s.mol, r.reference.electrons
    if len(charges) != len(ne):
        raise ValueError('give one charge per fragment')
    for f, q in enumerate(charges):
        atoms, _, _ = _fragment(s, f)
        expected = int(mol.atom_charges()[atoms].sum() - ne[f].sum())
        if isinstance(q, bool) or not isinstance(q, Integral) or q != expected:
            raise ValueError(f'fragment {f} has assigned charge {expected}, given {q!r}')
    results = []
    for f, q in enumerate(charges):
        atoms, opt, triples = _fragment(s, f)
        spin = int(ne[f, 0] - ne[f, 1])
        mf = _isolated_scf(s, atoms, q, spin, scf_threads)
        frag = mf.mol
        if frag.nelectron <= 1:
            # The isolated Hamiltonian has no electron pair. Even an open
            # fragment (e.g. H) has exactly zero CC and triples correlation.
            results.append(Monomer(float(mf.e_tot), 0., 0., tuple(frag.nelec), frag.atom_coords(),
                                   _bases(s, atoms), _method(s, opt, triples, spin)))
            continue
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        kw = dict(opt)
        pno = kw.pop('PNO')
        stability = driver.uhf_stability
        if spin and s.reference == 'qro' and stability == 'follow':
            from .uhf_ref import follow_instabilities
            mf = follow_instabilities(mf)
            stability = None
        if s.localizer == 'boys_checked':
            kw['c_lmo'] = _projected_lmos(s, f, mf, opt['LOCAL_CONVERGENCE'])
        # A diagonal rule may alter both the PNO cut and the prescreen.
        # Supply the already resolved thresholds to the standalone solve.
        sub = DLPNO_CCSD_T(mf, pno=pno, auxbasis=s.auxmol.basis, triples=triples,
                           localizer=s.localizer, frozen_core=s.frozen_core, verbose=s.verbose,
                           uhf_stability=stability, **kw)
        sub.kernel()
        results.append(monomer(sub))
        del sub
    return results


def _verify_monomers(s, r, inputs, *, fixed):
    from scipy.spatial.distance import pdist

    if len(inputs) != len(r.reference.electrons):
        raise ValueError('give one isolated calculation per fragment in partition order')
    result = []
    for f, x in enumerate(inputs):
        m = x if isinstance(x, Monomer) else monomer(x)
        atoms, opt, triples = _fragment(s, f)
        if m.nelec != tuple(r.reference.electrons[f]):
            raise ValueError(f'fragment {f} has different electron or spin counts')
        if m.basis != _bases(s, atoms):
            raise ValueError(f'fragment {f} atoms, ordering or basis sets differ')
        if m.method != _method(s, opt, triples, m.nelec[0]-m.nelec[1]):
            raise ValueError(f'fragment {f} requires matching reference, core, localization, thresholds and triples')
        if fixed and not np.allclose(pdist(m.coords), pdist(s.mol.atom_coords()[atoms]),
                                     rtol=0, atol=1e-7):
            raise ValueError(f'fragment {f} is not at the complex geometry')
        if not np.isfinite(m.energy):
            raise ValueError(f'fragment {f} has a non-finite energy')
        result.append(m)
    return result


def _distribute(matrix, weights):
    """Allocate each site's preparation energy once, over its incident edges."""
    edges = np.triu(matrix, 1)
    edges += edges.T
    if weights == 'absolute':
        edges = np.abs(edges)
    elif weights != 'signed':
        raise ValueError("weights must be 'absolute' or 'signed'")
    scale = np.abs(edges).sum(axis=1)
    denom = edges.sum(axis=1)
    singular = np.abs(denom) <= 1e-14*scale
    if np.any(singular & (matrix.diagonal() != 0)):
        raise ValueError('cannot distribute nonzero preparation over zero or cancelling pair energies')
    ratio = np.divide(matrix.diagonal(), denom, out=np.zeros_like(denom, dtype=float),
                      where=~singular)
    return _fold(ratio[:, None]*edges)


@dataclass
class Pairwise:
    """Unique fragment-pair interaction energies. Geometric strain stays separate."""
    electrostatic: np.ndarray
    exchange: np.ndarray
    ref_preparation: np.ndarray
    dispersion: np.ndarray
    nondispersion: np.ndarray
    triples: np.ndarray
    corr_preparation: np.ndarray

    @property
    def total(self):
        return (self.electrostatic + self.exchange + self.ref_preparation
                + self.dispersion + self.nondispersion + self.triples + self.corr_preparation)


@dataclass
class Interaction:
    """Interaction and optional strain at fixed monomer identities, in Eh."""
    ref: np.ndarray
    ccsd: np.ndarray
    triples: np.ndarray
    three_center: dict
    strain: np.ndarray
    electrostatic: np.ndarray
    exchange: np.ndarray
    dispersion: np.ndarray
    monomers: tuple

    @property
    def standard(self):
        """Diagonal preparation and unique pairs. Three-center triples stay separate."""
        return self.ref + self.ccsd + self.triples

    @property
    def e_int(self):
        return float(self.standard.sum() + sum(self.three_center.values()))

    @property
    def e_bind(self):
        return self.e_int + float(self.strain.sum())

    @property
    def nondispersion(self):
        return float(self.ccsd.sum() - self.dispersion.sum())

    @property
    def components(self):
        """Additive binding-energy terms, including optional geometric strain."""
        return dict(strain=float(self.strain.sum()), ref_preparation=float(np.trace(self.ref)),
                    electrostatic=float(self.electrostatic.sum()), exchange=float(self.exchange.sum()),
                    dispersion=float(self.dispersion.sum()), nondispersion=self.nondispersion,
                    triples=float(self.triples.sum()+sum(self.three_center.values())))

    def fp_led(self, *, weights='absolute', three_center=None):
        """Distribute electronic preparation over pairs (fp-LED).

        'absolute' follows LEDAW, 'signed' uses signed pair energies.
        Irreducible three-fragment triples require an explicit projection.
        """
        if three_center not in (None, 'equal'):
            raise ValueError("three_center must be None or 'equal'")
        t = np.triu(self.triples, 1)
        for (i, j, k), value in self.three_center.items():
            if value and three_center is None:
                raise ValueError("use three_center='equal' to share three-fragment triples")
            t[i, j] += value/3
            t[j, k] += value/3
            t[i, k] += value/3
        ref_prep = _distribute(self.ref, weights)
        prep = _distribute(self.ref + self.ccsd + np.diag(self.triples.diagonal()) + t, weights)
        out = Pairwise(self.electrostatic, self.exchange, ref_prep, self.dispersion,
                       np.triu(self.ccsd, 1)-self.dispersion, t, prep-ref_prep)
        _check(out.total.sum(), self.e_int, 'pairwise interaction', 1e-10)
        return out


def interaction(driver, monomers=None, *, charges=None, relaxed=None):
    """Subtract isolated fragment energies from a completed complex LED.

    Provide completed monomer drivers/snapshots, or charges to run them.
    Optionally supply separate optimized monomers to include strain.
    """
    s, r = driver.solver, driver.led
    if r is None:
        raise ValueError('run the complex with led=True first')
    if (monomers is None) == (charges is None):
        raise ValueError('give either monomers or charges')
    if charges is not None:
        monomers = isolated(driver, charges)
    fixed = _verify_monomers(s, r, monomers, fixed=True)
    free = fixed if relaxed is None else _verify_monomers(s, r, relaxed, fixed=False)
    ref = r.reference.pairs - np.diag([m.ref for m in fixed])
    ccsd = r.strong.pairs + r.weak - np.diag([m.ccsd for m in fixed])
    triples = -np.diag([m.triples for m in fixed])
    three = {}
    for (i, j, k), value in r.triples.items():
        if i == j or j == k:
            triples[i, k] += value
        else:
            three[i, j, k] = value
    strain = np.array([x.energy-y.energy for x, y in zip(fixed, free)])
    out = Interaction(ref, ccsd, triples, three, strain, np.triu(r.reference.electrostatic, 1),
                      np.triu(r.reference.exchange, 1), r.dispersion, tuple(fixed))
    _check(out.e_int, driver.e_tot-sum(m.energy for m in fixed), 'interaction energy')
    _check(sum(out.components.values()), driver.e_tot-sum(m.energy for m in free), 'binding energy')
    return out
