"""CAS spin-orbit state interaction on a common real orbital basis.

Energies, diagonal shifts and the spatial SOMF integrals are in hartree.
The spin-free basis is ordered by input root, then M = S, ..., -S.
The magnetic operators use a common gauge origin in bohr. See
docs/M2_CAS_QDPT.md for the Hamiltonian, tests and scope.
"""
from dataclasses import dataclass, field, replace
from math import comb
from time import perf_counter

import numpy as np
from pyscf import fci, lib, mcscf
from pyscf.data import nist

from electrolites import somf
from electrolites.isc.soc import SpinState, _host, _tdm_blocks


def _spin(s):
    """Cartesian spin matrices, rows and columns in descending M order."""
    m = np.arange(s, -s - .5, -1.)
    plus = np.diag(np.sqrt((s - m[1:]) * (s + m[1:] + 1)), 1)
    return np.array([.5 * (plus + plus.T), -.5j * (plus - plus.T), np.diag(m)])


def _cross_spin(s, xyz):
    """<s+1,M|Hso|s,m> from the highest-weight alpha/beta transition.

    The spherical components of the spin tensor are -T+/sqrt(2), Tz,
    T-/sqrt(2). The highest-weight Clebsch-Gordan coefficient is one.
    """
    x, y, z = xyz
    m = np.arange(s, -s - .5, -1.)
    j = np.arange(len(m))
    norm = 2 * (s + 1) * (2 * s + 1)
    out = np.zeros((len(m) + 2, len(m)), complex)
    out[j, j] = .5 * (x - 1j*y) * np.sqrt((s+m+1) * (s+m+2) / norm)
    out[j+1, j] = -z * np.sqrt(((s+1)**2 - m**2) / norm)
    out[j+2, j] = -.5 * (x + 1j*y) * np.sqrt((s-m+1) * (s-m+2) / norm)
    return 1j * out


def _check_states(states):
    if not states:
        raise ValueError('at least one spin-free root is required')
    n, ne = states[0].norb, sum(states[0].nelec)
    for i, st in enumerate(states):
        if (st.norb != n or sum(st.nelec) != ne or st.s < 0
                or st.energy is None or np.iscomplexobj(st.energy)
                or not np.isfinite(st.energy)):
            raise ValueError('roots must share a CAS and have finite energies')
        if hasattr(st, 'spin_blocks'):          # e.g. mrci.State, not a full CI vector
            if any(abs(prev.overlap(st)) > 1e-7 for prev in states[:i]):
                raise ValueError('same-spin CI roots must be orthogonal')
            continue
        ci = st.highest
        for part in (ci.real, ci.imag) if np.iscomplexobj(ci) else (ci,):
            ss = fci.spin_op.contract_ss(np.ascontiguousarray(part), n, st.nelec)
            if np.linalg.norm(ss - st.s * (st.s + 1) * part) > 1e-7:
                raise ValueError(f'root {i} is not a pure S={st.s} state')
        for prev in states[:i]:
            if st.s == prev.s and abs(np.vdot(prev.highest, ci)) > 1e-8:
                raise ValueError('same-spin CI roots must be orthogonal')


def _blocks(a, b):
    """Only highest-weight densities. Indices p,q mean <create p, remove q>."""
    if hasattr(a, 'spin_blocks'):
        return a.spin_blocks(b)
    ca, cb = a.highest, b.highest
    if a.s == b.s and not (np.iscomplexobj(ca) or np.iscomplexobj(cb)):
        aa, bb = fci.direct_spin1.trans_rdm1s(ca, cb, a.norb, a.nelec)
        return {(0, 0): aa.T, (1, 1): bb.T}
    return _tdm_blocks(ca, a.nelec, cb, b.nelec, a.norb)


@dataclass
class MagneticResponse:
    """One molecule in a static field. Energies are relative to E0(B=0)."""
    levels_eh: np.ndarray
    populations: np.ndarray
    free_energy_eh: float
    moment_mu_b: np.ndarray
    susceptibility_cm3_mol: np.ndarray

    @property
    def isotropic_cm3_mol(self):
        return float(np.trace(self.susceptibility_cm3_mol) / 3)


def _thermal_response(h, operators, kt):
    """Canonical averages for a Hermitian H and Hermitian operators O.

    Returns levels, populations, free energy, <O_a> and the isothermal
    response -d<O_a>/dx_b for H + sum_b x_b O_b. H and kt share one unit.
    """
    levels, u = np.linalg.eigh(h)
    p = np.exp(-(levels - levels[0]) / kt)
    free = levels[0] - kt * np.log(p.sum())
    p /= p.sum()
    op = u.conj().T @ operators @ u
    mean = np.einsum('i,aii->a', p, op).real
    # Divided difference of the Boltzmann weights. In each degenerate
    # subspace the limiting coefficient is p_i, including off-diagonals.
    gap = abs(levels[:, None] - levels) / kt
    w = np.divide(-np.expm1(-gap), gap, out=np.ones_like(gap), where=gap != 0)
    w *= np.maximum(p[:, None], p)
    flat = op.reshape(len(op), -1)
    response = ((w.ravel() * flat) @ flat.conj().T).real - np.outer(mean, mean)
    return levels, p, float(free), mean, response / kt


def _magnetic_response(e, zeeman, temperature, field):
    """Canonical ensemble for H(B) = H(0) + mu_B B.(L + g_e S)."""
    field = np.asarray(field)
    if (field.shape != (3,) or np.iscomplexobj(field) or not np.isfinite(field).all()
            or not np.isscalar(temperature) or np.iscomplexobj(temperature)
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError('give a positive temperature in K and a finite field vector in T')
    mu = nist.BOHR_MAGNETON / nist.HARTREE2J
    kt = nist.BOLTZMANN * temperature / nist.HARTREE2J
    h = np.diag(e - e[0]) + mu * np.einsum('a,aij->ij', field, zeeman)
    levels, p, free, mean, response = _thermal_response(h, zeeman, kt)
    # One J/T = 1e3 erg/G, one T = 1e4 G. Convert mu_B/T to cgs molar units.
    chi = response * mu * (.1 * nist.AVOGADRO * nist.BOHR_MAGNETON)
    return MagneticResponse(levels, p, free, -mean, chi)


def _sphere(order):
    """Lebedev directions and weights (sum 1)."""
    from pyscf.dft.LebedevGrid import LEBEDEV_ORDER, MakeAngularGrid
    if order not in LEBEDEV_ORDER or order < 3:
        raise ValueError('give a valid Lebedev order >= 3')
    grid = MakeAngularGrid(LEBEDEV_ORDER[order])
    return grid[:, :3], grid[:, 3]


@dataclass
class ZeroFieldSplitting:
    """Splitting in cm^-1. Columns of axes are lab-frame x, y, z."""
    tensor_cm: np.ndarray
    D_cm: float
    E_cm: float
    axes: np.ndarray
    effective_cm: np.ndarray
    residual_cm: float
    min_weight: float


def _fit_zfs(spin, heff, weight):
    """Fit the five independent coefficients of S.D.S, Tr(D) = 0."""
    x, y, z = spin
    q = np.array([x@x - z@z, y@y - z@z, x@y + y@x, x@z + z@x, y@z + z@y])
    design = q.reshape(5, -1).T
    c = np.linalg.lstsq(np.vstack((design.real, design.imag)),
                        np.r_[heff.real.ravel(), heff.imag.ravel()], rcond=None)[0]
    xx, yy, xy, xz, yz = c
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, -xx-yy]])
    vals, axes = np.linalg.eigh(tensor)
    order = np.argsort(abs(vals))
    dx, dy, dz = vals[order]
    axes = axes[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    residual = np.linalg.norm(heff - np.einsum('i,ijk->jk', c, q))
    return ZeroFieldSplitting(tensor, 1.5*dz, .5*(dx-dy), axes, heff, residual, weight)


@dataclass
class Interaction:
    """SOC eigensystem. Columns of vectors are the mixed states.

    hamiltonian is relative to offset (the lowest shifted spin-free
    energy). energies are absolute. soc and spin are in the unmixed basis.
    """
    states: tuple
    labels: tuple
    shifts: np.ndarray
    offset: float
    hamiltonian: np.ndarray
    soc: np.ndarray
    vectors: np.ndarray
    relative_energies: np.ndarray
    spin: np.ndarray
    transition_dm: np.ndarray
    z_act: np.ndarray
    metadata: dict = field(default_factory=dict)
    density: np.ndarray | None = None
    active: np.ndarray | None = None
    core: np.ndarray | None = None
    mol: object = None
    ssc: np.ndarray | None = None

    @property
    def energies(self):
        return self.offset + self.relative_energies

    @property
    def levels_cm(self):
        e = self.relative_energies
        return (e - e[0]) * nist.HARTREE2WAVENUMBER

    @property
    def weights(self):
        """Weight of each spin-free root in each mixed state, summed over M."""
        return np.add.reduceat(abs(self.vectors)**2,
                               [i for i, (_, s, m) in enumerate(self.labels) if m == s],
                               axis=0)

    def transform(self, operator):
        """Transform one or many full spin-projection operators to the SOC basis."""
        op = np.asarray(operator)
        if op.shape[-2:] != self.hamiltonian.shape:
            raise ValueError('operator must have one row/column per (root, M)')
        return self.vectors.conj().T @ op @ self.vectors

    def one_body(self, active_integrals):
        """Spin-free one-body operator on the active orbitals, in the SOC basis.

        A doubly occupied core contributes an additional scalar times identity.
        """
        op = np.asarray(active_integrals)
        if op.shape[-2:] != self.z_act.shape[-2:]:
            raise ValueError('one-body integrals must be in the active space')
        mat = np.einsum('...pq,ijpq->...ij', op, self.transition_dm)
        root, s, m = np.array(self.labels).T
        root = root.astype(int)
        same = (s[:, None] == s) & (m[:, None] == m)
        return self.transform(mat[..., root[:, None], root] * same)

    def _origin(self, origin):
        if self.mol is None:
            raise ValueError('AO properties require the casci driver')
        if origin is None:
            return np.average(self.mol.atom_coords(), axis=0,
                              weights=self.mol.atom_charges())
        o = np.asarray(origin, dtype=float)
        if o.shape != (3,) or not np.isfinite(o).all():
            raise ValueError('origin must be a finite 3-vector in bohr')
        return o

    def dipole(self, origin=None):
        """Total length-gauge dipole matrices in atomic units, including nuclei."""
        o = self._origin(origin)
        with self.mol.with_common_orig(o):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        fixed = self.mol.atom_charges() @ (self.mol.atom_coords() - o)
        fixed -= 2 * np.einsum('xij,ik,jk->x', r, self.core, self.core)
        return (fixed[:, None, None] * np.eye(len(self.labels))
                - self.one_body(self.active.T @ r @ self.active))

    def zeeman(self, origin=None):
        """Dimensionless L + g_e S in the mixed basis, common origin (bohr).

        Default origin is the center of nuclear charge. Only the orbital
        and free-spin Zeeman terms are included.
        """
        o = self._origin(origin)
        with self.mol.with_common_orig(o):
            ang = -1j * self.mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        return (self.one_body(self.active.T @ ang @ self.active)
                + nist.G_ELECTRON * self.transform(self.spin))

    def magnetic_response(self, temperature, field=(0., 0., 0.), origin=None):
        """Moment (mu_B) and differential molar susceptibility (cgs cm^3/mol).

        Temperature is in kelvin and field is a Cartesian vector in tesla.
        Only the linear Zeeman term in this finite state manifold is used.
        The result includes thermal redistribution and interlevel mixing.
        """
        return _magnetic_response(self.relative_energies, self.zeeman(origin),
                                  temperature, field)

    def powder_moment(self, temperature, field, order=5, origin=None):
        """Longitudinal moment in mu_B, averaged over a Lebedev sphere.

        Use a scalar field in tesla. Check quadrature convergence for
        anisotropic systems by increasing the Lebedev order.
        """
        if not np.isscalar(field) or np.iscomplexobj(field) or not np.isfinite(field):
            raise ValueError('give a scalar field in T')
        directions, weights = _sphere(order)
        op = self.zeeman(origin)
        moment = 0.
        for direction, weight in zip(directions, weights):
            r = _magnetic_response(self.relative_energies, op, temperature, field*direction)
            moment += weight * (direction @ r.moment_mu_b)
        return float(moment)

    def kramers_g(self, first=0, origin=None, tol=1e-9):
        """Principal effective g values and laboratory axes (columns).

        Project the linear Zeeman operator into an isolated Kramers pair.
        The squared g matrix is invariant to arbitrary unitary rotations
        of the two spinors. No sign convention for a pseudospin is assumed.
        """
        e = self.relative_energies
        if (self.states[0].s % 1 != .5 or not isinstance(first, (int, np.integer))
                or first < 0 or first + 1 >= len(e) or not np.isfinite(tol) or tol <= 0
                or abs(e[first + 1] - e[first]) > tol
                or (first and e[first] - e[first-1] <= tol)
                or (first + 2 < len(e) and e[first+2] - e[first+1] <= tol)):
            raise ValueError('select an isolated Kramers doublet')
        m = self.zeeman(origin)[:, first:first+2, first:first+2]
        m = m - .5 * np.trace(m, axis1=1, axis2=2)[:, None, None] * np.eye(2)
        gg = 2 * np.einsum('aij,bji->ab', m, m).real
        g2, axes = np.linalg.eigh(gg)
        return np.sqrt(np.maximum(0, g2)), axes

    def with_spin_spin(self, *, backend='cpu', coupling='same_spin',
                       g_factor=nist.G_ELECTRON):
        """Return the SOC + dipolar SSC eigensystem on the same CAS roots.

        'same_spin' keeps all SSC transitions of equal multiplicity,
        including inter-root terms. 'full' also couples different spins
        allowed by the rank-two selection rule. The original SOC-only
        object is unchanged. The backend controls the spatial integrals.
        """
        from electrolites import spin_spin
        if self.ssc is not None:
            raise ValueError('spin-spin coupling already included')
        if self.metadata.get('contracted_spin_tensors'):
            raise NotImplementedError('contracted PT2 states provide only one-body spin tensors')
        if self.mol is None or self.active is None:
            raise ValueError('spin-spin integrals require the CASCI orbital information')
        if coupling not in ('same_spin', 'full'):
            raise ValueError("coupling must be 'same_spin' or 'full'")
        start = perf_counter()
        v = spin_spin.integrals(self.mol, self.active, backend=backend, g_factor=g_factor)
        middle = perf_counter()
        ssc = spin_spin._matrix(self.states, v, same_spin=coupling == 'same_spin')
        h = self.hamiltonian + ssc
        levels, u = np.linalg.eigh(h)
        info = dict(self.metadata, ssc_backend=backend, ssc_coupling=coupling,
                    ssc_g_factor=float(g_factor), ssc_integrals_s=middle-start,
                    ssc_interaction_s=perf_counter()-middle)
        return replace(self, ssc=ssc, hamiltonian=h, vectors=u, relative_energies=levels,
                       metadata=info)

    def spin_spin_zfs(self, parent=0):
        """First-order SSC of one spin-free parent, without state mixing (cm^-1)."""
        if self.ssc is None:
            raise ValueError('call with_spin_spin() first')
        if (not isinstance(parent, (int, np.integer)) or not 0 <= parent < len(self.states)
                or self.states[parent].s < 1):
            raise ValueError('select a spin-free parent with S >= 1')
        rows = [i for i, (r, _, _) in enumerate(self.labels) if r == parent]
        heff = self.ssc[np.ix_(rows, rows)] * nist.HARTREE2WAVENUMBER
        return _fit_zfs(_spin(self.states[parent].s), heff, 1.)

    def zfs(self, parent=0, first=0, tol=1e-9):
        """Splitting of an isolated multiplet for the current Hamiltonian, in cm^-1.

        Project 2S+1 consecutive mixed states from index first onto the
        spin-free root parent. Symmetric orthogonalization gives a unitary
        map to the parent spin basis. Inspect the minimum squared singular
        value of the projection and the Frobenius norm of the fit residual,
        especially for strong mixing and higher-rank terms (S >= 2).
        """
        if not isinstance(parent, (int, np.integer)) or not 0 <= parent < len(self.states):
            raise ValueError('parent must index a spin-free root')
        s = self.states[parent].s
        n = int(2*s+1)
        e = self.relative_energies
        if (s < 1 or not isinstance(first, (int, np.integer))
                or first < 0 or first+n > len(e) or not np.isfinite(tol) or tol <= 0
                or (first and e[first] - e[first-1] <= tol)
                or (first+n < len(e) and e[first+n] - e[first+n-1] <= tol)):
            raise ValueError('select an isolated multiplet with S >= 1')
        rows = [i for i, (r, _, _) in enumerate(self.labels) if r == parent]
        u, sv, vh = np.linalg.svd(self.vectors[rows, first:first+n])
        if sv[-1] < 1e-8:
            raise ValueError('singular projection onto the selected spin-free root')
        rotation = u @ vh
        levels = e[first:first+n]
        levels = (levels - levels.mean()) * nist.HARTREE2WAVENUMBER
        heff = (rotation * levels) @ rotation.conj().T
        return _fit_zfs(_spin(s), heff, float(sv[-1]**2))


def state_interaction(states, z_act, *, shifts=None):
    """Diagonalize spin-free energies plus SOMF for orthonormal SpinState roots.

    All roots must refer to exactly the same spatial orbitals. z_act is
    real antisymmetric (3,ncas,ncas), including the Breit-Pauli prefactor.
    shifts gives optional *additive*, diagonal-only corrections, one per
    spin-free root, in hartree. The CI vectors and SOMF are unchanged.
    """
    states = tuple(states)
    _check_states(states)
    n, nr = states[0].norb, len(states)
    z = _host(z_act)
    if (z.shape != (3, n, n) or np.iscomplexobj(z) or not np.isfinite(z).all()
            or np.max(abs(z + z.transpose(0, 2, 1))) > 1e-10):
        raise ValueError('expected three finite real antisymmetric SOMF matrices')
    z = (z - z.transpose(0, 2, 1)) * .5
    shifts = np.zeros(nr) if shifts is None else np.asarray(shifts)
    if shifts.shape != (nr,) or np.iscomplexobj(shifts) or not np.isfinite(shifts).all():
        raise ValueError('give one finite real energy shift per spin-free root')
    e0 = np.array([st.energy for st in states]) + shifts
    labels = tuple((i, st.s, m) for i, st in enumerate(states)
                   for m in np.arange(st.s, -st.s - .5, -1.))
    size = len(labels)
    cuts = np.cumsum([0] + [int(2 * st.s + 1) for st in states])
    slices = [slice(a, b) for a, b in zip(cuts, cuts[1:])]
    hso = np.zeros((size, size), complex)
    spin = np.zeros((3, size, size), complex)
    dm = np.zeros((nr, nr, n, n), complex)
    for i, a in enumerate(states):
        si = slices[i]
        spin[:, si, si] = _spin(a.s)
        for j, b in enumerate(states):
            if a.s == b.s:
                if i < j:
                    continue
                g = _blocks(a, b)
                aa, bb = g.get((0, 0), 0.), g.get((1, 1), 0.)
                dm[i, j] = aa + bb
                dm[j, i] = dm[i, j].conj().T
                if a.s == 0:
                    continue
                xyz = np.einsum('kpq,pq->k', z, aa - bb) / (2 * a.s)
                block = 1j * np.einsum('k,kij->ij', xyz, spin[:, si, si])
            elif a.s == b.s + 1:
                g = _blocks(a, b)[0, 1]
                block = _cross_spin(b.s, np.einsum('kpq,pq->k', z, g))
            else:
                continue
            hso[si, slices[j]] = block
            if i != j:
                hso[slices[j], si] = block.conj().T
    if not np.allclose(hso, hso.conj().T, atol=1e-12, rtol=0):
        raise ValueError('non-Hermitian spin-orbit Hamiltonian')
    h = hso + np.diag(np.repeat(e0 - e0.min(), np.diff(cuts)))
    levels, u = np.linalg.eigh(h)
    return Interaction(states, labels, shifts, e0.min(), h, hso, u, levels, spin,
                       dm, z, {'diagonal_shifts': bool(np.any(shifts))})


def _sectors(ncas, nelec, roots):
    """Check electron parity and the exact dimension of each spin sector."""
    if not roots:
        raise ValueError('specify at least one spin sector')
    for s, count in roots.items():
        if (not isinstance(count, (int, np.integer)) or count < 1
                or not np.isfinite(s) or s < 0 or (nelec - 2*s) % 2):
            raise ValueError(f'invalid spin or root count for S={s}')
        a = int(nelec / 2 + s)
        b = nelec - a
        if a > ncas or b < 0:
            raise ValueError(f'S={s} is impossible in this CAS')
        dim = comb(ncas, a) * comb(ncas, b)
        if b:
            dim -= comb(ncas, a + 1) * comb(ncas, b - 1)
        if count > dim:
            raise ValueError(f'only {dim} roots with S={s} exist in this CAS')
        yield float(s), count, (a, b)


def _active_eri_gpu(mc, active):
    """Exact (pq|rs) in packed pair order using batched Coulomb builds.

    As in casscf_gpu._DirectERIS, J[(C_r C_s^T + C_s C_r^T)/2] gives
    (mu nu|rs). CASCI only needs the projection onto active p,q. Avoid
    four-centre AO tiles and the orbital optimizer's exchange builds.
    """
    import cupy as cp
    c = cp.asarray(active)
    p, q = np.tril_indices(c.shape[1])
    eri = cp.empty((len(p), len(p)))
    mf = mc._jk_mf()
    for i in range(0, len(p), 16):
        b = slice(i, i+16)
        d = c.T[p[b], :, None] * c.T[q[b], None, :]
        j = mf.get_j(mc.mol, .5 * (d + d.transpose(0, 2, 1)), hermi=1)
        eri[b] = (c.T @ j @ c)[:, p, q]
    return cp.asnumpy(.5 * (eri + eri.T))


def _hamiltonian(mf, mo, ncore, ncas, ne, backend, density_fit):
    """Active one- and two-electron integrals, the core energy and an FCI class."""
    if backend == 'gpu':
        from electrolites import casscf_gpu, fci_gpu
        mc = casscf_gpu.CASCI(mf, ncas, ne, ncore=ncore, density_fit=density_fit)
        solver = fci_gpu.FCISolver
    elif backend == 'cpu':
        ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
        auxbasis = getattr(getattr(ref, 'with_df', None), 'auxbasis', None)
        if hasattr(ref, 'undo_df'):
            ref = ref.undo_df()
        mc = mcscf.CASCI(ref, ncas, ne, ncore=ncore)
        if density_fit:
            mc = mc.density_fit(auxbasis=auxbasis)
        solver = fci.direct_spin1.FCI
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")
    h1, ecore = mc.get_h1eff(mo)
    if backend == 'gpu' and not density_fit:
        h2 = _active_eri_gpu(mc, mo[:, ncore:ncore+ncas])
    else:
        h2 = mc.get_h2eff(mo)
    return h1, h2, ecore, solver


def _solve(mf, mo, ncore, ncas, sectors, backend, density_fit, conv_tol):
    # Use exactly one core potential and integral transformation in all
    # sectors. Canonicalizing the orbitals separately could change phases.
    if backend == 'gpu' and any(max(comb(ncas, na), comb(ncas, nb)) >= 65536
                                for _, _, (na, nb) in sectors):
        raise NotImplementedError('GPU FCI string addresses exceed 16 bits')
    h1, h2, ecore, solver = _hamiltonian(mf, mo, ncore, ncas, sectors[0][2], backend,
                                         density_fit)
    states = []
    for s, count, ne in sectors:
        fs = solver(mf.mol)
        fs.spin, fs.nroots = int(2*s), count
        fs.conv_tol, fs.max_cycle, fs.verbose = conv_tol, 200, 0
        fs.conv_tol_residual = min(1e-9, np.sqrt(conv_tol))
        fs.lindep, fs.max_space = 1e-22, max(40, min(128, comb(ncas, ne[0])*comb(ncas, ne[1])))
        # A higher-spin root shifted by only 0.1 Eh per unit of S^2
        # can sit below a requested excited state. Check S^2 again below.
        fs = fci.addons.fix_spin_(fs, shift=1., ss=s*(s+1))
        es, cis = fs.kernel(h1, h2, ncas, ne, ecore=ecore)
        es = np.atleast_1d(es)
        if len(es) != count or not np.all(fs.converged):
            raise RuntimeError(f'CASCI did not converge {count} roots at S={s}')
        if count == 1:
            cis = [cis]
        for r, (e, ci) in enumerate(zip(es, cis, strict=True)):
            states.append(SpinState(s, _host(ci), ne, ncas, float(e), f'S={s} root {r}'))
    return states


def _pt2_energy(driver, engine, single_cutoff):
    """Optionally screen only the singly external Sr and Si classes.

    Both implementations read PySCF's NUMERICAL_ZERO when accumulating
    a class. Scope its override to those two contractions. Like the GPU
    NEVPT adapter, use separate processes for concurrent calculations.
    """
    if single_cutoff is None:
        return driver.kernel()
    from pyscf.mrpt import nevpt2

    def screened(func):
        def evaluate(*args, **kwargs):
            with lib.temporary_env(nevpt2, NUMERICAL_ZERO=single_cutoff):
                return func(*args, **kwargs)
        return evaluate

    with lib.temporary_env(engine, Sr=screened(engine.Sr), Si=screened(engine.Si)):
        return driver.kernel()


def _sc_nevpt2(mf, mo, states, backend, single_cutoff):
    """All-electron SC-NEVPT2 diagonal corrections in input root order.

    Each state has a private CASCI object with canonical core and virtual
    orbitals. All roots keep the common active space. The default of PySCF
    is not used: it mixes natural active orbitals of occupation 2 or 0 with
    the core or virtual orbitals, separately for each root.
    """
    if backend == 'gpu':
        from electrolites import nevpt2_gpu as engine
    else:
        from pyscf.mrpt import nevpt2 as engine
    ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
    if hasattr(ref, 'undo_df'):
        ref = ref.undo_df()
    shifts = []
    for st in states:
        mc = mcscf.CASCI(ref, st.norb, st.nelec)
        mc.fcisolver = fci.direct_spin1.FCI(ref.mol)
        mc.fcisolver.spin = int(2*st.s)
        mc.mo_coeff = mo.copy()
        mc.ci = st.highest.copy()
        mc.e_tot = st.energy
        driver = engine.NEVPT(mc, density_fit=False)
        driver.mo_coeff, driver.ci, driver.mo_energy = mc.canonicalize(
            mc.mo_coeff, mc.ci, cas_natorb=False, verbose=0)
        driver.canonicalized = True
        shifts.append(_pt2_energy(driver, engine, single_cutoff))
    return np.array(shifts)


def casci(mf, ncas, nelecas, roots, *, mo_coeff=None, method='exact',
          density='sa', weights=None, shifts=None, pt2=None,
          pt2_single_cutoff=None, backend='cpu',
          somf_device='cpu', density_fit=None, auxbasis='def2-universal-jfit',
          conv_tol=1e-12):
    """CASCI + SOC for a mapping {spin S: number of spin-free roots}.

    The orbitals are common to every root, with doubly occupied core
    followed by active orbitals. Use mo_coeff to supply CASSCF or natural
    orbitals. Input, output and shifts use mapping order, then root number.
    The default mean field gives equal weight to each spin block, then
    equal weight within each block. Alternatively give per-root weights,
    density='scf', or an explicit real AO density. density_fit controls
    CASCI independently of the SOMF method ('exact', 'ri1x', '1e').
    pt2='sc-nevpt2' computes diagonal-only, state-specific corrections.
    This requires exact integrals and a complete MO matrix. Alternatively
    supply shifts in hartree. Both leave the CASCI density and SOC fixed.
    pt2_single_cutoff screens the squared norms of the Sr and Si perturbers
    only. The default uses PySCF's standard numerical zero. Run concurrent
    screened or GPU NEVPT calculations in separate processes.
    """
    t0 = perf_counter()
    mol = mf.mol
    if not np.isfinite(conv_tol) or conv_tol <= 0:
        raise ValueError('conv_tol must be positive and finite')
    if mo_coeff is None and not mf.converged:
        raise ValueError('converge the reference or provide common orbitals')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('X2C property picture change is not implemented')
    if (not isinstance(ncas, (int, np.integer)) or ncas < 1
            or not isinstance(nelecas, (int, np.integer))
            or not 0 < nelecas <= 2*ncas or mol.nelectron < nelecas
            or (mol.nelectron - nelecas) % 2):
        raise ValueError('invalid CAS or non-closed inactive core')
    sectors = list(_sectors(ncas, nelecas, roots))
    ncore = (mol.nelectron - nelecas) // 2
    mo = _host(mf.mo_coeff if mo_coeff is None else mo_coeff)
    if (mo.ndim != 2 or np.iscomplexobj(mo) or mo.shape[0] != mol.nao
            or mo.shape[1] < ncore+ncas or not np.isfinite(mo).all()):
        raise ValueError('provide one common real spatial MO matrix')
    if pt2_single_cutoff is not None and (
            pt2 is None or not np.isfinite(pt2_single_cutoff) or pt2_single_cutoff < 0):
        raise ValueError('pt2_single_cutoff requires PT2 and a nonnegative finite cutoff')
    if pt2 is not None:
        if pt2 != 'sc-nevpt2' or shifts is not None:
            raise ValueError("choose pt2='sc-nevpt2' or external shifts")
        if mo.shape[1] != mol.nao:
            raise ValueError('SC-NEVPT2 requires the complete virtual space')
    orbitals = mo if pt2 else mo[:, :ncore+ncas]
    ovlp = mol.intor_symmetric('int1e_ovlp')
    if not np.allclose(orbitals.T @ ovlp @ orbitals, np.eye(orbitals.shape[1]),
                       rtol=0, atol=1e-8):
        raise ValueError('orbitals must be S-orthonormal')
    core, active = mo[:, :ncore], mo[:, ncore:ncore+ncas]
    if density_fit is None:
        density_fit = getattr(mf, 'with_df', None) is not None
    if pt2 and density_fit:
        raise NotImplementedError('diagonal SC-NEVPT2 requires density_fit=False')
    if method not in ('exact', 'ri1x', '1e'):
        raise ValueError('SOMF method must be exact, ri1x or 1e')
    device = somf.resolve_device(mol, somf_device)
    if method != 'exact':
        device = 'cpu'
    if isinstance(density, str) and density == 'sa':
        if weights is None:
            weights = [1. / (len(sectors)*nr) for _, nr, _ in sectors
                       for _ in range(nr)]
        weights = np.asarray(weights)
        if (weights.shape != (sum(roots.values()),) or np.iscomplexobj(weights)
                or not np.isfinite(weights).all() or np.any(weights < 0)
                or abs(weights.sum() - 1) > 1e-12):
            raise ValueError('need nonnegative per-root weights summing to one')
    elif weights is not None:
        raise ValueError("weights require density='sa'")
    elif isinstance(density, str) and density != 'scf':
        raise ValueError("density must be 'sa', 'scf' or a real AO density")
    states = _solve(mf, mo, ncore, ncas, sectors, backend, density_fit, conv_tol)
    t1 = perf_counter()
    if pt2:
        _check_states(states)
        shifts = _sc_nevpt2(mf, mo, states, backend, pt2_single_cutoff)
    t_pt = perf_counter() if pt2 else t1
    if weights is not None:
        dm1 = sum(w * fci.direct_spin1.make_rdm1(st.highest, ncas, st.nelec)
                  for w, st in zip(weights, states, strict=True))
        dm = 2 * core @ core.T + active @ dm1 @ active.T
    else:
        dm = mf.make_rdm1() if isinstance(density, str) else density
    dm = somf.total_density(mol, dm)
    if abs(np.einsum('ij,ji', dm, ovlp) - mol.nelectron) > 1e-6:
        raise ValueError('wrong electron count in the SOMF density')
    z = somf.somf_integrals(mol, dm, method, auxbasis, device=device)
    t2 = perf_counter()
    result = state_interaction(states, active.T @ z @ active, shifts=shifts)
    result.core, result.active, result.mol, result.density = core, active, mol, dm
    result.metadata.update(
        backend=backend, density_fit=density_fit, method=method,
        somf_device=device, density=density if isinstance(density, str) else 'explicit',
        weights=None if weights is None else weights.tolist(),
        pt2=pt2, pt2_single_cutoff=pt2_single_cutoff,
        pt2_s=t_pt-t1, casci_s=t1-t0, somf_s=t2-t_pt,
        interaction_s=perf_counter()-t2)
    return result
