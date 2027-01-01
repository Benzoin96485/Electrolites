"""Delta-SCF absorption spectra with automatic choice of the configurations.

The excitations follow from the orbital energies of a converged ground state.
Every one is converged as an excited SCF solution, examined (stationarity,
character, collapse, duplicates, triplet partner) and turned into a spectral
line. The matrix elements come from ``nonorthogonal``, the SCF solutions from
PySCF, ``delta_scf`` (GPU), ``dscf_saddle`` and ``csf_rohf``. See
docs/M3_AUTO_DELTA_SCF.md.
"""
from dataclasses import replace
import warnings

import numpy as np
from pyscf import scf
from pyscf.data.nist import HARTREE2EV
from scipy.sparse.linalg import LinearOperator, minres

from . import nonorthogonal as no
from . import trah
from ._population import array_module, host

__all__ = ['configurations', 'spectrum', 'format_table']

SCHEMES = ('purified', 'mixed', 'csf')
SOLVERS = ('imom', 'newton')
# Newton attempts: number of steps, largest rotation and smallest curvature (Eh)
# of the preconditioner.
_NEWTON, _STEP, _CURVATURE = 15, .2, .05


# ------------------------------------------------------------ configurations
def _levels(mf):
    """Occupations and energies with a spin axis of length 1 (closed shell) or 2."""
    occ, e = host(mf.mo_occ), host(mf.mo_energy)
    if occ.ndim == 1:
        if np.any((occ != 0) & (occ != 2)):
            raise ValueError('restricted open-shell references are not supported; use UHF or UKS')
        return occ[None]/2, e[None]
    if not np.all(np.isin(occ, (0, 1))):
        raise ValueError('integer occupations are required')
    return occ, e


def configurations(mf, nroots=None, *, interval=None, complete=False, degeneracy=1e-5):
    """Single excitations of a ground state in the order of the orbital gap.

    Give either nroots, the number of excitations, or interval, an upper
    bound in eV that the gaps must stay below. A closed-shell reference has
    one entry for each spatial pair, an unrestricted one has alpha and beta
    entries. Gaps that differ by less than degeneracy (Eh) from their
    neighbour form one set, ordered by decreasing occupied and increasing
    virtual index. complete=True extends the list to the end of a set that
    the limit cuts. Returns a list of dicts (spin, pair, gap in Eh, set) and
    a flag that tells whether a set is cut.
    """
    if (nroots is None) == (interval is None):
        raise ValueError('give either nroots or interval')
    occ, e = _levels(mf)
    rows = []
    for s in range(len(occ)):
        o, v = np.flatnonzero(occ[s] > 0), np.flatnonzero(occ[s] == 0)
        rows += [(float(e[s, a]-e[s, i]), s, int(i), int(a)) for i in o for a in v]
    rows.sort(key=lambda r: r[0])
    gaps = np.array([r[0] for r in rows])
    label = np.append(0, np.cumsum(np.diff(gaps) > degeneracy)) if rows else np.zeros(0, int)
    if nroots is not None:
        if isinstance(nroots, bool) or int(nroots) != nroots or not 0 < nroots <= len(rows):
            raise ValueError('nroots must be between 1 and the number of orbital pairs')
        n = int(nroots)
    else:
        n = int(np.sum(gaps*HARTREE2EV < interval))
    cut = bool(0 < n < len(rows) and label[n] == label[n-1])
    if cut and complete:
        n, cut = int(np.sum(label <= label[n-1])), False
    # With nroots the members of a cut set follow the tie rule. An interval is a
    # strict bound, so the members themselves must satisfy it.
    order = sorted(range(len(rows)), key=lambda k: (
        interval is not None and k >= n, label[k], rows[k][1], -rows[k][2], rows[k][3]))
    return [dict(spin=rows[k][1], pair=rows[k][2:], gap=rows[k][0], set=int(label[k]))
            for k in order[:n]], cut


def _oriented(mf, degeneracy):
    """A copy of mf whose degenerate orbitals diagonalize x^2 + 2 y^2 + 4 z^2.

    The SCF fixes such orbitals only up to a rotation, and the Delta-SCF
    solutions depend on it. Occupied and virtual orbitals are never mixed.
    """
    occ, e = _levels(mf)
    c = host(mf.mo_coeff).astype(float)
    c, e = (c[None] if c.ndim == 2 else c).copy(), np.array(e, dtype=float)
    mol = mf.mol
    with mol.with_common_origin(no.gauge_origin(mol, 'charge')):
        rr = mol.intor_symmetric('int1e_rr', comp=9)[[0, 4, 8]]
    weight = np.einsum('x,xpq->pq', (1., 2., 4.), rr)
    for s in range(len(occ)):
        for group in (np.flatnonzero(occ[s] > 0), np.flatnonzero(occ[s] == 0)):
            group = group[np.argsort(e[s, group], kind='stable')]
            for k in np.split(group, np.flatnonzero(np.diff(e[s, group]) > degeneracy)+1):
                if len(k) > 1:
                    u = np.linalg.eigh(c[s][:, k].T @ weight @ c[s][:, k])[1]
                    c[s][:, k], e[s, k] = c[s][:, k] @ u, e[s, k] @ u**2
    xp, new = array_module(mf.mo_coeff), mf.copy()
    if mf.mo_occ.ndim == 1:
        c, e = c[0], e[0]
    new.mo_coeff, new.mo_energy = xp.asarray(c), xp.asarray(e)
    return new


# ------------------------------------------------------------- SCF solutions
def _with_spin(mol, occ):
    na, nb = (int(n) for n in occ.sum(axis=1))
    if mol.spin != na-nb:
        mol = mol.copy()
        mol.spin = na-nb
        mol.build(False, False)
    return mol


def _host_dscf(ref, mo, occ, conv_tol, conv_tol_grad, max_cycle, level_shift):
    """One IMOM calculation with PySCF from the ground-state orbitals."""
    mf = ref.copy().reset(_with_spin(ref.mol, occ))
    mf = scf.addons.mom_occ_(mf, mo, occ)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = conv_tol, conv_tol_grad, max_cycle
    mf.level_shift = level_shift
    # The last iterate already has a gradient below conv_tol_grad. An extra
    # diagonalization without DIIS can step away from a saddle point.
    mf.conv_check = False
    mf.kernel(mf.make_rdm1(mo, occ))
    return mf


def _device_dscf(ref, mo, occ, conv_tol, conv_tol_grad, max_cycle, level_shift):
    """The same with GPU4PySCF."""
    from . import delta_scf
    mf = delta_scf.unrestricted(ref, _with_spin(ref.mol, occ))
    return delta_scf._run(mf, mo, occ, 'imom', 'projection', conv_tol, conv_tol_grad, max_cycle,
                          level_shift)


def _newton(model, tol, max_cycle):
    """Newton steps from model.start to a stationary point, which may be a saddle
    point. Each step solves H x = -g with MINRES, which allows an indefinite H.
    Returns the final trah._Point, or None without convergence."""
    c, xp = model.start, model.xp
    for _ in range(min(_NEWTON, max_cycle)):
        p = trah._Point(model, c)
        if p.norm < tol:
            return p
        g, n = host(p.g), (model.size,)*2
        diag = np.maximum(abs(host(p.diagonal())), _CURVATURE)

        def product(v, p=p):
            return host(p.product(xp.asarray(v.reshape(1, -1))))[0]

        h = LinearOperator(n, product, dtype=float)
        m = LinearOperator(n, lambda v: v.ravel()/diag, dtype=float)
        x = minres(h, -g, M=m, rtol=min(.1, p.norm), maxiter=30)[0]
        c = model.rotate(c, xp.asarray(x*min(1., _STEP/abs(x).max())))
    return None


def _newton_dscf(mf, mo, occ, conv_tol_grad, max_cycle):
    """Newton attempt for the determinant of mf. Without convergence mf is unchanged."""
    xp = array_module(mo)
    model = trah._Model(mf, mo, xp.asarray(occ))
    p = _newton(model, conv_tol_grad, max_cycle)
    if p is not None:
        mf.mo_coeff, mf.mo_occ = model.native(p.c), xp.asarray(occ)
        mf.mo_energy = model.native([f.diagonal() for f in p.fock])
        mf.e_tot, mf.converged = p.energy, True
    return mf


def _gradient_norm(mf):
    """Norm of the orbital gradient with a Fock matrix of the final orbitals."""
    return float(np.linalg.norm(host(mf.get_grad(mf.mo_coeff, mf.mo_occ))))


class _Determinants:
    """Runs the unrestricted solutions of one reference."""

    def __init__(self, mf, **options):
        self.options = options
        self.gpu = array_module(mf.mo_coeff) is not np
        xp = array_module(mf.mo_coeff)
        closed = mf.mo_occ.ndim == 1
        self.mo = xp.stack([mf.mo_coeff]*2) if closed else xp.asarray(mf.mo_coeff)
        occ, energy = _levels(mf)
        self.occ, self.energy = (np.repeat(x, 2, axis=0) if closed else x for x in (occ, energy))
        if self.gpu:
            from . import delta_scf
            self.ref = delta_scf.unrestricted(mf)
        elif closed:
            self.ref = mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf()
        else:
            self.ref = mf
        # The unrestricted object must describe the same Hamiltonian.
        probe = self.ref.copy().reset()
        e = float(probe.energy_tot(probe.make_rdm1(self.mo, xp.asarray(self.occ))))
        if abs(e-float(mf.e_tot)) > 1e-6:
            raise NotImplementedError(f'the unrestricted object changes the energy of the '
                                      f'ground state by {e-float(mf.e_tot):.1e} Eh')

    def empty(self, occ):
        """An SCF object for these occupations, for Newton steps."""
        mol = _with_spin(self.ref.mol, occ)
        if self.gpu:
            from . import delta_scf
            mf = delta_scf.unrestricted(self.ref, mol)
        else:
            mf = self.ref.copy().reset(mol)
        mf.converged = False
        return mf

    def imom(self, occ):
        solve = _device_dscf if self.gpu else _host_dscf
        return solve(self.ref, self.mo, occ, **self.options)

    def newton(self, mo, occ):
        return _newton_dscf(self.empty(occ), mo, occ, self.options['conv_tol_grad'],
                            self.options['max_cycle'])

    def run(self, hole, particle, solvers=SOLVERS):
        """Move an electron from hole to particle, both (spin, orbital). The
        solvers are tried in turn until one converges."""
        occ = self.occ.astype(float)
        occ[hole], occ[particle] = 0., 1.
        for solver in solvers:
            if solver == 'imom':
                mf = self.imom(occ)
            elif solver == 'newton':
                mf = self.newton(self.mo, occ)
            else:
                from . import dscf_saddle
                mf = self.empty(occ)
                dscf_saddle.solve(mf, self.mo, occ, self.energy, solver,
                                  conv_tol_grad=self.options['conv_tol_grad'],
                                  max_cycle=self.options['max_cycle'])
            if mf.converged:
                break
        return mf

    def triplet_of(self, mixed, mo, s):
        """Newton attempt for the M_s = 1 determinant from the orbitals of mixed."""
        xp = array_module(self.mo)
        c = xp.asarray(_restricted_guess(mixed, mo, s))
        n = mixed.nelec[0]
        occ = np.array([np.arange(c.shape[1]) < k for k in (n+1, n-1)], dtype=float)
        return self.newton(xp.stack([c, c]), occ)


# ------------------------------------------------------------------- analysis
def _minors(m):
    """y with |det[m, x]| = |x.y| for an (n+1, n) matrix m and any column x."""
    u, w, _ = np.linalg.svd(m)
    return np.prod(w)*u[:, -1]


def _single_amplitudes(ground, state, orbitals, s):
    """Overlaps with all spin-conserving single excitations of the ground
    state, in the ground-state orbitals: [spin][occupied, virtual]."""
    d = no.pair_density(ground, state)[1]
    return [(v.T @ s @ d[x] @ s @ o).T for x, (o, v) in enumerate(orbitals)]


def _triplet_amplitudes(triplet, orbitals, s):
    """Overlaps of an M_s = 1 determinant with all beta -> alpha excitations."""
    (ta, tb), (oa, va), (ob, _) = triplet.orbitals[0], *orbitals
    return np.outer(_minors(ob.T @ s @ tb), va.T @ s @ ta @ _minors(ta.T @ s @ oa))


def _partner(mixed, triplet, s):
    """|<T|S_+|A>|^2 of an M_s = 0 and an M_s = 1 determinant; 1 if both have the
    same orbitals."""
    (aa, ab), (ta, tb) = mixed.orbitals[0], triplet.orbitals[0]
    return abs(float((ta @ _minors(ta.T @ s @ aa)) @ s @ (ab @ _minors(ab.T @ s @ tb))))**2


def _dominant(amplitudes):
    """(weight, spin, occupied, virtual) of the largest squared overlap."""
    return max((float(a.max()**2), x, *map(int, np.unravel_index(a.argmax(), a.shape)))
               for x, a in ((x, abs(a)) for x, a in enumerate(amplitudes)) if a.size)


def _csf_state(mol, mo, nclosed, multiplicity, energy):
    """Open-shell singlet or M_s = 1 triplet of restricted orbitals."""
    c = host(mo)
    low, high = c[:, :nclosed+1], c[:, [*range(nclosed), nclosed+1]]
    if multiplicity == 3:
        return no.State(mol, ((c[:, :nclosed+2], c[:, :nclosed]),), np.ones(1), energy)
    return replace(no.singlet(no.State(mol, ((high, low),), np.ones(1))), energy=energy)


class _Analysis:
    """Examines the solutions of one ground state."""

    def __init__(self, mf, ground, same, stationary):
        self.ground, self.same, self.stationary = ground, same, stationary
        self.s = mf.mol.intor_symmetric('int1e_ovlp')
        occ, self.energy = _levels(mf)
        c = host(mf.mo_coeff)
        self.coeff = c
        c, self.occ = (c[None], occ) if c.ndim == 2 else (c, occ)
        self.orbitals = [(c[x % len(c)][:, occ[x % len(occ)] > 0],
                          c[x % len(c)][:, occ[x % len(occ)] == 0]) for x in range(2)]
        self.accepted = []

    def _index(self, spin, i, a):
        o = self.occ[spin % len(self.occ)]
        return int(np.flatnonzero(o > 0)[i]), int(np.flatnonzero(o == 0)[a])

    def character(self, rec, amplitudes, prefix=''):
        """Weights of the intended and of the largest single excitation."""
        weight, x, i, a = _dominant(amplitudes)
        o = self.occ[rec['spin']]
        k, b = (int(np.sum(o[:p] == q)) for p, q in zip(rec['pair'], (1, 0)))
        rec[prefix+'weight'] = float(amplitudes[rec['spin']][k, b]**2)
        rec[prefix+'dominant'] = self._index(x, i, a)
        rec[prefix+'dominant_weight'] = weight
        rec[prefix+'changed'] = bool(
            weight > rec[prefix+'weight']+1e-6
            and (x, rec[prefix+'dominant']) not in rec['members'])

    def check(self, rec, state, gradient, energy):
        """Status from the stationarity and the overlaps with the other states."""
        rec['gradient'] = gradient
        rec['overlap_ground'] = float(abs(no.pair_density(self.ground, state)[0]))
        if not gradient < self.stationary:
            return 'not stationary'
        if (rec['overlap_ground'] > self.same or abs(energy-self.ground.energy) < 1e-6
                or rec['overlap_ground']**2 > rec['dominant_weight']):
            return 'collapsed'
        for k, other in self.accepted:
            if abs(no.pair_density(other, state)[0]) > self.same:
                rec['duplicate_of'] = k
                return 'duplicate'
        return 'accepted'


def _members(mf, chosen, degeneracy):
    """All pairs of the full list that share the set of each chosen pair."""
    occ, _ = _levels(mf)
    total = int(sum((o > 0).sum()*(o == 0).sum() for o in occ))
    out = {}
    for r in configurations(mf, total, degeneracy=degeneracy)[0]:
        out.setdefault(r['set'], set()).add((r['spin'], r['pair']))
    for r in chosen:
        key = (r['spin'], r['pair'])
        r['members'] = next(m for m in out.values() if key in m)


# ------------------------------------------------------------------- spectrum
def spectrum(mf, nroots=None, *, interval=None, pairs=None, scheme='purified', complete=False,
             degeneracy=1e-5, orient=True, conv_tol=1e-10, conv_tol_grad=1e-6,
             max_cycle=100, level_shift=0., stationary=1e-5, same=.9, min_partner=.5,
             orthogonalize='symmetric', origin='charge', solvers=SOLVERS, orders=False):
    """Delta-SCF absorption spectrum from a converged ground state.

    nroots, interval (eV), complete and degeneracy select the excitations as
    in configurations. pairs lists them by hand instead: (i, a), or
    (spin, i, a) for an unrestricted reference.

    scheme 'purified' converges a mixed (M_s = 0) and a triplet determinant
    for every pair of a closed-shell RHF or RKS reference and returns the
    singlet with the energy 2 E(mixed) - E(triplet). 'csf' optimizes the
    orbitals of the open-shell singlet and of the triplet configuration state
    function with ROHF (RHF reference only). 'mixed' returns the single
    determinants and also accepts UHF and UKS ground states of any spin.

    orient fixes the rotation of degenerate ground-state orbitals with respect
    to the Cartesian axes. Otherwise the solutions depend on the rotation that
    the SCF happened to return.

    A candidate is dropped unless its status is 'accepted'. See the document
    for all statuses. same is the largest allowed overlap with the ground
    state or an accepted state, stationary the largest norm of the orbital
    gradient, and min_partner the smallest |<T|S_+|mixed>|^2 for which a
    triplet is taken as the partner of a mixed determinant.

    solvers are tried in this order for each determinant until one gives the
    intended character: 'imom', 'newton', 'gmf', 'freeze-gmf' and
    'freeze-newton' (see dscf_saddle). orders=True adds the saddle point order
    of each determinant to the records. Both are for determinants, not 'csf'.

    Returns a dict with ground, states (ordered by energy), records (one
    for every candidate, in the order of selection), lines
    (nonorthogonal.spectrum), pairs (of the lines), triplets (energies in eV
    of the spin-forbidden lines) and cut (see configurations).
    """
    if scheme not in SCHEMES:
        raise ValueError(f'scheme must be one of {SCHEMES}')
    occ, _ = _levels(mf)
    closed = len(occ) == 1
    if scheme != 'mixed' and (not closed or mf.mol.spin):
        raise ValueError(f"scheme '{scheme}' requires a closed-shell RHF or RKS ground state")
    if scheme == 'csf' and hasattr(mf, 'xc'):
        raise NotImplementedError("scheme 'csf' is defined for Hartree-Fock only")
    solvers = _solvers(solvers)
    if scheme == 'csf' and (solvers != SOLVERS or orders):
        raise ValueError("solvers and orders are not available for the scheme 'csf'")
    ground = no.from_scf(mf)
    if orient:
        mf = _oriented(mf, degeneracy)
    if pairs is None:
        chosen, cut = configurations(mf, nroots, interval=interval, complete=complete,
                                     degeneracy=degeneracy)
    else:
        if nroots is not None or interval is not None:
            raise ValueError('pairs replaces nroots and interval')
        chosen, cut = _explicit(mf, pairs), False
    _members(mf, chosen, degeneracy)
    look = _Analysis(mf, ground, same, stationary)
    work = _Determinants(mf, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
                         max_cycle=max_cycle, level_shift=level_shift)
    records, states = [], []
    for k, rec in enumerate(chosen):
        rec['degenerate'] = len(rec['members']) > 1
        if scheme == 'csf':
            state = _csf(mf, rec, look, work)
        else:
            state = _unrestricted(work, rec, look, scheme == 'purified', min_partner, solvers,
                                  orders)
        del rec['members']
        if state is not None and rec['status'] == 'accepted':
            rec['energy'] = state.energy
            if state.energy <= ground.energy:
                rec['status'] = 'below ground'
            else:
                look.accepted.append((k, rec['mixed'] if scheme == 'purified' else state))
                states.append((state, k))
        records.append(rec)
    states.sort(key=lambda x: x[0].energy)
    kept = [records[k] for _, k in states]
    changed = [r['pair'] for r in kept if r['changed'] or r.get('triplet_changed')]
    if changed:
        warnings.warn(f'the converged states of {changed} have another dominant configuration')
    lines = no.spectrum([ground, *(s for s, _ in states)], orthogonalize=orthogonalize,
                        origin=origin)
    return dict(ground=ground, states=[s for s, _ in states], records=records, lines=lines,
                pairs=[(r['spin'], *r['pair']) for r in kept], changed=changed, cut=cut,
                triplets=np.array([(r['e_triplet']-ground.energy)*HARTREE2EV for r in kept
                                   if 'e_triplet' in r]))


def _solvers(solvers):
    from . import dscf_saddle
    solvers = (solvers,) if isinstance(solvers, str) else tuple(solvers)
    if not solvers or not set(solvers) <= set(dscf_saddle.METHODS):
        raise ValueError(f'solvers must be taken from {dscf_saddle.METHODS}')
    return solvers


def _saddle_entries(mf, prefix=''):
    from . import dscf_saddle
    x = dscf_saddle.saddle_order(mf)
    return {prefix+'order': x['order'], prefix+'eigenvalues': x['eigenvalues']}


def _explicit(mf, pairs):
    occ, e = _levels(mf)
    out = []
    for n, p in enumerate(pairs):
        s, i, a = (0, *p) if len(p) == 2 else p
        s, i, a = int(s), int(i), int(a)
        if not (0 <= s < len(occ) and 0 <= i < occ.shape[1] and 0 <= a < occ.shape[1]
                and occ[s, i] and not occ[s, a]):
            raise ValueError(f'{tuple(p)} is not an occupied-virtual pair of the ground state')
        out.append(dict(spin=s, pair=(i, a), gap=float(e[s, a]-e[s, i]), set=n))
    return out


def _unrestricted(work, rec, look, purify, min_partner, solvers, orders):
    """One determinant, or the purified singlet of two."""
    s, (i, a) = rec['spin'], rec['pair']
    first = None
    for solver in solvers:
        trial = work.run((s, i), (s, a), (solver,))
        if not trial.converged:
            continue
        state, new = no.from_scf(trial), dict(rec, solver=solver)
        look.character(new, _single_amplitudes(look.ground, state, look.orbitals, look.s))
        zero = no.pair_density(look.ground, state)[0]
        lost = new['changed'] or zero**2 > new['dominant_weight']
        if first is None or not lost:
            first, mixed, found = trial, state, new
        if not lost:
            break
    if first is None:
        rec['status'] = 'not converged'
        return None
    rec.update(found, mixed=mixed, e_mixed=float(first.e_tot))
    rec['status'] = look.check(rec, mixed, _gradient_norm(first), mixed.energy)
    if orders:
        rec.update(_saddle_entries(first))
    if not purify:
        return mixed
    second = work.run((1, i), (0, a), solvers)
    rec['triplet_ground'] = _frontier(look, rec)
    partner = _partner(mixed, no.from_scf(second), look.s) if second.converged else 0.
    if partner < min_partner and rec['status'] == 'accepted':
        # The triplet went elsewhere. Look for the one next to the mixed state.
        other = work.triplet_of(mixed, look.coeff, look.s)
        if other.converged:
            near = _partner(mixed, no.from_scf(other), look.s)
            if near > partner:
                second, partner, rec['triplet_restarted'] = other, near, True
    if not second.converged:
        rec['status'] = 'not converged'
        return None
    rec['e_triplet'] = float(second.e_tot)
    triplet = rec['triplet'] = no.from_scf(second)
    look.character(rec, [_triplet_amplitudes(triplet, look.orbitals, look.s)], 'triplet_')
    rec['triplet_gradient'], rec['partner'] = _gradient_norm(second), partner
    if orders:
        rec.update(_saddle_entries(second, 'triplet_'))
    if rec['status'] == 'accepted':
        if not rec['triplet_gradient'] < look.stationary:
            rec['status'] = 'triplet not stationary'
        elif partner < min_partner:
            rec['status'] = 'no triplet partner'
    return no.singlet(mixed, triplet.energy) if rec['status'] == 'accepted' else None


def _restricted_guess(mixed, mo, s):
    """Orbitals closed, i, a, virtual from the corresponding orbitals of an
    unrestricted M_s = 0 determinant; mo supplies the virtual space."""
    a, b = mixed.orbitals[0]
    u, _, vt = np.linalg.svd(a.T @ s @ b)
    x, y = a @ u, b @ vt.T
    c = np.column_stack([x[:, :-1]+y[:, :-1], y[:, -1], x[:, -1]])
    e, q = np.linalg.eigh(c.T @ s @ c)
    c = c @ (q/np.sqrt(e)) @ q.T
    v = mo-c @ (c.T @ s @ mo)
    e, q = np.linalg.eigh(v.T @ s @ v)
    return np.column_stack([c, (v @ q/np.sqrt(abs(e)))[:, c.shape[1]:]])


def _csf_newton(mf, signs, mo, closed, options):
    """Newton attempt for one configuration state function. Returns orbitals."""
    from . import csf_rohf
    shells, vectors = csf_rohf.coupling(signs)
    n, a, b = csf_rohf._with_closed(closed, *csf_rohf._open_coupling(shells, vectors))
    edge = np.cumsum([0, *([closed] if closed else []), *(k for k, _ in shells)])
    blocks = [slice(int(i), int(j)) for i, j in zip(edge, edge[1:])]
    model = csf_rohf._ShellModel(mf, mo, dict(occupation=n, a=a, b=b, shells=blocks))
    p = _newton(model, .1*options['conv_tol_grad'], options['max_cycle'])
    if p is None:
        raise RuntimeError('no convergence')
    return p.c[0]


def _csf(mf, rec, look, work):
    """Open-shell singlet and triplet configuration state functions.

    The attempts are the iterations of csf_rohf and Newton steps from the
    ground-state orbitals, then Newton steps from the orbitals of the mixed
    determinant. The first result with the intended character is taken, or
    the first result of all.
    """
    from . import csf_rohf
    xp = array_module(mf.mo_coeff)
    (i, a), occ = rec['pair'], look.occ[0]
    docc = [p for p in np.flatnonzero(occ) if p != i]
    order = [*docc, i, a, *(p for p in np.flatnonzero(occ == 0) if p != a)]
    start, n = mf.mo_coeff[:, xp.asarray(order)], len(docc)
    options = {k: v for k, v in work.options.items() if k != 'level_shift'}
    relaxed = []

    def mixed_orbitals():
        if not relaxed:
            d = work.run((0, i), (0, a))
            if not d.converged:
                raise RuntimeError('no convergence')
            relaxed.append(xp.asarray(
                _restricted_guess(no.from_scf(d), host(mf.mo_coeff), look.s)))
        return relaxed[0]

    def solve(signs, guess, newton):
        """State, entries of the record, and whether the character is lost."""
        mo = guess()
        if newton:
            mo = _csf_newton(mf, signs, mo, n, options)
        r = csf_rohf.scf(mf, signs, mo_coeff=mo, **options)
        singlet, new = signs == '+-', dict(rec)
        state = _csf_state(mf.mol, r['mo_coeff'], n, 1 if singlet else 3, float(r['e_tot']))
        prefix = '' if singlet else 'triplet_'
        new[prefix+'gradient'] = float(r['grad'])
        if not singlet:
            look.character(new, [_triplet_amplitudes(state, look.orbitals, look.s)], prefix)
            return state, new, new['triplet_changed']
        x = _single_amplitudes(look.ground, state, look.orbitals, look.s)
        look.character(new, [(x[0]+x[1])/np.sqrt(2)])
        zero = no.pair_density(look.ground, state)[0]
        return state, new, new['changed'] or zero**2 > new['dominant_weight']

    rec['triplet_ground'] = _frontier(look, rec)
    out = []
    for signs in ('+-', '++'):
        found = None
        for guess, newton in ((lambda: start, False), (lambda: start, True),
                              (mixed_orbitals, True)):
            try:
                trial = solve(signs, guess, newton)
            except (RuntimeError, np.linalg.LinAlgError):
                continue
            if found is None or not trial[2]:
                found = trial
            if not trial[2]:
                break
        if found is None:
            rec['status'] = 'not converged'
            return None
        out.append(found[0])
        rec.update(found[1])
    singlet, triplet = out
    rec.update(singlet=singlet, triplet=triplet, e_singlet=singlet.energy,
               e_triplet=triplet.energy)
    rec['status'] = look.check(rec, singlet, rec['gradient'], singlet.energy)
    return singlet


def _frontier(look, rec):
    """Highest occupied to lowest virtual orbital: the pair of the triplet
    that an ordinary SCF would start from."""
    o, e = look.occ[0], look.energy[0]
    return rec['pair'] == (int(np.argmax(np.where(o > 0, e, -np.inf))),
                           int(np.argmin(np.where(o > 0, np.inf, e))))


def format_table(result):
    """Plain-text table of the lines and of the dropped candidates."""
    x = result['lines']
    out = [f"{'pair':>12} {'E / eV':>10} {'f(length)':>10} {'f(vel.)':>10} {'overlap':>9}  note"]
    for k, p in enumerate(result['pairs']):
        rec = next(r for r in result['records'] if (r['spin'], *r['pair']) == p)
        note = ', '.join(['degenerate']*rec['degenerate']
                         + [f"now {rec['dominant']}"]*rec['changed'])
        out.append(f"{'ab'[p[0]]}{p[1]:>5} ->{p[2]:>3} {x['energy_ev'][k]:10.5f} "
                   f"{x['f_length'][k]:10.6f} {x['f_velocity'][k]:10.6f} "
                   f"{abs(x['overlap'][k]):9.5f}  {note}".rstrip())
    out += [f"{'ab'[r['spin']]}{r['pair'][0]:>5} ->{r['pair'][1]:>3} dropped: {r['status']}"
            for r in result['records'] if r['status'] != 'accepted']
    return '\n'.join(out)
