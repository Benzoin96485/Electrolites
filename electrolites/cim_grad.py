"""Analytic CIM response at fixed domain, shell and PAO selections.

See docs/M5_CIM_GRAD.md and docs/M5_CIM_CC_GRAD.md for the models and
independent finite differences. The cluster adjoints run on the reference
backend. SCF and Boys adjoints and primitive AO integrals run on the host.
"""
from copy import copy
from numbers import Integral

import numpy as np
from pyscf.data.nist import AU2DEBYE

from ._cim_pairs import Frame, Interactions
from .cc_triples import _need
from .cim import _S_CUT
from .dlpno import open_orbitals as oo
from .dlpno import reverse as ad
from .dlpno.orbital_response import one_center_derivatives
from .dlpno.setup import orthocanonicalize


def _rhf(c0, s, mf, fixed, no, diagnostics):
    """One metric and one occupied-virtual response, including frozen MOs."""
    a, i = np.indices((c0.shape[1]-no, no))
    a, i = (a+no).ravel(), i.ravel()
    frame = oo._transport(c0, s)

    def orbitals(k):
        return frame+c0 @ oo._skew(c0.shape[1], (a, i), k)

    def fock(c):
        def vjp(bar):
            return bar, np.asarray(mf.get_veff(mf.mol, .5*(bar+bar.T)))
        return ad.operation(fixed.v, [fixed, 2*oo._density(c, no)], vjp)

    x = ad.Variable(np.zeros(len(a)))
    c = orbitals(x)
    mo = c.T @ fock(c) @ c
    diag = mo.v[a, a]-mo.v[i, i]
    k = oo.implicit('rhf', x, mo[a, i], diag, diagnostics)
    c = orbitals(k)
    return c, fock(c)


def _reference(base, mf, s, diagnostics):
    """Match the orbital ordering and block energies used by CIM."""
    unrestricted = base.method.startswith('u')
    coeff = base.mo_coeff if unrestricted else [base.mo_coeff]
    eps = base.mo_energy if unrestricted else [base.mo_energy]
    if any(c.shape != s.shape for c in coeff):
        raise NotImplementedError('CIM response needs a full-rank SCF orbital space')
    actual = np.asarray(mf.get_fock(dm=mf.make_rdm1()))
    if not unrestricted:
        actual = actual[None]
    error = float(max(np.max(abs(c.T @ f @ c-np.diag(e)))
                      for c, e, f in zip(coeff, eps, actual, strict=True)))
    diagnostics['scf_residual'] = error
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError(f'CIM response needs a stationary HF reference, residual {error:.2e}')
    sc = s.v @ np.asarray(coeff)
    f = (sc*np.asarray(eps)[:, None, :]) @ sc.transpose(0, 2, 1)
    fixed = ad.Variable(f if unrestricted else f[0])
    if unrestricted:
        cs = oo._uhf_orbitals(coeff, s, mf, fixed, base.nocc, diagnostics)
        dm = [oo._density(c, n) for c, n in zip(cs, base.nocc)]
        f = oo._fock(mf, fixed, dm)
        return fixed, [(cs[i], f[i], base.nocc[i], base.ncore[i], base.orb[i].lmo)
                       for i in range(2)]
    c, f = _rhf(coeff[0], s, mf, fixed, base.nocc, diagnostics)
    return fixed, [(c, f, base.nocc, base.ncore, base.orb.C_lmo)]


class _Orbitals:
    """One spin's localized occupied space and moving projected virtual frames."""

    def __init__(self, base, s, r, spin, orbitals, diagnostics):
        c, f, no, core, lmo = orbitals
        self.base, self.s, self.spin, self.f = base, s, spin, f
        self.vir = c[:, no:]
        active = oo._freeze(c, (f, f), core, no)[:, core:no]
        if base.near.all():
            # Every cluster retains all occupied orbitals. The sum is
            # invariant to rotations within the active occupied space.
            self.lmo = active @ (active.v.T @ s.v @ lmo)
        else:
            _localization_memory(base, active.shape[1])
            self.lmo = oo._boys(base.mf.mol, active, lmo, s, r, f'boys_{spin}', diagnostics)
        self.cache = {}

    def virtual(self, atoms, *, dipole=False, cut=_S_CUT):
        key = (tuple(atoms), dipole, cut)
        if key not in self.cache:
            cols = np.flatnonzero(np.isin(self.base.ao_atom, atoms))
            self.cache[key] = self._project(cols, dipole, cut)
        return self.cache[key]

    def _project(self, cols, dipole, cut):
        """Follow the span of the selected PAOs with a metric connection.

        The rotation to quasi-canonical orbitals is held at its value at
        the evaluation point. Its derivative cancels against the complete
        noncanonical Fock response in the amplitude adjoint.
        """
        v, s, orb = self.vir, self.s, self.base.orb
        unrestricted = self.base.method.startswith('u')
        if len(cols) == len(v) and (unrestricted or not dipole):
            return v
        if unrestricted:
            space = orb[self.spin]
            cols = cols[np.any(space.pao[:, cols] != 0., axis=0)]
            if not len(cols):
                return v[:, :0]
            pao = space.pao[:, cols]
            x, _ = orthocanonicalize(pao.T @ pao, (pao.T*space.ev) @ pao, cut)
        else:
            ix = np.ix_(cols, cols)
            x, _ = orthocanonicalize(orb.S_pao[ix], orb.F_pao[ix], cut)
        p = v.T @ s[:, cols]
        norm = np.linalg.norm(p.v, axis=0)
        if np.any(norm <= 1e-10):
            raise ValueError('CIM response has a null PAO on the retained domain')
        raw = v @ (p @ (x/norm[:, None]))
        metric = raw.T @ s @ raw
        if np.max(abs(metric.v-np.eye(len(metric))), initial=0.) > 1e-7:
            raise RuntimeError('ill-conditioned CIM virtual space')
        return raw-.5*raw.v @ (metric-metric.v)

    def cluster(self, x):
        nodes, base, spin = x.orbitals, self.base, self.spin
        if base.method.startswith('u'):
            nodes = nodes[base.spin[nodes] == spin]-spin*base.nactive[0]
            fock = base.orb[spin].fock
        else:
            fock = base.orb.F_lmo
        _, u = np.linalg.eigh(fock[np.ix_(nodes, nodes)])
        o = self.lmo[:, nodes] @ u
        v = self.virtual(x.atoms)
        return Frame(o, v, o.T @ self.f @ o, v.T @ self.f @ v, u)

    def transition(self, i, k, r, opts):
        o = self.lmo[:, k]
        atoms = np.unique(self.base.ao_atom[self.base.doi_virtual[i] > opts['T_CUT_DO_PRE']])
        v = self.virtual(atoms, dipole=True, cut=opts['S_CUT'])
        return o @ r @ o, o @ self.f @ o, o @ r @ v, v.T @ self.f @ v


def _tail(base, spaces, r, xp, stats):
    """One term per unordered pair outside the near graph."""
    from ._cim_tail import dipole_tail
    from .dlpno.options import make_options
    if base.distant != 'dipole' or base.near.all():
        return 0.
    opts, data = make_options(), {}
    for i in np.flatnonzero((~base.near).any(axis=1)):
        spin, k = (0, i) if len(spaces) == 1 else (base.spin[i], i-base.spin[i]*base.nactive[0])
        data[i] = spaces[spin].transition(i, k, r, opts)
    factor = 4 if len(spaces) == 1 else 1
    return dipole_tail(xp, base.near, data, factor, stats, base.mf.max_memory)


def _weights(x, job, result):
    """Central rows plus multiplicity-weighted environmental pairs."""
    w = np.zeros((len(x.orbitals),)*2)
    w[job.central] = 1.
    if job.environment is not None:
        for i, j in zip(*job.environment):
            _, count = result.outside_pairs[x.orbitals[i], x.orbitals[j]]
            w[i, j] = w[j, i] = len(x.central)/count
    return w


def _model(base):
    if base.method not in ('mp2', 'ump2', 'ccsd', 'uccsd', 'ccsd(t)', 'uccsd(t)'):
        raise NotImplementedError('CIM derivatives require canonical MP2, CCSD or CCSD(T) clusters')
    mf = base.mf
    if (mf.mol.has_ecp() or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None or getattr(mf, 'only_dfj', False)):
        raise NotImplementedError('CIM response supports nonrelativistic all-electron HF in vacuum')


def _margins(base):
    """Report distances to the tested cuts. Exact ties have no smooth branch."""
    from scipy.spatial.distance import pdist
    from .dlpno.options import make_options
    out = {}

    def record(key, values, cut):
        if values.size:
            out[key] = float(np.min(abs(values-cut)))
            if out[key] <= 1e-13*max(1., abs(cut)):
                raise ValueError(f'CIM response is undefined at a {key} selection boundary')

    if base.distance is not None:
        record('distance', pdist(base.centroids), base.distance)
    if getattr(base, 'dipole_min_distance', 0.):
        record('dipole_distance', pdist(base.centroids), base.dipole_min_distance)
    if base.doi_threshold:
        record('doi', base.doi[np.triu_indices(len(base.near), 1)], base.doi_threshold)
    if base.virtual_threshold or (base.distant == 'dipole' and not base.near.all()):
        values = np.zeros((len(base.near), base.mf.mol.natm))
        np.maximum.at(values.T, base.ao_atom, base.doi_virtual.T)
        if base.virtual_threshold:
            selected = np.array([values[x.orbitals].max(axis=0) for x in base.clusters])
            record('virtual', selected, base.virtual_threshold)
        if base.distant == 'dipole':
            record('dipole', values[(~base.near).any(axis=1)], make_options()['T_CUT_DO_PRE'])
    return out


def _localization_memory(base, n):
    _need(np, base.mf.max_memory, 48*(n*(n-1)//2)**2, 'CIM Boys Hessian')


def _stationary(base, stats):
    """Tighten default Jacobi convergence in the same Boys well.

    The energy code stops on the gain, a quadratic measure. A final Newton
    correction can be needed to make its first derivative stationary.
    Never change a user-supplied frame or the caller's stored energy.
    """
    from pyscf import lo
    from scipy.linalg import expm
    from .dlpno.options import make_options
    if base.c_lmo is not None or base.near.all():
        return base

    def polish(x):
        n = x.shape[1]
        if n < 2:
            return x
        y = x
        for _ in range(4):
            g, hop, _ = lo.Boys(base.mf.mol, y).gen_g_hop(np.eye(n))
            if np.max(abs(g)) < 1e-11:
                break
            _localization_memory(base, n)
            h = np.column_stack([hop(v) for v in np.eye(len(g))])
            w, u = np.linalg.eigh((h+h.T)*.5)
            keep = abs(w) > 1e-9
            k = np.zeros((n, n))
            k[np.tril_indices(n, -1)] = -u[:, keep] @ ((u[:, keep].T @ g)/w[keep])
            if np.linalg.norm(k) > 1e-5:
                raise RuntimeError('CIM Boys correction too large for a stationary local response')
            y = y @ expm(k-k.T)
        return y

    unrestricted = base.method.startswith('u')
    old = [x.lmo for x in base.orb] if unrestricted else [base.orb.C_lmo]
    y = [polish(x) for x in old]
    if all(a is b for a, b in zip(y, old)):
        return base
    refined = copy(base)
    refined.c_lmo = y if unrestricted else y[0]
    refined.build()
    stats['boys_refinement'] = float(max(np.max(abs(a-b), initial=0.) for a, b in zip(y, old)))
    changed = not np.array_equal(base.near, refined.near)
    if not changed and base.distant == 'dipole':
        t = make_options()['T_CUT_DO_PRE']
        changed = not np.array_equal(base.doi_virtual > t, refined.doi_virtual > t)
    if not changed:
        for a, b in zip(base.clusters, refined.clusters, strict=True):
            if (not np.array_equal(a.atoms, b.atoms)
                    or (base.ao_cut and not np.array_equal(base._job(a).ao_atoms,
                                                           refined._job(b).ao_atoms))):
                changed = True
                break
    if changed:
        raise RuntimeError('CIM Boys refinement changed a discrete selection')
    return refined


def _atoms(mol, atmlst):
    atoms = list(range(mol.natm)) if atmlst is None else list(atmlst)
    if (not atoms or any(isinstance(a, bool) or not isinstance(a, Integral)
                         or not 0 <= a < mol.natm for a in atoms)
            or len(set(atoms)) != len(atoms)):
        raise ValueError('atmlst must contain distinct valid atom indices')
    return atoms


class Response:
    """One relaxed density and all nuclear sources, freshly built from CIM.

    Treat this as a snapshot. Rebuild it after changing the molecule,
    reference or CIM options. Returned arrays are on the host.
    """

    def __init__(self, base):
        _model(base)
        # Always reconstruct the parent, including all screening decisions.
        base.build()
        margins = _margins(base)
        interaction = Interactions
        if 'ccsd' in base.method:
            from ._cim_cc_grad import CoupledCluster
            interaction = CoupledCluster
            # Recompute the reference energy with tight amplitudes without
            # changing any settings on the user's energy driver.
            base = copy(base)
            base.conv_tol = min(base.conv_tol, 1e-12)
            base.conv_tol_normt = min(base.conv_tol_normt, 1e-10)
        self.result = base.kernel()
        self.mf = mf = (base.mf.to_cpu() if base.gpu else base.mf).copy()
        # UCIM accepts occupied/virtual rotations. Both parents compute
        # orbital energies from the Fock matrix. Keep that gauge for the
        # HF Pulay term even if the caller's eigenvalues are stale.
        mf.mo_coeff = np.asarray(base.mo_coeff)
        mf.mo_energy = np.asarray(base.mo_energy)
        if base.method.startswith('u'):
            mf.mo_occ = (np.arange(mf.mo_energy.shape[1]) < np.asarray(base.nocc)[:, None]).astype(float)
        else:
            mf.mo_occ = 2.*(np.arange(mf.mo_energy.size) < base.nocc)
        mol, xp = mf.mol, np
        if base.gpu:
            import cupy as xp
        self.diagnostics = stats = dict(backend=xp.__name__, clusters=len(base.clusters),
                                        cut_margins=margins)
        base = _stationary(base, stats)
        s = ad.Variable(np.asarray(mf.get_ovlp()))
        with mol.with_common_orig((0., 0., 0.)):
            r = ad.Variable(mol.intor('int1e_r', comp=3))
        fixed, blocks = _reference(base, mf, s, stats)
        spaces = [_Orbitals(base, s, r, z, block, stats) for z, block in enumerate(blocks)]
        self.integrals = eri = interaction(base, xp, stats)
        if any(rank != stats.get('cd_rank') for rank in self.result.eri_ranks):
            raise RuntimeError('inconsistent CIM Cholesky rank')
        total = ad.Variable(np.asarray(0.))
        ranks = []
        for x in base.clusters:
            job = base._job(x)
            frames = [space.cluster(x) for space in spaces]
            if base.ao_cut:
                coefficients = np.hstack([a.v for y in frames for a in (y.occ, y.vir)])
                largest = np.zeros(mol.natm)
                np.maximum.at(largest, base.ao_atom, abs(coefficients).max(axis=1))
                gap = float(np.min(abs(largest-base.ao_cut)))
                margins['ao'] = min(margins.get('ao', np.inf), gap)
                if gap < 1e-13*max(1., base.ao_cut):
                    raise ValueError('CIM response is undefined at an AO selection boundary')
            ranks.append(tuple(a.vir.shape[1] for a in frames))
            total += eri.cluster(job, frames, _weights(x, job, self.result))
        tail = _tail(base, spaces, r, xp, stats)
        total += tail
        stats.update(virtual_ranks=ranks, replay_energy=float(total.v),
                     replay_error=float(total.v-self.result.e_corr),
                     tail_error=float(ad.primal(tail)-self.result.parts['dipole']))
        if base.method.endswith('(t)'):
            cc = stats['cc_clusters']
            stats['triples_error'] = sum(x['triples'] for x in cc)-self.result.parts['t']
            aligned = zip(cc, self.result.cluster_energies, strict=True)
            if not (abs(stats['triples_error']) < 2e-9 and
                    all(abs(x['triples']-y['t']) < 2e-9 for x, y in aligned)):
                raise RuntimeError('CIM response cannot reproduce the central (T) energy')
        if not all(abs(stats[k]) < 2e-8 for k in ('replay_error', 'tail_error')):
            raise RuntimeError(f"CIM response cannot reproduce parent energy: {stats['replay_error']:.2e}")
        self.s_bar, f, self.r_bar = ad.gradients(total, [s, fixed, r])
        self.density = .5*(f+f.swapaxes(-2, -1))
        if not all(np.isfinite(x).all() for x in (self.s_bar, f, self.r_bar)):
            raise RuntimeError('nonfinite CIM response')
        self.reference_dm = np.asarray(mf.make_rdm1())
        traces = np.einsum('...ij,ij->...', self.density, s.v)
        stats['trace_correction'] = traces.tolist()
        if np.max(abs(traces)) > 1e-7:
            raise RuntimeError('CIM density violates electron conservation')

    def make_rdm1(self, *, with_mf=True):
        """Relaxed AO density including HF by default. UHF returns alpha and beta."""
        return self.density+self.reference_dm if with_mf else self.density.copy()

    def dip_moment(self, *, origin=None, unit='Debye'):
        """Total dipole moment at an origin in bohr."""
        mol, dm = self.mf.mol, self.make_rdm1()
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('origin must be a finite three-vector in bohr')
        with mol.with_common_orig(origin):
            r = mol.intor('int1e_r', comp=3)
        dip = mol.atom_charges() @ (mol.atom_coords()-origin)-np.einsum('xmn,mn->x', r, dm)
        if unit == 'Debye':
            return dip*AU2DEBYE
        if unit == 'AU':
            return dip
        raise ValueError("unit must be 'Debye' or 'AU'")

    def gradient(self, atmlst=None):
        """Total nuclear gradient in Eh/bohr, including the HF gradient."""
        mf, mol = self.mf, self.mf.mol
        atoms = _atoms(mol, atmlst)
        if getattr(mf, 'field_components', None) is not None or 'get_hcore' in vars(mf):
            raise NotImplementedError('CIM nuclear gradients require an unmodified field-free hcore')
        g = mf.nuc_grad_method()
        g.verbose = 0
        grad = np.array(g.kernel(atmlst=atoms))
        if not self.integrals.has_blocks and not any(
                np.any(b) for b in (self.s_bar, self.density, self.r_bar)):
            if not np.isfinite(grad).all():
                raise RuntimeError('nonfinite HF nuclear gradient')
            return grad
        hess = mf.Hessian()
        if hasattr(hess, 'auxbasis_response'):
            hess.auxbasis_response = 2
        h1 = hess.make_h1(mf.mo_coeff, mf.mo_occ, atmlst=atoms)
        three = self.integrals.nuclear()
        row = {a: i for i, a in enumerate(atoms)}
        for a in atoms:
            if self.density.ndim == 3:
                f1 = np.stack([h[a] for h in h1])
                grad[row[a]] += np.einsum('sxij,sij->x', f1, self.density)+three[a]
            else:
                grad[row[a]] += np.einsum('xij,ij->x', h1[a], self.density)+three[a]
        for a, axis, ds, dr in one_center_derivatives(mol):
            if a in row:
                grad[row[a], axis] += (ds*self.s_bar).sum()+(dr*self.r_bar).sum()
        if not np.isfinite(grad).all():
            raise RuntimeError('nonfinite CIM nuclear gradient')
        return grad


class Gradients:
    """CIM nuclear gradient driver. Every kernel call recomputes the response."""

    def __init__(self, base):
        _model(base)
        self.base, self.de, self.response = base, None, None

    def kernel(self, atmlst=None):
        self.de = self.response = None
        atoms = _atoms(self.base.mf.mol, atmlst)
        response = Response(self.base)
        self.de = response.gradient(atoms)
        self.response = response
        return self.de
