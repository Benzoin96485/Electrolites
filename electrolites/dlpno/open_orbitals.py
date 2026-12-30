"""Open-shell reference and orbital adjoints shared by both RI backends.

All orbital charts below are *first-order* charts at the supplied solution.
Only rotations between different occupation blocks enter the SCF solve.
Internal rotations are fixed by the frozen-core and Boys conditions.
"""
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from pyscf import scf

from . import reverse as ad
from .orbital_response import one_center_derivatives, three_center_derivatives
from .setup import asnumpy


def _check_adjoint(name, info, status, product, seed, iterations, start):
    error = float(np.max(abs(product+seed), initial=0.))
    info['verification_seconds'] = time.perf_counter()-start
    if status or not np.isfinite(error) or error > 1e-8:
        raise RuntimeError(f'{name} adjoint failed (status {status}, error {error:.3e})')
    info.update(adjoint_residual=error, iterations=iterations,
                lambda_solves=info['lambda_solves']+1)


class CCSDSourceCheck:
    """Recover the independent host J.T @ lambda in the local source sweep.

    The unrelaxed coordinate x is private to R. Every downstream consumer
    uses the implicit solution instead. Requesting x as one more boundary
    input therefore returns precisely R_x.T @ lambda, even for a GPU solve.
    """
    def __init__(self, x):
        self.x = x
        self.active = False
        self.pending = None

    def sweep(self, linear, seed, window):
        if linear.inputs[-1] is not self.x._record or self.active:
            raise ValueError('Expected the independent CCSD variable as the last input')
        self.active = True
        try:
            bars = linear([seed], release_graph=True, source_window=window)
            if self.pending is None:
                raise RuntimeError('CCSD adjoint missing from correlation reverse')
            info, status, incoming, iterations = self.pending
            _check_adjoint('ccsd', info, status, bars.pop(), incoming, iterations,
                           time.perf_counter())
            info['verification_in_source_sweep'] = True
            return bars
        finally:
            self.active = False
            self.pending = None


def implicit(name, x, residual, diagonal, diagnostics, *, limit=1e-8, transpose=None,
             precondition=None, source_check=None):
    """Replace independent coordinates by a root of R(x, p) = 0.

    Solve R_x.T lambda = -incoming once per reverse sweep. Attaching the
    solution to R includes its dependence on every upstream quantity
    and skips the initial guess and iteration history.
    """
    err = float(np.max(abs(residual.v), initial=0.))
    if not np.isfinite(err) or err > limit:
        raise RuntimeError(f'{name} residual {err:.3e} exceeds {limit:.1e}. '
                           'Tighten SCF, localization or amplitude convergence')
    if not x.size:
        return x
    linear = ad.Linearization([residual], [x])
    info = diagnostics[name] = dict(variables=x.size, primal_residual=err,
                                    lambda_solves=0)
    diag = np.asarray(diagonal).ravel()
    diag = np.where(abs(diag) > 1e-9, diag, 1.)

    def pullback(seed):
        start = time.perf_counter()
        action = None
        if transpose is not None and np.linalg.norm(seed) > 1e-12:
            action = transpose(linear)
            info['operator'] = action.statistics
        info['operator_setup_seconds'] = time.perf_counter()-start
        start = time.perf_counter()

        def apply(v):
            return linear([v])[0] if action is None else action(v)

        def inverse(v):
            return v/diag if precondition is None else precondition(v, diag)

        op = LinearOperator((x.size, x.size), matvec=apply, dtype=float)
        pre = LinearOperator(op.shape, matvec=inverse, dtype=float)
        try:
            rhs = -seed
            tol = dict(atol=1e-12, rtol=1e-10)
            solve = getattr(action, 'solve_adjoint', None)
            result = solve(rhs, **tol) if solve is not None else None
            if result is None:
                history = []
                lam, status = gmres(op, rhs, M=pre, **tol, maxiter=60, restart=min(50, x.size),
                                    callback=history.append, callback_type='pr_norm')
                iterations = len(history)
            else:
                lam, iterations = result
                status = 0
        finally:
            if action is not None:
                action.close()
        info['krylov_seconds'] = time.perf_counter()-start
        # Always verify the result against the original host graph, including
        # when the repeated transpose products were evaluated on a device.
        if source_check is not None and source_check.active:
            source_check.pending = info, status, seed.copy(), iterations
        else:
            start = time.perf_counter()
            _check_adjoint(name, info, status, linear([lam])[0], seed, iterations, start)
        return (lam,)

    return ad.operation(x.v, [residual], pullback)


def _skew(size, indices, vector):
    lower = ad.Numpy().zeros((size, size))
    lower[indices] = vector
    return lower-lower.T


def _transport(c, s):
    """Metric-compatible frame with zero antisymmetric connection."""
    return c - .5*c @ (c.T @ (s-s.v) @ c)


def _density(c, n):
    return c[:, :n] @ c[:, :n].T


def _fock(mf, fixed, densities):
    """Explicit Fock leaf + linearized self-adjoint spin J/K action."""
    def vjp(bar):
        potential = mf.get_veff(mf.mol, (bar+bar.transpose(0, 2, 1))*.5)
        return (bar, *np.asarray(potential))
    return ad.operation(fixed.v, [fixed, *densities], vjp)


def _rohf(c0, s, mf, fixed, n, diagnostics):
    na, nb = n
    # DOMO-SOMO, DOMO-virtual, SOMO-virtual each occur exactly once.
    occ = (np.arange(c0.shape[1]) < na).astype(int) + (np.arange(c0.shape[1]) < nb)
    a, i = np.where(occ[:, None] < occ[None, :])
    wa = (a >= na).astype(float)
    wb = (i < nb).astype(float)
    frame = _transport(c0, s)

    def orbitals(k):
        return frame + c0 @ _skew(len(occ), (a, i), k)

    x = ad.Variable(np.zeros(len(a)))
    c = orbitals(x)
    f = _fock(mf, fixed, [_density(c, no) for no in n])
    fa, fb = (c.T @ f[spin] @ c for spin in (0, 1))
    residual = wa*fa[a, i] + wb*fb[a, i]
    diag = wa*(fa.v[a, a]-fa.v[i, i]) + wb*(fb.v[a, a]-fb.v[i, i])
    k = implicit('rohf', x, residual, diag, diagnostics)
    return orbitals(k)


def _uhf_orbitals(coeff, s, mf, fixed, n, diagnostics):
    """Both spins' orbital frames with occupied-virtual rotations relaxed."""
    frames = [_transport(c, s) for c in coeff]
    indices = []
    for c, no in zip(coeff, n):
        a, i = np.indices((c.shape[1]-no, no))
        indices.append(((a+no).ravel(), i.ravel()))
    sizes = [len(a) for a, i in indices]

    def orbitals(k):
        return [frame + c @ _skew(c.shape[1], ix, part)
                for c, frame, ix, part in zip(coeff, frames, indices,
                                               (k[:sizes[0]], k[sizes[0]:]))]

    x = ad.Variable(np.zeros(sum(sizes)))
    cs = orbitals(x)
    f = _fock(mf, fixed, [_density(c, no) for c, no in zip(cs, n)])
    residual, diag = [], []
    for spin, (c, (a, i)) in enumerate(zip(cs, indices)):
        mo = c.T @ f[spin] @ c
        residual.append(mo[a, i])
        diag.append(mo.v[a, a]-mo.v[i, i])
    k = implicit('uhf', x, ad.concatenate(residual), np.concatenate(diag), diagnostics)
    return orbitals(k)


def _uhf(coeff, s, mf, fixed, n, diagnostics):
    cs = _uhf_orbitals(coeff, s, mf, fixed, n, diagnostics)
    densities = [_density(c, no) for c, no in zip(cs, n)]
    return densities, _fock(mf, fixed, densities)


def _separate_blocks(matrix, rows, cols, *, tolerance, name):
    """Off-block eigenvector response in arbitrary intrablock frames.

    Solve A_rr K - K A_cc = -dA_rc without dividing by *within*-block
    splittings. The value is zero since matrix is block diagonal at R0.
    """
    a, b = matrix.v[rows, rows], matrix.v[cols, cols]
    e, u = np.linalg.eigh(a)
    f, v = np.linalg.eigh(b)
    gap = f[None, :]-e[:, None]
    if np.min(abs(gap), initial=np.inf) < tolerance:
        raise ValueError(f'{name} gap closes across a retained subspace boundary')
    block = matrix[rows, cols]
    if np.max(abs(block.v), initial=0.) > 1e-8:
        raise RuntimeError(f'{name} frame is not stationary')
    return u @ ((u.T @ (block-block.v) @ v)/gap) @ v.T


def _quasi_restricted(c0, s, densities, n):
    """Response of the three natural-occupation subspaces of Da + Db."""
    na, nb = n
    frame = _transport(c0, s)
    matrix = frame.T @ s @ (densities[0]+densities[1]) @ s @ frame
    blocks = (slice(0, nb), slice(nb, na), slice(na, c0.shape[1]))
    k = ad.Numpy().zeros(matrix.shape)
    for p, rows in enumerate(blocks):
        for cols in blocks[:p]:
            k[rows, cols] = _separate_blocks(matrix, rows, cols,
                                              tolerance=1e-8, name='QRO occupation')
    return frame + c0 @ (k-k.T)


def _freeze(c, f, nc, nd, *, qro_fock='average'):
    if not nc or nc == nd:
        return c
    # Use the same UHF operator that separated core and valence in qro().
    fock = f[1] if qro_fock == 'spin_blocks' else (f[0]+f[1])*.5
    matrix = c.T @ fock @ c
    core, active = slice(0, nc), slice(nc, nd)
    k = ad.Numpy().zeros(matrix.shape)
    k[active, core] = _separate_blocks(matrix, active, core, tolerance=1e-9,
                                        name='Frozen core')
    return c + c.v @ (k-k.T)


def _boys(mol, c, lmo, s, r, name, diagnostics, minimum=None):
    """Rotate one occupied block subject to stationary Boys conditions."""
    size = lmo.shape[1]
    rotation = c.v.T @ s.v @ lmo
    if np.max(abs(c.v @ rotation-lmo), initial=0.) > 1e-8:
        raise ValueError(f'Inconsistent {name} orbital span')
    frame = c @ rotation
    if size < 2:
        return frame
    ij = np.tril_indices(size, -1)
    dip = ad.einsum('mi,xmn,nj->xij', frame, r, frame)
    idx = np.arange(size)
    g0 = ad.einsum('xi,xip->pi', dip[:, idx, idx], dip)
    residual = -2*(g0-g0.T)[ij]
    # Use the same Newton operator as the energy localizer. Project any
    # continuous localization degeneracy, reporting the discarded source.
    from pyscf import lo
    loc = lo.Boys(mol, lmo)
    g, hop, diagonal = loc.gen_g_hop(np.eye(size))
    if max(abs(g)) > 1e-8 or max(abs(residual.v-g)) > 1e-8:
        raise RuntimeError(f'{name} Boys orbitals are not stationary')
    info = diagnostics[name] = dict(stationary_residual=float(max(abs(g))),
                                    variables=len(g), lambda_solves=0)
    if minimum and minimum['verified_minimum'] and minimum['scaled_curvature'] > 1e-8:
        from .orbital_adjoint import solve_boys_adjoint
        info.update(solver='minres', nullity=0, negative_modes=0,
                    scaled_curvature=float(minimum['scaled_curvature']))
        if 'mode_curvature' in minimum:
            info['mode_curvature'] = float(minimum['mode_curvature'])

        def solve(bar):
            lam, error = solve_boys_adjoint(hop, bar, diagonal)
            info.update(null_source=0., adjoint_residual=error, lambda_solves=1)
            return (lam,)

        k = ad.operation(np.zeros(len(g)), [residual], solve)
        return frame + lmo @ _skew(size, ij, k)

    h = np.column_stack([hop(v) for v in np.eye(len(g))])
    w, u = np.linalg.eigh((h+h.T)*.5)
    keep = abs(w) > 1e-9
    # A stationary localized parent can lie on a saddle. Report that
    # branch without rotating the orbitals used for its energy.
    info.update(solver='spectral', nullity=int(sum(~keep)),
                negative_modes=int(np.count_nonzero(w < -1e-9)),
                mode_curvature=float(w[0]))

    def vjp(bar):
        projected = u.T @ bar
        discarded = float(np.linalg.norm(projected[~keep]))
        if discarded > 1e-8:
            raise RuntimeError(f'{name} gradient depends on an unresolved Boys rotation')
        lam = -u[:, keep] @ (projected[keep]/w[keep])
        error = float(np.max(abs(h.T @ lam+bar), initial=0.))
        if not np.isfinite(error) or error > 1e-8:
            raise RuntimeError(f'{name} Boys adjoint residual {error:.3e} exceeds 1e-8')
        info.update(null_source=discarded, adjoint_residual=error, lambda_solves=1)
        return (lam,)

    k = ad.operation(np.zeros(len(g)), [residual], vjp)
    return frame + lmo @ _skew(size, ij, k)


class OrbitalInputs:
    """Primitive AO inputs and contractions of their relaxed derivatives."""

    def __init__(self, base, diagnostics, *, dense_ri=True, fixed_frame=False):
        from pyscf import df
        mol, mf = base.mol, base.mf
        self.mol = mol
        self.auxmol = base.auxmol
        self.n = na, nb = mol.nelec
        mu = self.mu = scf.UHF(mol)
        if getattr(mf, 'with_df', None) is not None:
            mu = self.mu = mu.density_fit(auxbasis=mf.with_df.auxbasis)
        c0 = np.asarray(base.C_ref)
        self.det_coeff = np.stack((c0, c0))
        self.occ = np.array([np.arange(c0.shape[1]) < no for no in self.n], dtype=float)
        self.det_dm = np.array([_density(c0, no) for no in self.n])
        # The direct solver can retain a GPU4PySCF reference. Move the
        # matrices needed by the host orbital response explicitly.
        s = ad.Variable(asnumpy(mf.get_ovlp()))
        fixed = ad.Variable(np.stack([base.Fa_ao, base.Fb_ao]))
        with mol.with_common_orig((0., 0., 0.)):
            r = ad.Variable(mol.intor('int1e_r', comp=3))
        self.leaves = dict(s=s, f=fixed, r=r)
        if dense_ri:
            self.leaves.update(b=ad.Variable(df.incore.aux_e2(
                mol, self.auxmol, 'int3c2e')), m=ad.Variable(base.J2c))
        if fixed_frame:
            # An unrelaxed spin field differentiates neither the
            # determinant nor the localized orbitals. Keep the exact
            # parent frame, including the chosen frozen-core boundary.
            self.c = ad.Variable(c0)
            self.lmo = ad.Variable(np.asarray(base.orb.C_lmo))
            self.f = fixed
            self.energy = ad.Variable(np.asarray(base.e_ref))
            diagnostics['fixed_frame'] = True
            return
        if base.reference == 'qro':
            self.uhf_coeff = asnumpy(mf.mo_coeff)
            uf = ad.Variable(asnumpy(mf.get_fock(dm=mf.make_rdm1())))
            self.leaves['uf'] = uf
            densities, canonical = _uhf(self.uhf_coeff, s, mu, uf, self.n, diagnostics)
            c = _quasi_restricted(c0, s, densities, self.n)
        else:
            c = _rohf(c0, s, mu, fixed, self.n, diagnostics)
            canonical = _fock(mu, fixed, [_density(c, no) for no in self.n])
        self.c = c = _freeze(c, canonical, base.ncore, nb, qro_fock=base.qro_fock)
        dm = [_density(c, no) for no in self.n]
        self.f = _fock(mu, fixed, dm)
        # E_ref is the QRO determinant energy, generally nonstationary
        # with respect to the underlying UHF orbital variables.
        self.energy = base.e_ref + sum(((d-d.v)*f).sum() for d, f in zip(dm, fixed.v))
        minimum = getattr(base, 'localization_info', {})
        self.lmo = ad.concatenate([
            _boys(mol, c[:, base.ncore:nb], base.orb.C_lmo[:, :base.nda], s, r,
                  'boys_domo', diagnostics, minimum.get('domo')),
            _boys(mol, c[:, nb:na], base.orb.C_lmo[:, base.nda:], s, r,
                  'boys_somo', diagnostics, minimum.get('somo'))], axis=1)

    def contract(self, bars, atoms, *, reference=True):
        """Contract explicit Fock, overlap, dipole and correlation RI terms."""
        hess = self.mu.Hessian()
        if hasattr(hess, 'auxbasis_response'):
            hess.auxbasis_response = 2
        h1 = hess.make_h1(self.det_coeff, self.occ, atmlst=atoms)
        if 'uf' in bars:
            u1 = hess.make_h1(self.uhf_coeff, self.occ, atmlst=atoms)
        # A correlation contribution still depends on the full SCF
        # response. Only the explicit determinant and nuclear terms drop.
        if reference:
            method = self.mu.nuc_grad_method()
            hcore = method.hcore_generator(self.mol)
            grad = method.grad_nuc(atmlst=atoms)
        else:
            grad = np.zeros((len(atoms), 3))
        row = {atom: i for i, atom in enumerate(atoms)}
        for atom in atoms:
            f1 = np.asarray([h1[spin][atom] for spin in (0, 1)])
            if reference:
                grad[row[atom]] += .5*np.einsum('sxij,sij->x', f1+hcore(atom), self.det_dm)
            grad[row[atom]] += np.einsum('sxij,sij->x', f1, bars['f'])
            if 'uf' in bars:
                uf1 = np.asarray([u1[spin][atom] for spin in (0, 1)])
                grad[row[atom]] += np.einsum('sxij,sij->x', uf1, bars['uf'])
        for atom, axis, ds, dr in one_center_derivatives(self.mol):
            if atom in row:
                grad[row[atom], axis] += np.sum(ds*bars['s']) + np.sum(dr*bars['r'])
        if 'b' in bars:
            for atom, axis, db, dm in three_center_derivatives(self.mol, self.auxmol):
                if atom in row:
                    grad[row[atom], axis] += np.sum(db*bars['b']) + np.sum(dm*bars['m'])
        return grad
