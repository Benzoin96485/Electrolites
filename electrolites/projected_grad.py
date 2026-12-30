"""Ground-state projected triples and CCSDTQ densities and analytic gradients.

make_rdm12s gives stationary densities for the full projections.
integral_derivatives also supports CC3 and CCSDT-n. kernel includes the
response of a canonical RHF, UHF or high-spin ROHF determinant. See
docs/M6_PROJECTED_GRAD.md and docs/M6_APPROX_GRAD.md.
"""
from dataclasses import dataclass
from numbers import Real, Integral

import numpy as np
from pyscf import lib
from pyscf.data import nist

from . import _cc_gradient as grad
from ._population import host
from .projected_response import _Ground, _IterativeGround, _method

__all__ = ['Result', 'make_rdm12s', 'integral_derivatives', 'kernel', 'estimate_krylov']


def estimate_krylov(calc, *, max_space=32):
    """Extra working MB for the iterative adjoint, excluding density arrays."""
    from ._projected_krylov import plan
    _method(calc, derivatives=True)
    return plan(calc, max_space, fields=False)


@dataclass
class Result:
    """Spin-resolved relaxed AO density, dipoles and gradient in atomic units."""

    e_tot: float
    e_corr: float
    e_density: float
    dm1: np.ndarray
    dipole: np.ndarray
    fixed_dipole: np.ndarray
    de: np.ndarray | None
    amplitude_residual: float
    adjoint_residual: float
    orbital_residual: float
    backend: str
    method: str

    @property
    def residual(self):
        return max(self.amplitude_residual, self.adjoint_residual, self.orbital_residual)

    @property
    def dipole_debye(self):
        return self.dipole*nist.AU2DEBYE


def _occupied(calc):
    occ = host(calc.mf.mo_occ)
    if calc.reference == 'RHF':
        return [occ > 0]*2
    if calc.reference == 'ROHF':
        return occ > 0, occ == 2
    return occ[0] > 0, occ[1] > 0


def _sym_pair(x, same):
    # Real Hermitian part and pair exchange, retaining the Pauli zeros.
    x = .5*(x+x.transpose(1, 0, 3, 2))
    return .5*(x+x.transpose(2, 3, 0, 1)) if same else x


def _budget(calc, op, memory, all_orbitals):
    h = sum(op.layout.by_rank[:op.layout.order+2])
    n = max(op.layout.nmo)
    m = max(map(len, _occupied(calc))) if all_orbitals else n
    # Two sets of spin actions (both sides), one signed index table and
    # gather temporaries. Reserve room for MO reconstruction and copies.
    amount = 8.e-6*(10*h*n*n+9*n**4+8*m**4)
    if op.xp is np:
        if amount > memory-lib.current_memory()[0]:
            raise MemoryError(f'projected densities need about {amount:.1f} additional host MB')
    else:
        xp = op.xp
        pool = xp.get_default_memory_pool()
        available = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        if amount > .9e-6*available:
            raise MemoryError(f'projected densities need about {amount:.1f} additional device MB')
        if 1.e-6*(4*h*n*n+24*m**4) > memory-lib.current_memory()[0]:
            raise MemoryError('insufficient host memory for projected density tables')


def _intermediates(op, left, right):
    """Intermediate determinant D only extends to rank p+1.

    Store <L|{p+ q}|D> and <D|{r+ s}|R> by spin. A product of the two
    single substitutions covers the p+2 ket without full CI expansion.
    """
    from ._projected_derivatives import density_links
    xp = op.xp
    n = op.layout.size
    bra = xp.zeros(n+1)
    r = xp.zeros(n+1)
    bra[1:len(left)+1] = left
    r[1:len(right)+1] = right
    a, b, one = [], [], []
    for spin in range(2):
        links = xp.asarray(density_links(op, spin))
        m, p, _ = links.shape
        sign, index = xp.sign(links), xp.abs(links)
        u = (sign*bra[index]).transpose(0, 2, 1).reshape(m, p*p)
        v = (sign*r[index]).reshape(m, p*p)
        a.append(u)
        b.append(v)
        one.append((bra[1:m+1] @ v).reshape(p, p))
    return a, b, one


def _normal_pair(op, left, right):
    """Normal-ordered derivatives for one (possibly unnormalized) pair."""
    xp = op.xp
    a, b, one = _intermediates(op, left, right)
    overlap = left @ right[:len(left)]
    g = []
    for s, t in ((0, 0), (0, 1), (1, 1)):
        ns, nt = op.layout.nmo[s], op.layout.nmo[t]
        z = (a[s].T @ b[t]).reshape(ns, ns, nt, nt)
        if s == t:
            # {p+ q}{r+ s} = {p+ r+ s q} + delta_qr (1-n_q) {p+ s}
            #                 - delta_ps n_p {r+ q} + delta_ps delta_qr n_p(1-n_q).
            p = xp.eye(ns)
            p[op.layout.nocc[s]:] = 0.
            v = xp.eye(ns)-p
            z -= v[None, :, :, None]*(one[s]+overlap*p)[:, None, None, :]
            z += p[:, None, None, :]*one[s].T[None, :, :, None]
        g.append(_sym_pair(z, s == t))
    return [grad._sym(x) for x in one], g


def _normal(ground):
    """Accumulate derivatives of the Fock and bare fluctuation integrals."""
    if not hasattr(ground, 'pairs'):
        return _normal_pair(ground.op, ground.left, ground.right)
    # The first term is the Hamiltonian in the energy, singles and doubles.
    _, left, right = ground.pairs[0]
    one, two = _normal_pair(ground.op, left, right)
    for kind, left, right in ground.pairs[1:]:
        a, b = _normal_pair(ground.op, left, right)
        if kind != 'V':
            for total, x in zip(one, a):
                total += x
        if kind != 'F':
            for total, y in zip(two, b):
                total += y
    return one, two


def _embed(calc, gamma, cumulants, with_frozen, xp):
    """Restore ordinary, spin-resolved, chemists' densities."""
    occ = _occupied(calc)
    indices = calc.active_indices
    core, d = [], []
    for spin, (x, i) in enumerate(zip(gamma, indices)):
        pop = occ[spin]
        if with_frozen:
            z = xp.zeros((len(pop), len(pop)))
            j = xp.asarray(i)
            z[xp.ix_(j, j)] = x
        else:
            z = x
            pop = pop[i]
        p = xp.diag(xp.asarray(pop, dtype=float))
        core.append(p)
        d.append(z+p)

    two = []
    for y, (s, t) in zip(cumulants, ((0, 0), (0, 1), (1, 1))):
        if with_frozen:
            i, j = [xp.asarray(indices[v]) for v in (s, t)]
            z = xp.zeros((*d[s].shape, *d[t].shape))
            z[xp.ix_(i, i, j, j)] = y
        else:
            z = y.copy()
        extra = core[s][:, :, None, None]*d[t][None, None, :, :]
        extra += (d[s]-core[s])[:, :, None, None]*core[t][None, None, :, :]
        z += extra
        if s == t:
            z -= extra.transpose(0, 3, 2, 1)
        two.append(host(z))
    return tuple(map(host, d)), tuple(two)


def _densities(calc, tol, ground_tol, memory, with_frozen, solver, max_space, max_cycle):
    opts = dict(tol=tol, ground_tol=ground_tol, max_memory=memory)
    approximate = _method(calc, derivatives=True) not in ('ccsdt', 'ccsdtq', 'cisdt')
    if solver == 'auto':
        solver = 'krylov' if approximate else 'dense'
    if approximate:
        if solver != 'krylov':
            raise ValueError('approximate triples require the Krylov solver')
        from ._projected_approx import Ground
        q = Ground(calc, **opts, max_space=max_space, max_cycle=max_cycle)
    elif solver == 'dense':
        q = _Ground(calc, **opts)
    elif solver == 'krylov':
        q = _IterativeGround(calc, **opts, max_space=max_space, max_cycle=max_cycle)
    else:
        raise ValueError("solver must be 'auto', 'dense' or 'krylov'")
    _budget(calc, q.op, memory, with_frozen)
    one, two = _normal(q)
    return q, one, two


def make_rdm12s(calc, *, with_frozen=True, tol=1.e-9, ground_tol=1.e-7, max_memory=None,
                solver='auto', max_space=32, max_cycle=160):
    """Return ((Da, Db), (Gaa, Gab, Gbb)) in the parent molecular orbitals.

    D[p,q] = <p+ q> and G[p,q,r,s] = <p+ r+ s q>, Hermitian parts.
    The default includes the frozen orbitals and retains original indices.
    Set with_frozen=False to use calc.active_indices in each spin channel.
    Use solver='krylov' for restarted GMRES. This density interface
    is limited to CISDT, CCSDT and CCSDTQ.
    """
    if not isinstance(with_frozen, bool):
        raise ValueError('with_frozen must be boolean')
    if _method(calc, derivatives=True) not in ('cisdt', 'ccsdt', 'ccsdtq'):
        raise ValueError('CC3 and CCSDT-n provide integral_derivatives, not full spin RDMs')
    memory = calc.max_memory if max_memory is None else max_memory
    q, a, b = _densities(calc, tol, ground_tol, memory, with_frozen,
                          solver, max_space, max_cycle)
    return _embed(calc, a, b, with_frozen, q.xp)


def integral_derivatives(calc, *, with_frozen=True, tol=1.e-9, ground_tol=1.e-7,
                         max_memory=None, solver='auto', max_space=32, max_cycle=160):
    """Fixed-orbital one- and two-electron energy derivatives in MO order.

    For real spin-conserving perturbations the energy change is
    sum_s D_s : dh_s + (G_aa : dv_aa + G_bb : dv_bb)/2 + G_ab : dv_ab.
    The arrays use chemists' index order and include the reference.
    For CC3 and CCSDT-n treat them as integral derivatives only.
    In particular, contracting G need not reproduce the particle-number
    multiple of D. Use kernel for the response of the reference orbitals.
    """
    if not isinstance(with_frozen, bool):
        raise ValueError('with_frozen must be boolean')
    _method(calc, derivatives=True)
    memory = calc.max_memory if max_memory is None else max_memory
    q, a, b = _densities(calc, tol, ground_tol, memory, with_frozen,
                          solver, max_space, max_cycle)
    if calc.coupling != 1.:
        b = [calc.coupling*x for x in b]
    return _embed(calc, a, b, with_frozen, q.xp)


class _Density:
    def __init__(self, xp, gamma, g, coupling):
        self.xp, self.gamma = xp, gamma
        self.nmo = sum(map(len, gamma))
        self.coupling = coupling
        # AO factors are symmetric in their two MO indices.
        self.g = [grad._sym(y).reshape(y.shape[0]**2, -1) for y in g]

    def factors(self, parts):
        a, b = [x.reshape(-1, x.shape[-1]) for x in parts]
        u, v, w = self.g
        pair = (u @ a+v @ b, v.T @ a+w @ b)
        return [self.coupling*grad._sym(y.reshape(x.shape)) for x, y in zip(parts, pair)]


def _rohf_reference(calc, nf, xp):
    """Common spatial ROHF frame with physical spin Focks and an equivalent JK object."""
    from ._population import array_module
    from .multipole import _check
    from .rohf_cis import _spin_focks
    mf = calc.mf
    _check(mf)
    if (getattr(mf, 'only_dfj', False) or getattr(mf, 'disp', None)
            or getattr(mf, 'with_pressure', None) is not None
            or getattr(mf, 'field_components', None) is not None):
        raise NotImplementedError('use unmodified vacuum ROHF with exact JK or full DF-JK')
    if xp is not array_module(mf.mo_coeff):
        mf = mf.to_cpu() if xp is np else mf.to_gpu()
    occ = host(mf.mo_occ)
    if len(occ) != mf.mol.nao or np.any(np.diff(occ) > 0):
        raise ValueError('use all ROHF orbitals in doubly, singly occupied, virtual order')
    c = xp.asarray(mf.mo_coeff)
    if not float(abs(c.T @ mf.get_ovlp() @ c-xp.eye(len(occ))).max()) < 1.e-7:
        raise ValueError('orthonormal spatial orbitals required')
    f, spin, _ = _spin_focks(mf, xp, c, occ, 1.e-6)
    f = xp.asarray(f)
    na, nd = nocc = list(mf.mol.nelec)
    if nf < 0 or nf > nd or nf >= na:
        raise ValueError('invalid doubly occupied frozen core')
    eps = [x.diagonal() for x in f]
    if xp is np:
        u = mf.to_uhf()
        u.mo_energy = np.stack(eps)
    else:
        from .dfromp2 import _uhf_like
        u = _uhf_like(mf, [c, c], eps, nocc)
    return u, [c, c], eps, nocc, (f, spin)


def _rohf_relax(mf, density, c, nocc, nf, x, tol, max_cycle, f, spin):
    """One Roothaan frozen block and a common vd, vs, sd Z vector."""
    from ._nuclear_response import _normalized_solve
    xp = density.xp
    na, nd = nocc
    response = grad._response(mf, xp)
    c = c[0]
    y = xp.stack(x)
    d = xp.zeros_like(f)
    d[:, nf:, nf:] = xp.stack(density.gamma)
    energy = float((f*d).sum()+.25*xp.trace(y, axis1=1, axis2=2).sum())

    def increment(q):
        g = c.T @ response(c @ q @ c.T) @ c
        return 2.*(f @ q + g*spin[:, None, :])

    def skew(a):
        t = a.sum(axis=0)
        return .5*(t-t.T)

    # The frozen orbitals are shared by the spins. The stationary
    # constraint is the off-diagonal block of Fc=(Fa+Fb)/2, even if
    # neither physical spin Fock is diagonal there.
    if 0 < nf < nd:
        fc = .5*(f[0]+f[1])
        part = slice(nf, nd)
        if not float(abs(fc[:nf, part]).max()) < 1.e-6:
            raise ValueError('frozen ROHF block must diagonalize the common closed-shell Fock')
        a, u = xp.linalg.eigh(fc[:nf, :nf])
        b, v = xp.linalg.eigh(fc[part, part])
        delta = a[:, None]-b
        if not float(delta.max()) < -1.e-3:
            raise ValueError('degenerate or unordered frozen-active ROHF levels')
        rhs = skew(y+increment(d))[:nf, part]
        z = -.5*u @ ((u.T @ rhs @ v)/delta) @ v.T
        d[:, :nf, part] = z
        d[:, part, :nf] = z.T

    # Each common rotation enters the spins whose occupation changes.
    # The F Q commutator in the full spatial space couples vs to sd.
    p = spin.sum(axis=0)
    a, i = xp.where(p[:, None] < p[None, :])
    weight = spin[:, i]-spin[:, a]
    diag = xp.diagonal(f, axis1=1, axis2=2)
    pre = xp.maximum(.01, ((diag[:, a]-diag[:, i])*weight).sum(axis=0))

    def embed(w):
        z = xp.zeros_like(f)
        z[:, a, i] = z[:, i, a] = w[None]*weight
        return z

    def action(w):
        t = skew(increment(embed(w[0])))
        return (t[a, i]/pre)[None]-w

    rhs = -skew(y+increment(d))[a, i]
    if rhs.size and float(abs(rhs).max()) > tol:
        z = _normalized_solve(action, rhs/pre, xp, tol/max(1., float(abs(pre).max())), max_cycle)
        d += embed(z)
    mat = y+increment(d)
    residual = float(abs(skew(mat)).max())
    if not residual < max(5.e-8, 20*tol):
        raise RuntimeError(f'nonstationary ROHF Lagrangian ({residual:.3g} Eh)')
    w = [.5*grad._sym(t) for t in mat]
    # _separable includes the diagonal reference energy weights.
    # Restore the occupied off-diagonal part for common orbitals.
    for s, n in enumerate(nocc):
        block = f[s, :n, :n]
        w[s][:n, :n] += block-xp.diag(block.diagonal())
    return d, w, energy, residual


def kernel(calc, *, gradient=True, tol=1.e-9, ground_tol=1.e-7, z_tol=1.e-10,
           max_cycle=100, max_memory=None, solver='auto', max_space=32):
    """Relax the converged projected ground-state density and optionally differentiate.

    RHF/UHF or high-spin ROHF with a count of doubly occupied frozen orbitals.
    The reference orbital response uses the parent's correlation backend.
    With solver='krylov', max_cycle also limits CC adjoint iterations.
    CC3 and CCSDT-n use this solver automatically.
    """
    _method(calc, derivatives=True)
    nf = 0 if calc.frozen is None else calc.frozen
    if isinstance(nf, bool) or not isinstance(nf, Integral):
        raise NotImplementedError('orbital relaxation needs a doubly frozen core count')
    if not isinstance(z_tol, Real) or isinstance(z_tol, bool) or not 0 < z_tol < 1:
        raise ValueError('z_tol must be between zero and one')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    if not isinstance(gradient, bool):
        raise ValueError('gradient must be boolean')
    memory = calc.max_memory if max_memory is None else max_memory
    q, one, two = _densities(calc, tol, ground_tol, memory, False,
                             solver, max_space, max_cycle)
    xp = q.xp
    device = 'cpu' if xp is np else 'gpu'
    rohf = calc.reference == 'ROHF'
    if rohf:
        mf, c, eps, nocc, spin = _rohf_reference(calc, nf, xp)
    else:
        mf, c, eps, nocc = grad._reference(calc.mf, nf, device)
    mol = mf.mol
    density = _Density(xp, one, two, calc.coupling)
    if calc.auxbasis is None:
        x, de = grad._exact(mol, density, c, nf, gradient, memory)
    else:
        x, de = grad._fitted(mf, density, c, nf, calc.auxbasis, gradient, memory)
    if rohf:
        d, w, energy, residual = _rohf_relax(mf, density, c, nocc, nf, x, z_tol, max_cycle, *spin)
    else:
        d, w, energy, residual = grad._relax(mf, density, c, eps, nocc, nf, x, z_tol, max_cycle)
    if not abs(energy-calc.e_corr) <= max(2.e-8, 20*ground_tol):
        raise RuntimeError(f'density and projected correlation differ by {energy-calc.e_corr:.3g} Eh')
    dm = xp.stack([a @ y @ a.T for a, y in zip(c, d)])
    if gradient:
        de += grad._separable(mf, c, eps, nocc, d, dm, w, xp)
    ref = xp.stack([a[:, :n] @ a[:, :n].T for a, n in zip(c, nocc)])
    total = host(ref+dm)
    bare = sum(a[:, nf:] @ y @ a[:, nf:].T for a, y in zip(c, one))
    with mol.with_common_orig((0., 0., 0.)):
        r = mol.intor_symmetric('int1e_r', comp=3)

    def dipole(dm):
        return mol.atom_charges() @ mol.atom_coords()-np.einsum('xij,ij->x', r, dm)

    return Result(q.e_tot, calc.e_corr, energy, total, dipole(total.sum(axis=0)),
                  dipole(host(bare+ref.sum(axis=0))), de, q.amplitude_residual,
                  q.adjoint_residual, residual, q.backend, q.method)
