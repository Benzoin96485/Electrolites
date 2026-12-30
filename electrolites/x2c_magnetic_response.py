"""Linear spin-orbit hyperfine response of a spin-free molecular Dirac Fock.

Use analyze(x2c_mean_field.solve(mol)). See docs/M6_X2C_MAGNETIC_RESPONSE.md
for the spin expansion, RKB conventions and negative-energy diagnostic.
"""
import numpy as np

from . import _x2c_odd as odd
from . import efg_hfc, x2c_mean_field
from ._population import host
from .magnetic_pc import _Magnetic
from .x2c_coulomb import _boolean, _positive

__all__ = ['analyze']


def _blocks(system, sites, two, memory):
    """Budget for the resident Coulomb kernels, response and uncut AO shells."""
    xp, n, mol = system.xp, system.n, system.mol
    q = max(k*(2*n-k) for k in mol.nelec)
    m = 6+3*len(sites)
    fixed = system.g.workspace_mb*1.e6
    budget = 1.e6*memory
    if xp is not np:
        pool = xp.get_default_memory_pool()
        free = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        budget = min(budget, fixed+free)
    sources = 8*((80+12*m)*n*n+8*q*m)
    response = 8*(10*q*q+4*n*n*q+4*n**4)
    loc = list(map(int, mol.ao_loc_nr()))
    unit = 32*8*n**3
    minimum = unit*max(np.diff(loc)) if two else 0
    required = fixed+sources+max(response, minimum)
    if required > budget:
        raise MemoryError(f'X2C magnetic response needs at least {required/1.e6:.2f} MB')
    if not two:
        return (), required/1.e6
    # Limit individual host/device transfers even with a large memory budget.
    target = max(minimum, min(budget-fixed-sources, 128.e6))
    blocks, first, peak = [], 0, required
    while first < mol.nbas:
        end = first+1
        while end < mol.nbas and unit*(loc[end+1]-loc[first]) <= target:
            end += 1
        blocks.append((first, end, loc[first], loc[end]))
        peak = max(peak, fixed+sources+unit*(loc[end]-loc[first]))
        first = end
    return blocks, peak/1.e6


def _spin_orbit(state, blocks):
    """Imaginary coefficients of dF/ds in the raw AO and gradient basis."""
    system = state._system
    xp, n, mol = system.xp, system.n, system.mol
    out = xp.zeros((2, 2, 3, 2*n, 2*n))
    z = xp.asarray(mol.intor_asymmetric('int1e_pnucxp', 3))
    if np.any(system.field):
        # The uniform electric potential adds grad(V) x p. Integration
        # by parts places the derivative on the bra. No origin dependence.
        ip = mol.intor('int1e_ipovlp', comp=3)
        z += xp.asarray(np.cross(system.field, ip, axis=0))
    out[0, 0, :, n:, n:] = 2.*z
    out[0, 1] = -out[0, 0]
    if not blocks:
        return out
    d = state.rkb_density
    for first, end, lo, hi in blocks:
        shls = (first, end)+(0, mol.nbas)*3
        for b in (0, n):
            if b:
                # Pauli indices are ordered (second pair, first pair).
                raw = mol.intor('int2e_spsp1spsp2', shls_slice=shls)
                cross = raw.reshape(4, 4, hi-lo, n, n, n)[3, :3]
            else:
                cross = mol.intor('int2e_p1vxp1', shls_slice=shls)
            t = xp.asarray(cross)
            # T_ij,kl is antisymmetric in i,j and symmetric in k,l.
            a = slice(b, b+n)
            direct = xp.einsum('xijkl,kl->xij', t, d[:, a, a].sum(axis=0))
            for spin, sign in enumerate((2., -2.)):
                h = out[1, spin]
                h[:, n+lo:n+hi, n:] += sign*direct
                r = xp.einsum('xijkl,il->xjk', t, d[spin, n+lo:n+hi, a])
                h[:, n:, a] += sign*r
                h[:, a, n:] -= sign*r.swapaxes(1, 2)
            del t, cross
            if b:
                del raw
    return .5*(out-out.swapaxes(-1, -2))


def _nuclear(state, sites, magnetization, g_factors):
    """Direct spin tensor and nuclear-orbital sources in one integral pass."""
    system = state._system
    xp, n = system.xp, system.n
    op = _Magnetic(system.helper, 2)
    d = state.rkb_density
    dls = d[0, :n, n:]-d[1, :n, n:]
    nuc = xp.zeros((len(sites), 3, 2*n, 2*n))
    spin = xp.empty((len(sites), 3, 3))
    rows = []
    for i, k in enumerate(sites):
        iso, gn, factor = efg_hfc._hyperfine_site(state.mol, k, g_factors)
        if not np.isfinite(factor):
            raise ValueError('expected a finite nuclear g factor')
        f, _, zeta = op._field(k, magnetization, None)
        m = 2.*system.c*op._noc(f).imag
        nuc[i, :, :n, n:] = m
        nuc[i, :, n:, :n] = -m.swapaxes(1, 2)
        spin[i] = 4.*system.c*factor*xp.einsum('abij,ij->ab', f, dls)
        rows.append((iso, gn, factor, zeta))
    return host(spin), nuc.reshape(-1, 2*n, 2*n), rows



def analyze(state, atoms=None, *, magnetization='charge', g_factors=None,
            two_electron=True, max_memory=None):
    """Spin and orbital hyperfine tensors of an open-shell RKB mean field.

    Return host arrays of shape (site, spin direction, nuclear direction)
    in MHz. The scalar UHF solution includes the Coulomb interaction in
    every block. two_electron adds the spin-linear derivative of that
    interaction. No Gaunt, Breit, spin-spin or higher-order SOC terms.
    A_orb_positive restricts response to electronic virtuals. A_orb_negative
    measures the change when rotations into both branches are allowed.
    The latter is included exactly once in A_orb and A_model.
    """
    if not isinstance(state, x2c_mean_field.Result):
        raise TypeError('expected a result of x2c_mean_field.solve')
    system = state._system
    system._check()
    if state.mol.spin <= 0 or not state.unrestricted:
        raise ValueError('orbital hyperfine response requires positive spin UHF')
    sites = system._atoms(atoms)
    if not sites:
        raise ValueError('select at least one real nucleus')
    two = _boolean(two_electron, 'two_electron')
    budget = system.max_memory if max_memory is None else _positive(max_memory, 'max_memory')
    blocks, workspace = _blocks(system, sites, two, budget)
    spin, nuc, info = _nuclear(state, sites, magnetization, g_factors)
    so = _spin_orbit(state, blocks)
    full, pos, residual, reciprocity, ratio = odd.response(state, so, nuc)
    iso, gn, factor, zeta = zip(*info, strict=True)

    def tensors(value):
        raw = host(value).reshape(2, 3, len(sites), 3).transpose(0, 2, 1, 3)
        return raw*np.asarray(factor)[:, None, None]

    one, two_body = tensors(full)
    orbital, positive = one+two_body, tensors(pos).sum(axis=0)
    total = spin+orbital
    if not (np.isfinite(total).all() and np.isfinite(positive).all()):
        raise ArithmeticError('nonfinite X2C hyperfine tensor')
    return dict(atoms=sites, isotopes=list(iso), g_N=np.array(gn), magnetization_zeta=np.array(zeta),
                A_spin=spin, A_orb_1e=one, A_orb_2e=two_body, A_orb=orbital,
                A_orb_positive=positive, A_orb_negative=orbital-positive, A_model=total,
                A_iso=np.trace(total, axis1=1, axis2=2)/3.,
                response_residual=residual, reciprocity_error=reciprocity,
                scaled_rcond=ratio, backend=state.backend, two_electron=two,
                workspace_mb=workspace)
