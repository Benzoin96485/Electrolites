"""Spin-adapted triplet TDA and TDHF/TDDFT gradients in vacuum and LR-C-PCM.

Use analyze(td, state=1) on a converged restricted triplet response.
By default, the KS quadrature moves with the nuclei. Atomic units.
"""
import numpy as np

from . import _td_grid, _td_reference, _td_response
from ._nuclear_response import _origin
from ._population import array_module, host

__all__ = ['analyze', 'kernel']


def _cpu_integrals(td, d0, diff, p, m, w, terms):
    mf = td._scf
    mol = mf.mol
    g = mf.nuc_grad_method()
    core, s1 = g.hcore_generator(mol), g.get_ovlp(mol)
    total = d0+diff
    dm = np.stack((d0, diff, p+p.T, m-m.T))
    j = g.get_j(mol, dm[:3 if td.singlet else 2])
    k = np.zeros((4, 3, mol.nao, mol.nao))
    for coeff, omega in terms:
        k += coeff*g.get_k(mol, dm, omega=omega or None)
    # Each integral derivative acts on the first AO index.
    bra = (j[0]-.5*k[0])*total + (j[1]-.5*k[1])*d0 - s1*w
    bra -= k[2]*dm[2] + k[3]*dm[3]
    if td.singlet:
        bra += 2*j[2]*dm[2]
    grad = g.grad_nuc()
    for a, (i, j) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        grad[a] += np.einsum('xij,ij->x', core(a), total) + 2*bra[:, i:j].sum(axis=(1, 2))
    return grad


def _gpu_integrals(td, d0, diff, p, m, w, terms):
    from gpu4pyscf.grad import rhf
    from gpu4pyscf.df import int3c2e
    import cupy as cp
    mol = td._scf.mol
    g = td._scf.nuc_grad_method()
    total = d0+diff
    grad = g.grad_nuc()
    grad += rhf.contract_h1e_dm(mol, cp.asarray(g.get_hcore(mol)), total, hermi=1)
    grad += host(int3c2e.get_dh1e(mol, total))
    grad -= rhf.contract_h1e_dm(mol, cp.asarray(g.get_ovlp(mol)), w, hermi=1)
    pairs = [(d0+2*diff, d0), (p, p+p.T), (m, m-m.T)]
    jk = td.Gradients().jk_energies_per_atom
    exchange = {omega: coeff for coeff, omega in terms}
    for omega in sorted(set(exchange) | {0.}):
        jf = None if omega else [1., 4. if td.singlet else 0., 0.]
        kf = exchange[omega]*np.array([1., 4., -4.]) if omega in exchange else None
        grad += host(jk(pairs, jf, kf, omega=omega, sum_results=True))
    return grad


def analyze(td, state=1, *, grid_response=True, block_size=4096, tol=1e-10,
            max_cycle=80, root_tol=1e-6):
    """Total gradient and spin-summed relaxed AO density of a triplet root.

    The one-based state refers to td.xy. The gradient differentiates
    E(SCF) + excitation energy and includes nuclear repulsion. Set
    grid_response=False to hold both points and weights fixed. The
    density matrices stay on the SCF backend. Gradients are NumPy arrays.

    For LR-C-PCM the cavity follows the nuclei in both dielectric regimes.
    The explicit solvent terms are included in the gradient and reported
    in cpcm. The workspace estimate is checked against the SCF max_memory.
    """
    if getattr(td, 'singlet', None):
        raise NotImplementedError('triplet gradients require td.singlet=False')
    return _restricted_gradient(td, state, grid_response, block_size, tol, max_cycle, root_tol)


def _restricted_gradient(td, state, grid_response, block_size, tol, max_cycle, root_tol,
                         *, max_memory=None, split=False):
    """Contract the total state Lagrangian in the selected spin sector."""
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    options = dict(block_size=block_size, tol=tol, max_cycle=max_cycle, root_tol=root_tol)
    bare, solvent, work = td, None, None
    if getattr(td._scf, 'with_solvent', None) is not None:
        bare, r, solvent, work = _td_reference.solvated_response(
            td, state, max_memory=max_memory, **options)
    else:
        r = _td_response.solve(td, state, **options)
    return _result(td, state, bare, r, solvent, work, block_size, grid_response, split)


def _result(td, state, bare, r, solvent, work, block_size, grid_response, split):
    """Assemble the gradient and densities after the orbital adjoint."""
    grad, grid = _contract(bare, r, block_size, grid_response)
    out = dict(grid_gradient=grid, density=r.ground+r.difference,
               difference=r.difference, state=int(state), energy=float(td._scf.e_tot)+r.excitation,
               excitation=r.excitation, tda=r.tda, backend='cpu' if array_module(r.ground) is np else 'gpu',
               orbital_residual=r.orbital_residual, root_residual=r.root_residual)
    if solvent is not None:
        terms = solvent.first(r.ground, r.difference, np.sqrt(2.)*r.plus,
                              components=True, split=split)
        grad += terms['gradient']
        if not np.isfinite(grad).all():
            raise RuntimeError('nonfinite C-PCM gradient')
        out.update(cpcm={**solvent.details(td), **terms}, workspace_mb=work)
    out['gradient'] = grad
    return out


def _contract(td, r, block_size=4096, grid_response=True):
    """Contract a spin-adapted relaxed response with all integral derivatives."""
    xp = array_module(r.ground)
    integrals = _cpu_integrals if xp is np else _gpu_integrals
    with _origin(td._scf.mol):
        grad = integrals(td, r.ground, r.difference, r.plus, r.minus, r.weighted, r.exchange)
    grid = np.zeros_like(grad)
    if r.kind:
        xc, move = _td_grid.gradient(td._scf, r.kind, r.ground, r.difference,
                                    .5*(r.plus+r.plus.T), xp, block_size, grid_response, td.singlet)
        grid = host(move)
        grad += host(xc) + grid
    if not np.isfinite(grad).all():
        raise RuntimeError('nonfinite TD gradient')
    return grad, grid


def kernel(td, state=1, **kwargs):
    """Return the total triplet gradient in hartree/bohr, shape (natm, 3)."""
    return analyze(td, state, **kwargs)['gradient']
