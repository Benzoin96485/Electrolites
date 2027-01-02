"""Spin-conserving UHF/UKS TDA and full-response gradients in LR-C-PCM."""
from numbers import Integral, Real

import numpy as np

from . import _td_grid, _td_response, _utd_response, excited_population
from ._nuclear_response import _origin
from ._population import array_module, host

__all__ = ['analyze', 'kernel']


def _cpu_integrals(mf, ground, diff, plus, minus, w, exchange):
    mol = mf.mol
    g = mf.nuc_grad_method()
    core, s1 = g.hcore_generator(mol), g.get_ovlp(mol)
    total = (ground+diff).sum(axis=0)
    d, r, p = (density.sum(axis=0) for density in (ground, diff, plus))
    j0, jr, jp = g.get_j(mol, np.stack((d, r, p)))
    bra = j0*total + jr*d + .5*jp*p - s1*w
    # Exchange is spin diagonal, including the antisymmetric X-Y part.
    dm = np.stack((ground, diff, plus, minus))
    for coeff, omega in exchange:
        k = g.get_k(mol, dm.reshape(-1, mol.nao, mol.nao), omega=omega or None)
        k0, kr, kp, km = k.reshape(4, 2, 3, mol.nao, mol.nao)
        bra -= coeff*(k0*(ground+diff)[:, None] + kr*ground[:, None]
                      + .5*(kp*plus[:, None] + km*minus[:, None])).sum(axis=0)
    grad = g.grad_nuc()
    for a, (i, j) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        grad[a] += np.einsum('xij,ij->x', core(a), total) + 2*bra[:, i:j].sum(axis=(1, 2))
    return grad


def _gpu_integrals(td, ground, diff, plus, minus, w, exchange):
    import cupy as cp
    from gpu4pyscf.grad import rhf
    from gpu4pyscf.df import int3c2e

    mf = td._scf
    mol = mf.mol
    g = mf.nuc_grad_method()
    total = (ground+diff).sum(axis=0)
    grad = g.grad_nuc()
    grad += rhf.contract_h1e_dm(mol, cp.asarray(g.get_hcore(mol)), total, hermi=1)
    grad += host(int3c2e.get_dh1e(mol, total))
    grad -= rhf.contract_h1e_dm(mol, cp.asarray(g.get_ovlp(mol)), w, hermi=1)
    jk = td.Gradients().get_veff
    terms = {omega: coeff for coeff, omega in exchange}
    for omega in sorted(set(terms) | {0.}):
        args = dict(j_factor=float(not omega), k_factor=terms.get(omega, 0.), omega=omega)
        # Subtract the spurious quadratic difference-density energy.
        value = jk(mol, ground+diff, hermi=1, **args)-jk(mol, diff, hermi=1, **args)
        value += .5*jk(mol, plus, hermi=1, **args)
        if args['k_factor']:
            value -= .5*jk(mol, minus, hermi=2, **args)
        # gpu4pyscf.grad.tduhf.get_veff returns half the JK derivative.
        grad += 2*host(value)
    return grad


def analyze(td, state=1, *, grid_response=True, block_size=512, tol=1.e-10,
            max_cycle=80, root_tol=1.e-6):
    """Differentiate the total solvated state energy, indexed from one.

    The returned gradient is in Eh/bohr. The relaxed density and its change
    from the SCF state are alpha and beta AO matrices on the input device.
    grid_response=False holds only the KS quadrature fixed. The surface
    remains attached to the nuclei. See docs/M3_UTD_CPCM.md for scope.
    """
    if getattr(td._scf, 'with_solvent', None) is None:
        raise NotImplementedError('supply an unrestricted LR-C-PCM reference')
    return _analyze(td, state, grid_response=grid_response, block_size=block_size, tol=tol,
                    max_cycle=max_cycle, root_tol=root_tol)


def _analyze(td, state, *, grid_response=True, block_size=512, tol=1.e-10,
             max_cycle=80, root_tol=1.e-6, selection=None, max_memory=None):
    """First-order iterative reference, including the vacuum limit."""
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    if (any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1
            for i in (block_size, max_cycle))
            or any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0
                   for x in (tol, root_tol))):
        raise ValueError('use positive integer counts and positive finite tolerances')
    fixed, c, occ, keep, amps, tda = excited_population._fixed(td, state)
    if len(c) != 2:
        raise NotImplementedError('use spin-conserving unrestricted TDA or TD')
    bare, solvent, work = _utd_response.prepare(
        td, c, occ, tda, block_size=block_size, max_cycle=max_cycle, derivatives=True,
        max_memory=max_memory)
    windows, info = None, {}
    if selection is not None:
        from . import _utd_population_window
        active, info, gap_tol, canonical_tol = selection
        windows = _utd_population_window.rotations(bare._scf, solvent, active, info,
                                                   gap_tol, canonical_tol)
    z, residual, err, w = _utd_response.correction(
        bare, state, c, occ, keep, amps, tda, fixed, solvent=solvent, derivatives=True,
        block_size=block_size, tol=tol, max_cycle=max_cycle, root_tol=root_tol, windows=windows)
    if windows is not None:
        _utd_population_window.describe(info, windows)
    ground = fixed['ground']
    diff = fixed['difference']+z
    t = fixed['transition']
    grad, grid = _contract(bare, ground, diff, t, w, block_size, grid_response)
    # Field.first uses the restricted normalization convention for its
    # third row. The unrestricted total transition is sum_s sym(T_s).
    details = None
    if solvent is not None:
        parts = solvent.first(ground.sum(axis=0), diff.sum(axis=0), t.sum(axis=0)/np.sqrt(2.),
                              components=True, split=True)
        grad += parts['gradient']
        details = {**solvent.details(td), **parts}
    if not np.isfinite(grad).all():
        raise RuntimeError('nonfinite unrestricted LR-C-PCM gradient')
    excitation = float(td.e[state-1])
    return dict(gradient=grad, grid_gradient=grid, density=ground+diff, difference=diff,
                orbital_response=z, orbital_residual=residual, root_residual=err,
                state=int(state), tda=tda, backend=fixed['backend'], excitation=excitation,
                energy=float(td._scf.e_tot)+excitation, workspace_mb=work,
                cpcm=details, **info)


def _contract(bare, ground, diff, t, w, block_size, grid_response):
    """Explicit electronic, nuclear and quadrature terms before external fields."""
    plus, minus = t+t.swapaxes(1, 2), t.swapaxes(1, 2)-t
    mf = bare._scf
    xp = array_module(ground)
    kind, exchange = _td_response._functional(mf)
    with _origin(mf.mol):
        if xp is np:
            grad = _cpu_integrals(mf, ground, diff, plus, minus, w, exchange)
        else:
            grad = _gpu_integrals(bare, ground, diff, plus, minus, w, exchange)
    grid = np.zeros_like(grad)
    if kind:
        xc, move = _td_grid.gradient(mf, kind, ground, diff, .5*plus, xp, block_size, grid_response, None)
        grid = host(move)
        grad += host(xc)+grid
    return grad, grid


def kernel(td, state=1, **kwargs):
    """Return the total state gradient in Eh/bohr, shape (natm, 3)."""
    return analyze(td, state, **kwargs)['gradient']
