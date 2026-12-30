"""Analytic derivatives of ctLDA, ctPBE and ctPBE0 after restricted CASSCF.

The target is one isolated state, including when the orbitals minimize
a fixed-weight average. Orbital, CI and atom-centered grid responses
are all included. See docs/M4_CT_MCPDFT_GRADIENTS.md for input-state
energies and docs/M4_CI_CT_MCPDFT.md for full-space CI-ct response.
"""
from dataclasses import dataclass, field
from math import comb
from numbers import Integral
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo
from pyscf.fci import direct_spin1, direct_uhf
from pyscf.mcscf import addons

from electrolites import ct_mcpdft, dcdcas_grad as casscf
from electrolites._ct_grid import Grid, pair_factor
from electrolites._population import host
from electrolites.dcdcas import _Active
from electrolites.dcdcas_grad import _eri_sym, _field, _jk, _maxabs, _pair, _sym

__all__ = ['response', 'gradient', 'ci_response', 'ci_gradient', 'Response']


def _project(mc, state, block, tol, gap_tol, *, ensemble=False):
    """Match the input density projector and follow the actual target CI vector.

    A fixed-weight average can include degenerate spectators. Reject a
    rotation across different weights and any degenerate selected root.
    """
    if isinstance(mc.fcisolver, addons.StateAverageMixFCISolver):
        raise ValueError('mixed CASSCF solvers are not supported')
    states = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    nr = len(states)
    limit = len(block.e_cas) if ensemble else nr
    if not isinstance(state, Integral) or isinstance(state, bool) or not 0 <= state < limit:
        if ensemble:
            raise ValueError('state must index a CI-ct root in the selected spin block')
        raise ValueError('state must index a computed CASSCF state')
    weights = np.asarray(getattr(mc.fcisolver, 'weights', [1.]), dtype=float)
    roots = block.ci_cas
    ns = roots.shape[1]
    if (weights.shape != (nr,) or nr > ns or np.any(weights < 0.)
            or not abs(weights.sum() - 1.) < 1.e-11):
        raise ValueError('invalid weights for one spin block')
    ci = np.column_stack([np.ravel(v) for v in states])
    if (np.iscomplexobj(ci) or len(ci) != len(roots)
            or not _maxabs(ci.T @ ci - np.eye(nr)) < 1.e-8):
        raise ValueError('expected normalized orthogonal real CAS vectors')
    overlap = roots.T @ ci
    i, gap = None, np.inf
    if not ensemble:
        i = int(abs(overlap[:, state]).argmax())
        gap = np.min(abs(np.delete(block.e_cas, i) - block.e_cas[i]), initial=np.inf)
        if not gap > gap_tol:
            raise ValueError('non-isolated target CAS state')
    weighted = (overlap**2) @ weights
    p = np.zeros(ns)
    p[np.argsort(weighted)] = np.sort(np.pad(weights, (0, ns - nr)))
    err = _maxabs((ci * weights) @ ci.T - (roots * p) @ roots.T)
    if not ensemble:
        err = max(err, _maxabs(ci[:, state] - np.sign(overlap[i, state])*roots[:, i]))
    if not err <= tol:
        raise ValueError('CASSCF states do not match a stationary projector at S=M_S')
    return i, p, float(gap), err


def _ci_response(one, two, ref, block, target, ci, potential, interaction, exchange):
    """Pull the selected-state density dependence back to bare CAS integrals.

    This is the derivative of one root, even between two equally weighted
    roots. The projector derivative of the orbital objective is separate.
    """
    n, ne = ref.a.stop - ref.a.start, block.nelec
    if len(block.e_cas) == 1:
        return 0.
    op = direct_spin1.absorb_h1e(host(_sym(potential)), host(_eri_sym(interaction)),
                                 n, ne, .5)
    source = direct_spin1.contract_2e(op, ci, n, ne)
    if exchange is not None:
        source += direct_uhf.contract_1e(host(exchange), ci, n, ne)
    # Differentiating the spin-free CAS Hamiltonian only mixes states of
    # the target spin. Project the spin-dependent exchange source as well.
    other = np.arange(len(block.e_cas)) != target
    vec = block.ci_cas[:, other]
    delta = block.e_cas[target] - block.e_cas[other]
    z = vec @ ((vec.T @ source.ravel()) / delta)
    d, t = direct_spin1.trans_rdm12(z.reshape(ci.shape), ci, n, ne)
    xp, a = ref.xp, ref.a
    x = xp.zeros_like(one)
    x[a, a] = xp.asarray(2*_sym(d))
    one += x
    two[a, a, a, a] += xp.asarray(_eri_sym(t))
    two += _eri_sym(_pair(x, ref.dc))
    return float(np.linalg.norm(z))


def _target(ref, block, target, ci, grid, dm, dm2, spins, hyb, hybrid, enuc, info):
    """Energy and the integral response after eliminating the target CI."""
    g, h, a, dc = ref.g, ref.h, ref.a, ref.dc
    wf = hyb if hybrid == 'mcscf' else 0.
    alpha = 1. - wf
    direct = .5 * dm[:, :, None, None] * dm
    classical = enuc + float((dm*h).sum() + (direct*g).sum())
    wave = _pair(dm - .5*dc, dc)
    wave[a, a, a, a] += .5*dm2
    wave = _eri_sym(wave)
    e_wf = enuc + float((dm*h).sum() + (wave*g).sum())
    ex, ec, ne, ncplx = host(grid.totals)
    energy = alpha*classical + wf*e_wf + grid.sx*ex + grid.sc*ec
    one = dm.copy()
    two = alpha*direct + wf*wave
    coulomb = (g.reshape(dm.size, -1) @ dm.ravel()).reshape(dm.shape)
    potential = alpha * (h + coulomb)[a, a] + grid.u
    exchange = None
    if hyb and hybrid != 'mcscf':
        d = spins if hybrid == 'exchange' else ref.xp.stack([dm*.5, dm*.5])
        pair = -.5 * sum(s[:, None, :, None] * s[None, :, None] for s in d)
        exact = float((pair*g).sum())
        info['e_x_exact'] = exact
        two += hyb * pair
        energy += hyb * exact
        # d E_x^HF / dD_s = -K[D_s].
        n = len(dm)
        k = g.transpose(0, 2, 1, 3).reshape(n*n, -1) @ d.reshape(2, -1).T
        exchange = -hyb * k.T.reshape(2, n, n)[:, a, a]
    info.update(e_classical=classical, e_mcscf=e_wf, e_x=float(ex), e_c=float(ec),
                electrons=float(ne), fraction_complex=float(ncplx/ne))
    two = _eri_sym(two)
    info['ci_z_norm'] = _ci_response(one, two, ref, block, target, ci,
                                     potential, grid.w, exchange)
    return float(energy), one, two


@dataclass
class Response(casscf.Response):
    """Relaxed MO derivatives and explicit quadrature terms.

    The direct grid derivative is split into AO center motion at fixed
    points, point displacement and partition weight derivatives. It is
    additional to one, two and overlap and included in gradient().
    """
    grid_basis: object = field(repr=False)
    grid_motion: object = field(repr=False)
    grid_weight: object = field(repr=False)
    ci_vector: np.ndarray | None = field(default=None, repr=False, kw_only=True)
    ci_energies: np.ndarray | None = field(default=None, repr=False, kw_only=True)

    def gradient(self, atmlst=None):
        """Total nuclear energy derivative in Eh/bohr in the given atom order."""
        atoms = casscf._atoms(self.mol, atmlst)
        extra = self.grid_basis + self.grid_motion + self.grid_weight
        return super().gradient(atoms) + host(extra)[list(atoms)]


def _check_space(mc, max_det, block_size, density_fit=None, linear=False):
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    n, a = mc.mol.nao, mc.ncas
    d = comb(a, mc.nelecas[0]) * comb(a, mc.nelecas[1])
    if d > max_det:
        raise ValueError(f'CAS sector has {d} determinants, more than max_det')
    nr = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
    fixed = 14*n**4 + 12*d**2 + nr*d*(2*a**4 + 2*n*n)
    estimate = 8.e-6 * (fixed + block_size*(40*n + 8*a*a + 128))
    if linear:
        # Two grid passes, local Hessian actions and a second eigensystem.
        estimate += 8.e-6 * (6*d*d + 3*n**4 + block_size*(24*n + 12*a*a + 640))
    if density_fit is not None:
        from ._dcdcas_df import extra_mb
        estimate += extra_mb(mc)
    if estimate > mc.max_memory:
        raise MemoryError(f'ct-MC-PDFT gradient estimate {estimate:.1f} MB exceeds max_memory')
    return estimate


def response(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf', *,
             device='cpu', max_det=400, block_size=8192, gap_tol=1.e-6,
             stationarity_tol=1.e-6, curvature_tol=1.e-8, density_fit=None):
    """Relaxed derivative of a ct-MC-PDFT energy after restricted CASSCF.

    The input state index follows mc.ci. The target must be isolated
    within spin S=M_S. Grids use the PySCF atom-centered configuration
    (default level 4). ctPBE0 uses the same hybrid conventions as
    ct_mcpdft.energy. A CUDA request uses GPU4PySCF and CuPy.

    Supply density_fit=mc.with_df for the same density fit in the
    stationary equations and the target, including metric response.
    """
    return _response(mc, functional, state, grids, hybrid, device, max_det, block_size,
                     gap_tol, stationarity_tol, curvature_tol, density_fit, linear=False)


def ci_response(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf', *,
                device='cpu', max_det=400, block_size=8192, gap_tol=1.e-6,
                stationarity_tol=1.e-6, curvature_tol=1.e-8, density_fit=None):
    """Relaxed response of a full-space linearized CI-ct state.

    state indexes the isolated eigenvalue in the S=M_S block of the
    effective Hamiltonian, which is built from the stationary CASSCF
    average. The result includes ci_vector and the full ci_energies.
    The implicit response uses on-top Hessian-vector products.
    """
    return _response(mc, functional, state, grids, hybrid, device, max_det, block_size,
                     gap_tol, stationarity_tol, curvature_tol, density_fit, linear=True)


def _response(mc, functional, state, grids, hybrid, device, max_det, block_size,
              gap_tol, stationarity_tol, curvature_tol, density_fit, *, linear):
    xp = casscf._check(mc, device, 0, 0, max_det, gap_tol, stationarity_tol, curvature_tol,
                       density_fit)
    cplx, xc, hyb = ct_mcpdft._checked(mc, functional, hybrid)
    if not cplx:
        raise NotImplementedError('the analytic derivative requires ctLDA, ctPBE or ctPBE0')
    if linear and hyb and hybrid == 'exchange':
        raise ValueError("the linearized hybrid is spin free: 'mcscf' or 'spinfree'")
    if linear and isinstance(mc.fcisolver, addons.StateSpecificFCISolver):
        raise ValueError('CI-ct needs a ground state or fixed-weight CASSCF average')
    estimate = _check_space(mc, max_det, block_size, density_fit, linear)
    mol, c, ne = mc.mol, mc.mo_coeff.copy(), tuple(mc.nelecas)
    n, nc, na = len(c), mc.ncore, mc.ncas
    a = slice(nc, nc+na)
    h = xp.asarray(c.T @ mc.get_hcore() @ c)
    info = {}
    if density_fit is None:
        fit = None
        g = xp.asarray(ao2mo.kernel(mol, c, compact=False, max_memory=mc.max_memory)
                       .reshape((n,)*4))
    else:
        from ._dcdcas_df import Fit
        fit = Fit(xp, density_fit, c, info)
        g = fit.g
    dc = xp.zeros_like(h)
    dc[:nc, :nc] = 2 * xp.eye(nc)
    fc = h + _jk(g, dc)
    active = _Active(np.ascontiguousarray(host(fc[a, a])),
                     np.ascontiguousarray(host(g[a, a, a, a])))
    e, roots = active.spin_states(ne)
    block = SimpleNamespace(nelec=ne, e_cas=e, ci_cas=roots)
    target, weights, gap, ci_err = _project(mc, state, block, stationarity_tol, gap_tol,
                                           ensemble=linear)
    ecore = mol.energy_nuc() + .5*float((dc*(h + fc)).sum())
    energy_err = abs(ecore + weights @ e - float(mc.e_tot))
    if not energy_err < 1.e-8:
        raise ValueError('integrals and CAS weights do not reproduce the CASSCF energy')
    ref = casscf._Stationary(xp, h, g, fc, dc, block, weights, nc, na, gap_tol)
    if not ref.residual <= stationarity_tol:
        raise ValueError(f'CASSCF orbitals are not stationary (residual {ref.residual:.3g})')
    info.update(device=device, state=int(state), reference_energy_error=float(energy_err),
                estimated_memory_mb=estimate, stationarity=ref.residual, ci_residual=ci_err)
    vector, levels = None, None
    if linear:
        from ._ci_ct import target as linearized_target
        energy, one, two, grid, vector, levels = linearized_target(
            ref, block, weights, active, mc, c, state, grids, xc, hyb, hybrid,
            block_size, gap_tol, info)
    else:
        ci = np.ascontiguousarray(roots[:, target].reshape(comb(na, ne[0]), comb(na, ne[1])))
        dm1s = direct_spin1.make_rdm1s(ci, na, ne)
        dm2 = xp.asarray(direct_spin1.make_rdm12(ci, na, ne)[1])
        spins = xp.stack([dc*.5, dc*.5])
        spins[:, a, a] = xp.asarray(np.stack(dm1s))
        dm = spins.sum(axis=0)
        sx = 1.-hyb
        sc = sx if hybrid == 'mcscf' else 1.
        grid = Grid(mol, grids, xp.asarray(c), nc, dm[:a.stop, :a.stop],
                    pair_factor(active.ladder, ne, ci), xc, sx, sc, block_size)
        info.update(cas_root=target, cas_gap=gap)
        energy, one, two = _target(ref, block, target, ci, grid, dm, dm2, spins, hyb, hybrid,
                                   mol.energy_nuc(), info)
    field0 = _field(h, g, one, two) + grid.field
    ref.solve_orbitals(one, two, field0, curvature_tol, info)
    field = _field(h, g, one, two) + grid.field
    info['rotation_residual'] = _maxabs(field - field.T)
    if not info['rotation_residual'] < 1.e-8 + 10*stationarity_tol*(1 + info['orbital_z_norm']):
        raise RuntimeError('inaccurate relaxed orbital stationarity')
    if not abs(float(one.trace()) - mol.nelectron) < 1.e-8:
        raise RuntimeError('ct-MC-PDFT derivative violates electron conservation')
    fitted = fit.derivative(two, info) if fit is not None else None
    return Response(mol.copy(), c, energy, one, two, -.5*_sym(field), info,
                    grid.basis, grid.moving, grid.weight, _fit=fitted,
                    ci_vector=vector, ci_energies=levels)


def gradient(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf', *,
             atmlst=None, **options):
    """Total nuclear derivative of one ct-MC-PDFT state in Eh/bohr."""
    atoms = casscf._atoms(mc.mol, atmlst)
    return response(mc, functional, state, grids, hybrid, **options).gradient(atoms)


def ci_gradient(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf', *,
                atmlst=None, **options):
    """Analytic nuclear derivative of one full-space linearized CI-ct root."""
    atoms = casscf._atoms(mc.mol, atmlst)
    return ci_response(mc, functional, state, grids, hybrid, **options).gradient(atoms)
