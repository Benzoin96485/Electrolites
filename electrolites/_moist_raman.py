"""Analytic static Raman tensors from two field orders of the SCF equations."""
import numpy as np

from . import _equilibrium_hessian as scf
from . import _moist_field as medium
from . import _polar_response as polar
from . import _td_grid, _td_response
from ._population import array_module, host

# Three axes and three pair sums determine a symmetric field Hessian.
_DIRECTIONS = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                        [1., 1., 0.], [1., 0., 1.], [0., 1., 1.]])


def _regular_surface(surface):
    """Check hard screening and projected branches before the spatial derivative."""
    from . import drop
    from ._pressure_drop import _anchors
    from ._pressure_hessian import _check_spheres, _near_cutoff

    if not isinstance(surface, drop.Surface):
        _check_spheres(surface)
        return
    surface._check_pruning()
    state = surface._state
    branches = state['branches']
    _near_cutoff(branches['area'], state['pruning'].threshold(branches['radius']))
    _, _, active = _anchors(surface._level, surface['ng'], state['pruning'])
    if not np.array_equal(np.union1d(branches['anchor'], state['closed_anchors']), active):
        raise ValueError('missing stationary DROP projection')
    if (np.max(np.linalg.cond(state['kkt'])) > 1.e8 or np.min(state['jac']) < 1.e-7
            or np.min(abs(state['cos'])) < 1.e-8 or np.min(state['margin']) < 1.e-6):
        raise ValueError('singular or grazing DROP projection')
    for group, _, _ in state['shares']:
        if group.shape[1] > 1:
            if 'window' in state['scheme'] and not state['kept'][group].all():
                raise ValueError('a pruned DROP branch affects another composited weight')
            for i in range(group.shape[1]):
                for j in range(i):
                    delta = branches['r'][group[:, i]]-branches['r'][group[:, j]]
                    if np.min(np.linalg.norm(delta, axis=1)) < 2.e-5:
                        raise ValueError('coalescing DROP branches')


def _tensor(directional):
    out = np.empty(directional.shape[1:]+(3, 3))
    for i in range(3):
        out[..., i, i] = directional[i]
    for (i, j), value in zip(((0, 1), (0, 2), (1, 2)), directional[3:]):
        out[..., i, j] = out[..., j, i] = .5*(value-directional[i]-directional[j])
    return out


def _xc_source(mf, kind, dm, first, xp, size):
    """Third XC derivatives contracted with two field perturbations."""
    if kind is None:
        return xp.zeros_like(first)
    if len(dm) == 1:
        # The restricted TD routines use a singlet density per spin.
        k = [_td_grid.source(mf, kind, dm[0], .5*d[0], xp, size, True)[1] for d in first]
        return xp.stack(k)[:, None]
    return xp.stack([_td_grid.unrestricted_kxc(mf, kind, dm, d, xp, size) for d in first])


def _xc_gradient(mf, kind, dm, first, second, xp, size):
    """Derivative of v_xc P'' + P' f_xc P' including grid and AO motion."""
    closed = len(dm) == 1
    ground = dm[0] if closed else dm

    def gradient(x, y):
        delta, transition = (y[0], .5*x[0]) if closed else (y, x)
        terms = _td_grid.gradient(mf, kind, ground, delta, transition, xp, size, True, closed)
        return host(sum(terms))

    base = gradient(xp.zeros_like(dm), xp.zeros_like(dm))
    return np.array([gradient(x, y)-base for x, y in zip(first, second)])


def _solve(mf, response, interface, kind, xp, tol, max_cycle, size, contour=None):
    """Second field densities and energy-weighted densities for the force."""
    fac = response['occ_fac']
    spaces = polar._orbitals(mf, xp)
    co, cv = spaces[:2]
    directions = xp.asarray(_DIRECTIONS)

    def combine(a):
        return xp.einsum('tx,xij->tij', directions, a)

    def transpose(a):
        return a.swapaxes(-1, -2)

    dm = xp.asarray(mf.make_rdm1())
    f = xp.asarray(mf.get_fock())
    if contour is not None:
        # The isodensity driver attaches the kernel to a bare electronic
        # reference. Restore the central medium Fock matrix in P F P.
        f = f+xp.asarray(contour['fock'])
    if response['restricted']:
        dm, f = dm[None], f[None]
    first = xp.stack([combine(d) for d in response['dms']], axis=1)
    f1 = xp.stack([combine(v+response['int_r']) for v in response['v1']], axis=1)
    us = [combine(u) for u in response['us']]

    # The diagonal blocks of P'' are fixed by idempotency. Its occupied-
    # virtual block is the only unknown in the second CPHF solve.
    fixed = []
    for o, v, u in zip(co, cv, us):
        t = v @ u
        fixed.append(2.*fac*(t @ transpose(t)-o @ (transpose(u) @ u) @ o.T))
    fixed = xp.stack(fixed, axis=1)
    kernel = mf.gen_response(hermi=1)
    if response['restricted']:
        f2 = xp.asarray(kernel(fixed[:, 0]))[:, None]
    else:
        f2 = xp.asarray(kernel(fixed.swapaxes(0, 1))).swapaxes(0, 1)
    f2 = f2+_xc_source(mf, kind, dm, first, xp, size)
    if contour is not None:
        f2 += xp.asarray(contour['fock2'])[:, None]
    elif interface is not None or getattr(mf, 'with_pressure', None) is not None:
        f2 += medium.nonlinear(mf, interface, dm.sum(axis=0), first.sum(axis=1))[:, None]
    sources = []
    for i, (o, v, u) in enumerate(zip(co, cv, us)):
        h = f1[:, i]
        rhs = v.T @ f2[:, i] @ o + 2.*((v.T @ h @ v) @ u-u @ (o.T @ h @ o))
        sources.append(rhs.reshape(len(h), -1))
    field2 = polar._channels(mf, xp.hstack(sources), spaces, xp, tol, max_cycle, orbitals=True)
    second = fixed+xp.stack(field2['dms'], axis=1)
    f2 += field2['v1'].swapaxes(0, 1)
    # W = P F P / occupation for each spin channel, at self-consistency.
    left = (second @ f + 2.*first @ f1) @ dm
    w = (left+transpose(left)+2.*first @ f @ first+dm @ f2 @ dm).sum(axis=1)/fac
    return dm, first, second, w, field2['residual']


def _integrals(mf, dm, first, second, weighted, exchange):
    """Contract exact or fitted J/K derivatives, core, field and Pulay terms."""
    mol = mf.mol
    driver = mf.nuc_grad_method()
    if len(mol._ecpbas):
        from pyscf import lib
        from ._scalar_ecp import ScalarECPGrad
        if not isinstance(driver, ScalarECPGrad):
            lib.set_class(driver, (ScalarECPGrad, type(driver)))
    # In RI-J only the Coulomb derivative has an auxiliary contribution.
    exact_k = getattr(mf, 'only_dfj', False) and getattr(mf, 'with_df', None) is not None
    exchange_driver = mf.undo_df().nuc_grad_method() if exact_k else driver
    if hasattr(driver, 'auxbasis_response'):
        driver.auxbasis_response = True
    core = driver.hcore_generator(mol)
    overlap = driver.get_ovlp(mol)
    with mol.with_common_orig((0., 0., 0.)):
        ip = mol.intor('int1e_irp').reshape(3, 3, mol.nao, mol.nao)
    spin = len(dm)
    # The weights act on ordered pairs of (P, P', P''). Exchange is
    # spin diagonal with half weight on a spin-summed closed shell.
    coeff = np.array([[0., 0., 1.], [0., 2., 0.], [1., 0., 0.]])
    cj = np.kron(coeff, np.ones((spin, spin)))
    ck = np.kron(coeff, np.eye(spin))*(spin/2.)
    out = np.zeros((len(first), mol.natm, 3))
    for i, (x, y, w) in enumerate(zip(first, second, weighted)):
        densities = np.concatenate((dm, x, y), axis=0)
        bra = -overlap*w

        def contract(potential, factors):
            bra[:] += np.einsum('ab,axmn,bmn->xmn', factors, potential, densities, optimize=True)
            if hasattr(potential, 'aux'):
                out[i] += np.einsum('ab,abjx->jx', factors, potential.aux)

        contract(driver.get_j(mol, densities), cj)
        for scale, omega in exchange:
            # The response densities can be indefinite. Use the general
            # decomposition for exchange instead of occupied orbitals.
            contract(exchange_driver.get_k(mol, densities, omega=omega or None), -scale*ck)
        for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            out[i, atom] += np.einsum('xmn,mn->x', core(atom), y.sum(axis=0))
            out[i, atom] += 2.*bra[:, lo:hi].sum(axis=(1, 2))
            out[i, atom] -= 4.*np.einsum('a,axmn,mn->x', _DIRECTIONS[i], ip[:, :, :, lo:hi],
                                        x.sum(axis=0)[:, lo:hi])
    return out


def calculate(mf, response, interface, tol, max_cycle, size, *, contour=None, exchange=None):
    """Differentiate the analytic force twice, with all spatial terms."""
    xp = array_module(mf.mo_coeff)
    kind, terms = _td_response._functional(mf)
    if exchange is None:
        exchange = terms
    dm, first, second, weighted, residual = _solve(
        mf, response, interface, kind, xp, tol, max_cycle, size, contour)
    bare = scf.bare(mf)
    if xp is not np:
        bare = bare.to_cpu()
    grad = _integrals(bare, host(dm), host(first), host(second), host(weighted), exchange)
    if kind is not None:
        grad += _xc_gradient(mf, kind, dm, first, second, xp, size)
    densities = dm.sum(axis=0), first.sum(axis=1), second.sum(axis=1)
    result = {}
    if contour is not None:
        grad += contour['gradient2']
        grad += np.einsum('axij,tij->tax', contour['fock1'], host(densities[2]))
    elif getattr(getattr(mf, 'with_solvent', None), 'radii', None) is not None:
        from . import _draco_field
        fixed, radial, jac = _draco_field.gradient(mf.with_solvent, *densities)
        grad += fixed
        contribution = np.einsum('tr,rax->tax', radial, jac)
        result.update(fixed_radii=-_tensor(grad), radius_derivative=-_tensor(radial),
                      radius_jacobian=jac, radius_response=-_tensor(contribution))
        grad += contribution
    elif getattr(mf, 'with_solvent', None) is not None or getattr(mf, 'with_pressure', None) is not None:
        grad += medium.gradient(mf, interface, *densities)
    if not np.isfinite(grad).all():
        raise FloatingPointError('nonfinite static Raman derivative')
    beta = -host(xp.einsum('xij,tij->tx', response['int_r'], second.sum(axis=1)))
    result.update(derivative=-_tensor(grad), hyperpolarizability=_tensor(beta),
                  second_residual=residual)
    return result
