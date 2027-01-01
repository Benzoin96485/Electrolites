"""Explicit uniform-field curvatures in a moving Dirac basis.

The tensors here are traces over the initial Kramers pair. First-order
orbital relaxation and normalization in the field-dependent metric are
contracted separately in spinor_magnetism.
"""
import numpy as np

from . import spinor_doublet as sd
from ._magnetic_ecp import _raised
from ._population import host
from ._spinor_second import _basis


def _project(mol, raw):
    """Put the large and differentiated spatial functions on one molecule."""
    n = mol.nao
    aux, t = _basis(mol)
    aux._bas = np.vstack((mol._bas, aux._bas))
    nc, n0 = mol.nao_nr(cart=True), aux.nao
    c = np.eye(n) if mol.cart else mol.cart2sph_coeff()
    coeff = raw.reshape(2, 2, n, -1)
    # Include the nuclear Gaussians only once, including for point nuclei.
    spatial = np.zeros((2, n0, 2, raw.shape[1]), dtype=complex)
    spatial[:, :nc] = np.einsum('pi,asik->apsk', c, coeff, optimize=True)
    momentum = np.zeros_like(spatial)
    d = np.einsum('xip,asik->axpsk', t, coeff, optimize=True)
    momentum[:, nc:] = np.einsum('xts,axpsk->aptk', -1j*sd._SIGMA, d, optimize=True)
    return aux, spatial, momentum


def _maps(aux, origin):
    """Local-coordinate products for phase and kinetic derivatives."""
    nr = np.diff(aux.ao_loc_nr())
    centers = np.repeat(aux.atom_coords()[aux._bas[:, 0]], nr, axis=0)
    powers, ids, norm = _raised(aux)
    ids = {k: (idx, norm[len(k)][:, None, None]) for k, idx in ids.items()}
    # omega[i,j] is the coefficient of x_j in the London phase
    # derivative about B_i. Here x is local to the original AO shell.
    omega = np.zeros((3, 3, aux.nao, 1, 1), dtype=complex)
    if origin is None:
        for j, e in enumerate(np.eye(3)):
            omega[:, j, :, 0, 0] = -.5j*np.cross(centers, e).T
    return powers, ids, centers, omega


def _field(scalar, centers, origin):
    """sigma . (e_i x (r-R))/2 in constant and linear local terms."""
    linear = np.zeros((3, 3, *scalar.shape), dtype=complex)
    constant = np.zeros((3, *scalar.shape), dtype=complex)
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        linear[i, j] = .5*sd._SIGMA[k] @ scalar
        linear[i, k] = -.5*sd._SIGMA[j] @ scalar
    if origin is not None:
        constant = np.einsum('ixpsa,px->ipsa', linear, centers-origin)
    return constant, linear


def _expand(xp, maps, n1, f, magnetic=None, *, second=True):
    """Value, first derivatives and second derivatives on raised AOs."""
    aux, ids, centers, omega = maps
    n = len(f)
    d = np.zeros((3, n1, 2, f.shape[-1]), dtype=complex)
    linear = omega*f
    if magnetic is not None:
        d[:, :n] = magnetic[0]
        linear += magnetic[1]
    for a in range(3):
        idx, norm = ids[(a,)]
        # x*p_y and y*p_x raise to the same Cartesian xy function.
        d[:, idx] += norm*linear[:, a]
    dd = None
    if second and omega.any():
        dd = np.zeros((3, 3, aux.nao, 2, f.shape[-1]), dtype=complex)
        # The magnetic potential is linear in B. The second derivative
        # is the phase square plus two phase-potential cross terms.
        for a in range(3):
            for b in range(3):
                idx, norm = ids[tuple(sorted((a, b)))]
                v = omega[:, None, a]*linear[None, :, b]
                if magnetic is not None:
                    v += omega[None, :, a]*magnetic[1][:, None, b]
                dd[:, :, idx] += norm*v

    def flat(a):
        return xp.asarray(a.reshape(*a.shape[:-2], -1))

    return flat(f), flat(d), None if dd is None else flat(dd)


def _second(xp, a, matrix, b):
    """Trace of the full second derivative of a(B)^dagger M b(B)."""
    x, dx, ddx = a
    y, dy, ddy = b
    cross = xp.einsum('ipq,jpq->ij', dx.conj(), matrix[:dx.shape[1]] @ dy)
    ans = cross+cross.T
    if ddx is not None:
        ans += xp.einsum('abpq,pq->ab', ddx.conj(), matrix[:, :len(y)] @ y)
    if ddy is not None:
        ans += xp.einsum('pq,abpq->ab', (matrix[:, :len(x)] @ x).conj(), ddy)
    return ans


def _mixed(xp, aux, nbase, large, small, atoms, zeta, c):
    """B derivative of the expectation of the nuclear dipole vertex."""
    l0, dl, _ = large
    s0, ds, _ = small
    n, width = l0.shape
    l0 = l0.reshape(n, 2, -1)
    s0 = s0.reshape(n, 2, -1)
    sigma = xp.asarray(sd._SIGMA)
    ans = xp.empty((len(atoms), 3, 3), dtype=xp.float64)
    for p, (atom, exponent) in enumerate(zip(atoms, zeta, strict=True)):
        with aux.with_rinv_origin(aux.atom_coord(atom)), aux.with_rinv_zeta(exponent):
            # F=-grad G, integrated by parts on the two basis functions.
            f = aux.intor('int1e_iprinv_cart', shls_slice=(0, 2*nbase, 0, nbase))
            f += aux.intor('int1e_iprinv_cart',
                           shls_slice=(0, nbase, 0, 2*nbase)).swapaxes(1, 2)
        field = xp.asarray(f)
        for i in range(3):
            j, k = (i+1) % 3, (i+2) % 3

            def vertex(t):
                return (field[j] @ (sigma[k] @ t).reshape(n, width)
                        - field[k] @ (sigma[j] @ t).reshape(n, width))

            left = xp.einsum('ipq,pq->i', dl.conj(), vertex(s0))
            right = xp.einsum('ipq,pq->i', ds.conj(), vertex(l0))
            # Two conjugate blocks times the mean Kramers population 1/2.
            ans[p, :, i] = (left+right).real/c
    return ans


def explicit(sys, mol, epsilon, raw, origin, balance, atoms, zeta):
    """Pair-averaged matrix derivatives before normalization or relaxation."""
    xp, c = sys.xp, sys.c
    # libcint ANG_MAX is 15. A differentiated Gaussian and two
    # powers from the London phase raise the angular momentum by three.
    if mol._bas[:, 1].max()+3 > 15:
        raise NotImplementedError('angular momentum too high for a moving magnetic basis')
    aux, spatial, momentum = _project(mol, host(raw))
    maps = _maps(aux, origin)
    raised = maps[0]
    n1 = int(raised.ao_loc_nr()[2*aux.nbas])
    last = raised.nbas if maps[-1].any() else 2*aux.nbas
    n2 = int(raised.ao_loc_nr()[last])
    need = 8*(5*n2*n1+9*n1*aux.nao)+16*240*n2
    if need > sys.max_memory*1.e6:
        raise MemoryError(f'moving magnetic integrals need {need/1.e6:.2f} MB')
    large = _expand(xp, maps, n1, spatial[0])
    kinetic = _expand(xp, maps, n1, momentum[0], _field(spatial[0], maps[2], origin))
    term = _field(spatial[1], maps[2], origin) if balance == 'rmb' else None
    small = _expand(xp, maps, n1, momentum[1], term)
    shells = (0, last, 0, 2*aux.nbas)
    overlap = xp.asarray(raised.intor('int1e_ovlp_cart', shls_slice=shells))
    v = xp.asarray(raised.intor('int1e_nuc_cart', shls_slice=shells))-epsilon*overlap
    result = _second(xp, large, v, large).real*.5
    result += _second(xp, kinetic, overlap, small).real*c
    result += _second(xp, small, v-2*c*c*overlap, small).real*.5
    del v, overlap
    return result, _mixed(xp, raised, aux.nbas, large, small, atoms, zeta, c)
