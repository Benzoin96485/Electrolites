"""Field derivatives of scalar semilocal ECPs in a London orbital basis.

Two distinct operators are available. The line integral of the magnetic
vector potential runs through the ECP center (Pickard and Mauri) or from
the bra point to the ket point (Ismail-Beigi, Chang and Louie). Neither
choice reconstructs core orbitals or a spin-orbit operator.
"""
from itertools import combinations_with_replacement

import numpy as np
from pyscf import gto


def check(mol, path):
    if path not in ('center', 'straight'):
        raise ValueError("ecp_path must be 'center' or 'straight'")
    if not len(mol._ecpbas):
        raise ValueError('ecp_path requires a scalar molecular ECP')
    check_scalar(mol)


def check_scalar(mol):
    """Limits shared with nuclear derivatives of the scalar potential."""
    if mol.has_ecp_soc():
        raise NotImplementedError('spin-orbit ECP channels require a spinor treatment')
    if mol._bas[:, gto.ANG_OF].max() > 4 or mol._ecpbas[:, gto.ANG_OF].max() > 5:
        raise NotImplementedError('requires orbital shells through g and ECP channels through h')


def _cartesian(ell):
    return [(x, y, ell-x-y) for x in range(ell, -1, -1) for y in range(ell-x, -1, -1)]


def _raised(mol, max_degree=2):
    """Map products of local coordinates and Cartesian AOs to raised shells.

    Leave all radial contractions unchanged. Only s and p have a common
    angular factor in libcint's Cartesian convention.
    """
    aux = mol.copy()
    aux.cart = True
    aux._bas = np.tile(mol._bas, (max_degree+1, 1))
    aux._bas[:, gto.ANG_OF] += np.repeat(np.arange(max_degree+1), mol.nbas)
    offsets = aux.ao_loc_nr()
    angular = np.ones(aux._bas[:, gto.ANG_OF].max()+1)
    angular[:2] = (1/np.sqrt(4*np.pi), np.sqrt(3/(4*np.pi)))
    index, norm = {}, []
    for degree in range(max_degree+1):
        norm.append(np.empty(offsets[mol.nbas]))
        for powers in combinations_with_replacement(range(3), degree):
            ids = index[powers] = np.empty(offsets[mol.nbas], dtype=int)
            for i in range(mol.nbas):
                ell = mol.bas_angular(i)
                raised = _cartesian(ell+degree)
                monomials = _cartesian(ell)
                lookup = []
                for xyz in monomials:
                    m = list(xyz)
                    for axis in powers:
                        m[axis] += 1
                    lookup.append(raised.index(tuple(m)))
                start = offsets[i+degree*mol.nbas]
                sl = slice(offsets[i], offsets[i+1])
                shifts = len(raised)*np.arange(mol.bas_nctr(i))[:, None]
                ids[sl] = start+(shifts+lookup).ravel()
                norm[degree][sl] = angular[ell]/angular[ell+degree]
    return aux, index, norm


def _phase(origins, center):
    """P in exp(i B.P/2) as powers of r-A and u-B on the bra and ket.

    Center path: (A-C) x r - (B-C) x u, for the ECP centered at C.
    Straight path: A x r - B x u + r x u.
    """
    a = origins
    eye = np.eye(3)
    if center is None:
        cross = np.cross(a[:, None], a)
    else:
        single = np.cross(a, center)
        cross = single[:, None]-single[None, :]
    for axis in range(3):
        terms = [((), (), cross[..., axis])]
        i, j = (axis+1) % 3, (axis+2) % 3
        for k in (i, j):
            if center is None:
                left = np.cross(a[:, None]-a, eye[k])[..., axis]
                right = left
            else:
                x = np.cross(a-center, eye[k])[:, axis]
                left, right = x[:, None], -x[None, :]
            terms.extend([((k,), (), left), ((), (k,), right)])
        if center is None:
            terms.extend([((i,), (j,), 1.), ((j,), (i,), -1.)])
        yield terms


def derivatives(mol, dm, path):
    """Return the imaginary coefficient of V' and the real trace Tr[D V''].

    The density may be a single AO matrix or a stack of AO matrices.
    For a first-order response pass dm=None to skip the curvature and
    the extra set of twice-raised shells. The second result is then None.
    """
    check(mol, path)
    aux, ids, norm = _raised(mol, 1 if dm is None else 2)
    c = None if mol.cart else mol.cart2sph_coeff()
    if c is not None and dm is not None:
        dm = c @ dm @ c.T
    ao = mol.ao_loc_nr(cart=True)
    origins = np.repeat(np.array([mol.bas_coord(i) for i in range(mol.nbas)]),
                        np.diff(ao), axis=0)
    first = np.zeros((3, ao[-1], ao[-1]))
    second = None if dm is None else np.zeros((*dm.shape[:-2], 3, 3))
    atoms = mol._ecpbas[:, gto.ATOM_OF]
    for site in ([None] if path == 'straight' else np.unique(atoms)):
        if site is not None:
            aux._ecpbas = mol._ecpbas[atoms == site]
        value = aux.intor_symmetric('ECPscalar_cart')
        phase = list(_phase(origins, None if site is None else mol.atom_coord(site)))

        def moment(p, q):
            left, right = tuple(sorted(p)), tuple(sorted(q))
            return (value[np.ix_(ids[left], ids[right])]
                    * norm[len(p)][:, None] * norm[len(q)])

        for x, terms in enumerate(phase):
            for p, q, factor in terms:
                first[x] += .5*factor*moment(p, q)
                if dm is None:
                    continue
                density = dm.swapaxes(-1, -2)*factor
                for y in range(x+1):
                    for i, j, coefficient in phase[y]:
                        term = density*coefficient*moment(p+i, q+j)
                        second[..., x, y] -= .25*term.sum(axis=(-2, -1))
    if c is not None:
        first = c.T @ first @ c
    curvature = None if dm is None else second+np.tril(second, -1).swapaxes(-1, -2)
    return .5*(first-first.swapaxes(1, 2)), curvature
