"""Nuclear derivatives of the one-electron DKH magnetic AO matrices."""
import numpy as np

from ._nuclear_response import _origin
from ._scalar_property_grad import _integral_blocks, _sylvester
from .magnetic_pc import _adj
from .scalar_rel import _Dual, _dkh_factors, _momentum


def _field(mol, atom, zeta, shifts):
    """Differentiate F_ab = <a|G|b> + <i|G|ab> with the probe moving.

    In coordinates relative to the probe each AO picks up a spatial
    derivative weighted by (probe displacement - AO displacement).
    The second term puts both spatial derivatives on the ket.
    """
    shape = (3, 3, 3, mol.nao, mol.nao)
    with mol.with_rinv_origin(mol.atom_coord(atom)), mol.with_rinv_zeta(zeta):
        v = mol.intor('int1e_ipiprinvip', comp=27).reshape(shape)
        cross = np.einsum('pic,cabij->pabij', shifts, v)
        df = cross + _adj(cross.swapaxes(1, 2))  # <ca|b>, <a|cb>
        df += _adj(np.einsum('pjc,abcij->pabij', shifts, v))  # <c|ab>
        del v, cross
        t = mol.intor('int1e_ipipiprinv', comp=27).reshape(shape)
        df += _adj(np.einsum('pic,cabij->pabij', shifts, t))  # <i|cab>
    trace = np.einsum('paaij->pij', df)
    for a in range(3):
        df[:, a, a] -= trace
    return df


def _soc(mol, axes, motion):
    """Derivative of int1e_pnucxp, with the charge shape at each site."""
    n = mol.nao
    left = np.zeros((len(axes), 3, n, n))
    for atom, charge in enumerate(mol.atom_charges()):
        shifts = axes[:, atom, None] - motion
        if not charge or not shifts.any():
            continue
        with mol.with_rinv_at_nucleus(atom):
            v = mol.intor('int1e_ipiprinvip', comp=27).reshape(3, 3, 3, n, n)
        # Differentiate the bra in -Z <grad i|G| x grad j>. The ket
        # contribution is its negative transpose, also for a finite charge.
        for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
            left[:, k] -= charge * np.einsum('pic,cij->pij', shifts, v[:, a, b] - v[:, b, a])
        del v
    return left - _adj(left)


def _dagger(m):
    # _Dual.T is for a scalar zero-order matrix. Here both the value
    # and its derivative may have Cartesian axes and imaginary entries.
    return _Dual(_adj(m.x), _adj(m.d))


def _block(model, tr, integrals, f, df, z, dz):
    """Differentiate fpFW in a fixed orthonormal gauge, without eigenvector gaps."""
    xp, c = tr.xp, tr.c
    b, back = model.b, model.back
    # Two Cartesian axes after the direction index. Singleton dimensions
    # allow the SOC and NOC odd blocks to form their Cartesian product.
    s, t, v, w = ((b.T @ xp.asarray(m) @ b)[:, None, None] for m in integrals)

    def connection(m):
        return .5 * (s @ m + m @ s)

    def transform(m, dm):
        x = b.T @ m @ b
        return _Dual(x, b.T @ dm @ b - connection(x))

    def ao(h):
        return back.T @ (h.d + connection(h.x)) @ back

    tau = t - connection(xp.diag(tr.t))
    e, _, energy, a, beta = _dkh_factors(xp, tr.t, tau, c)
    ws = transform(z[:, None], dz[:, :, None]) * 2j
    soc = beta @ ws @ beta
    if model.order == 2:
        p, pinv = _momentum(xp, tr.t, tau)
        gap = e[:, None] + e
        pb = p @ beta

        def rotate(o):
            # E Y + Y E = O, including both occurrences of dE in dY.
            return o, _sylvester(energy, energy, o, lambda x: x / gap)

        def pair(u, v):
            first, y1 = u
            second, y2 = v
            h = y1 @ _dagger(second) + y2 @ _dagger(first)
            return (h + _dagger(h)) * .5

        v = _Dual(tr.v, v - connection(tr.v))
        w = _Dual(tr.w, w - connection(tr.w))
        ov = rotate(beta @ w @ pinv @ a - a @ v @ pb)
        os = rotate(beta @ ws @ pinv @ a)
        soc = soc + pair(ov, os)

    def magnetic(m):
        h = (a @ m @ beta) * (2*c)
        h = h + _dagger(h)
        if model.order == 1:
            return ao(h), None
        ls = (m @ pinv) * (2*c)
        odd = rotate(a @ ls @ a - pb @ _dagger(ls) @ pb)
        return ao(h + pair(ov, odd)), odd

    spin = magnetic(transform(f, df))[0]
    # _noc takes the cross product over the leading two axes.
    dn = model._noc(xp.moveaxis(df, 0, 2)).swapaxes(0, 1)
    noc, on = magnetic(transform(model._noc(f)[None], dn[:, None]))
    mixed = (ao(pair(os, on)).real if model.order == 2 else xp.zeros_like(spin))
    return dict(soc=ao(soc)[:, :, 0], noc=noc[:, 0], spin=spin, mixed=mixed)


def operator_derivatives(model, atom, magnetization, axes):
    """Derivatives of _Model.terms on its backend, with a leading direction axis."""
    mol, xp = model.mol, model.xp
    tr = model.helper._build()[2]
    if model.helper.one_centre:
        tr = tr[0][1]  # only the single-atom case passes _picture_order
    if not tr.full:
        raise ValueError('property derivatives require an independent uncontracted basis')
    f, _, zeta = model._field(atom, magnetization, None)
    z = xp.asarray(mol.intor_asymmetric('int1e_pnucxp', 3))
    axes = np.asarray(axes, dtype=float)
    centers = np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:]).ravel())
    blocks = []
    with _origin(mol), mol.with_rinv_zeta(0.):
        for sl, integrals in _integral_blocks(mol, axes):
            motion = axes[sl, centers]
            df = _field(mol, atom, zeta, axes[sl, atom, None] - motion)
            dz = _soc(mol, axes[sl], motion)
            blocks.append(_block(model, tr, integrals, f, xp.asarray(df), z, xp.asarray(dz)))
    if len(blocks) == 1:
        return blocks[0]
    return {key: xp.concatenate([b[key] for b in blocks]) for key in blocks[0]}
