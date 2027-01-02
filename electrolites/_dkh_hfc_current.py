"""Nuclear variation of the spin-current response at fixed AO density."""


def explicit(odd, ao, dao, rho, drho, weighted, dweighted, xp):
    """Return dK[odd] per displacement including AO, grid and weight changes.

    weighted is w_grid * v_tau. The even and odd density matrices are
    fixed in this derivative. Orbital relaxation is included separately.
    """
    tail = rho <= 1.e-12
    safe = xp.where(tail, 1., rho)
    q = xp.where(tail, 0., weighted/safe)
    dq = xp.where(tail, 0., (dweighted-q*drho)/safe)
    n = ao.shape[-1]
    out = xp.empty((len(dao), len(odd), n, n))
    for i, p in enumerate(odd):
        # The current of iP is -sum_ij chi_i P_ij grad chi_j.
        left = ao[0] @ p
        j = -xp.einsum('gi,xgi->xg', left, ao[1:])
        dj = -xp.einsum('dgi,xgi->dxg', dao[:, 0] @ p, ao[1:])
        dj -= xp.einsum('gi,dxgi->dxg', left, dao[:, 1:])
        # Differentiate both AO factors of the antisymmetric operator.
        u = j*q
        du = dj*q + j*dq[:, None]
        t = xp.einsum('xg,xgi->gi', u, ao[1:])
        dt = xp.einsum('dxg,xgi->dgi', du, ao[1:])
        dt += xp.einsum('xg,dxgi->dgi', u, dao[:, 1:])
        half = dt.swapaxes(-1, -2) @ ao[0] + t.T @ dao[:, 0]
        out[:, i] = -.5*(half-half.swapaxes(-1, -2))
    return out
