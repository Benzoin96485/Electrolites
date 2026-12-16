"""Adjoints of rectangular local projections, shared by both spin cases."""


def projection_bars(s, t, seed, need_s=True, need_t=True, need_weight=False):
    """Differentiate S T S^T and optionally pair its value with the seed.

    S, T and the seed may have a leading batch axis. No symmetry of T or
    the seed is assumed. An amplitude-only transpose may pass T=None.
    The scalar pairing uses <Z S, S T>, so the weight derivative never
    needs the full projected block.
    """
    if not (need_s or need_t or need_weight):
        return None, None, None
    q = seed @ s
    if need_s or need_weight:
        u = s @ t
    ds = dt = dw = None
    if need_s:
        ds = q @ t.swapaxes(-2, -1)
        ds += seed.swapaxes(-2, -1) @ u
    if need_t:
        dt = s.swapaxes(-2, -1) @ q
    if need_weight:
        dw = (q*u).sum(axis=(-2, -1))
    return ds, dt, dw
