"""Occupied-space density-fitting contractions for a ct-MC-PDFT state."""
import numpy as np

from ._dcdcas_df import check_fit


def _factors(fit, c, xp):
    """Transform stored packed AO factors one auxiliary block at a time."""
    i = xp.arange(len(c))
    high = xp.maximum(i[:, None], i)
    packed = (high*(high+1))//2 + xp.minimum(i[:, None], i)
    for block in fit.loop(blksize=128):
        if block.ndim != 2 or block.shape[1] != len(c)*(len(c)+1)//2 or np.iscomplexobj(block):
            raise ValueError('expected real packed AO factors')
        yield c.T @ xp.asarray(block)[:, packed] @ c


def terms(mc, fit, dm1s, dm2, exchange, gpu):
    """Return classical, wavefunction and optional exchange contributions.

    Use the same auxiliary factors for all three terms. The closed shells
    enter the exact CASSCF energy via core-core and core-active contractions.
    Only the active-active block needs the spin-summed two-body density.
    """
    check_fit(mc, fit)
    if gpu:
        import cupy as xp
    else:
        xp = np
    nc, na = mc.ncore, mc.ncas
    m = nc + na
    if any(np.iscomplexobj(x) for x in (mc.mo_coeff, dm1s, dm2)):
        raise ValueError('the fitted energy requires a real restricted reference')
    c = xp.asarray(mc.mo_coeff[:, :m])
    spin = xp.zeros((2, m, m))
    spin[:, :nc, :nc] = xp.eye(nc)
    spin[:, nc:, nc:] = xp.asarray(dm1s)
    d = spin.sum(axis=0)
    if exchange == 'spinfree':
        spin[:] = d*.5
    active = d[nc:, nc:]
    pair = xp.asarray(dm2).reshape(na*na, na*na)
    base = mc.energy_nuc() + float(((c.T @ xp.asarray(mc.get_hcore()) @ c)*d).sum())
    classical, wave, ex = xp.zeros(3)
    rank = 0
    for b in _factors(fit, c, xp):
        rank += len(b)
        cc, ca, aa = b[:, :nc, :nc], b[:, :nc, nc:], b[:, nc:, nc:]
        core = 2*cc.trace(axis1=1, axis2=2)
        val = (aa * active).sum(axis=(1, 2))
        classical += .5 * ((core + val)**2).sum()
        wave += ((.5*core + val) @ core - (cc*cc).sum() - ((ca @ active)*ca).sum())
        aa = aa.reshape(len(b), na*na)
        wave += .5 * ((aa @ pair)*aa).sum()
        if exchange:
            for ds in spin:
                z = b @ ds
                ex -= .5 * (z * z.swapaxes(1, 2)).sum()
    if not rank or rank != fit.get_naoaux():
        raise ValueError('unexpected auxiliary rank in the stored fitting factors')
    values = base + float(classical), base + float(wave), float(ex)
    if not np.isfinite(values).all():
        raise RuntimeError('nonfinite density-fitted energy')
    return values
