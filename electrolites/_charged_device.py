"""DF-CCSD charged-state amplitude and orbital response on the GPU."""

from copy import copy

import cupy as cp
import numpy as np
from pyscf.grad.rhf import grad_nuc

from . import _charged_space as space
from . import ccsd_lambda_gpu as lam
from . import dfccsd, dfuccsd, dfuccsd_grad as grad, eom_gpu


def _pad(block, labels, sector):
    """Append the spectator to every matching class of MO index."""
    extra = 'v' if sector == 'IP' else 'o'
    if extra not in labels:
        return block
    shape = tuple(n + int(label == extra) for n, label in zip(block.shape, labels))
    out = cp.zeros(shape, dtype=block.dtype)
    out[tuple(slice(n) for n in block.shape)] = block
    return out


def _insert(a, k):
    """Pad the two leading MO indices of a Fock or DF matrix."""
    m = len(k) + 1
    out = cp.zeros((m, m) + a.shape[2:], dtype=a.dtype)
    out[k[:, None], k] = a
    return out


def _restricted(mc, sector, x, left, k):
    imds = eom_gpu._Imds(mc)
    for name in ('ovvv', 'ovoo', 'ovov', 'oooo', 'oovv'):
        setattr(imds, name, _pad(getattr(imds, name), name, sector))
    imds.ovvo = imds.ovov.transpose(0, 1, 3, 2)
    imds.fock = _insert(imds.fock, k)
    imds.nocc, imds.nvir = x[0].shape
    imds.t1, imds.t2 = x
    # Every IP L2 contains a spectator particle, so the bare particle
    # ladder vanishes. EA still uses the original physical virtual MOs.
    ladder = None
    if sector == 'IP':
        ladder = cp.zeros_like
    else:
        imds.orbv_s = eom_gpu._ladder_setup(mc).coeff @ mc._df.C[:, mc.nocc :]
    lam.make_intermediates(imds)
    a, b = lam.lambda_linear(imds, mc, left[0][None], left[1][None], ladder=ladder)
    return a[0], b[0]


def _unrestricted(mc, sector, x, left, k):
    eris = mc.ao2mo()
    ints = copy(eris.ints)
    ints.B = [
        {name: _pad(v, name + 'P', sector) for name, v in blocks.items()} for blocks in ints.B
    ]
    ints.nocc = tuple(a.shape[0] for a in x[:2])
    ints.nmo = tuple(n + 1 for n in ints.nmo)
    aug = dfuccsd._UEris(ints, _insert(eris.focka, k[0]), _insert(eris.fockb, k[1]), eris.e_hf)
    imds = grad.make_intermediates(mc, x[:2], x[2:], aug)
    a, b = grad.update_lambda(mc, x[:2], x[2:], left[:2], left[2:], aug, imds, linear=True)
    return a + b


def _density(mc, u, sector, right, left, omega, *, jr1=None):
    """Build a callback for DF gradient fitting, returning gamma and Gamma.c."""

    def device(amplitudes):
        return tuple(cp.asarray(a) for a in space.flat(amplitudes, u))

    t = device((mc.t1, mc.t2))

    def charged(v):
        if not u:
            return device(v)
        p = device(v)
        return p[:2], p[2:]

    x = space.extend(t, sector, charged(right))
    dual = space.extend(t, sector, charged(left), dual=True)
    if u:
        k = tuple(cp.asarray(space.keep(o, m, sector)) for o, m in zip(mc.nocc, mc.nmo))
        action = _unrestricted
    else:
        k = cp.asarray(space.keep(mc.nocc, mc.nmo, sector))
        action = _restricted

    sigma = None if jr1 is None else space.ip_singles(x, tuple(cp.asarray(v) for v in jr1))
    src = space.source(t, x, dual, lambda a, b: action(mc, sector, a, b, k),
                       cp.einsum, omega, jr1=sigma)
    args = dict(max_cycle=mc.max_cycle, tol=mc.conv_tol_normt, verbose=mc.verbose)
    if u:
        conv, z1, z2 = grad.solve_lambda(
            mc, mc.ao2mo(), t[:2], t[2:], source=space.parts(src), **args
        )
    else:
        conv, z1, z2 = lam.kernel(mc, source=src, **args)
    if not conv:
        raise RuntimeError('charged EOM gradient: CC multiplier did not converge')
    space.put_multiplier(dual, device((z1, z2)))

    def density(c):
        if not u:
            d = dfccsd._gamma1(mc, *x, *dual)
            g = dfccsd._gamma_P(mc, *x, *dual, _insert(c, k))
            return d[k[:, None], k], g[k[:, None], k]
        a = x[:2], x[2:], dual[:2], dual[2:]
        d = grad.gamma1(*a)
        g = grad.gamma_P(*a, tuple(_insert(y, i) for y, i in zip(c, k)))

        def crop(pair):
            return [y[i[:, None], i] for y, i in zip(pair, k)]

        return crop(d), crop(g)

    return density


def response(mc, eris, u, sector, right, left, omega, tol, *, jr1=None, core=None):
    build = None
    # The RHF Lambda driver stores its solution on mc, even with a source.
    # Never reuse the charged multiplier as a ground-state solution.
    mc.l1 = mc.l2 = None
    if sector == 'EE':
        from . import eom_grad

        make = eom_grad._unrestricted if u else eom_grad._restricted
        density = eom_gpu._on_pool(make)(mc, right, left, omega, jr1=jr1)
        build = eom_gpu._on_pool(density)
    elif sector == 'SF':
        from . import _ueom_sf_response as sf

        density = eom_gpu._on_pool(sf.density)(mc, right, left, omega)
        build = eom_gpu._on_pool(density)
    elif sector is not None:
        density = eom_gpu._on_pool(_density)(mc, u, sector, right, left, omega, jr1=jr1)
        build = eom_gpu._on_pool(density)
    mod = grad if u else dfccsd
    prel, de = mod.grad_elec(mc, z_tol=tol, _density=build, _core=core)
    if sector is None and not mc.converged_lambda:
        raise RuntimeError('reference CC multiplier did not converge')
    if u:
        dm = tuple(cp.asnumpy(d) + np.diag(o) for d, o in zip(prel, mc.mo_occ))
    else:
        dm = cp.asnumpy(prel) + np.diag(mc.mo_occ)
    return de + grad_nuc(mc.mol), dm, float(mc._grad_ecorr - mc.e_corr - omega)
