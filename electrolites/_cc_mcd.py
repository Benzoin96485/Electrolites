"""Shared conventions for the fixed-orbital CC2 and CCSD MCD responses."""
import numpy as np

from ._cc_spectrum import _frequencies
from .ecd import gauge_origin


def _origin(mol, origin):
    if origin is not None and not isinstance(origin, str):
        raw = np.asarray(origin)
        if raw.shape != (3,) or raw.dtype.kind not in 'iuf':
            raise ValueError('expected a real gauge origin in bohr')
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('expected a finite gauge origin in bohr')
    return point.copy()


def _orbital(mol, point):
    """Real K, with the -i in the perturbation +L/2 = -i K stripped."""
    with mol.with_common_orig(point):
        return mol.intor('int1e_cg_irxp', comp=3, hermi=2)*.5


def _magnetic_tensor(g):
    # Physical alpha is minus the linear response function. Time reversal
    # exchanges the two electric legs and conjugates the magnetic prefactor.
    return .5j*(g-g.swapaxes(0, 1))


def _contract(chi):
    # Levi-Civita convention epsilon_xyz=+1. Include both orders of each
    # electric pair. No orientational average or field strength is included.
    return (chi[..., 1, 2, 0]-chi[..., 2, 1, 0]
            + chi[..., 2, 0, 1]-chi[..., 0, 2, 1]
            + chi[..., 0, 1, 2]-chi[..., 1, 0, 2])


def _validate(freq, derivatives, allow_unrestricted):
    freq_list = _frequencies(freq)
    if any(z.imag < 0 for z in freq_list):
        raise ValueError('MCD requires nonnegative damping in Hartree')
    for name, val in [('allow_unrestricted', allow_unrestricted), ('derivatives', derivatives)]:
        if not isinstance(val, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    return freq_list


def _collect(method, freq, freq_list, point, unrestricted, derivatives, evaluate):
    cache = {}
    alphas, tensors, slopes = [], [], []
    for z in freq_list:
        w = complex(abs(z.real), z.imag)
        if w not in cache:
            cache[w] = evaluate(w)
        a, t, dt = cache[w]
        alphas.append(a.conj() if z.real < 0 else a)
        tensors.append(t.conj() if z.real < 0 else t)
        if derivatives:
            slopes.append(-dt.conj() if z.real < 0 else dt)

    single = np.ndim(freq) == 0

    def output(items):
        values = np.stack(items)
        if not np.isfinite(values).all():
            raise RuntimeError(f'nonfinite {method} magnetic response')
        return values[0] if single else values

    omega = np.asarray(freq, dtype=complex).real
    chi = output(tensors)
    raw = -_contract(chi).real
    out = {}
    out.update(frequency=np.asarray(freq).copy(), origin=point, alpha=output(alphas),
               dalpha_dB=chi, raw_mcd=raw, theta_mcd=-omega*raw,
               unrestricted=unrestricted, unique_frequencies=len(cache),
               definition=f'fixed-orbital {method} electric-electric-magnetic response')
    if derivatives:
        slope = output(slopes)
        out.update(d2alpha_dB_dz=slope, dtheta_domega=-raw+omega*_contract(slope).real)
    return out
