"""Spin-orbit state interaction of ROCIS on a reference CSF with any spin coupling.

Mixes the S, S+1 and S-1 roots of ``gs_rocis``.  See docs/M3_ROCIS_GENERAL_SOC.md.
"""
from numbers import Real

import numpy as np

from . import gs_rocis, ops, qdpt, rocis, rocis_soc
from ._population import array_module, host
from ._rocis_soc import momenta
from .ecd import gauge_origin
from .soc_magnetism import MagneticMultiplets

__all__ = ['analyze', 'l_edge', 'group_lines', 'spectrum']
spectrum = ops.spectrum
group_lines = rocis_soc.group_lines


def _shift(sectors, shifts):
    """Add constant energies to the S+1 and S-1 roots."""
    if (np.shape(shifts) != (2,) or any(not isinstance(x, Real) or isinstance(x, bool)
                                        or not np.isfinite(x) for x in shifts)):
        raise ValueError('shifts must be two finite energies for S+1 and S-1')
    for change, value in zip((1, -1), shifts):
        if change in sectors:
            sectors[change]['energy'] = sectors[change]['energy']+value
        elif value:
            raise ValueError('a shift needs roots of this multiplicity')


def _initial(sectors):
    """Number of sublevels of the lowest spin-free root, which must be isolated."""
    roots = sorted((e, sec['spin']) for sec in sectors.values() for e in sec['energy'])
    if len(roots) > 1 and roots[1][0]-roots[0][0] < 1.e-8:
        raise ValueError('the lowest spin-free roots are degenerate, specify initial')
    return int(2*roots[0][1]+1)


def _magnetic(mol, c, sectors, result):
    """Orbital and spin Zeeman operators of all sublevels, as in soc_magnetism."""
    xp = array_module(c)
    origin = np.average(mol.atom_coords(), weights=mol.atom_charges(), axis=0)
    # L = -i r x grad and p = -i grad. The integral ipovlp differentiates the bra.
    with mol.with_common_orig(origin):
        ang = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    mom = mol.intor('int1e_ipovlp', comp=3, hermi=2)
    op = host(momenta(sectors, c.T @ xp.asarray(np.concatenate((-ang, mom))) @ c))
    labels, u = result['labels'], result['vectors']
    spin = np.zeros((3, len(labels), len(labels)), dtype=complex)
    for i, (_, s, m) in enumerate(labels):
        if s == m:
            k = slice(i, i+int(2*s+1))
            spin[:, k, k] = qdpt._spin(s)
    roots = tuple((change, k) for change, sec in sectors.items() for k in range(len(sec['energy'])))
    s = np.array([sectors[change]['spin'] for change, _ in roots])
    one = np.eye(len(roots))
    return MagneticMultiplets(
        roots=roots, labels=labels, s2=s*(s+1), spin_free=result['spin_free'], soc=result['soc'],
        energies=result['energies'], vectors=u, dipoles=result['dipoles'],
        unmixed_dipoles=u @ result['dipoles'] @ u.conj().T, input_roots=roots,
        input_energy=result['root_energy'], input_s2=s*(s+1), gram=one, transform=one,
        projected_h=None, origin=origin, spin=spin, orbital=1j*op[:3], momentum=1j*op[3:],
        metadata=dict(backend=result['backend'], reference_spin=sectors[0]['spin'],
                      degeneracy_tol=1.e-9, reference_model='gs_rocis'))


def analyze(mf, reference, nroots=None, *, higher=0, lower=0, space='published', orbwin=None,
            classes=None, method='exact', somf_device='auto', auxbasis='def2-universal-jfit',
            soc_scale=1., temperature=10., initial=None, origin='charge', shifts=(0., 0.),
            magnetic=False, resolve_core=False, core_shell=None, complete_multiplets=False,
            block_size=32, stationarity_tol=1.e-5, max_memory=None):
    """Mix all sublevels of the S, S+1 and S-1 roots and compute dipole absorption.

    ``reference``, ``space``, ``orbwin``, ``classes`` and the root counts follow
    ``gs_rocis.analyze``.  S-1 needs a reference with S >= 1.  The other
    arguments and the results follow ``rocis_soc.analyze``.  The spin-orbit
    mean field uses the spin-summed density of the reference CSF.

    initial is the number of lowest mixed levels that absorb.  The default is
    the multiplicity of the lowest spin-free root of any spin.
    shifts adds constants (Hartree) to the S+1 and S-1 roots before mixing.
    magnetic=True adds ``magnetic``, a soc_magnetism.MagneticMultiplets with
    kramers_g, spin_hamiltonian, zfs, field_scan and powder_response.
    Energies are relative to the lowest root of spin S, in Hartree except
    energy_ev and levels_cm.
    """
    requests = rocis._requests(nroots, higher, lower)
    device = rocis_soc._device(mf.mol, method, somf_device, soc_scale, temperature, initial,
                               resolve_core, complete_multiplets, core_shell)
    if not isinstance(magnetic, (bool, np.bool_)):
        raise ValueError('magnetic must be a boolean')
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    signs, c, closed = gs_rocis._reference(mf, reference, stationarity_tol)
    if resolve_core:
        orbwin = rocis_soc._core_window(_occupation(signs, closed, c.shape[1]), orbwin)
    o, t = c[:, :closed], c[:, closed:closed+len(signs)]
    dm = 2*o @ o.T+t @ t.T
    c, f, eri, specs, checks = gs_rocis._prepare(
        mf, reference, requests, orbwin, classes, space, block_size, stationarity_tol, max_memory,
        interaction=True)
    limit = mf.max_memory if max_memory is None else max_memory
    sectors, details = rocis_soc._sectors(f, eri, specs, checks, limit, complete_multiplets)
    _shift(sectors, shifts)
    for change, info in details.items():
        info.pop('lower_space', None)
        info['couplings'] = specs[change]['couplings']
    result = rocis_soc._interact(mf, dm, c, sectors, point, method=method, device=device,
                                 auxbasis=auxbasis, soc_scale=soc_scale,
                                 resolve_core=resolve_core, core_shell=core_shell)
    if magnetic:
        result['magnetic'] = _magnetic(mf.mol, c, sectors, result)
    rocis_soc._sticks(result, _initial(sectors) if initial is None else initial, temperature)
    k = specs[0]['couplings'].index(gs_rocis._reference_pattern(specs[0], checks['csf']))
    root = checks['high_spin_energy']+result['ground_shift']
    result.update(**checks, sectors=details, space=space, shifts=tuple(map(float, shifts)),
                  reference_weight=float(details[0]['coeff'][0, k]**2),
                  ground_shift=root-checks['reference_energy'],
                  ground_energy=root+result['energies'][0])
    return result


def _occupation(signs, closed, nmo):
    return np.array([2]*closed+[1]*len(signs)+[0]*(nmo-closed-len(signs)))


def l_edge(mf, reference, core, nroots=None, *, higher=0, lower=0, acceptor_stop=-1,
           resolve_core=True, stationarity_tol=1.e-5, **options):
    """L2,3 absorption from three closed 2p orbitals given by core=(first, last).

    Indices are inclusive and zero-based in the order closed, CSF, virtual.
    All CSF orbitals and by default all virtuals accept an electron.
    The results contain the L2 and L3 hole weights of each mixed level as in
    ``rocis_soc.l_edge``.  Other keywords follow ``analyze``.
    """
    if not isinstance(core, (list, tuple, np.ndarray)) or np.shape(core) != (2,):
        raise ValueError('core must be a pair of MO bounds')
    signs, c, closed = gs_rocis._reference(mf, reference, stationarity_tol)
    win = rocis_soc._core_window(_occupation(signs, closed, c.shape[1]),
                                 (*core, 0, acceptor_stop))
    result = analyze(mf, reference, nroots, higher=higher, lower=lower, orbwin=win,
                     resolve_core=resolve_core, stationarity_tol=stationarity_tol, **options)
    result['core'] = win[:2]
    return result
