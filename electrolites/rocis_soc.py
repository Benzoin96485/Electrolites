"""State interaction and thermal electric dipole spectra from high-spin ROCIS."""
from numbers import Real

import numpy as np
from pyscf.data import nist

from . import ops, qdpt, rocis, rohf_cis, somf
from ._population import array_module, host
from ._rocis_soc import TransitionDensity, core_holes, hole_operators, momenta, operators
from .ecd import gauge_origin
from .soc_magnetism import MagneticMultiplets

__all__ = ['analyze', 'l_edge', 'group_lines', 'spectrum']
spectrum = ops.spectrum


def _integrals(mf, dm, c, point, method, device, auxbasis, compute_soc):
    xp = array_module(c)
    mol = mf.mol
    if compute_soc:
        z = somf.somf_integrals(mol, dm, method=method,
                                device=device, auxbasis=auxbasis)
        if not np.isfinite(z).all() or np.max(abs(z+z.transpose(0, 2, 1))) > 1.e-10:
            raise RuntimeError('invalid antisymmetric SOC integrals')
        z = c.T @ xp.asarray(.5*(z-z.transpose(0, 2, 1))) @ c
    else:
        z = xp.zeros((3, c.shape[1], c.shape[1]))
    with mol.with_common_orig(point):
        r = mol.intor_symmetric('int1e_r', comp=3)
    return z, c.T @ xp.asarray(r) @ c


def _roots(f, eri, specs, complete_multiplets=False):
    sectors, diagnostics = {}, {}
    for change, spec in specs.items():
        w, x, u, links, info = rocis._solve(f, eri, spec, interaction=True,
                                            complete_multiplets=complete_multiplets)
        sectors[change] = dict(energy=w, coeff=u @ x, links=links, spin=spec['spin']/2,
                               determinants=info.pop('determinants'))
        # Retain the actual root phases for independent operator checks.
        info['coeff'] = host(x.T)
        diagnostics[change] = info
    return sectors, diagnostics


def _mix(sectors, z, r):
    roots = np.concatenate([sec['energy'] for sec in sectors.values()])
    return _diagonalize(*operators(sectors, z, r), roots)


def _diagonalize(labels, soc, dip, roots):
    """Mix spin-free roots (Hartree) given the (root, M) SOC and dipole matrices."""
    xp = array_module(soc)
    if (not xp.isfinite(soc).all() or not xp.isfinite(dip).all()
            or float(abs(soc-soc.conj().T).max()) > 1.e-10
            or float(abs(dip-dip.transpose(0, 2, 1)).max()) > 1.e-9):
        raise RuntimeError('non-Hermitian or nonfinite state interaction operators')
    shift = roots[0]
    indices = np.array([i for i, _, _ in labels])
    spin_free = roots[indices]-shift
    h = soc + xp.diag(xp.asarray(spin_free))
    energies, vectors = xp.linalg.eigh(h)
    residual = xp.linalg.norm(h @ vectors-vectors*energies, axis=0)
    metric = float(abs(vectors.conj().T @ vectors-xp.eye(len(h))).max())
    if (not xp.isfinite(residual).all() or float(residual.max()) > 1.e-8
            or not np.isfinite(metric) or metric > 1.e-9):
        raise RuntimeError('inconsistent SOC residual or metric')
    moments = vectors.conj().T @ dip.astype(complex) @ vectors
    u = host(vectors)
    weights = np.add.reduceat(abs(u)**2, np.r_[0, 1+np.flatnonzero(np.diff(indices))], axis=0)
    e = host(energies)
    return dict(labels=labels, spin_free=spin_free, root_energy=roots-shift,
                ground_shift=shift, soc=host(soc), hamiltonian=host(h), vectors=u,
                energies=e, levels_cm=(e-e[0])*nist.HARTREE2WAVENUMBER, weights=weights,
                dipoles=host(moments), root_residual=host(residual), metric_error=metric)


def _populations(e, initial, temperature):
    if initial >= len(e) or e[initial]-e[initial-1] < 1.e-10:
        raise ValueError('initial must leave final states and must not split a degenerate level')
    # Populate only the chosen low levels. At T=0 take the equal mixture
    # on the lowest eigenspace, independent of the diagonalizer convention.
    delta = e[:initial]-e[0]
    delta[delta < 1.e-10] = 0.
    if temperature:
        p = np.exp(-delta/(nist.BOLTZMANN*temperature/nist.HARTREE2J))
    else:
        p = (delta == 0).astype(float)
    return p/p.sum()


def _sticks(result, initial, temperature):
    e = result['energies']
    if initial is None:
        if min(result['root_energy'][1:]) < 1.e-8:
            raise ValueError('reference is not an isolated lowest root, specify initial explicitly')
        initial = int(2*result['labels'][0][1]+1)
    p = _populations(e, initial, temperature)
    i = np.repeat(np.arange(initial), len(e)-initial)
    j = np.tile(np.arange(initial, len(e)), initial)
    gaps = e[j]-e[i]
    dipole = result['dipoles'][:, i, j].T
    strength = (2./3)*gaps*(abs(dipole)**2).sum(axis=1)
    result.update(initial=i, final=j, populations=p, temperature=temperature,
                  energy=gaps, energy_ev=gaps*ops.HARTREE2EV, dipole=dipole,
                  f_unweighted=strength, f_length=strength*p[i])


def _core_window(occ, orbwin):
    win = rohf_cis._window(occ, orbwin)
    lo, hi, start, stop = win
    if (hi-lo != 2 or not np.all(occ[lo:hi+1] == 2)
            or np.any(occ[:start] == 1) or np.any(occ[stop+1:] == 1)):
        raise ValueError('select three doubly occupied 2p orbitals and include all singly occupied acceptors')
    return win


def group_lines(result, *, tol_ev=1.e-8):
    """Sum population-weighted strengths between groups of degenerate levels.

    Group adjacent levels within tol_ev on each side independently.
    Return first and last indices (inclusive), mean gaps and summed
    strengths. Any hole counts are averages over the final subspace.
    """
    rohf_cis._positive(tol_ev, 'tol_ev')
    n = len(result['populations'])
    e = result['energies']
    a = np.r_[0, 1+np.flatnonzero(np.diff(e[:n])*ops.HARTREE2EV > tol_ev)]
    b = np.r_[n, n+1+np.flatnonzero(np.diff(e[n:])*ops.HARTREE2EV > tol_ev)]
    i = np.repeat(a, len(b))
    j = np.tile(b, len(a))
    ilast = np.repeat(np.r_[a[1:], n]-1, len(b))
    jlast = np.tile(np.r_[b[1:], len(e)]-1, len(a))
    strength = result['f_length'].reshape(n, -1)
    strength = np.add.reduceat(np.add.reduceat(strength, a, axis=0), b-n, axis=1)
    ends = np.add.reduceat(e, b)/(np.r_[b[1:], len(e)]-b)
    starts = np.add.reduceat(e[:n], a)/(np.r_[a[1:], n]-a)
    gaps = (ends-starts[:, None]).ravel()
    lines = dict(initial=i, initial_last=ilast, final=j, final_last=jlast,
                 energy=gaps, energy_ev=gaps*ops.HARTREE2EV, f_length=strength.ravel())
    for key in ('l2_hole', 'l3_hole', 'core_hole'):
        if key in result:
            means = np.add.reduceat(result[key], b)/(np.r_[b[1:], len(e)]-b)
            lines[key] = np.tile(means, len(a))
    order = np.argsort(gaps, kind='stable')
    return {k: v[order] for k, v in lines.items()}


def _device(mol, method, somf_device, soc_scale, temperature, initial, resolve_core,
            complete_multiplets, core_shell):
    """Check the options shared with general-spin references. Return the SOMF device."""
    if not isinstance(method, str) or method not in somf.PRESETS:
        raise ValueError("method must be 'exact', '1e' or 'ri1x'")
    device = somf.resolve_device(mol, somf_device)
    for key, value in (('soc_scale', soc_scale), ('temperature', temperature)):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be finite and nonnegative')
    if initial is not None:
        rohf_cis._positive(initial, 'initial', True)
    if not isinstance(resolve_core, (bool, np.bool_)):
        raise ValueError('resolve_core must be a boolean')
    if not isinstance(complete_multiplets, (bool, np.bool_)):
        raise ValueError('complete_multiplets must be a boolean')
    if core_shell is not None and (
            np.shape(core_shell) != (2,) or core_shell[1] not in (0, 1)
            or not isinstance(core_shell[0], (int, np.integer)) or core_shell[0] < 1):
        raise ValueError('core_shell must be (ncore, l) with l 0 or 1')
    return device


def _sectors(f, eri, specs, checks, limit, complete_multiplets):
    """Spin-free roots of each spin, with the memory of extended multiplets."""
    sectors, diagnostics = _roots(f, eri, specs, complete_multiplets)
    if complete_multiplets:
        counts = {k: info['retained_roots'] for k, info in diagnostics.items()}
        extra = rocis._root_workspace(specs, True, counts)-rocis._root_workspace(specs, True)
        checks['workspace_mb'] += extra
        if checks['workspace_mb'] > limit:
            raise MemoryError(f"complete multiplets require {checks['workspace_mb']:.1f} MB")
    return sectors, diagnostics


def _interact(mf, dm, c, sectors, point, *, method, device, auxbasis, soc_scale, resolve_core,
              core_shell):
    """Mix all sublevels with the SOMF operator of the density dm."""
    # Without SOC the j levels of a p shell share each hole statistically.
    spinors = core_shell is not None and core_shell[1] == 1 and soc_scale != 0
    compute_soc = resolve_core or soc_scale != 0
    z, r = _integrals(mf, dm, c, point, method, device, auxbasis, compute_soc)
    result = _mix(sectors, soc_scale*z, r)
    if resolve_core:
        result.update(core_holes(sectors, z, result['vectors']))
    if core_shell is not None:
        ops, w = hole_operators(sectors, z, *core_shell, spinors=spinors)
        result.update(hole_operators=host(ops), core_spinor_energy=w)
    result.update(method=method, soc_scale=soc_scale, origin=point,
                  somf_device=(device if method == 'exact' else 'cpu') if compute_soc else None,
                  backend='cpu' if array_module(c) is np else 'gpu')
    return result


def _magnetic(mol, c, sectors, result, model='rocis'):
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
                      degeneracy_tol=1.e-9, reference_model=model),
        _plane_wave=(mol, TransitionDensity(sectors, c)))


def analyze(mf, nroots=None, *, higher=0, lower=0, lower_space='singles', orbwin=None,
            method='exact', somf_device='auto', auxbasis='def2-universal-jfit', soc_scale=1.,
            temperature=10., initial=None, origin='charge', block_size=32,
            stationarity_tol=1.e-6, max_memory=None, resolve_core=False, dftcis=None, pno=None,
            complete_multiplets=False, core_shell=None, lower_exchange='hf', magnetic=False):
    """Mix the high-spin ROCIS roots of one calculation, including all M.

    For ROKS pass dftcis as in rocis.analyze. Its S-1 sector requires
    lower_space='contracted', or 'contracted_external' for open donors.
    lower_exchange selects its closed-to-virtual weight as in rocis.analyze.
    Pass pno=rocis.CorePNO(...) to share one truncated virtual space.

    Root counts follow rocis.analyze. The reference-spin CI ground state
    participates in SOC. A split multiplet raises by default. Setting
    complete_multiplets=True extends each spin-free cutoff through all
    adjacent gaps below 1.e-8 Hartree. See requested_roots and retained_roots
    in each sector. The mixed-state initial count is never extended.
    method is 'exact', 'ri1x' or '1e'. Set soc_scale=0 for the spin-free
    limit. The initial lowest mixed levels (default 2S+1) have normalized
    Boltzmann weights at temperature in kelvin. Absorption is to states
    above this set. f_length includes population factors. Dipole matrices
    are relative to the reference permanent dipole. Energy units are Hartree
    except energy_ev and levels_cm. Set resolve_core for the 2p hole
    analysis used by l_edge. core_shell=(ncore, l) stores hole_operators
    in the (root, M) basis for the first ncore closed donors, an s (l=0)
    or complete p (l=1) shell, as used by rocis_rixs. With soc_scale=0 a
    p hole is shared one third j=1/2 and two thirds j=3/2. magnetic=True
    adds magnetic, a soc_magnetism.MagneticMultiplets with the Zeeman
    operators, as needed by mcd.from_rocis. All returned arrays are on
    the host.
    """
    requests = rocis._requests(nroots, higher, lower)
    device = _device(mf.mol, method, somf_device, soc_scale, temperature, initial, resolve_core,
                     complete_multiplets, core_shell)
    if not isinstance(magnetic, (bool, np.bool_)):
        raise ValueError('magnetic must be a boolean')
    if resolve_core:
        orbwin = _core_window(host(mf.mo_occ), orbwin)
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    c, f, eri, specs, checks = rocis._prepare(
        mf, orbwin, None, requests, block_size, stationarity_tol, max_memory, lower_space,
        interaction=True, dftcis=dftcis, pno=pno, lower_exchange=lower_exchange)
    limit = mf.max_memory if max_memory is None else max_memory
    sectors, diagnostics = _sectors(f, eri, specs, checks, limit, complete_multiplets)
    result = _interact(mf, mf.make_rdm1(), c, sectors, point,
                       method=method, device=device, auxbasis=auxbasis, soc_scale=soc_scale,
                       resolve_core=resolve_core, core_shell=core_shell)
    if magnetic:
        result['magnetic'] = _magnetic(mf.mol, c, sectors, result)
    _sticks(result, initial, temperature)
    result.update(**checks, sectors=diagnostics,
                  reference_weight=float(diagnostics[0]['coeff'][0, 0]**2),
                  ground_energy=float(mf.e_tot)+result['ground_shift']+result['energies'][0])
    return result


def l_edge(mf, core, nroots=None, *, higher=0, lower=0, acceptor_stop=-1,
           resolve_core=True, lower_space='core', **options):
    """L2,3 absorption for an explicitly identified 2p donor shell.

    core=(first, last) selects three consecutive doubly occupied MOs,
    inclusive and zero-based. Verify their character before use. All
    SOMOs and by default all virtuals are acceptors. acceptor_stop
    sets an inclusive upper bound. The optional S-1 sector uses
    complete SOMO occupations with exactly one donor hole by default.
    Choose lower_space='contracted' for one projected spin flip per
    pair (required for S-1 on ROKS). Other
    keywords follow analyze. Return L2 and L3 hole weights per mixed
    state from the unscaled core spinors unless resolve_core=False.
    No empirical energy shift is applied.
    """
    if not isinstance(core, (list, tuple, np.ndarray)) or np.shape(core) != (2,):
        raise ValueError('core must be a pair of MO bounds')
    win = _core_window(host(mf.mo_occ), (*core, 0, acceptor_stop))
    if lower_space not in ('core', 'contracted'):
        raise ValueError("L-edge lower_space must be 'core' or 'contracted'")
    result = analyze(mf, nroots, higher=higher, lower=lower, lower_space=lower_space,
                     orbwin=win, resolve_core=resolve_core, **options)
    result['core'] = win[:2]
    return result
