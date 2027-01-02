"""Restricted TDA and linear-response TD state interaction with SOMF.

Use mix(singlets, triplets) on converged PySCF or GPU4PySCF response
objects sharing a closed-shell SCF reference. See docs/M2_SOC_TD.md for
normalization, the response-state approximation, and validation.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from pyscf.data import nist

from electrolites import somf
from electrolites.isc.soc import _host
from electrolites.qdpt import _spin


@dataclass
class Spectrum:
    """Energies in hartree relative to the original spin-free ground state.

    Basis order: reference, excited singlets, triplets in root order, each
    with M = +1, 0, -1. Dipole matrices are in atomic units and in the
    mixed basis, relative to the permanent reference dipole.
    """
    labels: tuple
    spin_free: np.ndarray
    soc: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    dipoles: np.ndarray
    metadata: dict

    @property
    def hamiltonian(self):
        return self.soc + np.diag(self.spin_free)

    @property
    def levels_cm(self):
        return (self.energies - self.energies[0]) * nist.HARTREE2WAVENUMBER

    @property
    def oscillator_strengths(self):
        """Length-gauge absorption from the lowest mixed state, final states 1..N."""
        strength = np.sum(abs(self.dipoles[:, 0, 1:])**2, axis=0)
        return (2./3.) * (self.energies[1:]-self.energies[0]) * strength

    @property
    def weights(self):
        """Root weights including the reference, summed over M for each triplet."""
        first = [i for i, (_, s, m) in enumerate(self.labels) if s == m]
        return np.add.reduceat(abs(self.vectors)**2, first, axis=0)


def _xp(backend):
    if backend == 'gpu':
        import cupy
        return cupy
    if backend != 'cpu':
        raise ValueError("backend must be 'cpu' or 'gpu'")
    return np


def _read(td, o, v, xp):
    """Validate PySCF's one-spin metric and form spin-adapted X+Y."""
    frozen = getattr(td, 'frozen', None)
    if frozen is not None and (bool(frozen) if np.isscalar(frozen) else len(frozen) > 0):
        raise NotImplementedError('frozen response orbitals are not supported')
    return _read_active(td, o, v, xp)


def _read_active(td, o, v, xp):
    """Read and validate X,Y in an already checked response space."""
    if td.xy is None or td.e is None or not len(td.xy):
        raise ValueError('run the response calculation before analysis')
    e = _host(td.e)
    flags = _host(td.converged)
    if (e.shape != (len(td.xy),) or len(e) != td.nstates
            or flags.size != len(e) or not flags.all()):
        raise ValueError('each response root must be present and converged')
    if np.iscomplexobj(e) or not np.all(np.isfinite(e)) or np.any(e <= 0):
        raise ValueError('expected positive real excitation energies')
    scale = np.sqrt(2.)
    array = _host if xp is np else xp.asarray
    x = xp.stack([array(a) for a, _ in td.xy]) * scale
    tda = all(np.isscalar(b) and b == 0 for _, b in td.xy)
    y = xp.zeros_like(x) if tda else xp.stack([array(b) for _, b in td.xy]) * scale
    if x.shape != (len(e), o, v) or y.shape != x.shape:
        raise ValueError('response amplitudes must cover all occupied/virtual pairs')
    a, b = x.reshape(len(e), -1), y.reshape(len(e), -1)
    metric = a.conj() @ a.T - b.conj() @ b.T
    if not bool(xp.allclose(metric, xp.eye(len(e)), rtol=0, atol=1e-6)):
        raise ValueError('response roots violate the PySCF X,Y normalization or orthogonality')
    p = x + y
    norm = xp.linalg.norm(p.reshape(len(e), -1), axis=1)
    if not bool(xp.all(xp.isfinite(norm) & (norm > 1e-12))):
        raise ValueError('invalid X+Y projection')
    return e, p / norm[:, None, None], p, tda


def _bilinear(a, b, op, sign, xp):
    """VV particle term plus sign times the transposed OO hole term."""
    n, o, _ = a.shape
    left = a.reshape(n, -1).conj()
    vals = []
    for c in op:
        u = b @ c[o:, o:].T + sign * (c[:o, :o].T @ b)
        vals.append(left @ u.reshape(len(b), -1).T)
    return xp.stack(vals)


def _one_body(s, t, transition, op, xp):
    """Hermitian, spin-independent operator relative to the reference.

    The singlet reference column uses the supplied transition amplitudes.
    Excited-state blocks use the supplied singles amplitudes in both spin sectors.
    """
    k, o = len(s)+1, s.shape[1]
    n = k+3*len(t)
    out = xp.zeros((3, n, n), dtype=complex)
    out[:, 1:k, 0] = np.sqrt(2.) * xp.einsum('sia,cai->cs', transition.conj(), op[:, o:, :o])
    out[:, 0, 1:k] = out[:, 1:k, 0].conj()
    out[:, 1:k, 1:k] = _bilinear(s, s, op, -1., xp)
    out[:, k:, k:] = xp.kron(_bilinear(t, t, op, -1., xp), xp.eye(3))
    return out


def _response_dipole(s, t, r, xp):
    """Electronic length dipole between the full X+Y singles projections.

    The common reference dipole times I cancels. The determinant overlap
    in the excited blocks is the Gram matrix of X+Y, not the response
    metric. Its difference from I must multiply the reference moment.
    """
    mu = -_one_body(s, t, s, r, xp)
    o = s.shape[1]
    ref = -2*xp.trace(r[:, :o, :o], axis1=1, axis2=2)
    k = len(s)+1
    for amplitudes, block in ((s, slice(1, k)), (t, slice(k, None))):
        a = amplitudes.reshape(len(amplitudes), -1)
        correction = a.conj() @ a.T - xp.eye(len(a))
        if block.start == k:
            correction = xp.kron(correction, xp.eye(3))
        mu[:, block, block] += ref[:, None, None]*correction
    return mu


def _basis(es, et):
    """Spin-free levels and (root, S, M) labels of the state-interaction basis."""
    ns, nt = len(es), len(et)
    levels = np.concatenate(([0.], es, et.repeat(3)))
    labels = (tuple((i, 0, 0) for i in range(ns+1)) +
              tuple((i+ns+1, 1, m) for i in range(nt) for m in (1, 0, -1)))
    return levels, labels


def _spin_matrix(ts, tt, xp):
    """Expand Cartesian triplet-singlet (reference first) and triplet-triplet elements."""
    nt, k = ts.shape[1:]
    x, y, zz = ts
    cross = 1j * xp.stack(((x-1j*y)/np.sqrt(2.), -zz,
                           -(x+1j*y)/np.sqrt(2.)), axis=1)
    so = xp.zeros((k+3*nt,)*2, dtype=complex)
    so[k:, :k] = cross.reshape(3*nt, k)
    so[:k, k:] = so[k:, :k].conj().T
    so[k:, k:] = 1j * xp.einsum('cij,cab->iajb', tt, xp.asarray(_spin(1))).reshape(3*nt, 3*nt)
    return so


def _assemble(es, et, s, t, transition, z, r, xp, response_triplets=None):
    """Spin-adapted Slater–Condon matrix elements for normalized singles.

    s,t have unit Euclidean norm. transition is the singlet X+Y with
    its linear-response normalization. MO order is occupied, virtual.
    """
    o = s.shape[1]
    levels, labels = _basis(es, et)
    # The triplet highest weight is a^+_(a alpha) a_(i beta) |0>.
    # The M=0 component is (beta-beta - alpha-alpha)/sqrt(2).
    ground = xp.einsum('tia,cai->ct', t.conj(), z[:, o:, :o]) / np.sqrt(2.)
    ts = _bilinear(t, s, z, -1., xp) * .5
    tt = _bilinear(t, t, z, +1., xp) * .5
    so = _spin_matrix(xp.concatenate([ground[:, :, None], ts], axis=2), tt, xp)

    # A common permanent dipole times the identity cancels in transitions.
    if response_triplets is None:
        mu = -_one_body(s, t, transition, r, xp)
    else:
        mu = _response_dipole(transition, response_triplets, r, xp)
    so, mu = _host(so), _host(mu)
    if (not np.allclose(so, so.conj().T, atol=1e-11, rtol=0)
            or not np.allclose(mu, mu.conj().transpose(0, 2, 1), atol=1e-10, rtol=0)):
        raise ValueError('non-Hermitian SOC or dipole matrix')
    e, u = np.linalg.eigh(np.diag(levels) + so)
    return Spectrum(labels, levels, so, e, u, u.conj().T @ mu @ u, {})


def _reference(mf, solvent=False, *, scalar_ecp=False):
    if not mf.converged:
        raise ValueError('the reference must be converged')
    mol = mf.mol
    if (mol.spin or (mol.has_ecp() and not scalar_ecp) or getattr(mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or (not solvent and getattr(mf, 'with_solvent', None) is not None)):
        raise NotImplementedError('requires a nonrelativistic all-electron closed shell in vacuum')
    occ = _host(mf.mo_occ)
    if (occ.ndim != 1 or not np.isin(occ, [0., 2.]).all() or occ.sum() != mol.nelectron
            or mf.mo_coeff.shape != (mol.nao, len(occ)) or mf.mo_coeff.dtype.kind == 'c'):
        raise NotImplementedError('requires real, restricted closed-shell orbitals')
    o = int(np.count_nonzero(occ))
    if not 0 < o < len(occ):
        raise ValueError('need both occupied and virtual orbitals')
    return mol, occ, o


def mix(singlets, triplets, *, method='exact', somf_device='auto', backend='auto',
        auxbasis='def2-universal-jfit', origin=None, dipole_model='projected', zeff=None):
    """Mix a closed-shell reference, excited singlets and all triplet components.

    Pass a matched pair of converged RHF/RKS TDA or TDHF/TDDFT objects.
    The mean-field density is the spin-summed SCF density. For full
    response the SOC uses unit-norm X+Y singles projections. The default
    projected dipoles use these for the excited blocks. dipole_model='response'
    keeps full X+Y amplitudes and their reference overlap in the dipoles,
    using the center of mass by default. This model depends on the choice
    of origin. Both keep the response normalization for reference transitions.
    This is a state-interaction approximation, with no
    quadratic response, orbital relaxation or spin-spin terms.

    backend controls orbital transformations and state contractions,
    somf_device controls the exact two-electron AO operator. origin is a
    point in bohr. The final small eigensolve is always on the CPU.
    """
    start = perf_counter()
    mf = singlets._scf
    if (triplets._scf is not mf or not singlets.singlet
            or triplets.singlet is None or triplets.singlet):
        raise ValueError('give singlets and triplets from one common SCF object, in that order')
    mol, occ, o = _reference(mf)
    if backend == 'auto':
        backend = 'gpu' if hasattr(mf.mo_coeff, 'get') else 'cpu'
    xp = _xp(backend)
    es, s, p, tda = _read(singlets, o, len(occ)-o, xp)
    et, t, pt, tda_t = _read(triplets, o, len(occ)-o, xp)
    if tda != tda_t:
        raise ValueError('singlet and triplet response types must agree')
    if method not in somf.PRESETS:
        raise ValueError('unknown SOMF method')
    if dipole_model not in ('projected', 'response'):
        raise ValueError("dipole_model must be 'projected' or 'response'")
    if origin is None and dipole_model == 'response':
        origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_mass_list(isotope_avg=True))
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('origin must be a finite Cartesian vector in bohr')
    device = somf.resolve_device(mol, somf_device)
    if method != 'exact':
        device = 'cpu'
    dm = _host(mf.make_rdm1())
    begin = perf_counter()
    zao = somf.somf_integrals(mol, dm, method, auxbasis, device=device, zeff=zeff)
    end = perf_counter()
    with mol.with_common_orig(origin):
        rao = mol.intor_symmetric('int1e_r', comp=3)
    c = _host(mf.mo_coeff) if xp is np else xp.asarray(mf.mo_coeff)
    c = c[:, np.argsort(-occ, kind='stable')]
    z, r = (c.T @ xp.asarray(a) @ c for a in (zao, rao))
    result = _assemble(es, et, s, t, p, z, r, xp,
                       response_triplets=pt if dipole_model == 'response' and not tda else None)
    result.metadata.update(backend=backend, somf_device=device, method=method,
                           dipole_model=dipole_model,
                           tda=tda, somf_s=end-begin, total_s=perf_counter()-start)
    return result


def _direct_hf(mf):
    return not hasattr(mf, 'xc') and not getattr(mf, 'with_df', None) and not mf.mol.cart


def _dense(td, o, v, tda, nroots, xp, tol, *, use_action=False):
    """Solve a stable small real response problem, checking both equations."""
    mf = td._scf
    n = o*v
    if not use_action and _direct_hf(mf) and not getattr(td, 'frozen', None):
        if xp is np:
            # PySCF's restricted get_ab returns the singlet. Build both
            # sectors from (i p|q r) on exactly the supplied orbitals.
            from pyscf import ao2mo
            c = mf.mo_coeff[:, np.argsort(-mf.mo_occ, kind='stable')]
            en = mf.mo_energy[np.argsort(-mf.mo_occ, kind='stable')]
            eri = ao2mo.general(mf.mol, (c[:, :o], c, c, c), compact=False)
            eri = eri.reshape(o, o+v, o+v, o+v)
            ov = eri[:, o:, :o, o:]
            direct = 2*ov if td.singlet else 0.
            a = (direct-eri[:, :o, o:, o:].transpose(0, 2, 1, 3)).reshape(n, n)
            a[np.diag_indices(n)] += (en[o:] - en[:o, None]).ravel()
            b = (direct-ov.transpose(0, 3, 2, 1)).reshape(n, n)
        else:
            a, b = (xp.asarray(m).reshape(n, n) for m in td.get_ab())
    else:
        a, b = _action_ab(td.gen_vind()[0], n, tda, xp)
    td.e, x, y = _diagonalize(a, b, tda, nroots, xp, tol)
    td.converged = np.ones(nroots, dtype=bool)
    td.xy = [(x[:, j].reshape(o, v)/np.sqrt(2.),
              0 if tda else y[:, j].reshape(o, v)/np.sqrt(2.)) for j in range(nroots)]


def _action_ab(vind, n, tda, xp):
    """Build the response blocks by applying the generator to [I, 0]."""
    matrix = xp.empty((n, n if tda else 2*n))
    for j in range(0, n, 32):
        rows = min(n-j, 32)
        unit = xp.zeros((rows, matrix.shape[1]))
        unit[xp.arange(rows), j+xp.arange(rows)] = 1.
        matrix[j:j+rows] = vind(unit)
    return matrix[:, :n].T, -matrix[:, n:].T


def _diagonalize(a, b, tda, nroots, xp, tol):
    """Unit-metric columns in the supplied pair basis, before spin factors."""
    if not xp.allclose(a, a.T, atol=1e-9, rtol=0) or (
            not tda and not xp.allclose(b, b.T, atol=1e-9, rtol=0)):
        raise RuntimeError('asymmetric response matrix')
    if tda:
        e, x = xp.linalg.eigh(a)
        e, x = e[:nroots], x[:, :nroots]
        y = None
        res = a @ x - x*e
    else:
        # With A-B=LL^T, solve L^T (A+B) L u = omega^2 u.
        try:
            lower = xp.linalg.cholesky(a-b)
        except np.linalg.LinAlgError as exc:
            raise ValueError('A-B must be positive definite') from exc
        if not xp.isfinite(lower).all():
            raise ValueError('A-B must be positive definite')
        w2, u = xp.linalg.eigh(lower.T @ (a+b) @ lower)
        if not xp.isfinite(w2).all() or w2[0] <= 0:
            raise ValueError('nonpositive squared excitation energy')
        e = xp.sqrt(w2[:nroots])
        p = (lower @ u[:, :nroots]) / xp.sqrt(e)
        # q=sqrt(omega) L^(-T) u. Recovering q from (A+B)p/omega
        # amplifies the eigensolver residual for low-lying metal states.
        if xp is np:
            from scipy.linalg import solve_triangular
        else:
            from cupyx.scipy.linalg import solve_triangular
        q = solve_triangular(lower.T, u[:, :nroots], lower=False) * xp.sqrt(e)
        x, y = (p+q)*.5, (p-q)*.5
        res = xp.vstack((a @ x + b @ y - x*e, b @ x + a @ y + y*e))
    if not xp.isfinite(e).all() or e[0] <= 0:
        raise ValueError('nonpositive excitation energy')
    norms = _host(xp.linalg.norm(res, axis=0))
    if not (norms < tol).all():
        raise RuntimeError(f'dense response residuals {norms} exceed tolerance {tol}')
    return e, x, y


def run(mf, nroots=4, *, tda=True, solver='auto', conv_tol=1e-9, max_cycle=200,
        lindep=None, **options):
    """Solve both spin channels of a converged RHF/RKS reference and mix.

    nroots is the number of roots per spin channel. Use mix() with
    separate response objects for unequal numbers or custom solvers.
    'auto' uses dense matrices through 2048 pairs and 100 AOs for
    spherical, conventional RHF and through 512 pairs for the native
    response matrix builder. Larger problems use native iteration.
    The dense method requires a stable reference. Both solvers require
    every requested root to converge.
    """
    channels, info = _solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep)
    result = mix(*channels, **options)
    result.metadata.update(info)
    return result


def _solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep, *,
                    singlet_only=False, triplet_only=False):
    """Solve matching spin blocks, also used by the magnetic spectra driver."""
    _, occ, o = _reference(mf)
    v = len(occ)-o
    gpu = hasattr(mf.mo_coeff, 'get')
    if solver == 'auto':
        # Conventional GPU get_ab materializes the four-index AO tensor.
        # Bound that allocation independently of the response dimension.
        dense = (mf.mol.nao <= 100 and o*v <= 2048) if _direct_hf(mf) else o*v <= 512
        solver = 'dense' if dense else 'iterative'
    if solver not in ('dense', 'iterative'):
        raise ValueError("solver must be 'auto', 'dense' or 'iterative'")
    if lindep is None:
        lindep = 1e-22 if gpu else 1e-16
    if (not isinstance(nroots, (int, np.integer)) or not 0 < nroots <= o*v
            or not isinstance(max_cycle, (int, np.integer)) or max_cycle < 1
            or not isinstance(tda, (bool, np.bool_)) or not np.isfinite(conv_tol)
            or conv_tol <= 0 or not np.isfinite(lindep) or lindep <= 0):
        raise ValueError('invalid number of roots, response type or solver settings')
    if gpu:
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    start = perf_counter()
    channels = []
    if singlet_only and triplet_only:
        raise ValueError('select one spin channel or both')
    spins = (True,) if singlet_only else (False,) if triplet_only else (True, False)
    for singlet in spins:
        if tda:
            td = mf.TDA()
        elif hasattr(mf, 'xc'):
            # Even for pure KS, use X,Y response. The reduced Casida
            # generator has a different input dimension and metric.
            td = tdscf.rks.TDDFT(mf)
        else:
            td = mf.TDHF()
        td.singlet, td.nstates = singlet, nroots
        # A displaced-geometry solver can reuse the returned TD object
        # even after a dense solve. Preserve its requested tolerances.
        td.conv_tol, td.max_cycle, td.lindep = conv_tol, max_cycle, lindep
        if solver == 'dense':
            _dense(td, o, v, tda, nroots, _xp('gpu' if gpu else 'cpu'), conv_tol)
        else:
            td.kernel()
        flags = _host(td.converged)
        if len(td.e) != nroots or flags.size != nroots or not flags.all():
            name = 'singlet' if singlet else 'triplet'
            raise RuntimeError(f'{name} response converged {int(flags.sum())}/{nroots} roots')
        channels.append(td)
    end = perf_counter()
    info = dict(response_s=end-start, response_backend='gpu' if gpu else 'cpu',
                solver=solver, conv_tol=conv_tol)
    if solver == 'iterative':
        info.update(lindep=lindep, max_cycle=max_cycle)
    return channels, info
