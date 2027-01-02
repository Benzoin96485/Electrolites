"""Molecular AILFT from multistate second-order effective Hamiltonians.

The complete set of CASCI roots of each spin is dressed by QD-NEVPT2 (the
symmetrized form with off-diagonal couplings) or by DCD-CAS(2). The matrix is
transformed from the CASCI roots to ligand-field spin functions and fitted as
in ``ailft``. Energies are in hartree. See docs/M4_AILFT_MULTISTATE.md.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
from pyscf import ao2mo, mcscf
from scipy.linalg import block_diag

from electrolites import ailft, ailft_shells as sh, ailft_three as three
from electrolites._population import host, real_array

MODELS = ('qd-nevpt2', 'dcd-cas2')
_OPTIONS = {'qd-nevpt2': {'contraction', 'nfrozen', 'sc_thresh', 'metric', 'thresh',
                          'h_class', 'h_block_size'},
            'dcd-cas2': {'order', 'difference_dedicated', 'nfrozen', 'max_det'}}
DEGENERATE = 1e-7       # Eh, CASCI roots of one level


@dataclass
class MultistateAILFT:
    """Fit of one model. Matrices are keyed by the spin S."""
    model: str
    fit: ailft.LigandField | sh.ShellField
    diagonal: ailft.LigandField | sh.ShellField | None  # QD fit without the couplings
    hamiltonian: dict       # fitted matrix over ailft's spin functions, no core energy
    heff: dict              # total energies and couplings in the CASCI roots
    vectors: dict           # CASCI roots over ailft's spin functions, columns
    e_cas: dict             # total CASCI energies
    energies: dict          # eigenvalues of heff
    splitting: float        # largest splitting of a degenerate CASCI level in heff
    options: dict = field(default_factory=dict)


def to_spin_functions(heff, vectors, *, dimension=None):
    """C H C^T for an effective Hamiltonian over a complete set of roots.

    vectors: the roots in columns over an orthonormal basis of the model
    space. Phases and order of the roots cancel, if heff uses the same ones.
    """
    c = real_array(np, host(vectors), 'root vectors')
    h = real_array(np, host(heff), 'effective Hamiltonian')
    if c.ndim != 2:
        raise ValueError('the root vectors must be a matrix')
    dim = len(c) if dimension is None else dimension
    if c.shape != (dim, dim):
        raise ValueError(f'incomplete set of roots: {c.shape[1]} vectors of length {len(c)}, '
                         f'but the ligand-field space has dimension {dim}')
    if h.shape != (dim, dim) or not np.allclose(h, h.T, atol=1e-9, rtol=0):
        raise ValueError('need one symmetric effective Hamiltonian over all roots')
    if not np.allclose(c.T @ c, np.eye(dim), atol=1e-8, rtol=0):
        raise ValueError('the root vectors must be orthonormal')
    h = c @ h @ c.T
    return (h + h.T)/2


def degenerate_sets(e, tol=DEGENERATE):
    """Slices of consecutive equal energies, with at least two members."""
    cut = [0, *np.flatnonzero(np.diff(e) > tol) + 1, len(e)]
    return [slice(a, b) for a, b in zip(cut, cut[1:]) if b - a > 1]


def _complete(mol, occupied):
    """occupied | an orthonormal basis of the remaining AO space."""
    s = mol.intor_symmetric('int1e_ovlp')
    sc = s @ occupied
    if not np.allclose(occupied.T @ sc, np.eye(sc.shape[1]), atol=1e-8, rtol=0):
        raise ValueError('the orbitals of r must be S-orthonormal')
    w, v = scipy.linalg.eigh(s - sc @ sc.T, s)      # 0 inside, 1 outside
    return np.hstack([occupied, v[:, w > .5]])


def _roots(ham, given, norb, sectors):
    """{S: (energies, vectors over spin functions)}, diagonal and complete."""
    if given is not None and given.keys() != ham.keys():
        raise ValueError(f'give the roots of every spin {sorted(ham)}')
    out = {}
    for s, h in ham.items():
        if given is None:
            out[s] = np.linalg.eigh(h)
            continue
        u = ailft._spin_basis(norb, sectors[s])
        c = real_array(np, host(given[s]), f'S={s} roots')
        if c.ndim != 2 or len(c) != len(u):
            raise ValueError(f'the S={s} roots need one row per determinant ({len(u)})')
        if c.shape[1] != len(h):
            raise ValueError(f'incomplete set of roots for S={s}: {c.shape[1]} given, '
                             f'{len(h)} are needed')
        x = u.T @ c
        if not np.allclose(x.T @ x, np.eye(len(h)), atol=1e-8, rtol=0):
            raise ValueError(f'the S={s} roots are not orthonormal functions of this spin')
        hx = x.T @ h @ x
        if abs(hx - np.diag(np.diag(hx))).max() > 1e-7:
            raise ValueError(f'the S={s} roots are not eigenvectors of the CASCI Hamiltonian '
                             'in the active orbitals of r')
        out[s] = np.diag(hx).copy(), x
    return out


def _casci(ref, mo, ncore, norb, ne, s, e, c):
    """PySCF CASCI object that holds all roots of one spin."""
    mc = mcscf.CASCI(ref, norb, ne, ncore=ncore)
    shape = [ailft.comb(norb, k) for k in ne]
    mc.mo_coeff, mc.converged, mc.verbose = mo, True, 0
    mc.ci = [np.ascontiguousarray(x).reshape(shape)
             for x in (ailft._spin_basis(norb, ne) @ c).T]
    mc.e_tot, mc.fcisolver.spin = np.array(e), round(2*s)
    return mc


def _integrals(ref, mo, ncore, norb, ne, h1, h2, ecore):
    """Require the same CAS Hamiltonian, also when the core is empty."""
    if getattr(ref, 'with_x2c', None) is not None:
        from pyscf.x2c.sfx2c1e import SpinFreeX2CHelper
        if not isinstance(ref.with_x2c, SpinFreeX2CHelper):
            raise NotImplementedError('only spin-free one-electron X2C is supported')
    mc = mcscf.CASCI(ref, norb, ne, ncore=ncore)
    a, e = mc.get_h1eff(mo)
    b = ao2mo.restore(1, mc.get_h2eff(mo), norb)
    for actual, expected in [(a, h1), (b, h2), (e, ecore)]:
        if np.shape(actual) != np.shape(expected) or not np.allclose(
                actual, expected, atol=1e-7, rtol=0):
            raise ValueError('mf is not the reference of r, check the core and active integrals')


def _qd_nevpt2(solvers, backend, options):
    from electrolites.mrpt2_multistate import QDNEVPT2
    mc = next(iter(solvers.values()))
    df = getattr(mc, 'with_df', None)
    # The individual root solves would otherwise build their own fits.
    # Share the solver cache, scoped to this reference and this call only.
    if df is not None:
        if backend == 'cpu':
            from electrolites.caspt2_gpu import _HostDF
            options = dict(options, _host_df=_HostDF(mc.mol, with_df=df))
        else:
            from electrolites.casscf_gpu import GPUDF
            gdf = GPUDF(mc.mol, df.auxbasis)
            a = mc.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
            fitted = host(gdf.ao2mo(a, compact=False))
            if not np.allclose(fitted.reshape((mc.ncas,)*4),
                               ao2mo.restore(1, mc.get_h2eff(), mc.ncas), atol=1.e-8, rtol=0.):
                raise ValueError('GPU and reference density fits differ in the active space')
            options = dict(options, _gdf=gdf)
    out = {}
    for s, mc in solvers.items():
        pt = QDNEVPT2(mc, backend=backend, **options)
        pt.kernel()
        if not pt.converged:
            raise RuntimeError(f'QD-NEVPT2 failed for S={s}')
        out[s] = pt.heff
    return out


def _dcd_cas2(solvers, roots, nelec, options):
    from electrolites.dcdcas import dcdcas2
    mc = next(iter(solvers.values()))
    norb = mc.ncas
    res = dcdcas2(mc, list(solvers), dm_active=np.eye(norb)*nelec/norb,
                  density_fit=getattr(mc, 'with_df', None), **options)
    out = {}
    for s, b in res.blocks.items():
        # from its CASCI roots to ours: both are complete
        mine = np.array([c.ravel() for c in solvers[s].ci])
        x = mine @ b.ci_cas.reshape(mine.shape[1], -1)
        h = b.corrected_hamiltonian if options.get('order', 1) else b.hamiltonian
        out[s] = to_spin_functions(h, x, dimension=len(roots[s][0]))
    return out


def _field_fit(r, norb, nelec, fixed, dense_limit, backend):
    """Set up the spin sectors and the map from dressed matrices to fields."""
    if isinstance(r, ailft.AILFT):
        if fixed is not None:
            raise ValueError('a one-shell calculation keeps its CAS monopole')
        shell = {5: 'd', 7: 'f'}[norb]

        def one(matrices, bare):
            return ailft.fit(matrices, nelec, r.casscf.slater[0], shell=shell)

        return tuple(r.casscf.energies), one
    if not isinstance(r, (sh.TwoShell, three.ThreeShell)):
        raise TypeError('use an AILFT, TwoShell or ThreeShell result')
    fit = r.casci
    ns = len(fit.shells)
    if fit.nelec != nelec or sh._norb(fit.shells) != norb:
        raise ValueError('inconsistent shell or electron count')
    if len(fit.blocks) != 1:
        raise ValueError('multistate AILFT requires one complete CAS block')
    labels = tuple(s.label for s in fit.shells)
    spins = tuple(fit.dimensions if ns == 3 else fit.energies)
    if not spins:
        raise ValueError('the spin sectors must be available')
    # Undo the spin adaptation in PySCF determinant order, then permute
    # to the ORMAS order expected by the two shell fitters.
    transforms = {}
    for s in spins:
        n = ailft._strings(norb, nelec, s)
        dim = ailft.comb(norb, n[0])*ailft.comb(norb, n[1])
        if dim > dense_limit:
            raise ValueError(f'S={s} needs {dim} determinants, more than dense_limit')
        sp = sh._space(fit.blocks[0], nelec, s, dense_limit)
        if sp is None or sp.ndet != dim:
            raise ValueError('multistate AILFT requires a complete CAS in each spin sector')
        transforms[s] = ailft._spin_basis(norb, n)[sp.fci_address()]
    if fixed is None:
        fixed = sh._monopoles(fit.shells, inside=True)
    elif not isinstance(fixed, dict):
        fixed = tuple(fixed)

    def several(matrices, bare):
        corr = {s: [t @ (matrices[s]-bare[s]) @ t.T] for s, t in transforms.items()}
        opts = dict(spins=spins, corrections=corr, fixed=fixed, dense_limit=dense_limit)
        if ns == 3:
            return three.fit(r.h1, r.h2, nelec, labels, backend=backend, **opts)
        return sh.fit(r.h1, r.h2, nelec, labels, **opts)

    return spins, several


def multistate(mf, r, *, model='qd-nevpt2', roots=None, backend='cpu',
               fixed=None, dense_limit=2000, **options):
    """Fit the ligand field of a multistate effective Hamiltonian.

    r: the result of ``ailft``, ``two_shell`` or ``three_shell`` for the same
        reference. Its core, active orbitals and spins are kept.
        The remaining AO space is virtual.
        Use the same density fitting and scalar X2C settings as the fit.
    model: 'qd-nevpt2', options contraction='sc' (default) or 'fic', nfrozen,
        or 'dcd-cas2', options order, difference_dedicated, nfrozen.
    roots: {S: CASCI vectors in columns, over determinants with M = S} in the
        active orbitals of r. The default diagonalizes the complete matrix.
        Every spin of r needs all its roots.
    fixed: multi-shell parameters held at their orbital values or a mapping
        to given values. Default fixes intra-shell monopoles only.
    dense_limit: maximum determinants per multi-shell spin projection.
    """
    if model not in MODELS:
        raise ValueError(f'model must be one of {MODELS}')
    unknown = options.keys() - _OPTIONS[model]
    if unknown:
        raise ValueError(f'unknown options for {model}: {sorted(unknown)}')
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if model == 'dcd-cas2' and backend != 'cpu':
        raise ValueError('DCD-CAS(2) runs on the host')
    mol, norb = mf.mol, r.active.shape[1]
    ncore = r.core.shape[1]
    nelec = mol.nelectron - 2*ncore
    if (isinstance(dense_limit, bool) or not isinstance(dense_limit, (int, np.integer))
            or dense_limit < 1):
        raise ValueError('dense_limit must be a positive integer')
    nfrozen = options.get('nfrozen', 0)
    if isinstance(nfrozen, bool) or not isinstance(nfrozen, (int, np.integer)) \
            or not 0 <= nfrozen <= ncore:
        raise ValueError('nfrozen must count core orbitals')
    spins, fit = _field_fit(r, norb, nelec, fixed, dense_limit, backend)
    sectors = {s: ailft._strings(norb, nelec, s) for s in spins}
    mo = _complete(mol, np.hstack([r.core, r.active]))
    ref = mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf
    _integrals(ref, mo, ncore, norb, sectors[spins[0]], r.h1, r.h2, r.ecore)
    ham = {s: ailft._matrix(r.h1, r.h2, norb, ne) for s, ne in sectors.items()}
    states = _roots(ham, roots, norb, sectors)
    solvers = {s: _casci(ref, mo, ncore, norb, sectors[s], s, e + r.ecore, c)
               for s, (e, c) in states.items()}
    if model == 'qd-nevpt2':
        heff = _qd_nevpt2(solvers, backend, options)
    else:
        heff = _dcd_cas2(solvers, states, nelec, options)

    full, diagonal, split = {}, {}, 0.
    for s, h in heff.items():
        e, c = states[s]
        active = h - r.ecore*np.eye(len(h))
        full[s] = to_spin_functions(active, c, dimension=len(ham[s]))
        diagonal[s] = to_spin_functions(np.diag(np.diag(active)), c)
        order = np.argsort(e, kind='stable')
        for k in degenerate_sets(e[order]):
            i = order[k]
            split = max(split, float(np.ptp(np.linalg.eigvalsh(h[np.ix_(i, i)]))))
    return MultistateAILFT(
        model, fit(full, ham),
        fit(diagonal, ham) if model == 'qd-nevpt2' else None,
        full, heff, {s: c for s, (_, c) in states.items()},
        {s: e + r.ecore for s, (e, _) in states.items()},
        {s: np.linalg.eigvalsh(h) for s, h in heff.items()}, split, dict(options))


def rotate_degenerate(vectors, energies, rng):
    """Random rotations and signs inside degenerate levels, for invariance tests.

    vectors: {S: columns}. energies: {S: ascending CASCI energies}.
    """
    out = {}
    for s, c in vectors.items():
        sets = {k.start: k.stop - k.start for k in degenerate_sets(energies[s])}
        blocks, i = [], 0
        while i < c.shape[1]:
            n = sets.get(i, 1)
            blocks.append(np.linalg.qr(rng.normal(size=(n, n)))[0]
                          * rng.choice([-1., 1.], size=n))
            i += n
        out[s] = c @ block_diag(*blocks)
    return out
