"""Energy decomposition with NOCVs (ETS-NOCV / EDA-NOCV) for HF and KS (J03).

The interaction energy of two or more fragments is split into electrostatic,
Pauli, orbital and dispersion terms. The orbital term is resolved into pairs
of natural orbitals for chemical valence. Fragments may be closed shell, high
spin, or high spin with the excess electrons in the beta channel. A non-optimized
double hybrid adds the scaled RI-MP2 interaction as a separate component.
See docs/M3_EDA_NOCV.md for the equations and the sign conventions.

    res = eda_nocv.eda(mf, [[0, 1, 2, 3], [4, 5, 6, 7]], spins=[1, -1])
    print(eda_nocv.table(res))
    eda_nocv.write_cube(res, 'pair0.cube', pair=0, channel='alpha')

Energies are in Hartree. PySCF and GPU4PySCF mean fields are accepted.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf import gto
from pyscf.data import nist
from pyscf.df.addons import make_auxmol
from pyscf.lib import logger

from ._population import array_module, host

__all__ = ['eda', 'table', 'deformation_density', 'write_cube', 'double_hybrid_parameters',
           'refine_grid']

HARTREE2KCAL = nist.HARTREE2J*nist.AVOGADRO/4184.
PAIR_TOL = 1e-6
_RULES = {'midpoint': ((.5, 1.),),
          'simpson': ((0., 1/6), (.5, 4/6), (1., 1/6)),
          'boole': ((0., 7/90), (.25, 32/90), (.5, 12/90), (.75, 32/90), (1., 7/90))}


@dataclass(frozen=True)
class _AngularGrid:
    elements: frozenset
    original: object

    def __call__(self, charge, radial, n_ang):
        if charge in self.elements:
            return np.full(len(radial), n_ang, dtype=int)
        return self.original(charge, radial, n_ang)


def refine_grid(mf, elements):
    """Disable angular pruning for selected elements before the molecular KS run.

    Modify and return the unconverged mean field. The adduct and fragments
    then use the same angular rule on each selected real or ghost center.
    This can resolve counterpoise electrostatic errors when the local density
    is highly anisotropic near a ghost nucleus. No radial level is changed.
    Pass a symbol, atomic number or iterable of these, e.g. `['Cu', 'Zn']`.
    Settings at other elements and any separate nonlocal grid are preserved.
    """
    if not hasattr(mf, 'grids') or hasattr(mf.mol, 'lattice_vectors'):
        raise ValueError('refine_grid requires a molecular KS mean field')
    if mf.converged or mf.mo_coeff is not None:
        raise ValueError('refine_grid must precede the initial SCF calculation')
    if isinstance(elements, (str, Integral)):
        elements = [elements]
    try:
        numbers = set()
        for item in elements:
            if isinstance(item, str):
                z = gto.charge(item)
            elif isinstance(item, Integral) and not isinstance(item, bool):
                z = int(item)
            else:
                raise ValueError
            numbers.add(z)
    except (KeyError, TypeError, ValueError, IndexError, RuntimeError) as exc:
        raise ValueError('expected element symbols or atomic numbers') from exc
    available = {gto.charge(mf.mol.atom_symbol(i)) for i in range(mf.mol.natm)}
    if not numbers or 0 in numbers or not numbers <= available:
        raise ValueError('select one or more elements present in the molecule')

    grid = mf.grids
    previous = grid.prune
    if callable(previous):
        if isinstance(previous, _AngularGrid):
            numbers.update(previous.elements)
            previous = previous.original
        grid.prune = _AngularGrid(frozenset(numbers), previous)
        grid.reset(mf.mol)
    return mf


# ------------------------------------------------------------ input checks
def _check(mf):
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('EDA-NOCV: molecules only')
    if not (mf.istype('RHF') or mf.istype('UHF')) or mf.istype('ROHF') or mf.istype('GHF'):
        raise NotImplementedError('EDA-NOCV: RHF/RKS or UHF/UKS references only')
    if getattr(mf, '_scf', None) is not None:
        raise ValueError('EDA-NOCV: pass a plain SCF object, not a second-order solver')
    if mol.symmetry:
        raise ValueError('EDA-NOCV: build the molecule with symmetry=False')
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None and (type(solvent).__name__ != 'PCM' or solvent.frozen):
        raise NotImplementedError('EDA-NOCV: PCM with a self-consistent reaction field is the '
                                  'only solvent model')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('EDA-NOCV: X2C Hamiltonians are not supported')
    if not mf.converged:
        raise ValueError('EDA-NOCV: converge the SCF of the complete system first')
    occ = host(mf.mo_occ)
    full = 2. if occ.ndim == 1 else 1.
    if not np.all((occ == 0) | (occ == full)):
        raise NotImplementedError('EDA-NOCV: integer occupations only')


def _partition(mol, fragments, charges, spins):
    frags = [sorted(int(i) for i in f) for f in fragments]
    n = len(frags)
    if n < 2 or any(not f for f in frags):
        raise ValueError('EDA-NOCV: at least two non-empty fragments')
    if sorted(i for f in frags for i in f) != list(range(mol.natm)):
        raise ValueError('EDA-NOCV: every atom must belong to exactly one fragment')
    charges = [0]*n if charges is None else [int(q) for q in charges]
    spins = [0]*n if spins is None else [int(s) for s in spins]
    if len(charges) != n or len(spins) != n:
        raise ValueError('EDA-NOCV: one charge and one spin per fragment')
    if sum(charges) != mol.charge:
        raise ValueError(f'EDA-NOCV: fragment charges add to {sum(charges)}, '
                         f'the molecule has {mol.charge}')
    if sum(spins) != mol.spin:
        raise ValueError(f'EDA-NOCV: signed fragment spins (N_alpha - N_beta) add to '
                         f'{sum(spins)}, the molecule has {mol.spin}')
    for f, q, s in zip(frags, charges, spins):
        ne = int(mol.atom_charges()[f].sum()) - q
        if ne < abs(s) or (ne - s) % 2:
            raise ValueError(f'EDA-NOCV: {ne} electrons and spin {s} do not match')
    return frags, charges, spins


# ---------------------------------------------------- fragments, mean fields
def _own_mol(mol, atoms, charge, spin, coords=None):
    """The fragment with its own nuclei and basis functions only."""
    xyz = mol.atom_coords()[atoms] if coords is None else np.asarray(coords, float)
    if xyz.shape != (len(atoms), 3):
        raise ValueError('EDA-NOCV: relaxed coordinates must be (natm, 3) in Bohr')
    m = gto.Mole()
    m.atom = [(mol.atom_symbol(i), r) for i, r in zip(atoms, xyz)]
    m.unit, m.cart, m.charge, m.spin = 'Bohr', mol.cart, charge, spin
    m.basis, m.ecp, m.verbose = mol._basis, mol._ecp, mol.verbose
    m.stdout, m.max_memory = mol.stdout, mol.max_memory
    m.build(False, False)
    return m


def _ghosted_mol(mol, atoms, charge, spin):
    """The complete basis with nuclei (and ECPs) of ``atoms`` only. Atom labels
    are kept, so the integration grid is that of the complete system."""
    m = mol.copy()
    m._atm = mol._atm.copy()
    ghost = np.setdiff1d(np.arange(mol.natm), atoms)
    m._atm[ghost, gto.CHARGE_OF] = 0
    if len(mol._ecpbas):
        m._ecpbas = mol._ecpbas[np.isin(mol._ecpbas[:, gto.ATOM_OF], atoms)]
    m.charge, m.spin = charge, spin
    m._enuc = None        # cached for the complete system
    return m


def _is_gpu(mf):
    return any(c.__module__.startswith('gpu4pyscf') for c in type(mf).__mro__)


def _detach(mf):
    """A copy whose reset leaves the grids, DF object and caches of ``mf`` alone."""
    new = mf.copy()
    for name in ('grids', 'nlcgrids', 'cphf_grids', 'with_df', '_numint'):
        obj = getattr(mf, name, None)
        if obj is not None:
            setattr(new, name, obj.copy())
    return new


def _unrestricted(mf, mol=None):
    """UHF/UKS with the settings of ``mf``."""
    if mf.istype('UHF'):
        new = _detach(mf)
    elif _is_gpu(mf):
        from .delta_scf import unrestricted
        new = unrestricted(mf, mol)
        new.disp = mf.disp
        if hasattr(mf, 'only_dfj'):
            new.only_dfj = mf.only_dfj
        return new
    else:
        new = _detach(mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf())
    return new if mol is None else new.reset(mol)


def _fragment_scf(mf, mol, conv_tol, reference=None):
    """A fragment SCF object with the settings of ``mf``. ``reference`` =
    (mo_coeff, mo_occ) keeps that state by maximum overlap."""
    if mf.istype('UHF') or mol.spin or reference is not None:
        fm = _unrestricted(mf, mol)
    else:
        fm = _detach(mf).reset(mol)
    df = getattr(mf, 'with_df', None)
    if df is not None:
        # the default auxiliary set follows the basis name: resolve it once
        fm.with_df.auxbasis = make_auxmol(mf.mol, df.auxbasis)._basis
    fm.__dict__.pop('get_occ', None)
    fm.mo_coeff = fm.mo_occ = fm.mo_energy = None
    fm.converged, fm.chkfile, fm.callback = False, None, None
    fm.conv_tol = min(conv_tol, mf.conv_tol)
    if reference is not None:
        if _is_gpu(mf):
            from .delta_scf import mom
            mom(fm, *reference)
        else:
            from pyscf.scf.addons import mom_occ
            mom_occ(fm, *reference)
    return fm


def _run(fm, label, dm0=None, solvent=None):
    if solvent is not None:
        # atoms without nuclear charge keep their spheres
        fm = fm.PCM(solvent.copy().reset(fm.mol))
    fm.kernel(dm0=dm0)
    if not fm.converged:
        raise RuntimeError(f'EDA-NOCV: the SCF of {label} did not converge')
    return fm


def _spin_blocks(mf, xp):
    """[C_alpha,occ, C_beta,occ]."""
    c, o = mf.mo_coeff, mf.mo_occ
    if o.ndim == 1:
        block = xp.asarray(c[:, o > 0])
        return [block, block]
    return [xp.asarray(c[s][:, o[s] > 0]) for s in (0, 1)]


def _dm(blocks, xp):
    return xp.stack([c @ c.T for c in blocks])


def _embed(blocks, idx, nao, xp):
    out = []
    for c in blocks:
        full = xp.zeros((nao, c.shape[1]))
        full[idx] = c
        out.append(full)
    return out


def _reference(blocks, nao, xp):
    """Occupied orbitals as (2, nao, nao) coefficients and 0/1 occupations."""
    mo, occ = xp.zeros((2, nao, nao)), xp.zeros((2, nao))
    for k, c in enumerate(blocks):
        mo[k][:, :c.shape[1]] = c
        occ[k][:c.shape[1]] = 1.
    return mo, occ


def _polarization(mf, dm):
    """PCM polarization energy of spin densities (zero without a solvent)."""
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is None:
        return 0.
    solvent = solvent.copy()
    solvent._intermediates = dict(solvent._intermediates or {})
    return float(solvent._get_vind(dm[0] + dm[1])[0])


def _dispersion(mf):
    return float(mf.get_dispersion()) if mf.do_disp() else 0.


def _atomic_dispersion(mf, info):
    """D3 and D4 depend only on the real atoms of each fragment."""
    from . import adld
    whole = adld.dispersion(mf)
    three = whole.model.endswith('ATM')
    frag = [adld.dispersion(f['mf_own'], atm=three) for f in info]
    return adld.difference(whole, frag, [f['atoms'] for f in info])


# ----------------------------------------------------------- energy functional
class _Functional:
    """HF/KS energy components and Fock matrices of any density of the complete
    system, on the grid and with the integrals of ``mf``."""

    def __init__(self, mf, xp):
        self.mf, self.xp, self.mol = _unrestricted(mf), xp, mf.mol
        for name in ('grids', 'nlcgrids', 'with_df'):
            if getattr(mf, name, None) is not None:
                setattr(self.mf, name, getattr(mf, name))
        self.kin = xp.asarray(self.mol.intor_symmetric('int1e_kin'))
        self.hcore = xp.asarray(mf.get_hcore())

    def j(self, dm):
        return self.xp.asarray(self.mf.get_j(self.mol, dm[0] + dm[1]))

    def __call__(self, dm, vext=None):
        """Energy components with the external potential ``vext`` (default: all
        nuclei) and the Fock matrices."""
        xp = self.xp
        vext = self.hcore - self.kin if vext is None else vext
        v = self.mf.get_veff(self.mol, dm)
        exc, coul = getattr(v, 'exc', None), getattr(v, 'ecoul', None)
        v = xp.asarray(v).view(xp.ndarray)
        tot = dm[0] + dm[1]
        if coul is None:
            coul = .5*float((tot*self.j(dm)).sum())
        if exc is None:
            exc = .5*float((dm*v).sum()) - float(coul)
        e = {'kinetic': float((tot*self.kin).sum()), 'nuclear': float((tot*vext).sum()),
             'coulomb': float(coul), 'xc': float(exc)}
        return e, self.kin + vext + v


# --------------------------------------------------------- Pauli step, NOCVs
def _loewdin(blocks, s, xp):
    """Symmetrically orthonormalized occupied orbitals of the promolecule."""
    out, smallest = [], 1.
    for c in blocks:
        if c.shape[1]:
            w, v = xp.linalg.eigh(c.T @ s @ c)
            smallest = min(smallest, float(w[0]))
            if smallest < 1e-8:
                raise ValueError('EDA-NOCV: the occupied fragment orbitals are linearly '
                                 'dependent')
            c = c @ (v*w**-.5) @ v.T
        out.append(c)
    return out, smallest


def _nocv(c0, c1, s, xp):
    """NOCV pairs of the difference of two projectors of equal rank.

    Corresponding orbitals u, w of the two occupied spaces span planes with
    angle theta. In each plane, |w><w| - |u><u| has eigenvalues +-sin(theta).
    Returns (v, C_minus, C_plus), v > PAIR_TOL in decreasing order."""
    nao, nocc = c0.shape
    if nocc == 0:
        return np.zeros(0), xp.zeros((nao, 0)), xp.zeros((nao, 0))
    a, cos, bt = xp.linalg.svd(c0.T @ s @ c1)
    u, w = c0 @ a, c1 @ bt.T
    n = w - u*cos
    v = xp.sqrt(xp.maximum((n*(s @ n)).sum(0), 0.))
    order = xp.argsort(-v)
    order = order[v[order] > PAIR_TOL]
    v, u, n, cos = xp.minimum(v[order], 1.), u[:, order], n[:, order]/v[order], cos[order]
    if v.size:
        # ordered Gram-Schmidt: removes round-off of the smallest angles
        chol = xp.linalg.cholesky(n.T @ s @ n)
        n = xp.linalg.solve(chol, n.T).T
    phi = np.pi/4 + .5*xp.arctan2(v, cos)
    return (host(v), -u*xp.sin(phi) + n*xp.cos(phi), u*xp.cos(phi) + n*xp.sin(phi))


def _pair_energies(v, cm, cp, op):
    diag = ((cp*(op @ cp)).sum(0) - (cm*(op @ cm)).sum(0))
    return v*host(diag)


def _quadrature(rule):
    if isinstance(rule, str):
        if rule not in _RULES:
            raise ValueError(f'EDA-NOCV: quadrature {sorted(_RULES)} or a number of '
                             'Gauss-Legendre points')
        return _RULES[rule]
    if isinstance(rule, bool) or int(rule) != rule or rule < 1:
        raise ValueError('EDA-NOCV: number of Gauss-Legendre points must be positive')
    x, w = np.polynomial.legendre.leggauss(int(rule))
    return tuple(zip(.5*(x + 1), .5*w))


# ------------------------------------------------------------------ public API
def double_hybrid_parameters(name, *, orca7=False, dh_dispersion=None):
    """Return ``(xc, c_os, c_ss)`` for an EDA reference calculation.

    The default follows ``dhdft.PARAMETERS``. Use ``orca7=True`` for the
    PZ81 local part of P86 and rounded PBE-QIDH and PBE0-2 coefficients.
    Pass the same ``dh_dispersion`` as in ``eda``. For DSD functionals the
    D3(BJ) fit changes the KS functional and MP2 scaling. Pass ``xc``
    to RKS/UKS, or the entire tuple to a double-hybrid driver.
    """
    from ._eda_dh import parameters
    return parameters(name, orca7, dh_dispersion)


def eda(mf, fragments, charges=None, spins=None, counterpoise=True, quadrature='simpson',
        fragment_mf=None, relaxed=None, conv_tol=1e-10, verbose=None, *, adld=None,
        double_hybrid=None, ri_auxbasis=None, frozen=None, fragment_frozen=None,
        mp2_density=None, dh_dispersion=None, preparation_options=None, fragment_dm0=None):
    """Decompose the interaction energy of ``fragments`` in the converged ``mf``.

    fragments : list of atom index lists. They must cover the molecule.
    charges, spins : per fragment. ``spins`` are signed ``N_alpha - N_beta``;
        a negative value puts the excess electrons in the beta channel.
    counterpoise : fragments in the basis (and on the grid) of the complete
        system (True), or in their own basis (False).
    quadrature : 'midpoint', 'simpson', 'boole', or a number of Gauss-Legendre
        points, for the transition-state Fock matrix.
    fragment_mf : optional list of converged UHF/UKS (or None) in the fragment's
        own basis, spin ``abs(spins[i])``, to select a state or the orientation
        of a degenerate one. The state is kept by maximum overlap.
    fragment_dm0 : optional own-basis SCF trial densities (or None) per
        fragment, in sorted atom order with positive local spin. Unlike
        fragment_mf, a trial does not constrain subsequent occupations.
    relaxed : optional list with, per fragment, the energy of the relaxed
        fragment (own basis, Eh), its coordinates (Bohr), or None (rigid).
        Adds the preparation energy. Use 'optimize' for all fragments or as
        individual entries for own-basis ground-state optimization.
    preparation_options : dict with gradient_tol (maximum absolute Cartesian
        gradient in Eh/bohr, default 3e-6) and max_steps (default 80).
    adld : return the atomic D3 or D4 interaction as ``adld`` (docs/M3_ADLD.md).
        Automatic when using D3 or D4. Set False to suppress the atomic table.
    double_hybrid : name in ``double_hybrid_parameters`` matching the converged KS
        functional, or the explicit coefficients ``(c_os, c_ss)``. A
        ``DoubleHybrid`` object can also be passed directly as ``mf``.
    ri_auxbasis : correlation fitting basis, independent of the KS fit.
    frozen : core orbitals per spin in the adduct (default 0, 'auto' for
        chemical cores). ``fragment_frozen`` supplies matching counts per
        fragment when they differ from the chemical partition.
    mp2_density : 'relaxed' (default), 'unrelaxed' or 'none'. The MP2
        correction is a separate interaction component. The NOCV pairs
        retain their KS definition. See docs/M3_EDA_DH.md.
    dh_dispersion : optional 'd3bj', 'd3zero' or 'd4' for a named double
        hybrid, or ``(method, version[, atm])``. Use a dispersion-free
        KS reference. Three-body dispersion defaults to on for D4 only.

    Returns a dict. Energies: ``electrostatic``, ``pauli`` (= ``pauli_kinetic_
    potential`` + ``delta_xc0``), ``orbital``, ``dispersion``, ``numerical``,
    their sum ``interaction``, ``bsse``, ``interaction_uncorrected``, and with
    ``relaxed`` ``preparation`` and ``total``. With a PCM solvent, all SCF
    densities are those in solution, the terms above use the vacuum energy
    functional, and ``solvent`` is the change of the polarization energy, part of
    the sum. ``solvent_components`` splits it into the steps of the
    decomposition. With a double hybrid ``mp2`` is part of ``interaction``
    and ``interaction_ks`` retains the reference value. ``nocv`` holds the pairs per
    channel ('total' for closed shells, else 'alpha' and 'beta')."""
    hybrid = None
    if double_hybrid is not None or (hasattr(mf, 'c_os') and hasattr(mf, '_scf')):
        from . import _eda_dh
        mf, hybrid = _eda_dh.reference(mf, double_hybrid, frozen, ri_auxbasis, dh_dispersion)
    elif any(x is not None for x in (ri_auxbasis, frozen, fragment_frozen, mp2_density,
                                      dh_dispersion)):
        raise ValueError('EDA-NOCV: MP2 options require a double hybrid')
    _check(mf)
    full, solvent = mf, getattr(mf, 'with_solvent', None)
    if solvent is not None:
        mf = full.undo_solvent()        # the functional of the decomposition
    rule = _quadrature(quadrature)
    mol = mf.mol
    frags, charges, spins = _partition(mol, fragments, charges, spins)
    nfrag = len(frags)
    if hybrid is not None:
        if dh_dispersion is not None and mf.do_disp():
            raise ValueError('EDA-NOCV: the reference already has a dispersion correction')
        hybrid = _eda_dh.settings(hybrid, mol, frags, charges, spins,
                                  fragment_frozen, mp2_density, dh_dispersion)
    fragment_mf = [None]*nfrag if fragment_mf is None else list(fragment_mf)
    if len(fragment_mf) != nfrag:
        raise ValueError('EDA-NOCV: fragment_mf needs one entry per fragment')
    guesses = [None]*nfrag if fragment_dm0 is None else list(fragment_dm0)
    if len(guesses) != nfrag:
        raise ValueError('EDA-NOCV: fragment_dm0 needs one entry per fragment')
    if any(g is not None and r is not None for g, r in zip(guesses, fragment_mf)):
        raise ValueError('EDA-NOCV: pass either fragment_dm0 or fragment_mf for a fragment')
    if relaxed is not None or preparation_options is not None:
        from . import _eda_preparation as prep_opt
        relaxed, optimize, grad_tol, max_steps = prep_opt.requests(
            relaxed, fragment_mf, hybrid, preparation_options)
    log = logger.new_logger(mf, verbose)
    xp = array_module(mf.mo_coeff)
    nao = mol.nao
    s = xp.asarray(mf.get_ovlp())
    fun = _Functional(mf, xp)
    aoslice = mol.aoslice_by_atom()

    # fragment states
    info, blocks, vext = [], [], []
    for i, (atoms, q, sp) in enumerate(zip(frags, charges, spins)):
        idx = np.concatenate([np.arange(*aoslice[a, 2:]) for a in atoms])
        ghosted = _ghosted_mol(mol, atoms, q, abs(sp))
        own_mol = _own_mol(mol, atoms, q, abs(sp))
        own = fragment_mf[i]
        if own is None:
            fm = _fragment_scf(mf, own_mol, conv_tol)
            guess = guesses[i]
            if guess is not None:
                guess = xp.asarray(guess)
                shape = (own_mol.nao,)*2
                if fm.istype('UHF'):
                    shape = (2,)+shape
                if (guess.shape != shape or guess.dtype.kind not in 'fiu'
                        or not bool(xp.isfinite(guess).all())
                        or not bool(xp.allclose(guess, guess.swapaxes(-2, -1),
                                                rtol=0., atol=1.e-10))):
                    raise ValueError(f'EDA-NOCV: expected a real symmetric trial density '
                                     f'of shape {shape} for fragment {i}')
                guess = guess.astype(float, copy=False)
            own = _run(fm, f'fragment {i}', guess, solvent)
        else:
            _check(own)
            if (getattr(own, 'with_solvent', None) is None) != (solvent is None):
                raise ValueError(f'EDA-NOCV: fragment_mf[{i}] and the complete system need the '
                                 'same solvent model')
            if (own.mol.nelectron != own_mol.nelectron or own.mol.spin != abs(sp)
                    or own.mol.nao != own_mol.nao or not own.istype('UHF')
                    or getattr(own, 'xc', None) != getattr(mf, 'xc', None)
                    or not np.allclose(own.mol.intor('int1e_ovlp'),
                                       own_mol.intor('int1e_ovlp'), atol=1e-8)
                    or not np.allclose(own.mol.atom_coords(), own_mol.atom_coords(),
                                       atol=1e-8)):
                raise ValueError(f'EDA-NOCV: fragment_mf[{i}] is not a UHF/UKS of fragment '
                                 f'{i} at the same geometry, basis, functional and spin')
        # external potential of the fragment in the complete basis
        v = xp.asarray(_detach(mf).reset(ghosted).get_hcore(ghosted)) - fun.kin
        vext.append(v)
        block = _embed(_spin_blocks(own, xp), idx, nao, xp)
        e_disp = _dispersion(own)
        e_own = float(own.e_tot)
        fm, e_scf = own, e_own
        if counterpoise:
            dm0 = _dm(block, xp)
            ref = None if fragment_mf[i] is None else _reference(block, nao, xp)
            fm = _fragment_scf(mf, ghosted, conv_tol, ref)
            fm.disp = False
            fm = _run(fm, f'fragment {i} with ghosts',
                      dm0 if fm.istype('UHF') else dm0[0] + dm0[1], solvent)
            block = _spin_blocks(fm, xp)
            e_scf = float(fm.e_tot) + e_disp
        e_pol = 0.
        if solvent is not None:
            e_pol = _polarization(fm, _dm(_spin_blocks(fm, xp), xp))
        if sp < 0:
            block = block[::-1]
        blocks.append(block)
        info.append({'atoms': frags[i], 'charge': q, 'spin': sp, 'mf': fm, 'mf_own': own,
                     'energy': e_scf, 'energy_own': e_own, 'dispersion': e_disp,
                     'solvent': e_pol})
    defect = float(abs(fun.hcore - fun.kin - sum(vext)).max())
    if defect > 1e-8:
        raise NotImplementedError('EDA-NOCV: the core Hamiltonian is not a sum of the kinetic '
                                  f'energy and fragment nuclear potentials (defect {defect:.1e})')

    # frozen fragments
    dms = [_dm(b, xp) for b in blocks]
    vj = [fun.j(d) for d in dms]
    zs, xyz = mol.atom_charges(), mol.atom_coords()
    pair = np.zeros((nfrag, nfrag))
    for i in range(nfrag):
        for k in range(i):
            ti, tk = dms[i][0] + dms[i][1], dms[k][0] + dms[k][1]
            r = np.linalg.norm(xyz[frags[i]][:, None] - xyz[frags[k]][None], axis=2)
            nn = float((zs[frags[i]][:, None]*zs[frags[k]][None]/r).sum())
            pair[i, k] = pair[k, i] = nn + float((ti*vext[k]).sum() + (tk*vext[i]).sum()
                                                 + (ti*vj[k]).sum())
    electrostatic = float(pair.sum())/2

    def nuclear(m):
        return float(gto.mole.energy_nuc(m))

    frozen = [fun(d, v)[0] for d, v in zip(dms, vext)]
    refit = 0.
    for f, e, atoms, q in zip(info, frozen, frags, charges):
        ghosted = _ghosted_mol(mol, atoms, q, abs(f['spin']))
        refit += (f['energy'] - f['dispersion'] - f['solvent']
                  - (sum(e.values()) + nuclear(ghosted)))
    enuc = nuclear(mol)

    def total(e):
        return sum(e.values()) + enuc

    promolecule = xp.stack([sum(d[k] for d in dms) for k in (0, 1)])
    e_sum = fun(promolecule)[0]
    delta_xc0 = e_sum['xc'] - sum(e['xc'] for e in frozen)

    # antisymmetrized promolecule and adduct
    c0, smallest = _loewdin([xp.hstack([b[k] for b in blocks]) for k in (0, 1)], s, xp)
    c1 = _spin_blocks(mf, xp)
    dm0, dm1 = _dm(c0, xp), _dm(c1, xp)
    e0, f0 = fun(dm0)
    e1, f1 = fun(dm1)
    e_disp = _dispersion(mf)
    g1 = _polarization(full, dm1)
    defect = float(mf.e_tot) - e_disp - g1 - total(e1)
    if abs(defect) > 1e-6:
        raise RuntimeError('EDA-NOCV: the energy functional of the complete system is not '
                           f'reproduced ({defect:.1e} Eh); check SCF settings and convergence')
    refit = defect - refit
    pauli_tilde = total(e0) - total(e_sum)
    orbital = total(e1) - total(e0)

    # transition-state Fock matrix and NOCV pairs
    ddm = dm1 - dm0
    f_ts = xp.zeros_like(f0)
    for x, w in rule:
        f_ts += w*(f0 if x == 0 else f1 if x == 1 else fun(dm0 + x*ddm)[1])
    orbital_ts = float((ddm*f_ts).sum())
    closed = mol.spin == 0 and bool(abs(ddm[0] - ddm[1]).max() < 1e-9
                                    and abs(dm0[0] - dm0[1]).max() < 1e-9)
    nocv = {}
    for k, name in enumerate(('total',) if closed else ('alpha', 'beta')):
        v, cm, cp = _nocv(c0[k], c1[k], s, xp)
        fac = 2. if closed else 1.
        e = _pair_energies(v, cm, cp, f_ts[k])*fac
        t = _pair_energies(v, cm, cp, fun.kin)*fac
        nocv[name] = {'eigenvalues': v*fac, 'minus': cm, 'plus': cp, 'energies': e,
                      'kinetic': t, 'potential': e - t}

    e_frag = sum(f['energy'] for f in info)
    e_own = sum(f['energy_own'] for f in info)
    interaction = float(mf.e_tot) - e_frag
    res = {'electrostatic': electrostatic, 'electrostatic_pairs': pair,
           'pauli': pauli_tilde + delta_xc0, 'pauli_kinetic_potential': pauli_tilde,
           'delta_xc0': delta_xc0, 'orbital': orbital,
           'dispersion': e_disp - sum(f['dispersion'] for f in info),
           'numerical': refit, 'interaction': interaction,
           'pauli_components': {k: e0[k] - e_sum[k] for k in e0},
           'orbital_components': {k: e1[k] - e0[k] for k in e0},
           'orbital_ts': orbital_ts, 'quadrature_residual': orbital - orbital_ts,
           'pair_residual': orbital_ts - sum(float(n['energies'].sum()) for n in nocv.values()),
           'quadrature': quadrature, 'counterpoise': bool(counterpoise),
           'interaction_uncorrected': float(mf.e_tot) - e_own,
           'bsse': e_own - e_frag if counterpoise else None,
           'smallest_overlap': smallest, 'nocv': nocv, 'fragments': info, 'mol': mol,
           'dm_promolecule': promolecule, 'dm_orthogonal': dm0, 'dm_adduct': dm1,
           'orbitals_orthogonal': c0}
    if solvent is not None:
        g = [sum(f['solvent'] for f in info), _polarization(full, promolecule),
             _polarization(full, dm0), g1]
        res['solvent'] = g1 - g[0]
        res['solvent_components'] = {'promolecule': g[1] - g[0], 'pauli': g[2] - g[1],
                                     'orbital': g1 - g[2]}
    if hybrid is not None and hybrid.dispersion is not None:
        hybrid.dispersion.add(res, adld)
    elif adld or (adld is None and mf.do_disp()):
        res['adld'] = _atomic_dispersion(mf, info)
    if hybrid is not None:
        hybrid.add(res, full)
    if relaxed is not None:
        prep = []
        if optimize:
            res['optimizations'] = [None]*nfrag
        for i, r in enumerate(relaxed):
            if r is None:
                prep.append(0.)
                continue
            if isinstance(r, str):
                result = prep_opt.optimize(info[i], i, grad_tol, max_steps)
                res['optimizations'][i] = result
                e = result['energy']
            elif np.ndim(r) == 0:
                e = float(r)
            else:
                m = _own_mol(mol, frags[i], charges[i], abs(spins[i]), r)
                fm = _run(_fragment_scf(mf, m, conv_tol), f'relaxed fragment {i}', solvent=solvent)
                e = float(fm.e_tot)
                if hybrid is not None:
                    e += hybrid.contribution(fm, hybrid.cores[i]).energy
                    if hybrid.dispersion is not None:
                        e += hybrid.dispersion.evaluate(m).energy
            prep.append(info[i]['energy_own'] - e)
        res['preparation_fragments'] = np.array(prep)
        res['preparation'] = float(sum(prep))
        res['total'] = res['preparation'] + res['interaction']
    log.note('%s', table(res))
    if abs(res['quadrature_residual']) > 1e-4:
        log.warn('EDA-NOCV: quadrature residual %.2e Eh. The pair energies do not add to the '
                 "orbital term; use quadrature='boole' or Gauss-Legendre points",
                 res['quadrature_residual'])
    return res


def table(res, pairs=6):
    """Text summary in Eh and kcal/mol with the leading NOCV pairs."""
    rows = [('Electrostatic', 'electrostatic'), ('Pauli', 'pauli'),
            ('  kinetic + potential', 'pauli_kinetic_potential'),
            ('  delta E0(XC)', 'delta_xc0'), ('Orbital', 'orbital'),
            ('Dispersion', 'dispersion'), ('Solvent polarization', 'solvent'),
            ('MP2 correlation', 'mp2'), ('  opposite spin', 'mp2_os'),
            ('  same spin', 'mp2_ss'),
            ('Grid/auxiliary basis', 'numerical'), ('Interaction', 'interaction'),
            ('  BSSE', 'bsse'), ('    MP2 part', 'mp2_bsse'),
            ('  without counterpoise', 'interaction_uncorrected'),
            ('Preparation', 'preparation'), ('Total', 'total'),
            ('Quadrature residual', 'quadrature_residual')]
    out = ['EDA-NOCV'.ljust(28) + 'Eh'.rjust(16) + 'kcal/mol'.rjust(12)]
    for label, key in rows:
        if res.get(key) is not None:
            out.append(f'{label:28s}{res[key]:16.8f}{res[key]*HARTREE2KCAL:12.3f}')
    for name, n in res['nocv'].items():
        out.append(f'NOCV pairs, {name}: +-v, dE, dT, dV (kcal/mol)')
        for row in list(zip(n['eigenvalues'], n['energies'], n['kinetic'],
                            n['potential']))[:pairs]:
            v, e, t, u = row
            out.append(f'{v:10.5f}' + ''.join(f'{x*HARTREE2KCAL:12.3f}' for x in (e, t, u)))
        out.append(f'  sum of {len(n["energies"])}: {n["energies"].sum()*HARTREE2KCAL:.3f}')
    if 'adld' in res:
        from .adld import table as atoms
        out.append('Dispersion interaction by atom')
        out.append(atoms(res['adld']))
    return '\n'.join(out)


def deformation_density(res, pair=None, channel=None, kind='orbital'):
    """AO density matrix of a deformation density.

    ``kind='pauli'``: orthogonalized minus superposed fragment densities.
    ``kind='orbital'``: adduct minus orthogonalized promolecule, or one NOCV
    pair ``pair`` of ``channel``. Without ``channel`` the spins are summed.
    ``kind='mp2'`` gives the change of the correlation-only densities,
    'mp2_orca' includes the Pauli deformation as in ORCA's DP*.mp2, and
    'double_hybrid' adds both to the orbital deformation."""
    if kind not in ('orbital', 'pauli', 'mp2', 'mp2_orca', 'double_hybrid'):
        raise ValueError("EDA-NOCV: unknown deformation density kind")
    if pair is None or kind != 'orbital':
        if pair is not None:
            raise ValueError('EDA-NOCV: NOCV pairs belong to the orbital term')
        if kind == 'orbital':
            d = res['dm_adduct'] - res['dm_orthogonal']
        elif kind == 'pauli':
            d = res['dm_orthogonal'] - res['dm_promolecule']
        else:
            if 'dm_mp2_correction' not in res:
                raise ValueError('EDA-NOCV: compute an MP2 density for this deformation')
            d = res['dm_mp2_correction']
            if kind != 'mp2':
                final = res['dm_orthogonal'] if kind == 'mp2_orca' else res['dm_adduct']
                d = d + (final - res['dm_promolecule'])
        if channel in (None, 'total'):
            return d[0] + d[1]
        if channel not in ('alpha', 'beta'):
            raise ValueError("EDA-NOCV: channel is 'alpha', 'beta' or 'total'")
        return d[{'alpha': 0, 'beta': 1}[channel]]
    if channel is None and 'total' in res['nocv']:
        channel = 'total'
    if channel not in res['nocv']:
        raise ValueError(f"EDA-NOCV: channel must be one of {list(res['nocv'])}")
    n = res['nocv'][channel]
    if not 0 <= pair < len(n['eigenvalues']):
        raise ValueError(f'EDA-NOCV: no NOCV pair {pair}')
    v, m, p = float(n['eigenvalues'][pair]), n['minus'][:, pair], n['plus'][:, pair]
    return v*(p[:, None]*p[None] - m[:, None]*m[None])


def write_cube(res, outfile, pair=None, channel=None, kind='orbital', **box):
    """Write a deformation density (see :func:`deformation_density`) as a cube
    file and return the values. ``box``: nx, ny, nz, resolution, margin."""
    dm = deformation_density(res, pair, channel, kind)
    if array_module(dm) is np:
        from pyscf.tools import cubegen
    else:
        from . import cubegen_gpu as cubegen
    return cubegen.density(res['mol'], str(outfile), dm, **box)
