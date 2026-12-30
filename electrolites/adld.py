"""Atomic London dispersion energies and LED dispersion interaction densities.

Energies are in hartree. See docs/M3_ADLD.md and docs/M3_ADLD_DID.md.
"""
import ctypes
from dataclasses import dataclass, field

import numpy as np

from ._population import array_module, host, real_array

__all__ = ['Decomposition', 'dispersion', 'library_model', 'decompose', 'difference', 'table',
           'local', 'local_solver', 'interaction_density', 'interaction_density_solver',
           'density', 'write_cube', 'nonlocal_vv10']


@dataclass
class Decomposition:
    """``shares[A, B]`` is the part of the A-B energy assigned to atom A.

    The sum is ``energy``."""
    mol: object
    shares: np.ndarray
    model: str
    three_body: np.ndarray = None      # part of shares, D3(ATM) and D4
    constant: float = 0.               # VV10 beta*N, excluded from shares
    details: dict = field(default_factory=dict)

    @property
    def energy(self):
        return float(self.shares.sum())

    @property
    def atoms(self):
        """Atomic dispersion energies."""
        return self.shares.sum(axis=1)

    @property
    def pairs(self):
        """Symmetric matrix of complete pair energies. The energy is the sum of
        its upper triangle, including the diagonal."""
        p = self.shares + self.shares.T
        p[np.diag_indices(len(p))] *= .5
        return p

    def fragments(self, groups):
        """Upper-triangular energies within and between groups of atoms.

        A three-body energy enters with one third for each of its atom pairs."""
        label = _labels(len(self.shares), groups)
        out = np.zeros((len(groups),)*2)
        a, b = np.triu_indices(len(self.shares))
        i, j = label[a], label[b]
        np.add.at(out, (np.minimum(i, j), np.maximum(i, j)), self.pairs[a, b])
        return out


def _labels(natm, groups):
    from .dlpno.fragments import _partition
    return _partition(natm, groups, 'atom')


# ------------------------------------------------------------------- D3 and D4
def library_model(mol, model, name='D'):
    """Decompose a ``DFTD3Dispersion`` or ``DFTD4Dispersion`` object of PySCF."""
    from pyscf.dispersion import dftd3, dftd4
    d3 = isinstance(model, dftd3.DFTD3Dispersion)
    if not d3 and not isinstance(model, dftd4.DFTD4Dispersion):
        raise ValueError('ADLD: expected a dftd3 or dftd4 model of pyscf.dispersion')
    # PySCF installs the native pointer return types on these handles.
    # Loading a second CDLL can leave the ctypes default integer return type.
    lib = dftd3.libdftd3 if d3 else dftd4.libdftd4
    prefix = 'dftd3' if d3 else 'dftd4'
    check = dftd3.error_check if d3 else dftd4.error_check
    n = mol.natm
    # The native routine writes model.natm**2 entries to each buffer.
    if model.natm != n:
        raise ValueError('ADLD: the model and molecule have different atom counts')
    two, three = np.zeros((n, n)), np.zeros((n, n))
    err = getattr(lib, prefix + '_new_error')()
    try:
        getattr(lib, prefix + '_get_pairwise_dispersion')(
            err, model._mol, model._disp, model._param,
            two.ctypes.data_as(ctypes.c_void_p), three.ctypes.data_as(ctypes.c_void_p))
        check(err)
    finally:
        getattr(lib, prefix + '_delete_error')(ctypes.byref(err))
    total = float(model.get_dispersion()['energy'])
    out = Decomposition(mol, two + three, name, three)
    if not np.isfinite(total) or not np.isfinite(out.energy):
        raise RuntimeError('ADLD: nonfinite dispersion energy')
    if abs(out.energy - total) > 1e-12*max(1, n) + 1e-10*abs(total):
        raise RuntimeError(f'ADLD: pair energies add to {out.energy}, the model gives {total}')
    return out


def dispersion(mf, atm=None):
    """ADLD of the D3 or D4 correction of a mean field.

    ``atm`` switches the three-body term. The default follows the energy of the
    mean field. (PySCF 2.13 evaluates D4 without this term, GPU4PySCF with it.)"""
    from pyscf.dispersion import dftd3, dftd4
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('ADLD: molecules only')
    if not mf.do_disp():
        raise ValueError('ADLD: the mean field has no D3 or D4 correction (set mf.disp)')
    xc = getattr(mf, 'xc', 'hf')
    if any(c.__module__.startswith('gpu4pyscf') for c in type(mf).__mro__):
        from gpu4pyscf.scf import dispersion as rules
        method, version, three = rules.parse_disp(xc, mf.disp)
    else:
        from pyscf.scf import dispersion as rules
        version, three = rules.check_disp(mf), False
        method = rules.parse_disp(xc)[0]

    def model(flag):
        cls = dftd4.DFTD4Dispersion if version[:2] == 'd4' else dftd3.DFTD3Dispersion
        name = version + ('+ATM' if flag else '')
        return library_model(mol, cls(mol, xc=method, version=version, atm=flag), name)
    if atm is not None:
        return model(bool(atm))
    target = float(mf.get_dispersion())
    for flag in (three, not three):
        out = model(flag)
        if abs(out.energy - target) < 1e-10:
            return out
    raise RuntimeError('ADLD: the dispersion energy of the mean field is not reproduced')


def decompose(mf, model=None):
    """D3/D4 or VV10 decomposition, preferring D3/D4 when both are enabled."""
    if model == 'nl' or (model is None and not mf.do_disp()
                         and hasattr(mf, 'do_nlc') and mf.do_nlc()):
        return nonlocal_vv10(mf)
    if model not in (None, 'd'):
        raise ValueError("ADLD: model is 'd' or 'nl'")
    if not mf.do_disp():
        raise ValueError('ADLD: the mean field has no dispersion model (set mf.disp)')
    return dispersion(mf)


def difference(whole, parts, atoms=None):
    """``whole`` minus ``parts``, atom by atom.

    ``atoms[k]`` lists the atoms of ``whole`` that correspond to the atoms of
    ``parts[k]``. Without it every part has all atoms of ``whole``, for example
    another geometry or a fragment with ghost atoms."""
    n = len(whole.shares)
    atoms = [range(n)]*len(parts) if atoms is None else [list(a) for a in atoms]
    if len(atoms) != len(parts):
        raise ValueError('ADLD: one atom list per part')
    three = [d.three_body for d in (whole, *parts)]
    out = whole.shares.copy()
    three3 = None if whole.three_body is None else whole.three_body.copy()
    symbols = [whole.mol.atom_pure_symbol(i) for i in range(n)]
    for part, idx, t in zip(parts, atoms, three[1:]):
        if part.model != whole.model:
            raise ValueError(f'ADLD: different models, {whole.model} and {part.model}')
        if part.details.get('parameters') != whole.details.get('parameters'):
            raise ValueError('ADLD: different decomposition parameters')
        m = len(part.shares)
        if len(idx) != m or len(set(idx)) != m or any(not 0 <= i < n for i in idx):
            raise ValueError('ADLD: the atom list does not match the part')
        if [part.mol.atom_pure_symbol(i) for i in range(m)] != [symbols[i] for i in idx]:
            raise ValueError('ADLD: the elements do not match')
        out[np.ix_(idx, idx)] -= part.shares
        if three3 is not None:
            three3[np.ix_(idx, idx)] -= t
    params = whole.details.get('parameters')
    return Decomposition(whole.mol, out, whole.model, three3,
                         constant=whole.constant - sum(p.constant for p in parts),
                         details={} if params is None else {'parameters': params})


def table(d, unit=627.5094740631):
    """Text table of the atomic contributions, Eh and kcal/mol."""
    out = [f'ADLD ({d.model})'.ljust(16) + 'Eh'.rjust(16) + 'kcal/mol'.rjust(12)]
    for i, e in enumerate(d.atoms):
        out.append(f'{i:4d} {d.mol.atom_symbol(i):11s}{e:16.9f}{e*unit:12.4f}')
    out.append(f'{"Sum":16s}{d.energy:16.9f}{d.energy*unit:12.4f}')
    return '\n'.join(out)


# --------------------------------------------------------- LED, HFLD and DLPNO
def _orbital_populations(s, population, tails, cutoff):
    """Atomic fractions (natm, nlmo) of normalized occupied spatial orbitals."""
    if not np.isfinite(cutoff) or cutoff < 0.:
        raise ValueError('ADLD: cutoff must be finite and nonnegative')
    c, ovlp = np.asarray(s.orb.C_lmo), np.asarray(s.orb.S)
    if population == 'loewdin':
        w, v = np.linalg.eigh(ovlp)
        gross = ((v*np.sqrt(np.maximum(w, 0.))) @ (v.T @ c))**2
    elif population == 'mulliken':
        gross = c*(ovlp @ c)
    else:
        raise ValueError("ADLD: population is 'loewdin' or 'mulliken'")
    if tails not in ('fragment', 'molecule'):
        raise ValueError("ADLD: tails is 'fragment' or 'molecule'")
    plan = s.fragment_plan
    pop = np.zeros((len(plan.atom_fragment), s.n))
    np.add.at(pop, s.bf_atom, gross)
    if tails == 'fragment':
        pop[plan.atom_fragment[:, None] != plan.lmo_fragments] = 0.
    # Keep signed Mulliken populations in the unfiltered limit.
    if cutoff:
        pop[pop < cutoff] = 0.
    total = pop.sum(axis=0)
    if not np.all(np.isfinite(total) & (total > 1e-14)):
        raise ValueError('ADLD: the population cutoff or fragment restriction removes an orbital')
    return pop/total


def _ledger(driver):
    """Access both halves of a *completed* calculation, including weak-only HFLD."""
    s = getattr(driver, 'solver', None)
    if s is not None and getattr(driver, 'excitations', None) is not None:
        return s, driver.excitations, ('dipole', 'sc_lmp2', 'hfld_weak', 'hfld_trunc'), driver.weak
    if s is not None and getattr(driver, 'led', None) is not None:
        return (s, driver.led.strong, ('dipole', 'sc_lmp2', 'weak', 'pno_trunc'),
                np.triu(driver.led.weak, 1))
    raise ValueError('ADLD: run HFLD, or DLPNO_CCSD_T with led=True, first')


def _check_sum(lhs, rhs, name):
    if not np.allclose(lhs, rhs, rtol=1e-11, atol=1e-10):
        raise RuntimeError(f'ADLD: orbital contributions do not reconstruct {name}')


def _dispersion(s, strong, weak_names, weak, *, fragments=None, omega=None, expected=None):
    """Reduce sparse directed entries and unordered distant pairs without dense LMO matrices."""
    from .dlpno.fragments import _index
    plan = s.fragment_plan
    if not getattr(plan, 'led_requested', False):
        raise ValueError('ADLD: request LED before running the solver')
    nfrag, f = plan.nfrag, plan.lmo_fragments
    if fragments is not None:
        try:
            x, y = sorted(_index(a, nfrag, 'fragment') for a in fragments)
            if x == y:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError('DID: give two different fragment indices') from None
    energy, corr = np.zeros(s.n), np.zeros(s.n)
    strong_sum = np.zeros((nfrag, nfrag))
    weak_sum = np.zeros_like(strong_sum)
    # For atomic shares first contract the second end of every selected pair.
    # The transpose below then assigns the remaining half to the other end.
    if omega is not None:
        projected = np.zeros_like(omega.T)

    def add(i, j, e, totals):
        a, b = np.minimum(f[i], f[j]), np.maximum(f[i], f[j])
        keep = a != b
        np.add.at(totals, (a[keep], b[keep]), e[keep])
        if totals is weak_sum and not weak:
            return
        if fragments is not None:
            keep &= (a == x) & (b == y)
        i, j, e = i[keep], j[keep], e[keep]
        np.add.at(energy, i, .5*e)
        np.add.at(energy, j, .5*e)
        if omega is not None and len(i):
            if np.all(i == i[0]):  # e.g. one distant row
                projected[i[0]] += omega[:, j] @ e
            else:
                from scipy.sparse import coo_matrix
                projected[:] += coo_matrix((e, (i, j)), (s.n, s.n)) @ omega.T

    if strong.interfragment:
        i, j = np.array(list(strong.interfragment), dtype=int).T
        add(i, j, np.fromiter((p.dispersion for p in strong.interfragment.values()), float),
            strong_sum)
    if hasattr(strong, 'dispersion'):
        _check_sum(strong_sum, strong.dispersion, 'strong LED dispersion')

    def entries():
        for name, (i, j, e) in plan.orbital_pairs.items():
            yield name, i, j, e
        if 'dipole' in weak_names:
            for i, j, e in plan.distant_pairs(s):
                yield 'dipole', i, j, e

    for name, i, j, e in entries():
        if name in weak_names:
            add(i, j, e, weak_sum)
        if omega is not None and plan.subsystem is None:
            # CCSD pair correlation for the optional atomwise triples ratio.
            # Include intrafragment terms and the entire weak-pair correction.
            np.add.at(corr, i, .5*e)
            np.add.at(corr, j, .5*e)
    if expected is not None:
        _check_sum(weak_sum, expected, 'weak LED dispersion')
    if omega is None:
        return energy
    shares = .5*(omega @ projected)
    shares = shares + shares.T
    _check_sum(shares.sum(axis=1), omega @ energy, 'atomic dispersion')
    details = dict(strong=float(strong_sum.sum()), weak=float(weak_sum.sum()),
                   populations=omega, orbital_energies=energy)
    if plan.subsystem is None and 'lccsd' in plan.orbital_pairs:
        details['correlation'] = omega @ corr
    return shares, details


def local_solver(solver, strong, weak_names, population='loewdin', tails='fragment', cutoff=.1,
                 weak=True, triples=None, *, expected_weak=None):
    """As `local` for a solver retaining LED data, e.g. the host reference solver."""
    plan = solver.fragment_plan
    if not getattr(plan, 'led_requested', False):
        raise ValueError('ADLD: request LED before running the solver')
    omega = _orbital_populations(solver, population, tails, cutoff)
    shares, details = _dispersion(solver, strong, weak_names, weak, omega=omega,
                                  expected=expected_weak)
    if triples is not None:
        if triples != 'scaled':
            raise ValueError("ADLD: triples is None or 'scaled'")
        if 'correlation' not in details or not plan.orbital_triples:
            raise ValueError('ADLD: triples need a DLPNO-CCSD(T) calculation')
        c = details['correlation']
        t = details['triples'] = omega @ sum(plan.orbital_triples.values())
        if 't' in solver.e:
            _check_sum(t.sum(), solver.e['t'], 'triples correlation')
        nonzero = abs(c) > 1e-14
        if np.any(~nonzero & (abs(t) > 1e-14) & (np.max(abs(shares), axis=1) > 1e-14)):
            raise ValueError('ADLD: undefined triples ratio for an atom with zero correlation')
        scale = 1 + np.divide(t, c, out=np.zeros_like(t), where=nonzero)
        shares *= scale[:, None]
    details['parameters'] = (population, tails, cutoff, weak, triples)
    return Decomposition(solver.mol, shares, 'LED', details=details)


def local(driver, population='loewdin', tails='fragment', cutoff=.1, weak=True, triples=None):
    """Atomic LED dispersion of a completed DLPNO_CCSD_T(led=True) or HFLD.

    Split each interfragment dispersion pair equally between its occupied
    orbitals, then partition each electron with normalized Löwdin or Mulliken
    fractions. `tails='fragment'` uses only atoms on the orbital's fragment,
    `'molecule'` uses all atoms. `cutoff=0` disables population filtering.
    `weak=False` selects the strong dispersion. `triples='scaled'` adds an
    atomic estimate from the ratio of triples and CCSD pair correlation.
    """
    s, strong, names, expected = _ledger(driver)
    return local_solver(s, strong, names, population, tails, cutoff, weak, triples,
                        expected_weak=expected)


def _points(coords):
    xp = array_module(coords)
    coords = real_array(xp, coords, 'grid coordinates')
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError('grid coordinates must have shape (n, 3) in bohr')
    return xp, coords


def _ao_evaluator(mol, xp):
    """Build the GPU AO ordering once, also when a full cube spans many blocks."""
    from functools import partial
    if xp is np:
        from pyscf.dft.numint import eval_ao
        return partial(eval_ao, mol)
    from gpu4pyscf.dft.numint import eval_ao, _GDFTOpt
    return partial(eval_ao, mol, gdftopt=_GDFTOpt.from_mol(mol))


def interaction_density_solver(solver, strong, weak_names, coords, fragments=None, weak=True,
                               *, expected_weak=None):
    """As `interaction_density` for a solver retaining LED data."""
    e = _dispersion(solver, strong, weak_names, weak, fragments=fragments,
                    expected=expected_weak)
    xp, coords = _points(coords)
    eval_ao = _ao_evaluator(solver.mol, xp)
    energy = xp.asarray(e)
    c = xp.asarray(solver.orb.C_lmo)
    out = xp.empty(len(coords))
    for p in range(0, len(coords), 8192):
        block = slice(p, p + 8192)
        out[block] = (eval_ao(coords[block]) @ c)**2 @ energy
    return out


def interaction_density(driver, coords, fragments=None, weak=True):
    """LED dispersion interaction density Γ(r) in Eh/bohr³.

    At NumPy or CuPy points `coords` (bohr), sum half of each pair's
    dispersion energy times the two unit-normalized occupied orbital densities.
    `fragments=(X, Y)` selects one pair of zero-based fragments. `weak=False`
    restricts the sum to strong pairs. Triples are excluded.
    """
    s, strong, names, expected = _ledger(driver)
    return interaction_density_solver(s, strong, names, coords, fragments, weak,
                                      expected_weak=expected)


def density(d, coords, alpha=.5):
    """Normalized Gaussian representation of atomic energies, in Eh/bohr³.

    `coords` in bohr, `alpha` in bohr⁻². Use `interaction_density` for the
    separate orbital-based LED density.
    """
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('ADLD: alpha must be finite and positive')
    xp, coords = _points(coords)
    out = xp.zeros(len(coords))
    for e, r in zip(d.atoms, xp.asarray(d.mol.atom_coords()), strict=True):
        out += e*xp.exp(-alpha*((coords - r)**2).sum(axis=1))
    return out*(alpha/np.pi)**1.5


def write_cube(d, outfile, alpha=.5, nx=80, ny=80, nz=80, resolution=None, margin=6., **did):
    """Write and return a cube (Eh/bohr³) of `density` or `interaction_density`.

    Give a Decomposition for atomic Gaussians or a completed LED/HFLD driver
    for the orbital DID. `did` options (`fragments`, `weak`) apply only to DID.
    """
    from pyscf.tools.cubegen import Cube
    atomic = isinstance(d, Decomposition)
    cube = Cube(d.mol if atomic else _ledger(d)[0].mol, nx, ny, nz, resolution, margin)
    if atomic:
        if did:
            raise TypeError(f'ADLD: unknown options {sorted(did)}')
        values = density(d, cube.get_coords(), alpha)
    else:
        if alpha != .5:
            raise TypeError('DID uses orbital densities and has no Gaussian exponent')
        values = interaction_density(d, cube.get_coords(), **did)
    values = values.reshape(cube.nx, cube.ny, cube.nz)
    name = 'London dispersion density' if atomic else 'Dispersion interaction density'
    cube.write(values, str(outfile), comment=f'{name} (Eh/bohr^3)')
    return values


# -------------------------------------------------------------------- VV10 / NL
def _nl_parameters(mf, params):
    if params is None:
        if not hasattr(mf, 'xc') or not mf.do_nlc():
            raise ValueError('ADLD: no nonlocal functional, give params=(b, C)')
        ni = mf._numint
        terms = ni.nlc_coeff(mf.xc if ni.libxc.is_nlc(mf.xc) else mf.nlc)
    else:
        terms = [(params, 1.)]
    coeff = tuple((float(b), float(c), float(fac)) for (b, c), fac in terms)
    if not coeff or not np.isfinite(coeff).all() or any(b <= 0 or c < 0 for b, c, _ in coeff):
        raise ValueError('ADLD: finite VV10 coefficients with b > 0 and C >= 0 are required')
    return coeff


def _nl_grid(mol, grids):
    if grids is None:
        raise ValueError('ADLD: give a grid for a mean field without nlcgrids')
    if (not np.array_equal(mol.atom_charges(), grids.mol.atom_charges()) or
            not np.allclose(mol.atom_coords(), grids.mol.atom_coords(), atol=1e-12, rtol=0)):
        raise ValueError('ADLD: grid and molecular geometry differ')
    if grids.coords is None:
        grids = grids.copy().build()
    xp, r = _points(grids.coords)
    w = real_array(xp, grids.weights, 'grid weights')
    atom = getattr(grids, 'atm_idx', None)
    if atom is None or atom.shape != (len(r),) or w.shape != (len(r),):
        raise ValueError('ADLD: require one weight and generating atom index per grid point')
    atom = xp.asarray(atom)
    keep = w != 0                       # skip padding (often marked as atom -1)
    if atom.dtype.kind not in 'iu' or bool(xp.any(keep & ((atom < 0) | (atom >= mol.natm)))):
        raise ValueError('ADLD: invalid generating atom index on the nonlocal grid')
    if xp is not np:
        keep &= abs(w) > 1e-14          # GPU4PySCF 1.8.1 nonlocal quadrature
    return xp, r[keep], w[keep], atom[keep].astype(xp.int64, copy=False)


def _rho_gradient(mol, dm, r, xp):
    """Total density and squared gradient in the input AO order."""
    eval_ao = _ao_evaluator(mol, xp)
    rho, gamma = xp.empty(len(r)), xp.empty(len(r))
    for p in range(0, len(r), 8192):
        block = slice(p, p+8192)
        ao = eval_ao(r[block], deriv=1)
        c = ao[0] @ dm
        rho[block] = (c*ao[0]).sum(axis=1)
        gamma[block] = sum((2*(c*ao[k]).sum(axis=1))**2 for k in (1, 2, 3))
    return rho, gamma


def _kernel_sum(r, w0, k, rp, w0p, kp, q, xp):
    """Sum phi(i, j) q_j over the points of a single generating atom."""
    if xp is np:
        from pyscf.dft.numint import libdft
        if max(len(r), len(rp)) > np.iinfo(np.int32).max:
            raise OverflowError('VV10 grid exceeds native 32-bit point counts')
        out = [np.empty(len(r)) for _ in range(3)]
        args = [np.ascontiguousarray(x, dtype=np.float64) for x in (rp, r, w0p, w0, k, kp, q)]
        libdft.VXC_vv10nlc(*(x.ctypes.data_as(ctypes.c_void_p) for x in out + args),
                           ctypes.c_int(len(rp)), ctypes.c_int(len(r)))
        return out[0]
    # Importing fastnlc would globally modify GPU4PySCF. Evaluate the same
    # double integral on unequal inner/outer grids without a point-pair array.
    fun = xp.ReductionKernel(
        'T x, T y, T z, T w, T k, T u, T v, T s, T wp, T kp, T q', 'T f',
        '-1.5*q/((((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*w + k)'
        '*(((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*wp + kp)'
        '*(((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*(w + wp) + k + kp))',
        'a + b', 'f = a', '0', 'adld_vv10')
    out = xp.empty(len(r))
    for p in range(0, len(r), 4096):
        block = slice(p, p + 4096)
        out[block] = fun(*(x[block, None] for x in (*r.T, w0, k)),
                         *(x[None] for x in (*rp.T, w0p, kp, q)), axis=1)
    return out


def nonlocal_vv10(mf, params=None, dm=None, grids=None):
    """Partition the VV10 double integral on an atom-centred nonlocal grid.

    `params=(b, C)` gives a post-SCF NL correction. Otherwise use the functional
    of `mf`. The grid defaults to `mf.nlcgrids` and determines the backend.
    `energy` is the nonlocal term alone. `constant` gives βN on the same grid.
    """
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('ADLD: molecules only')
    coeff = _nl_parameters(mf, params)
    if dm is None:
        if not mf.converged:
            raise ValueError('ADLD: converge the SCF or supply an explicit density')
        dm = mf.make_rdm1()
    xp, r, w, atom = _nl_grid(mol, grids if grids is not None else getattr(mf, 'nlcgrids', None))
    dm = real_array(xp, host(dm) if xp is np else dm, 'density')
    if dm.shape == (2, mol.nao, mol.nao):
        dm = dm.sum(axis=0)
    if dm.shape != (mol.nao, mol.nao) or not bool(xp.allclose(dm, dm.T, atol=1e-10, rtol=0.)):
        raise ValueError('ADLD: expected symmetric total or alpha/beta AO densities')
    rho, gamma = _rho_gradient(mol, dm, r, xp)
    if xp is np:
        threshold = 1e-8
    else:
        from gpu4pyscf.dft.numint import NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD as threshold
    keep = xp.nonzero(rho >= threshold)[0]
    if not len(keep):
        return Decomposition(mol, np.zeros((mol.natm, mol.natm)), 'VV10',
                             details={'parameters': coeff, 'nelec': 0., 'grid_points': 0})
    order = keep[xp.argsort(atom[keep])]
    label, r, rho, gamma = atom[order], r[order], rho[order], gamma[order]
    q = rho*w[order]
    nelec = float(q.sum())
    stop = np.cumsum(host(xp.bincount(label, minlength=mol.natm)))
    shares, constant = xp.zeros((mol.natm, mol.natm)), 0.
    for b, c, fac in coeff:
        w0 = xp.sqrt(c*(gamma/rho**2)**2 + 4*np.pi/3*rho)
        k = b*1.5*np.pi*(9*np.pi)**(-1/6)*rho**(1/6)
        constant += fac*(3/b**2)**.75/32*nelec
        for a, end in enumerate(stop):
            start = stop[a-1] if a else 0
            if start == end:
                continue
            i, j = slice(start, end), slice(end)
            f = .5*fac*q[j]*_kernel_sum(r[j], w0[j], k[j], r[i], w0[i], k[i], q[i], xp)
            terms = xp.bincount(label[j], weights=f, minlength=mol.natm)
            shares[a, :a+1] += terms[:a+1]
            shares[:a, a] += terms[:a]
    energy = host(shares)
    if not np.isfinite(energy).all() or not np.isfinite(constant):
        raise ValueError('ADLD: nonfinite VV10 energy')
    return Decomposition(mol, energy, 'VV10', constant=constant,
                         details={'parameters': coeff, 'nelec': nelec, 'grid_points': len(r)})
