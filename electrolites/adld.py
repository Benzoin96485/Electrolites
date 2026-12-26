"""Atomic decomposition of the London dispersion energy, ADLD (J04, F04, J03).

The dispersion energy of a model is written as a sum over atoms and atom pairs.
Every pair energy is shared equally by its two atoms and every three-body
energy by its three atoms. Models: D3 and D4 (PySCF or GPU4PySCF mean fields),
the VV10/NL double integral, and the LED dispersion of DLPNO-CCSD(T) and HFLD.

    d = adld.dispersion(mf)            # mf.disp = 'd3bj', 'd3zero', 'd4', ...
    d = adld.nonlocal_vv10(mf)         # mf.xc = 'wb97m-v', or params=(b, C)
    d = adld.local(cc)                 # DLPNO_CCSD_T(..., led=True) or HFLD
    x = adld.difference(d, [da, db], [[0, 1, 2], [3, 4, 5]])
    adld.write_cube(x, 'disp.cube')

Energies are in Hartree. See docs/M3_ADLD.md.
"""
import ctypes
from dataclasses import dataclass, field

import numpy as np
from pyscf.lib import load_library

from ._population import array_module, host

__all__ = ['Decomposition', 'dispersion', 'library_model', 'nonlocal_vv10', 'decompose',
           'local', 'local_solver', 'difference', 'table', 'density', 'write_cube']


@dataclass
class Decomposition:
    """``shares[A, B]`` is the part of the A-B energy assigned to atom A.

    Its diagonal holds intra-atomic terms (VV10 only). The sum is ``energy``."""
    mol: object
    shares: np.ndarray
    model: str
    three_body: np.ndarray = None      # part of shares, D3(ATM) and D4
    constant: float = 0.               # VV10: beta*N, not decomposed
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
    d3 = 'dftd3' in type(model).__module__
    if not d3 and 'dftd4' not in type(model).__module__:
        raise ValueError('ADLD: expected a dftd3 or dftd4 model of pyscf.dispersion')
    lib = load_library('libs-dftd3' if d3 else 'libdftd4')
    prefix = 'dftd3' if d3 else 'dftd4'
    new, check, get, delete = (getattr(lib, f'{prefix}_{k}') for k in
                               ('new_error', 'check_error', 'get_error', 'delete_error'))
    n = mol.natm
    two, three = np.zeros((n, n)), np.zeros((n, n))
    err = new()
    try:
        getattr(lib, prefix + '_get_pairwise_dispersion')(
            err, model._mol, model._disp, model._param,
            two.ctypes.data_as(ctypes.c_void_p), three.ctypes.data_as(ctypes.c_void_p))
        if check(err):
            size, msg = ctypes.c_int(2048), ctypes.create_string_buffer(2048)
            get(err, msg, ctypes.byref(size))
            raise RuntimeError(msg.value.decode())
    finally:
        delete(ctypes.byref(err))
    total = float(model.get_dispersion()['energy'])
    out = Decomposition(mol, two + three, name, three)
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


# -------------------------------------------------------------------- VV10 / NL
def _nl_parameters(mf, params):
    if params is not None:
        b, c = params
        return [((float(b), float(c)), 1.)]
    if not hasattr(mf, 'xc') or not mf.do_nlc():
        raise ValueError('ADLD: no nonlocal functional; give params=(b, C)')
    ni = mf._numint
    return ni.nlc_coeff(mf.xc if ni.libxc.is_nlc(mf.xc) else mf.nlc)


def _nl_grid(mf, grids):
    """Points, weights and parent atoms of the nonlocal grid."""
    grids = mf.nlcgrids if grids is None else grids
    if grids.coords is None or grids.atm_idx is None or len(grids.atm_idx) != grids.size:
        grids = grids.copy()
        grids.build()
    xp = array_module(grids.coords)
    keep = xp.asarray(grids.weights) != 0
    return tuple(xp.asarray(x)[keep] for x in (grids.coords, grids.weights, grids.atm_idx))


def _density(mol, dm, coords, xp):
    """Density and squared gradient."""
    if xp is np:
        from pyscf.dft.numint import eval_ao
    else:
        from gpu4pyscf.dft.numint import eval_ao
    rho, gamma = xp.empty(len(coords)), xp.empty(len(coords))
    for p in range(0, len(coords), 8192):
        ao = eval_ao(mol, coords[p:p+8192], deriv=1)
        c = ao[0] @ dm
        rho[p:p+8192] = (c*ao[0]).sum(axis=1)
        gamma[p:p+8192] = sum((2*(c*ao[k]).sum(axis=1))**2 for k in (1, 2, 3))
    return rho, gamma


def _kernel_sum(r, w0, k, rp, w0p, kp, q, xp):
    """sum_j phi(i, j) q_j for the VV10 kernel phi."""
    if xp is np:
        lib = load_library('libdft')
        out = [np.empty(len(r)) for _ in range(3)]
        args = [np.ascontiguousarray(x) for x in (rp, r, w0p, w0, k, kp, q)]
        lib.VXC_vv10nlc(*(x.ctypes.data_as(ctypes.c_void_p) for x in out + args),
                        ctypes.c_int(len(rp)), ctypes.c_int(len(r)))
        return out[0]
    # fastnlc has a faster kernel, but importing it patches GPU4PySCF
    fun = xp.ReductionKernel(
        'T x, T y, T z, T w, T k, T u, T v, T s, T wp, T kp, T q', 'T f',
        '-1.5*q/((((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*w + k)'
        '*(((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*wp + kp)'
        '*(((x-u)*(x-u) + (y-v)*(y-v) + (z-s)*(z-s))*(w + wp) + k + kp))',
        'a + b', 'f = a', '0', 'adld_vv10')
    out = xp.empty(len(r))
    for p in range(0, len(r), 4096):
        s = slice(p, p + 4096)
        out[s] = fun(*(x[s, None] for x in (*r.T, w0, k)),
                     *(x[None] for x in (*rp.T, w0p, kp, q)), axis=1)
    return out


def nonlocal_vv10(mf, params=None, dm=None, grids=None):
    """ADLD of the VV10 double integral on the atom-partitioned grid.

    ``params=(b, C)`` evaluates NL after an SCF without it. ``grids`` defaults
    to ``mf.nlcgrids``. The local term beta*N is returned as ``constant``."""
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('ADLD: molecules only')
    params = _nl_parameters(mf, params)
    if not hasattr(mf, 'nlcgrids') and grids is None:
        raise ValueError('ADLD: give a grid for a mean field without nlcgrids')
    if dm is None:
        if not mf.converged:
            raise ValueError('ADLD: converge the SCF or supply a density')
        dm = mf.make_rdm1()
    coords, weights, atom = _nl_grid(mf, grids)
    xp = array_module(coords)
    dm = xp.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    rho, gamma = _density(mol, dm, coords, xp)
    if xp is np:
        threshold = 1e-8
    else:
        from gpu4pyscf.dft.numint import NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD as threshold
    keep = rho >= threshold
    r, q, rho, gamma = coords[keep], (rho*weights)[keep], rho[keep], gamma[keep]
    nelec = float(q.sum())
    label = atom[keep]
    index = [xp.nonzero(label == a)[0] for a in range(mol.natm)]
    e, constant = np.zeros((mol.natm, mol.natm)), 0.
    for (b, c), fac in params:
        w0 = xp.sqrt(c*(gamma/rho**2)**2 + 4*np.pi/3*rho)
        k = b*1.5*np.pi*(9*np.pi)**(-1/6)*rho**(1/6)
        constant += fac*(3/b**2)**.75/32*nelec
        for a, i in enumerate(index):
            if not len(i):
                continue
            j = xp.concatenate(index[:a+1])
            f = .5*q[j]*_kernel_sum(r[j], w0[j], k[j], r[i], w0[i], k[i], q[i], xp)
            stop = np.cumsum([0] + [len(x) for x in index[:a+1]])
            f = np.add.reduceat(np.append(host(f), 0.), stop[:-1])*(np.diff(stop) > 0)
            e[a, :a+1] += fac*f
            e[:a, a] += fac*f[:a]
    return Decomposition(mol, e, 'VV10', constant=constant,
                         details={'nelec': nelec, 'grid_points': int(len(r))})


def decompose(mf, model=None):
    """D3/D4 or VV10 decomposition, chosen from the settings of ``mf``."""
    d, nl = bool(mf.do_disp()), hasattr(mf, 'xc') and bool(mf.do_nlc())
    if model is None:
        if d == nl:
            raise ValueError("ADLD: choose model='d' or 'nl'" if d else
                             'ADLD: the mean field has no dispersion model')
        model = 'd' if d else 'nl'
    if model not in ('d', 'nl'):
        raise ValueError("ADLD: model is 'd' or 'nl'")
    return dispersion(mf) if model == 'd' else nonlocal_vv10(mf)


# --------------------------------------------------------- LED, HFLD and DLPNO
def _orbital_populations(s, population, tails, cutoff):
    """Atomic fractions (natm, nlmo) of the localized orbitals."""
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
    pop = np.zeros((len(plan.atom_fragment), c.shape[1]))
    np.add.at(pop, np.asarray(s.bf_atom), gross)
    if tails == 'fragment':
        pop[plan.atom_fragment[:, None] != plan.lmo_fragments[None]] = 0.
    pop[abs(pop) < cutoff] = 0.
    total = pop.sum(axis=0)
    if np.any(total < .1):
        raise ValueError('ADLD: the population cutoff removes an orbital')
    return pop/total


def _symmetric(n, i, j, e):
    """Half of each orbital-pair energy at (i, j) and half at (j, i)."""
    m = np.zeros((n, n))
    np.add.at(m, (i, j), .5*np.asarray(e))
    np.add.at(m, (j, i), .5*np.asarray(e))
    return m


def _orbital_dispersion(solver, strong, weak_names):
    """Strong and weak inter-fragment dispersion energies of the orbital pairs,
    and all pair correlation energies, as symmetric matrices."""
    s, plan = solver, solver.fragment_plan
    if not plan.led_requested:
        raise ValueError('ADLD: run the DLPNO calculation with led=True')
    f, n = plan.lmo_fragments, s.n
    keys = list(strong.interfragment)
    ij = np.array(keys, dtype=int).reshape(-1, 2).T
    e_strong = _symmetric(n, *ij, [strong.interfragment[k].dispersion for k in keys])
    e_weak, corr = np.zeros((n, n)), np.zeros((n, n))
    for name, (i, j, e) in plan.orbital_pairs.items():
        if name in weak_names:
            off = f[i] != f[j]
            e_weak += _symmetric(n, i[off], j[off], e[off])
        corr += _symmetric(n, i, j, e)
    return e_strong, e_weak, corr


def local_solver(solver, strong, weak_names, population='loewdin', tails='fragment', cutoff=0.,
                 weak=True, triples=None):
    """:func:`local` for a DLPNO solver and its LED excitations."""
    s, plan = solver, solver.fragment_plan
    e_strong, e_weak, corr = _orbital_dispersion(s, strong, weak_names)
    n = s.n
    omega = _orbital_populations(s, population, tails, cutoff)
    shares = omega @ (e_strong + (e_weak if weak else 0.)) @ omega.T
    details = {'strong': float(e_strong.sum()), 'weak': float(e_weak.sum()),
               'populations': omega}
    if 'lccsd' in plan.orbital_pairs and plan.subsystem is None:
        c = omega @ corr.sum(axis=1)
        details['correlation'] = c
        if triples is not None:
            if triples != 'scaled':
                raise ValueError("ADLD: triples is None or 'scaled'")
            if not plan.orbital_triples:
                raise ValueError('ADLD: the calculation has no triples')
            t = np.zeros(n)
            for ijk, e in plan.orbital_triples:
                for x in ijk.T:
                    np.add.at(t, x, e/3)
            details['triples'] = omega @ t
            shares = shares*((c + details['triples'])/c)[:, None]
    elif triples is not None:
        raise ValueError('ADLD: triples need a DLPNO-CCSD(T) calculation')
    return Decomposition(s.mol, shares, 'LED', details=details)


def _ledger(driver):
    """Strong-pair excitations, names of the weak terms, and both fragment sums."""
    if driver.solver is not None and getattr(driver, 'excitations', None) is not None:   # HFLD
        return (driver.excitations, ('dipole', 'sc_lmp2', 'hfld_weak', 'hfld_trunc'),
                (driver.excitations.dispersion, driver.weak))
    if driver.solver is not None and getattr(driver, 'led', None) is not None:
        return (driver.led.strong, ('weak', 'sc_lmp2', 'dipole', 'pno_trunc'),
                (driver.led.strong.dispersion, np.triu(driver.led.weak, 1)))
    raise ValueError('ADLD: run HFLD, or DLPNO_CCSD_T with led=True, first')


def local(driver, population='loewdin', tails='fragment', cutoff=0., weak=True, triples=None):
    """ADLD of the inter-fragment LED dispersion of a DLPNO_CCSD_T or HFLD object.

    The dispersion energy of each occupied orbital pair is halved between its
    orbitals, and each half is distributed by the atomic populations of that
    orbital. ``tails='fragment'`` counts only atoms of the orbital's own
    fragment; ``'molecule'`` counts all atoms. Populations below ``cutoff`` are
    dropped. The fractions are normalized to one. ``weak=False`` leaves out
    weak pairs. ``triples='scaled'`` multiplies each atomic value with the ratio
    of the atomic CCSD(T) and CCSD correlation energies."""
    strong, weak_names, parts = _ledger(driver)
    out = local_solver(driver.solver, strong, weak_names, population=population, tails=tails,
                       cutoff=cutoff, weak=weak, triples=triples)
    for name, part in zip(('strong', 'weak'), parts):
        if abs(out.details[name] - part.sum()) > 1e-10:
            raise RuntimeError(f'ADLD: the {name} orbital pairs do not add to the LED dispersion')
    return out


def interaction_density_solver(solver, strong, weak_names, coords, fragments=None, weak=True):
    """:func:`interaction_density` for a DLPNO solver and its LED excitations."""
    from pyscf.dft.numint import eval_ao
    e_strong, e_weak, _ = _orbital_dispersion(solver, strong, weak_names)
    e = e_strong + (e_weak if weak else 0.)
    if fragments is not None:
        x, y = fragments
        nfrag = solver.fragment_plan.nfrag
        if x == y or not (0 <= x < nfrag and 0 <= y < nfrag):
            raise ValueError('DID: give two different fragment indices')
        f = solver.fragment_plan.lmo_fragments
        e = e*(((f[:, None] == x) & (f == y)) | ((f[:, None] == y) & (f == x)))
    coords = np.asarray(coords, dtype=float)
    e, c = e.sum(axis=1), np.asarray(solver.orb.C_lmo)
    out = np.empty(len(coords))
    for p in range(0, len(coords), 8192):
        out[p:p+8192] = (eval_ao(solver.mol, coords[p:p+8192]) @ c)**2 @ e
    return out


def interaction_density(driver, coords, fragments=None, weak=True):
    """Dispersion interaction density (DID) of a DLPNO_CCSD_T or HFLD object.

    1/2 sum_ij e_ij (|phi_i|^2 + |phi_j|^2) with normalized localized orbitals i
    and j on different fragments, at ``coords`` (Bohr). It integrates to the LED
    dispersion energy. ``fragments=(X, Y)`` selects one pair of fragments.
    ``weak=False`` leaves out weak pairs."""
    strong, weak_names, _ = _ledger(driver)
    return interaction_density_solver(driver.solver, strong, weak_names, coords, fragments, weak)


# ------------------------------------------------------- differences and output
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
        m = len(part.shares)
        if len(idx) != m or len(set(idx)) != m or any(not 0 <= i < n for i in idx):
            raise ValueError('ADLD: the atom list does not match the part')
        if [part.mol.atom_pure_symbol(i) for i in range(m)] != [symbols[i] for i in idx]:
            raise ValueError('ADLD: the elements do not match')
        out[np.ix_(idx, idx)] -= part.shares
        if three3 is not None:
            three3[np.ix_(idx, idx)] -= t
    return Decomposition(whole.mol, out, whole.model, three3,
                         whole.constant - sum(p.constant for p in parts))


def table(d, unit=627.5094740631):
    """Text table of the atomic contributions, Eh and kcal/mol."""
    out = [f'ADLD ({d.model})'.ljust(16) + 'Eh'.rjust(16) + 'kcal/mol'.rjust(12)]
    for i, e in enumerate(d.atoms):
        out.append(f'{i:4d} {d.mol.atom_symbol(i):11s}{e:16.9f}{e*unit:12.4f}')
    out.append(f'{"Sum":16s}{d.energy:16.9f}{d.energy*unit:12.4f}')
    return '\n'.join(out)


def density(d, coords, alpha=.5):
    """London dispersion density: a Gaussian exp(-alpha r^2) at each atom.

    ``coords`` in Bohr, ``alpha`` in Bohr^-2. The density integrates to
    the energy."""
    if not alpha > 0:
        raise ValueError('ADLD: alpha must be positive')
    pre = (alpha/np.pi)**1.5
    out = np.zeros(len(coords))
    for e, r in zip(d.atoms, d.mol.atom_coords()):
        out += pre*e*np.exp(-alpha*((coords - r)**2).sum(axis=1))
    return out


def write_cube(d, outfile, alpha=.5, nx=80, ny=80, nz=80, resolution=None, margin=6., **did):
    """Write a density (Eh/Bohr^3) as a cube file and return the values.

    A :class:`Decomposition` gives :func:`density`. A DLPNO_CCSD_T or HFLD
    object gives :func:`interaction_density` with the options ``did``."""
    from pyscf.tools.cubegen import Cube
    atomic = isinstance(d, Decomposition)
    cube = Cube(d.mol if atomic else d.solver.mol, nx, ny, nz, resolution, margin)
    if atomic:
        if did:
            raise TypeError(f'ADLD: unknown options {sorted(did)}')
        values = density(d, cube.get_coords(), alpha)
    else:
        values = interaction_density(d, cube.get_coords(), **did)
    values = values.reshape(cube.nx, cube.ny, cube.nz)
    name = 'London dispersion density' if atomic else 'Dispersion interaction density'
    cube.write(values, str(outfile), comment=f'{name} (Eh/Bohr^3)')
    return values
