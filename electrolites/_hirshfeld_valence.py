"""Neutral spherical reference atoms in the actual site basis and scalar core potential."""
import numpy as np
from pyscf import gto
from pyscf.data.elements import CONFIGURATION
from pyscf.scf.atom_hf import AtomSphAverageRHF


def _site(mol, idx):
    """Isolate a site from the built molecule, including site-specific ECP rows."""
    # Use the built arrays rather than looking up basis or ECP names.
    # Preserve all contraction coefficients, even for decorated atom labels.
    atom = mol.copy(deep=False)
    atom.symmetry, atom.charge, atom.enuc = False, 0, 0.
    atom.verbose = 0
    atom.nelectron = int(mol.atom_charge(idx))
    atom.spin = atom.nelectron % 2
    atom._env = mol._env.copy()
    atom._atm = mol._atm[idx:idx+1].copy()
    atom._bas = mol._bas[mol._bas[:, gto.ATOM_OF] == idx].copy()
    atom._ecpbas = mol._ecpbas[mol._ecpbas[:, gto.ATOM_OF] == idx].copy()
    atom._bas[:, gto.ATOM_OF] = atom._ecpbas[:, gto.ATOM_OF] = 0
    offset = atom._atm[0, gto.PTR_COORD]
    atom._env[offset:offset+3] = 0.
    atom.atom = atom._atom = [(mol.atom_symbol(idx), [0., 0., 0.])]
    return atom


def _configuration(atom):
    """Count explicit electrons for each angular momentum at a real site."""
    symbol = atom.atom_pure_symbol(0)
    core = atom.atom_nelec_core(0)
    number = atom.nelectron+core
    if not 0 < number < len(CONFIGURATION):
        raise NotImplementedError(f'no neutral configuration for {symbol}')
    try:
        counts = np.asarray(gto.ecp.core_configuration(core, symbol))
    except RuntimeError as exc:
        raise NotImplementedError(f'unknown ECP core for {symbol} ({core} electrons)') from exc
    electrons = np.array(CONFIGURATION[number])-counts*[2, 6, 10, 14]
    if sum(electrons) != atom.nelectron or np.any(electrons < 0):
        raise NotImplementedError(f'require a filled subshell ECP core for {symbol}')
    for ell, count in enumerate(electrons):
        rows = atom._bas[:, gto.ANG_OF] == ell
        radial = atom._bas[rows, gto.NCTR_OF].sum()
        if count > radial*(4*ell+2):
            raise ValueError(f'atomic basis on {symbol} lacks capacity for {count} '
                             f'valence electrons of angular momentum {ell}')
    return electrons


def _commutator(c, occ, fock):
    return (c.T @ fock @ c)*(occ[None, :]-occ[:, None])


class _Atom(AtomSphAverageRHF):
    """Require stationarity in addition to the atomic energy criterion."""

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        if fock is None:
            fock = self.get_fock(dm=self.make_rdm1(mo_coeff, mo_occ))
        return _commutator(mo_coeff, mo_occ, fock).ravel()


def _solve(atom):
    angular = _configuration(atom)
    solver = _Atom(atom)
    solver.atomic_configuration = CONFIGURATION
    solver.conv_tol, solver.conv_tol_grad = 1.e-11, 1.e-8
    solver.max_cycle = 120
    solver.init_guess = '1e'
    solver.direct_scf = False
    h, s = solver.get_hcore(), solver.get_ovlp()
    e, c = solver.eig(h, s)
    occ = solver.get_occ(e, c)
    if atom.nelectron == 1:
        # Avoid fractional self-interaction even for a one-electron ECP.
        fock, energy = h, float(e @ occ)
    else:
        initial = solver.make_rdm1(c, occ)
        solver.kernel(dm0=initial)
        if not solver.converged:
            raise RuntimeError(f'neutral valence HF did not converge for {atom.atom_symbol(0)}')
        c, occ, energy = solver.mo_coeff, solver.mo_occ, solver.e_tot
        fock = h+solver.get_veff(atom, solver.make_rdm1())
    occupied = occ > 0
    a = c[:, occupied]*np.sqrt(occ[occupied])
    trace = float(np.sum((s @ a)*a))
    residual = float(abs(_commutator(c, occ, fock)).max())
    if not np.isclose(trace, atom.nelectron, atol=1.e-8, rtol=0):
        raise ValueError(f'wrong neutral valence count on {atom.atom_symbol(0)}')
    if not np.isfinite(residual) or residual > 5.e-8 or not np.isfinite(energy):
        raise RuntimeError(f'inaccurate HF atom {atom.atom_symbol(0)} ({residual:.3g})')
    return a, angular, trace, energy, residual


class ValenceHF:
    """Positive occupied-orbital squares for neutral atom stockholder weights."""

    def __init__(self, mol, xp):
        self.xp = xp
        self.sites = []
        labels, diagnostics = {}, []
        for idx, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
            site = _site(mol, idx)
            # Equal atom symbols need not have the same potential. Identical
            # rows point into a common, unmodified integral environment.
            key = (site.atom_pure_symbol(0), site.nelectron,
                   site._bas.tobytes(), site._ecpbas.tobytes())
            if key not in labels:
                factor, *info = _solve(site)
                labels[key] = xp.asarray(factor), info
            factor, info = labels[key]
            self.sites.append((slice(p, q), factor))
            diagnostics.append(info)
        names = ('proatom_angular', 'proatom_electrons', 'proatom_energy', 'proatom_residual')
        self.diagnostics = {key: np.asarray(values)
                            for key, values in zip(names, zip(*diagnostics), strict=True)}

    def __call__(self, ao, coords):
        xp = self.xp
        mos = [ao[:, rows] @ c for rows, c in self.sites]
        # Scale all orbitals at each point before squaring. If the AO
        # evaluator screened every contribution, leave that point at zero.
        scale = xp.stack([abs(c).max(axis=1) for c in mos]).max(axis=0)
        scale = xp.where(scale > 0., scale, 1.)
        pro = xp.stack([xp.sum((c/scale[:, None])**2, axis=1) for c in mos])
        total = pro.sum(axis=0)
        return pro/xp.where(total > 0., total, 1.)
