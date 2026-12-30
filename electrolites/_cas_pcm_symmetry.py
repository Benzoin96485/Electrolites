"""Finite Abelian point groups for equilibrium CAS / C-PCM."""
import numpy as np
from pyscf import lib, symm
from pyscf.fci import direct_spin0_symm, direct_spin1, direct_spin1_symm, spin_op
from pyscf.mcscf import addons
from scipy.spatial import cKDTree

from . import symmetry
from ._petite import _ao_rotation, _operations, _signature
from ._population import host
from .cas_pcm import ReactionField


class SymmetricField(ReactionField):
    """An aligned PCM quadrature with input-frame AO boundary conditions.

    The PCM object owns a separate molecule in the point-group frame. Its
    internal integral optimizers and grid stay in that frame on both devices.
    """

    def __init__(self, mc, solvent, gpu):
        mol = symmetry._check_mol(mc.mol)
        if solvent is not None and getattr(solvent, 'method', '').upper() not in ('C-PCM', 'CPCM'):
            raise ValueError('point-group symmetry requires equilibrium C-PCM')
        if getattr(solvent, 'frozen', False):
            raise ValueError('a frozen solvent is not equilibrium C-PCM')
        if not hasattr(mc, 'sort_mo_by_irrep'):
            raise ValueError('point-group symmetry requires a symmetry-adapted CAS solver')
        if isinstance(mc.fcisolver, addons.StateSpecificFCISolver):
            raise ValueError('state_specific_ cannot track symmetry roots during orbital updates. '
                             'Use an explicit irrep, a state average or fixed-orbital CASCI.')
        if np.any(mol.atom_charges() <= 0):
            raise NotImplementedError('point-group C-PCM needs a cavity atom for every center')

        self._molecule = mol
        self._signature = _signature(mol)
        self.errors = {}
        self.residual_checks = 0
        # Also validates the metric, symmetry partners, basis and geometry.
        _, self._representations = _operations(mol)
        axes = np.asarray(mol._symm_axes)
        xyz = (mol.atom_coords()-mol._symm_orig) @ axes.T
        # Passing an ndarray takes PySCF's fast path, which leaves the old
        # symmetry metadata in place. Use a fresh scalar integral molecule.
        atoms = [(mol.atom_symbol(i), x) for i, x in enumerate(xyz)]
        aligned = mol.set_geom_(atoms, unit='Bohr', symmetry=False, inplace=False)
        if aligned.symmetry or not np.array_equal(mol._bas[:, :5], aligned._bas[:, :5]):
            raise ValueError('incompatible integral basis for symmetry-adapted cavity')
        u = _ao_rotation(mol, axes)
        self._inverse = np.linalg.inv(u) if mol.cart else u.T
        super().__init__(aligned, solvent, gpu)
        self._check_surface(xyz)
        self._check_values('nuclear_potential', self.phi_nuc)
        self._check_ao('hcore', host(mc.get_hcore()))
        self._check_ao('overlap', host(mc._scf.get_ovlp()))

    def _record(self, key, error, tol=1.e-8):
        if not np.isfinite(error) or error > tol:
            raise ValueError(f'C-PCM symmetry violation in {key}: {error:.3g} > {tol:.3g}')
        self.errors[key] = max(float(error), self.errors.get(key, 0.))

    def _check_surface(self, xyz):
        """Check closure with the correct parent atom, including switch pruning."""
        mol, mesh = self._molecule, self.static.surface
        points, normals = host(mesh['grid_coords']), host(mesh['norm_vec'])
        atoms = symmetry._atom_keys(mol)
        tree = cKDTree(points)
        owners = np.repeat(np.arange(mol.natm), [int(b-a) for a, b in mesh['gslice_by_atom']])
        scalars = {k: host(mesh[k]) for k in ('weights', 'area', 'charge_exp', 'switch_fun')}
        perm = []
        for label in symm.param.OPERATOR_TABLE[mol.groupname]:
            op = symmetry._OPS[label]
            atom_map = symmetry._match(xyz @ op, xyz, atoms)
            distance, p = tree.query(points @ op)
            if (atom_map is None or np.unique(p).size != len(points)
                    or not np.array_equal(owners[p], atom_map[owners])):
                raise ValueError(f'C-PCM surface is not closed under symmetry operation {label}')
            self._record('grid_coords', distance.max(), 1.e-9)
            self._record('normals', np.max(abs(normals @ op-normals[p])), 1.e-9)
            for k, a in scalars.items():
                self._record(k, np.max(abs(a-a[p])), 1.e-9)
            perm.append(p)
        self._permutations = np.asarray(perm)

    def _check_values(self, key, values):
        self._record(key, np.max(abs(values[..., self._permutations]-values[..., None, :])))

    def _check_ao(self, key, matrix, *, density=False):
        worst = 0.
        for r in self._representations:
            rotated = r @ matrix @ r.T if density else r.T @ matrix @ r
            worst = np.maximum(worst, np.max(abs(matrix-rotated)))
        self._record(key, worst)

    def nonequilibrium(self, phi, eps_optical):
        raise NotImplementedError('point-group symmetry supports equilibrium C-PCM only')

    def potential(self, dms):
        dms = np.asarray(host(dms))
        self._check_ao('density', dms, density=True)
        # The columns of U expand aligned AOs in the input basis.
        a = self._inverse
        phi = super().potential(a @ dms @ a.T)
        self._check_values('potential', phi)
        return phi

    def charges(self, phi):
        q = super().charges(phi)
        self._check_values('charges', q)
        return q

    def operator(self, charges):
        self._check_values('charges', charges)
        a = self._inverse
        v = a.T @ super().operator(charges) @ a
        self._check_ao('operator', v)
        return v

    def orbitals(self, mc, mo):
        # A column permutation can leave a stale .orbsym tag on PySCF arrays.
        # Recompute rather than trusting or silently repairing that tag.
        mol = self._molecule
        if mc.mol is not mol or _signature(mol) != self._signature:
            raise ValueError('molecule changed after construction of the symmetry-adapted cavity')
        mo = np.asarray(host(mo))
        s = host(mc._scf.get_ovlp())
        if np.iscomplexobj(mo) or mo.ndim != 2 or mo.shape[0] != len(s):
            raise ValueError('real, symmetry-adapted orbitals are required')
        self._record('orbital_metric', np.max(abs(mo.T @ s @ mo-np.eye(mo.shape[1]))), 1.e-7)
        labels = symmetry.orbital_irreps(mol, mo, s)
        smo = s @ mo
        for r in self._representations:
            other = r @ mo
            signs = np.sign(np.sum(other*smo, axis=0))
            self._record('orbitals', np.max(abs(other-mo*signs)), 1.e-7)
        return lib.tag_array(mo, orbsym=labels)

    def check_orbitals(self, mc, mo):
        mo = self.orbitals(mc, mo)
        if not np.array_equal(mo.orbsym[mc.ncore:mc.ncore+mc.ncas], self.active):
            raise ValueError('active orbital symmetries changed since initialization')
        return mo

    def diagnostic_point(self, mc, mo, cis):
        if not hasattr(self, 'active'):
            return self.prepare(mc, mo, cis)
        mo = self.check_orbitals(mc, mo)
        self.labels(mc, cis, check_spin=False)
        return mo

    def prepare(self, mc, mo, ci0):
        """Assign the actual active irreps before direct calls to the CI kernel."""
        mo = mc.mo_coeff = self.orbitals(mc, mo)
        self._check_ao('hcore', host(mc.get_hcore()))
        active = mo.orbsym[mc.ncore:mc.ncore+mc.ncas]
        self.active = active.copy()
        fs = mc.fcisolver
        if ci0 is not None and len(ci0) != fs.nroots:
            raise ValueError('wrong number of initial CI vectors for the symmetry blocks')
        if isinstance(fs, addons.StateAverageMixFCISolver):
            fs.fcisolvers = [s.copy() for s in fs.fcisolvers]
            fs.orbsym = active.copy()
        targets = []
        for solver in getattr(fs, 'fcisolvers', [fs]):
            if not isinstance(solver, (direct_spin1_symm.FCISolver, direct_spin0_symm.FCISolver)):
                raise ValueError('point-group symmetry needs a symmetry-adapted determinant solver')
            solver.orbsym = active.copy()
            ne = direct_spin1._unpack_nelec(mc.nelecas, solver.spin)
            ir = solver.wfnsym
            if ir is None:
                if ci0 is not None:
                    w = symmetry.ci_weights(ci0[len(targets)], mc.ncas, ne, active)
                    ir = int(np.argmax(w))
                elif getattr(mc._scf, 'mo_occ', None) is not None and hasattr(mc._scf, 'get_wfnsym'):
                    ir = mc._scf.get_wfnsym()
                else:
                    raise ValueError('set wfnsym explicitly without a reference determinant')
            ir = solver.wfnsym = symmetry._irrep_id(mc.mol, ir)
            ss = getattr(solver, 'ss_value', None)
            if hasattr(solver, 'ss_value') and ss is None:
                spin = .5*abs(ne[0]-ne[1])
                ss = spin*(spin+1.)
            if isinstance(solver, direct_spin0_symm.FCISolver):
                ss = 0.
            lower = abs(ne[0]-ne[1])
            spins = range(lower, min(sum(ne), 2*mc.ncas-sum(ne))+1, 2)
            count = sum(symmetry._n_configurations(mc.ncas, sum(ne), active, ir, spin)
                        for spin in spins if ss is None or abs(spin*(spin+2)/4.-ss) < 1.e-9)
            if not 1 <= solver.nroots <= count:
                raise ValueError(f'{solver.nroots} roots requested but only {count} exist '
                                 'in this symmetry and spin block')
            targets.extend([(ne, ir, ss)]*solver.nroots)
        self.targets = targets
        if ci0 is not None:
            self.labels(mc, ci0, check_spin=False)
        return mo

    def check_ci_residual(self, h1, eri, e, cis):
        """Check a stalled Davidson result in the full unpenalized CI space.

        The GPU iteration tests energy change as well as residual. An exact
        first Ritz vector can leave no further direction for a second energy.
        """
        if self.gpu:
            from .fci_gpu import contract_2e
        else:
            contract_2e = direct_spin1.contract_2e
        n = len(h1)
        for energy, c, (ne, _, _) in zip(e, cis, self.targets, strict=True):
            h2 = direct_spin1.absorb_h1e(h1, eri, n, ne, .5)
            v = host(c)
            hv = host(contract_2e(h2, v, n, ne)).reshape(v.shape)
            err = np.linalg.norm(hv-energy*v)
            if not err <= 1.e-8:
                raise RuntimeError(f'symmetry-adapted CI did not converge (residual {err:.3g})')
            self._record('ci_residual', err)
            self.residual_checks += 1

    def labels(self, mc, cis, *, check_spin=True):
        if len(self.targets) != len(cis):
            raise ValueError('wrong number of CI roots for the requested symmetry blocks')
        out = []
        by_sector = {}
        for c, (ne, ir, target) in zip(cis, self.targets):
            ci = host(c)
            norm = np.linalg.norm(ci)
            if np.iscomplexobj(ci) or not np.isfinite(norm) or norm < 1.e-12:
                raise ValueError('invalid CI vector for symmetry labeling')
            w = symmetry.ci_weights(ci, mc.ncas, ne, self.active)
            self._record('wrong_irrep_weight', 1.-w[ir], 1.e-10)
            if check_spin:
                self._record('ci_norm', abs(norm-1.), 1.e-7)
                previous = by_sector.setdefault((tuple(ne), ir), [])
                for other in previous:
                    self._record('ci_overlap', abs(np.vdot(ci, other)), 1.e-7)
                previous.append(ci)
                ss, mult = spin_op.spin_square0(ci, mc.ncas, ne)
                if target is not None:
                    self._record('spin_square', abs(ss-target), 1.e-6)
                out.append(dict(irrep=symm.irrep_id2name(mc.mol.groupname, ir),
                                weight=float(w[ir]), multiplicity=float(mult)))
        return out
