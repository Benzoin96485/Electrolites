"""Stationary linear-response C-PCM terms for molecular TD derivatives."""
import numpy as np
from pyscf import df, gto
from pyscf.solvent import _attach_solvent, pcm
from pyscf.solvent.grad import pcm as grad
from pyscf.solvent.hessian import pcm as hess
from scipy.linalg import cho_factor, cho_solve

from ._population import array_module, host


def _check(obj, mol, pcm_type):
    if type(obj) is not pcm_type:
        from .td_point_potential import _is_point
        if not isinstance(obj, pcm_type) or not _is_point(obj):
            raise NotImplementedError('requires unfrozen C-PCM on a SWIG or ISWIG surface')
        obj._check_point()
    if (obj.method.upper() not in ('C-PCM', 'CPCM')
            or obj.surface_discretization_method.upper() not in ('SWIG', 'ISWIG')
            or obj.frozen
            or getattr(obj, 'frozen_dm0_for_finite_difference_without_response', None) is not None):
        raise NotImplementedError('requires unfrozen C-PCM on a SWIG or ISWIG surface')
    if pcm_type is not pcm.PCM and getattr(obj, 'lowmem_intermediate_storage', False):
        # GPU4PySCF's low-memory S solver only accepts a single vector.
        raise NotImplementedError('batched GPU LR-C-PCM requires the stored K factorization')
    if obj.mol is not mol or not obj._intermediates or not obj.surface:
        raise ValueError('use a built C-PCM surface on the reference molecule')
    if not obj.eps >= 1.:
        raise ValueError('invalid C-PCM dielectric constant')
    f = 1.-1./obj.eps
    if (not np.isclose(float(obj._intermediates['f_epsilon']), f, rtol=0., atol=1.e-14)
            or ('R_sw_J' in obj.surface) != (obj.surface_discretization_method.upper() == 'SWIG')
            or not np.array_equal(host(obj.surface['atom_coords']), mol.atom_coords())):
        raise ValueError('stale C-PCM surface or dielectric, rebuild and solve again')
    return f


def ground_field(mf, *, second=False):
    """Static scalar field for a solved Gaussian or point-solute C-PCM reference."""
    model = mf.with_solvent
    if array_module(mf.mo_coeff) is np:
        pcm_type = pcm.PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM as pcm_type
    f = _check(model, mf.mol, pcm_type)
    field = Field(model, f, f, False)
    work = field.workspace(second)
    if work > mf.max_memory:
        raise MemoryError('estimated surface derivative workspace exceeds max_memory')
    if pcm_type is not pcm.PCM:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    field.build()
    field.check_ground(mf)
    return field


def prepare(td, *, unrestricted=False):
    """Separate the integral driver from the two dielectric responses."""
    xp = array_module(td._scf.mo_coeff)
    if xp is np:
        td_type, pcm_type = _attach_solvent.TDSCFWithSolvent, pcm.PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM as pcm_type
        from gpu4pyscf.solvent.tdscf.pcm import WithSolventTDSCF as td_type
    if not isinstance(td, td_type):
        raise NotImplementedError('use the C-PCM reference TDA, TDHF or TDDFT method')
    if not unrestricted and not isinstance(getattr(td, 'singlet', None), (bool, np.bool_)):
        raise NotImplementedError('C-PCM derivatives require a restricted singlet or triplet')
    ground = td._scf.with_solvent
    target = td.with_solvent
    if hasattr(td, '_check_point_reference'):
        td._check_point_reference()
    elif type(ground) is not pcm_type or type(target) is not pcm_type:
        from .td_point_potential import _is_point
        if _is_point(ground) or _is_point(target):
            raise ValueError('use a matched point-potential SCF and TD solver')
    static = _check(ground, td.mol, pcm_type)
    optical = _check(target, td.mol, pcm_type)
    if (ground.surface_discretization_method.upper() != target.surface_discretization_method.upper()
            or any(not xp.array_equal(ground.surface[key], target.surface[key])
                   for key in ('grid_coords', 'charge_exp', 'switch_fun'))):
        raise NotImplementedError('SCF and TD must use the same C-PCM cavity')
    # PySCF's equilibrium TD operator explicitly uses the SCF dielectric.
    equilibrium = td.equilibrium_solvation if xp is np else target.equilibrium_solvation
    # For unrestricted roots the transition entering the scalar field is
    # already the spin sum. Its charge can cancel only after that sum.
    field = Field(ground, static, static if equilibrium else optical, unrestricted or td.singlet)
    bare = td.undo_solvent()
    # PySCF 2.13 retains the TD attribute on the unwrapped view.
    vars(bare).pop('with_solvent', None)
    if xp is not np:
        # GPU4PySCF leaves the solvent on its SCF view as well.
        bare._scf = td._scf.undo_solvent()
    return bare, field


def _charges(surface, subset=slice(None), *, point=False):
    if point:
        return gto.fakemol_for_charges(host(surface['grid_coords'][subset]))
    return gto.fakemol_for_charges(host(surface['grid_coords'][subset]),
                                   expnt=host(surface['charge_exp'][subset])**2)


class Field:
    """Three potential rows for the ground, relaxed and transition densities.

    Row k holds a potential V_k on the surface. With q = V K^-1 and
    Q = W q the solvent Lagrangian is (V : Q)/2. K is the symmetric
    interaction matrix. The minus sign and spin factors are in W.
    """

    def __init__(self, ground, static, transition, singlet):
        self.pcm = ground
        self.point = hasattr(ground, '_check_point')
        self.surface = ground.surface
        self.mol = ground.mol
        self.static = static
        self.transition = transition
        self.xp = array_module(ground.v_grids_n)
        self.weights = -self.xp.array([[static, static, 0.], [static, 0., 0.],
                                       [0., 0., 4.*singlet*transition]])
        self.size = len(ground.v_grids_n)
        self.slices = self.surface['gslice_by_atom']
        self.method = ground.surface_discretization_method

    def workspace(self, second, *, nfields=0, fixed=False):
        n, m, g = self.mol.nao, 3*self.mol.natm+nfields, self.size
        if fixed:
            # Field variations change the three densities and charges
            # with no derivatives of K or of the AO surface integrals.
            return 8.e-6*(8*g*g+6*g*n*n+12*nfields*(g+n*n))
        # The pair kernel and three-center integrals have different peaks.
        if not second:
            return 8.e-6*(24*g*g+6*g*n*n+12*g*m+12*m*n*n)
        return 8.e-6*(42*g*g+12*g*n*n+10*g*m*m+20*m*n*n)

    def build(self):
        if self.xp is np or not self.point:
            self.aux = _charges(self.surface, point=self.point)
        if self.xp is not np:
            from gpu4pyscf.gto.int3c1e import VHFOpt, int1e_grids
            from gpu4pyscf.solvent.hessian import pcm as gpu_hess
            self.hess = gpu_hess
            self.grid = self.surface['grid_coords']
            self.exponents = None if self.point else self.surface['charge_exp']**2
            self.opt = VHFOpt(self.mol)
            self.opt.build(cutoff=1.e-14, aosym=False)
            ints = int1e_grids(self.mol, self.grid, charge_exponents=self.exponents)
            self.b = -self.xp.asarray(ints).transpose(1, 2, 0)
            return
        self.hess = hess
        k = self.pcm._intermediates['K']
        # Small exposed fractions lead to very large self-interactions.
        self.scale = 1./np.sqrt(k.diagonal())
        self.factor = cho_factor(self.scale[:, None]*k*self.scale)
        self.b = -df.incore.aux_e2(self.mol, self.aux, aosym='s1')

    def solve(self, v):
        if self.xp is not np:
            # Use the existing static K factorization for both dielectrics.
            return self.pcm.left_solve_K(v.reshape(-1, self.size).T).T.reshape(v.shape)
        rhs = v.reshape(-1, self.size)*self.scale
        return (cho_solve(self.factor, rhs.T).T*self.scale).reshape(v.shape)

    def check_ground(self, mf):
        """Detect a rebuilt static field on orbitals from a different SCF.

        A triplet has zero transition charge. Its eigenpair can therefore
        pass a residual check with *any* new dielectric if the old orbital
        energies are left in place. Use only the static SCF energy here,
        never the possibly different optical dielectric of the TD object.
        """
        previous = mf.scf_summary.get('e_solvent', self.pcm.e)
        density = mf.make_rdm1()
        if density.ndim == 3:
            density = density.sum(axis=0)
        v = self.pcm.v_grids_n + self.xp.einsum('ijg,ij->g', self.b, density)
        energy = -.5*self.static*float(v @ self.solve(v))
        tol = max(1.e-10, min(1.e-6, 10*mf.conv_tol))
        if (previous is None or not np.isfinite(energy)
                or not np.isclose(energy, float(previous), atol=tol, rtol=0.)):
            raise ValueError('stale static C-PCM energy, rerun the SCF and TD calculations')
        self.ground_energy = energy

    def response(self, dm, *, transition=False):
        """Density derivative of the static or transition reaction potential."""
        v = self.xp.einsum('ijg,...ij->...g', self.b, dm)
        factor = self.transition if transition else self.static
        return -factor*self.xp.einsum('ijg,...g->...ij', self.b, self.solve(v))

    def _nuclear_derivative(self, *, second):
        """Derivatives in R_A - s_i. Parent motion is included by the caller."""
        xp = self.xp
        z = self.mol.atom_charges()
        if self.point:
            # Differentiating the Coulomb expression directly also avoids
            # subtracting large terms for two narrow auxiliary Gaussians.
            r = xp.asarray(self.mol.atom_coords())[:, None] - self.surface['grid_coords']
            r = r.transpose(2, 0, 1)
            r2 = xp.einsum('xag,xag->ag', r, r)
            scale = xp.asarray(z)[:, None] / (r2*xp.sqrt(r2))
            if not second:
                return -r*scale
            return (3*r[:, None]*r[None]/r2 - xp.eye(3)[:, :, None, None])*scale
        # For Gaussian sites use -d_A d_i to recover the same-center
        # curvature without taking two derivatives on the narrow nucleus.
        nuc = gto.fakemol_for_charges(self.mol.atom_coords())
        name = 'int2c2e_ip1ip2' if second else 'int2c2e_ip1'
        values = -gto.mole.intor_cross(name, nuc, self.aux)
        values *= z[None, :, None]
        if second:
            values = values.reshape(3, 3, self.mol.natm, self.size)
        return xp.asarray(values)

    def _first_integrals(self):
        """Explicit dV and (dB)q. A grid point moves with its parent atom."""
        mol = self.mol
        dn = self._nuclear_derivative(second=False)
        xp = self.xp
        # The electron potential has a minus sign, cancelling the bra sign.
        if xp is np:
            bra = df.incore.aux_e2(mol, self.aux, intor='int3c2e_ip1', aosym='s1')
            dv = np.zeros((3, mol.natm, 3, self.size))
            dbq = np.zeros((3, mol.natm, 3, mol.nao, mol.nao))
            for a, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
                dv[:, a] = 2*np.einsum('xijg,kij->kxg', bra[:, lo:hi], self.dm[:, lo:hi])
                dbq[:, a, :, lo:hi] = np.einsum('xijg,kg->kxij', bra[:, lo:hi], self.q)
            for a, (i, j) in enumerate(self.slices):
                dbq[:, a] -= np.einsum('xijg,kg->kxij', bra[:, :, :, i:j], self.q[:, i:j])
        else:
            from ._tda_gpu import surface_first
            dv, dbq = surface_first(self)
        dv[0] += dn.transpose(1, 0, 2)
        for a, (i, j) in enumerate(self.slices):
            dv[:, a, :, i:j] -= dv[:, :, :, i:j].sum(axis=1)
        dbq += dbq.swapaxes(-1, -2).copy()
        return dv.reshape(3, -1, self.size), dbq.reshape(3, -1, mol.nao, mol.nao)

    def details(self, td, transition=None):
        """Describe the response actually used by the original solvated TD object."""
        equilibrium = bool(td.equilibrium_solvation if self.xp is np
                           else td.with_solvent.equilibrium_solvation)
        eps = self.pcm.eps
        if transition is None:
            coupling = self.coupling
        else:
            # The population path never builds nuclear derivative integrals.
            t = .5*(transition+transition.T)
            coupling = float((t*self.response(t, transition=True)).sum())
        details = dict(equilibrium=equilibrium, eps=eps, surface=self.method,
                       solute_potential='point' if self.point else 'gaussian',
                       transition_eps=eps if equilibrium else td.with_solvent.eps,
                       points=self.size, ground_energy=self.ground_energy, coupling=coupling)
        if self.point:
            details.update(width_table=self.pcm.width_table, switch_cutoff=self.pcm.switch_cutoff)
        return details

    def potentials(self, d, r, p):
        """Common stationary field for fixed and moving cavities."""
        xp = self.xp
        self.dm = xp.stack((d, r, .5*(p+p.T)))
        v = xp.einsum('ijg,kij->kg', self.b, self.dm)
        v[0] += self.pcm.v_grids_n
        self.q = self.solve(v)
        self.weighted = self.weights @ self.q
        self.ground_energy = float(.5*self.weighted[1] @ v[0])
        self.coupling = float(.5*self.weighted[2] @ v[2])

    def first(self, d, r, p, *, components=False, split=False):
        """Evaluate the explicit solvent gradient and charge response sources."""
        xp = self.xp
        self.potentials(d, r, p)
        dv, self.dbq = self._first_integrals()
        if xp is np:
            self.df = grad.get_dF_dA(self.surface, self.method)[0]
            _, dk, diag = grad.get_dD_dS(self.surface, self.df)
        else:
            from gpu4pyscf.solvent.grad import pcm as gpu_grad
            self.df = gpu_grad.get_dF_dA(self.surface, False, self.method)[0]
            dk = gpu_grad.get_dD_dS(self.surface)[1]
            diag = gpu_grad.get_dSii(self.surface, self.df)
        dkq = xp.stack([self.hess.get_dS_dot_q(dk, diag, q, range(self.mol.natm), self.slices)
                        for q in self.q]).reshape(dv.shape)
        self.rhs = dv-dkq
        fixed = self.fixed_source = dv-.5*dkq
        g = xp.einsum('kg,kug->u', self.weighted, fixed)
        g = g.reshape(-1, 3)
        if not components:
            return g
        # Separate the potential and cavity-matrix derivatives, and the
        # ground-state piece at fixed AO density. The latter uses only q0.
        v = xp.einsum('kg,kug->u', self.weighted, dv)
        k = -.5*xp.einsum('kg,kug->u', self.weighted, dkq)
        ground = -self.static*(fixed[0] @ self.q[0])
        terms = dict(gradient=host(g), potential_gradient=host(v.reshape(-1, 3)),
                     matrix_gradient=host(k.reshape(-1, 3)),
                     ground_gradient=host(ground.reshape(-1, 3)))
        if split:
            # The two static cross terms are distinct even for symmetric K.
            difference = -self.static*(fixed[0] @ self.q[1] + fixed[1] @ self.q[0])
            transition = fixed[2] @ self.weighted[2]
            terms.update(difference_gradient=host(difference.reshape(-1, 3)),
                         transition_gradient=host(transition.reshape(-1, 3)))
        return terms

    def fock1(self):
        """Fixed-density derivative for the ground-state CP-SCF equation."""
        return -self.static*(self.dbq[0]+self.xp.einsum('ijg,ug->uij', self.b, self.solve(self.rhs[0])))

    def ground_hessian(self):
        """Explicit curvature at fixed AO density after first(d, zero, zero).

        The orbital terms enter the SCF Hessian separately via fock1 and
        the induced potential. The remaining charge relaxation is
        -f times the quadratic form in V' - K' K^-1 V.
        """
        d = self.rhs[0]
        m = self.mol.natm
        induced = -self.static*(d @ self.solve(d).T)
        return (self._second_surface()+self._second_integrals()
                + induced.reshape(m, 3, m, 3).transpose(0, 2, 1, 3))

    def _second_surface(self):
        d2f = self.hess.get_d2F_d2A(self.surface, self.method)[0]
        diag = self.hess.get_d2Sii(self.surface, self.df, d2f)
        d2k = self.hess.get_d2D_d2S(self.surface)[1]
        return -.5*sum(self.hess.get_v_dot_d2S_dot_q(d2k, diag, w, q, self.mol.natm, self.slices)
                       for w, q in zip(self.weighted, self.q))

    def _second_integrals(self):
        """Contract d²V at fixed densities, one surface atom at a time."""
        mol = self.mol
        nn = self._nuclear_derivative(second=True)
        xp = self.xp
        slices = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
        out = xp.zeros((mol.natm, mol.natm, 3, 3))
        for parent, (i, j) in enumerate(self.slices):
            if i == j:
                continue
            if xp is np:
                aux = _charges(self.surface, slice(i, j), point=self.point)

                def block(name):
                    ints = df.incore.aux_e2(mol, aux, intor=name, aosym='s1')
                    a = np.einsum('xijg,kg->kxij', ints, self.weighted[:, i:j])
                    return -np.einsum('kxij,kij->xij', a, self.dm).reshape(3, 3, mol.nao, mol.nao)

                aa = block('int3c2e_ipip1')
                ab = block('int3c2e_ipvip1')
            else:
                from gpu4pyscf.gto.int3c1e_ipip import int1e_grids_ipip1, int1e_grids_ipvip1
                exponents = None if self.point else self.exponents[i:j]

                def direct(kernel):
                    return -sum(dm*kernel(mol, self.grid[i:j], charge_exponents=exponents,
                                          charges=w[i:j], intopt=self.opt)
                                for dm, w in zip(self.dm, self.weighted))

                aa = direct(int1e_grids_ipip1)
                ab = direct(int1e_grids_ipvip1)
            h = xp.zeros_like(out)
            for a, sa in enumerate(slices):
                h[a, a] += nn[:, :, a, i:j] @ self.weighted[0, i:j]
                h[a, a] += 2*aa[:, :, sa].sum(axis=(2, 3))
                for b, sb in enumerate(slices):
                    h[a, b] += 2*ab[:, :, sa, sb].sum(axis=(2, 3))
            # Both derivatives are with respect to positions relative to
            # the point. Include all center-point and point-point terms.
            h[parent] -= h.sum(axis=0)
            h[:, parent] -= h.sum(axis=1)
            out += h
        return out

    def second(self, t, *, fixed=False, spin_dm=None):
        """Stationary variation, optionally with two independent orbital frames.

        spin_dm contains ground, difference and symmetric transition
        matrices per spin. Their sum uses the normalization in self.dm.
        """
        xp = self.xp
        if not fixed:
            m = 3*self.mol.natm
            h = self._second_surface()+self._second_integrals()
            h = h.transpose(0, 2, 1, 3).reshape(m, m)
        if spin_dm is None:
            frames = t[None]
            spin_dm = self.dm[None]
        else:
            frames = t
        first = frames[:, None] @ spin_dm[:, :, None]
        changes = first.sum(axis=0)
        dm1 = changes+changes.swapaxes(-1, -2)
        rhs = xp.einsum('ijg,kuij->kug', self.b, dm1)
        if not fixed:
            rhs[:, :m] += self.rhs
        dq = self.solve(rhs)
        induced = xp.einsum('kug,kl,lvg->uv', rhs, self.weights, dq, optimize=True)
        bw = xp.einsum('ijg,kg->kij', self.b, self.weighted)
        cross = xp.einsum('skuij,skvij->uv', first, bw[None, :, None] @ frames[:, None])
        trans = .5*bw[2]
        trans1 = self.weights[2, 2]*xp.einsum('ijg,ug->uij', self.b, dq[2])
        if not fixed:
            # Only the leading nuclear rows differentiate the cavity.
            # The MO and charge changes span *all* directions.
            induced[:m, :m] += h
            dbw = xp.einsum('kl,luij->kuij', self.weights, self.dbq)
            cross[:m] += xp.einsum('kuij,kvij->uv', dbw, dm1)
            trans1[:m] += dbw[2]
        induced += cross+cross.T
        trans1 *= .5
        return induced, trans, trans1
