"""Stationary linear-response C-PCM terms for restricted TDA derivatives."""
import numpy as np
from pyscf import df, gto
from pyscf.solvent import _attach_solvent, pcm
from pyscf.solvent.grad import pcm as grad
from pyscf.solvent.hessian import pcm as hess
from scipy.linalg import cho_factor, cho_solve


def _check(obj, mol):
    if (type(obj) is not pcm.PCM or obj.method.upper() not in ('C-PCM', 'CPCM')
            or obj.surface_discretization_method.upper() not in ('SWIG', 'ISWIG')
            or obj.frozen):
        raise NotImplementedError('requires unfrozen C-PCM on a SWIG or ISWIG surface')
    if obj.mol is not mol or not obj._intermediates or not obj.surface:
        raise ValueError('use a built C-PCM surface on the reference molecule')
    if not obj.eps >= 1.:
        raise ValueError('invalid C-PCM dielectric constant')
    f = 1.-1./obj.eps
    if (not np.isclose(obj._intermediates['f_epsilon'], f, rtol=0., atol=1.e-14)
            or ('R_sw_J' in obj.surface) != (obj.surface_discretization_method.upper() == 'SWIG')
            or not np.array_equal(obj.surface['atom_coords'], mol.atom_coords())):
        raise ValueError('stale C-PCM surface or dielectric, rebuild and solve again')
    return f


def prepare(td):
    """Separate the integral driver from the two dielectric responses."""
    if not isinstance(td, _attach_solvent.TDSCFWithSolvent):
        raise NotImplementedError('use the C-PCM reference TDA method')
    ground = td._scf.with_solvent
    target = td.with_solvent
    static = _check(ground, td.mol)
    optical = _check(target, td.mol)
    if (ground.surface_discretization_method.upper() != target.surface_discretization_method.upper()
            or any(not np.array_equal(ground.surface[key], target.surface[key])
                   for key in ('grid_coords', 'charge_exp', 'switch_fun'))):
        raise NotImplementedError('SCF and TDA must use the same C-PCM cavity')
    # PySCF's equilibrium TD operator explicitly uses the SCF dielectric.
    field = Field(ground, static, static if td.equilibrium_solvation else optical, td.singlet)
    bare = td.undo_solvent()
    # PySCF 2.13 retains the TD attribute on the unwrapped view.
    vars(bare).pop('with_solvent', None)
    return bare, field


def _charges(surface, subset=slice(None)):
    return gto.fakemol_for_charges(surface['grid_coords'][subset],
                                   expnt=surface['charge_exp'][subset]**2)


class Field:
    """Three potential rows for the ground, relaxed and transition densities.

    Row k holds a potential V_k on the surface. With q = V K^-1 and
    Q = W q the solvent Lagrangian is (V : Q)/2. K is the symmetric
    interaction matrix. The minus sign and spin factors are in W.
    """

    def __init__(self, ground, static, transition, singlet):
        self.pcm = ground
        self.surface = ground.surface
        self.mol = ground.mol
        self.static = static
        self.transition = transition
        self.weights = -np.array([[static, static, 0.], [static, 0., 0.],
                                  [0., 0., 4.*singlet*transition]])
        self.size = len(ground.v_grids_n)
        self.slices = self.surface['gslice_by_atom']
        self.method = ground.surface_discretization_method

    def workspace(self, second):
        n, m, g = self.mol.nao, 3*self.mol.natm, self.size
        # The pair kernel and three-center integrals have different peaks.
        if not second:
            return 8.e-6*(24*g*g+6*g*n*n+12*g*m+12*m*n*n)
        return 8.e-6*(42*g*g+12*g*n*n+10*g*m*m+20*m*n*n)

    def build(self):
        k = self.pcm._intermediates['K']
        # Small exposed fractions lead to very large self-interactions.
        self.scale = 1./np.sqrt(k.diagonal())
        self.factor = cho_factor(self.scale[:, None]*k*self.scale)
        self.aux = _charges(self.surface)
        self.b = -df.incore.aux_e2(self.mol, self.aux, aosym='s1')

    def solve(self, v):
        rhs = v.reshape(-1, self.size)*self.scale
        return (cho_solve(self.factor, rhs.T).T*self.scale).reshape(v.shape)

    def response(self, dm, *, transition=False):
        """Density derivative of the static or transition reaction potential."""
        v = np.einsum('ijg,...ij->...g', self.b, dm)
        factor = self.transition if transition else self.static
        return -factor*np.einsum('ijg,...g->...ij', self.b, self.solve(v))

    def _first_integrals(self):
        """Explicit dV and (dB)q. A grid point moves with its parent atom."""
        mol = self.mol
        nuc = gto.fakemol_for_charges(mol.atom_coords())
        dn = -gto.mole.intor_cross('int2c2e_ip1', nuc, self.aux)
        dn *= mol.atom_charges()[None, :, None]
        # The electron potential has a minus sign, cancelling the bra sign.
        bra = df.incore.aux_e2(mol, self.aux, intor='int3c2e_ip1', aosym='s1')
        dv = np.zeros((3, mol.natm, 3, self.size))
        dbq = np.zeros((3, mol.natm, 3, mol.nao, mol.nao))
        for a, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            dv[:, a] = 2*np.einsum('xijg,kij->kxg', bra[:, lo:hi], self.dm[:, lo:hi])
            dv[0, a] += dn[:, a]
            dbq[:, a, :, lo:hi] = np.einsum('xijg,kg->kxij', bra[:, lo:hi], self.q)
        for a, (i, j) in enumerate(self.slices):
            dv[:, a, :, i:j] -= dv[:, :, :, i:j].sum(axis=1)
            dbq[:, a] -= np.einsum('xijg,kg->kxij', bra[:, :, :, i:j], self.q[:, i:j])
        dbq += dbq.swapaxes(-1, -2).copy()
        return dv.reshape(3, -1, self.size), dbq.reshape(3, -1, mol.nao, mol.nao)

    def first(self, d, r, p):
        """Evaluate the explicit solvent gradient and charge response sources."""
        self.dm = np.stack((d, r, .5*(p+p.T)))
        v = np.einsum('ijg,kij->kg', self.b, self.dm)
        v[0] += self.pcm.v_grids_n
        self.q = self.solve(v)
        self.weighted = self.weights @ self.q
        self.ground_energy = float(.5*self.weighted[1] @ v[0])
        self.coupling = float(.5*self.weighted[2] @ v[2])
        dv, self.dbq = self._first_integrals()
        self.df = grad.get_dF_dA(self.surface, self.method)[0]
        _, dk, diag = grad.get_dD_dS(self.surface, self.df)
        dkq = np.stack([hess.get_dS_dot_q(dk, diag, q, range(self.mol.natm), self.slices)
                        for q in self.q]).reshape(dv.shape)
        self.rhs = dv-dkq
        g = np.einsum('kg,kug->u', self.weighted, dv-.5*dkq)
        return g.reshape(-1, 3)

    def fock1(self):
        """Fixed-density derivative for the ground-state CP-SCF equation."""
        return -self.static*(self.dbq[0]+np.einsum('ijg,ug->uij', self.b, self.solve(self.rhs[0])))

    def _second_surface(self):
        d2f = hess.get_d2F_d2A(self.surface, self.method)[0]
        diag = hess.get_d2Sii(self.surface, self.df, d2f)
        d2k = hess.get_d2D_d2S(self.surface)[1]
        return -.5*sum(hess.get_v_dot_d2S_dot_q(d2k, diag, w, q, self.mol.natm, self.slices)
                       for w, q in zip(self.weighted, self.q))

    def _second_integrals(self):
        """Contract d²V at fixed densities, one surface atom at a time."""
        mol = self.mol
        nuc = gto.fakemol_for_charges(mol.atom_coords())
        # Taking both derivatives on the 1e16-exponent nuclear Gaussian
        # loses the diagonal by cancellation. Use translational invariance.
        nn = -gto.mole.intor_cross('int2c2e_ip1ip2', nuc, self.aux)
        nn = nn.reshape(3, 3, mol.natm, self.size)*mol.atom_charges()[None, None, :, None]
        slices = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
        out = np.zeros((mol.natm, mol.natm, 3, 3))
        for parent, (i, j) in enumerate(self.slices):
            if i == j:
                continue
            aux = _charges(self.surface, slice(i, j))

            def block(name):
                ints = df.incore.aux_e2(mol, aux, intor=name, aosym='s1')
                a = np.einsum('xijg,kg->kxij', ints, self.weighted[:, i:j])
                return -np.einsum('kxij,kij->xij', a, self.dm).reshape(3, 3, mol.nao, mol.nao)

            aa = block('int3c2e_ipip1')
            ab = block('int3c2e_ipvip1')
            h = np.zeros_like(out)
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

    def second(self, t):
        """Total stationary second variation and transition operator tangents."""
        h = self._second_surface()+self._second_integrals()
        h = h.transpose(0, 2, 1, 3).reshape(len(t), len(t))
        first = t[None] @ self.dm[:, None]
        dm1 = first+first.swapaxes(-1, -2)
        rhs = self.rhs+np.einsum('ijg,kuij->kug', self.b, dm1)
        dq = self.solve(rhs)
        h += np.einsum('kug,kl,lvg->uv', rhs, self.weights, dq, optimize=True)
        # dB times dM, and the bilinear orbital term in B times d²M.
        dbw = np.einsum('kl,luij->kuij', self.weights, self.dbq)
        bw = np.einsum('ijg,kg->kij', self.b, self.weighted)
        cross = np.einsum('kuij,kvij->uv', dbw, dm1)
        cross += np.einsum('kuij,kvij->uv', first, bw[:, None] @ t[None])
        h += cross+cross.T
        trans = .5*bw[2]
        trans1 = .5*(dbw[2]+self.weights[2, 2]*np.einsum('ijg,ug->uij', self.b, dq[2]))
        return h, trans, trans1
