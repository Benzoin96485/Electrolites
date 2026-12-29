"""Two-electron hyperfine gauge operator vs explicit Fock space and fields."""
from dataclasses import replace
from math import erf, exp, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, fci, gto, scf
from pyscf.data import nist
from pyscf.fci import cistring
from scipy.sparse import csr_matrix

from electrolites import _kramers_gauge as pair
from electrolites import epr_response, kramers, ormas, qdpt
from electrolites.isc.soc import SpinState

GRID = (24, 74)
PAULI = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])


def model(core=False, ras=False, complex_ci=False):
    """Mixed doublets and a quartet, sharing random real orthonormal orbitals."""
    xyz = ('Be .1 .1 0; H .5 -.3 2.4; H -.6 2.1 .3' if core
           else 'H .1 .1 0; H .5 -.3 1.4; H -.6 1.1 1.3')
    mol = gto.M(atom=xyz, charge=int(core), spin=1, unit='B', basis='sto-3g', verbose=0)
    rng = np.random.default_rng(104)
    u = np.linalg.qr(rng.normal(size=(mol.nao, mol.nao)))[0]
    mo = np.linalg.solve(np.linalg.cholesky(mol.intor('int1e_ovlp')).T, u)
    solver = ormas.ORMASSolver(ormas.ras(3, 1, 1, 1, 1, 1) if ras else [(3, 0, 6)])
    states = []
    for s, ne, nr in [(.5, (2, 1), 3), (1.5, (3, 0), 1)]:
        sp = solver.space(3, ne)
        if s == .5:
            assert sp.ndet < 9 if ras else sp.ndet == 9
        ss = np.array([solver.contract_ss(x, 3, ne) for x in np.eye(sp.ndet)])
        spin, c = np.linalg.eigh(ss)
        cs = np.array([solver.to_fci(x, 3, ne) for x in c.T[np.isclose(spin, s*(s+1))]])
        x = rng.normal(size=(len(cs), nr))
        if complex_ci:
            x = x + 1j*rng.normal(size=x.shape)
        for ci in np.einsum('ir,iab->rab', np.linalg.qr(x)[0], cs):
            states.append(SpinState(s, ci, ne, 3, .2*len(states)))
    z = .02*rng.normal(size=(3, 3, 3))
    it = qdpt.state_interaction(states, z-z.transpose(0, 2, 1))
    it.mol, it.core, it.active = mol, mo[:, :int(core)], mo[:, int(core):int(core)+3]
    return it


def _annihilated(it):
    """Evaluate a_j a_i |S,M> including the core, lowering explicitly."""
    nc = it.core.shape[1]
    n = nc + it.active.shape[1]
    dim = 4**n
    a = []
    for p in range(2*n):
        bit = 1 << p
        cols = np.flatnonzero(np.arange(dim) & bit)
        sign = [(-1)**(int(col) & (bit-1)).bit_count() for col in cols]
        a.append(csr_matrix((sign, (cols ^ bit, cols)), shape=(dim, dim)))
    lower = sum(a[n+p].T @ a[p] for p in range(n))
    vacuum = np.zeros(dim)
    vacuum[0] = 1.
    for p in range(nc):
        vacuum = a[p].T @ (a[n+p].T @ vacuum)
    columns = []
    for st in it.states:
        v = np.zeros(dim, complex)
        alpha, beta = (cistring.make_strings(range(st.norb), ne) for ne in st.nelec)
        for i, j in np.ndindex(st.highest.shape):
            det = vacuum
            for off, bits in ((n, beta[j]), (0, alpha[i])):
                for p in range(st.norb):
                    if bits & (1 << p):
                        det = a[off+nc+p].T @ det
            v += st.highest[i, j]*det
        for m in np.arange(st.s, -st.s-.5, -1):
            columns.append(v)
            if m > -st.s:
                v = (lower @ v)/sqrt((st.s+m)*(st.s-m+1))
    c = np.column_stack(columns)
    assert_allclose(c.conj().T @ c, np.eye(len(it.labels)), atol=1e-10, rtol=0)
    return np.array([j @ (i @ c) for i in a for j in a])


def _direct(it, atom, h):
    """Minimal coupling with *displaced scalar potentials* and both Pauli spins."""
    mol = it.mol
    mo = np.hstack((it.core, it.active))
    n = mo.shape[1]
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid, grid.prune = GRID, None
    grid.build()
    x = grid.coords
    r = x - mol.atom_coord(atom)
    f = r/np.linalg.norm(r, axis=1)[:, None]**3
    phi = mol.eval_gto('GTOval', x) @ mo
    prod = np.einsum('gp,gq,g->gpq', phi, phi, grid.weights).reshape(len(x), -1)

    def potential(v):
        return mo.T @ mol.intor('int1e_grids', grids=x+v) @ mo

    grad = np.stack([(potential(v)-potential(-v))/(2*h) for v in h*np.eye(3)], axis=-1)
    grad = grad.reshape(len(x), n*n, 3)
    p = np.array([np.einsum('gp,gqm->mpq', prod, np.cross(grad, np.cross(e, f)[:, None, :]),
                            optimize=True) for e in np.eye(3)]).reshape(3, 3, n, n, n, n)
    t = (np.einsum('lmpqrs,mac,bd->lapbrcqds', p, PAULI/2, np.eye(2))
         + 2*np.einsum('lmpqrs,ac,mbd->lapbrcqds', p, np.eye(2), PAULI/2))
    b = _annihilated(it)
    return np.einsum('ira,lij,jrb->lab', b.conj(), t.reshape(3, 4*n*n, 4*n*n), b,
                     optimize=True)


@pytest.mark.parametrize('core,ras,complex_ci', [(False, False, True), (True, True, False)])
def test_direct(core, ras, complex_ci):
    it = model(core, ras, complex_ci)
    op = kramers.hyperfine_gauge_2e(it, 0, grid=GRID)
    assert abs(op[:, :-4, -4:]).max() > 1.e-4
    assert_allclose(op, op.conj().swapaxes(1, 2), atol=1e-13)
    a, b = (_direct(it, 0, h) for h in (.002, .001))
    assert abs(op-b).max() < .26*abs(op-a).max()
    ref = (4*b-a)/3
    assert_allclose(op, ref, atol=5e-10, rtol=0)
    if not complex_ci:
        # Check the sign, MHz and the laboratory-row convention independently.
        gn = -1.27
        out = kramers.kramers_tensors(it, atoms=[0], gauge_2e=True, gauge_grid=GRID,
                                      g_factors={0: gn})
        c = it.vectors[:, :2]
        a = np.einsum('lij,kji->lk', c.conj().T @ ref @ c, PAULI)
        unit = (nist.ALPHA**4*gn*nist.G_ELECTRON*nist.E_MASS/(8*nist.PROTON_MASS)
                * nist.HARTREE2J/nist.PLANCK*1.e-6)
        assert_allclose(out.hyperfine[0].parts['gauge_2e'], a*unit, atol=2e-12, rtol=0)


def test_casci_integer_spins():
    """Use a real solver, two residual electrons and non-monotone spin order."""
    mol = gto.M(atom='H .1 0 0; H .2 -.3 1.4; H -.6 1.1 1.3; H .7 2.1 .1',
                basis='sto-3g', unit='B', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    it = qdpt.casci(mf, 4, 4, {1: 2, 0: 2, 2: 1}, method='1e')
    op = kramers.hyperfine_gauge_2e(it, 1, grid=GRID)
    # Singlet-singlet and singlet-quintet blocks vanish. Both adjacent
    # multiplicities couple to the triplets.
    assert_allclose(op[:, 6:8, 6:], 0., atol=0.)
    assert abs(op[:, :6, 6:8]).max() > 1.e-4
    assert abs(op[:, :6, 8:]).max() > 1.e-4
    a, b = (_direct(it, 1, h) for h in (.002, .001))
    assert_allclose(op, (4*b-a)/3, atol=5.e-10, rtol=0)


def test_closed_form():
    """Concentric s Gaussians. Integrate electron 2 via Gauss's law."""
    basis = {'Li': [[0, [x, 1.]] for x in (2., .7, .23)]}
    mol = gto.M(atom='Li 0 0 0', spin=1, basis=basis, verbose=0)
    _, w = pair._spatial(mol, 0, np.eye(3), np.empty((3, 0)), (100, 38), np, 137)
    exps = np.array([mol.bas_exp(i)[0] for i in range(mol.nbas)])
    norm = (2*exps/pi)**.75
    p, q = np.tril_indices(3)
    a = (exps[p]+exps[q])[:, None]
    b = a.T
    c = norm[p]*norm[q]
    raw = -16*pi**2*np.outer(c, c)/(3*b)*(1-np.sqrt(a/b)*np.arctan(np.sqrt(b/a)))
    assert_allclose(w, np.eye(3)[:, :, None, None]*(raw+2*raw.T), atol=1.e-10, rtol=0)


def field_control(xp):
    """Absolute sign of the positive field vs the potential of a normalized 1s."""
    mol = gto.M(atom='H 0 0 0', spin=1, basis={'H': [[0, [.5, 1.]]]}, verbose=0)
    pts = np.array([[1., 0., 0.]])
    opt = None
    if xp is not np:
        from gpu4pyscf.gto.int3c1e import VHFOpt
        opt = VHFOpt(mol)
        opt.build(1.e-14, aosym=False)
    field = pair._field(mol, pts, xp.eye(1), xp, opt).ravel()
    if xp is not np:
        field = field.get()
    assert_allclose(field, [erf(1)-2*exp(-1)/sqrt(pi), 0., 0.], atol=1e-13, rtol=0)

    def v(shift):
        return mol.intor('int1e_grids', grids=pts+shift).item()

    a, b = ((v(-h*pts)-v(h*pts))/(2*h) for h in (.004, .002))
    assert abs(field[0]-b) < .26*abs(field[0]-a)
    assert abs(field[0]-(4*b-a)/3) < 1.e-10


def test_field():
    field_control(np)



def test_same_one_particle_densities():
    """Changing a double excitation's phase leaves both spin 1-RDMs unchanged."""
    it = model()
    # 0a 1a 0b and 0a 2a 2b are pure doublets sharing one occupied spin orbital.
    densities, fields = [], []
    for sign in (-1., 1.):
        ci = np.zeros((3, 3))
        ci[0, 0], ci[1, 2] = 1., sign
        st = SpinState(.5, ci, (2, 1), 3, 0.)
        si = qdpt.state_interaction([st], np.zeros((3, 3, 3)))
        si.mol, si.core, si.active = it.mol, it.core, it.active
        densities.append(fci.direct_spin1.make_rdm1s(st.highest, 3, (2, 1)))
        fields.append(kramers.hyperfine_gauge_2e(si, 0, grid=GRID))
    assert_allclose(densities[0], densities[1], atol=1e-14)
    assert abs(fields[0]-fields[1]).max() > 1.e-5


def test_single_determinant():
    """An unrestricted determinant exact in either CAS(1,1)+core or CAS(3,2)."""
    mol = gto.M(atom='He 0 0 0; He .7 -.2 1.6', charge=1, spin=1, unit='B',
                basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    assert mf.converged
    # The alpha space is complete, so choose the beta frame for both spins.
    mo = mf.mo_coeff[1]
    scf_a = epr_response.hyperfine_gauge(mf, atoms=[0], gauge_2e=True,
                                         soc='spin-resolved', grid=GRID)
    for n, ne, ci in [(1, (1, 0), [[1.]]), (2, (2, 1), [[1., 0.]])]:
        si = qdpt.state_interaction([SpinState(.5, ci, ne, n, 0.)], np.zeros((3, n, n)))
        si.mol, si.core, si.active = mol, mo[:, :2-n], mo[:, 2-n:]
        a = kramers.kramers_tensors(si, atoms=[0], gauge_2e=True, gauge_grid=GRID)
        for key, ref in [('gauge', 'gauge_1e'), ('gauge_2e', 'gauge_2e')]:
            assert_allclose(a.hyperfine[0].parts[key], scf_a.contributions[ref][0].T,
                            atol=1.e-13, rtol=0)


def test_one_electron():
    mol = gto.M(atom='H 0 0 0; H 0 0 2', charge=1, spin=1, unit='B', basis='sto-3g',
                verbose=0)
    si = qdpt.state_interaction([SpinState(.5, [[1.]], (1, 0), 1, 0.)], np.zeros((3, 1, 1)))
    si.mol, si.active = mol, np.array([[1.], [0.]])
    out = kramers.kramers_tensors(si, atoms=[1], gauge_2e=True, gauge_grid=GRID)
    assert_allclose(out.hyperfine[1].parts['gauge_2e'], 0., atol=0.)
    assert abs(out.hyperfine[1].parts['gauge']).max() > 1.e-7


def test_distant_probe():
    """He2+ inversion parity removes the leading diagonal field only."""
    scaled = []
    for r in (12., 24., 48.):
        probe = r*np.array([.5, 0., 1.])
        mol = gto.M(atom=[('He', (0, 0, -1)), ('He', (0, 0, 1)), ('GHOST', probe)],
                    unit='B', charge=1, spin=1, basis={'He': 'sto-3g'}, verbose=0)
        mf = scf.ROHF(mol).run(conv_tol=1e-13)
        it = qdpt.casci(mf, 2, 3, {.5: 2})
        op = kramers.hyperfine_gauge_2e(it, 2, grid=(70, 302))
        scaled.append([np.linalg.norm(op[:, :2, :2])*r**3,
                       np.linalg.norm(op[:, :2, 2:])*r**2])
    assert np.min(scaled) > .1
    # The next allowed multipole is two orders higher in either block.
    delta = np.diff(scaled, axis=0)
    assert_allclose(delta[0]/delta[1], 4., atol=.03)


def test_dcdcas():
    from pyscf import mcscf
    from electrolites.dcdcas import dcdcas2

    mol = model(core=True).mol
    mf = scf.ROHF(mol).run(conv_tol=1.e-11)
    assert mf.converged
    mc = mcscf.CASCI(mf, 3, 3)
    mc.kernel(mf.mo_coeff)
    res = dcdcas2(mc, [.5, 1.5], dm_active=mc.fcisolver.make_rdm1(mc.ci, 3, (2, 1)))
    si = res.spin_orbit(roots={.5: 2, 1.5: 1})
    assert len(si.labels) == 8

    def calc(it, **kwargs):
        return kramers.kramers_tensors(it, atoms=[1], gauge_grid=GRID, **kwargs)

    default = calc(si)
    assert set(default.hyperfine[1].parts) == {'orbital', 'contact', 'dipolar'}
    bare = calc(si, gauge='nuclear')
    screened = calc(si, gauge=.8*mol.atom_charges())
    full = calc(si, gauge='nuclear', gauge_2e=True)
    a = full.hyperfine[1]
    assert abs(a.parts['gauge_2e']).max() > 1.e-6
    assert_allclose(full.g.matrix, default.g.matrix, atol=0., rtol=0)
    assert_allclose(a.parts['gauge'], bare.hyperfine[1].parts['gauge'], atol=1.e-14)
    assert_allclose(screened.hyperfine[1].parts['gauge'], .8*a.parts['gauge'], atol=1.e-14)
    assert_allclose(a.matrix, bare.hyperfine[1].matrix + a.parts['gauge_2e'], atol=1.e-12)
    assert_allclose(a.values, sum(a.parts_diagonal.values()), atol=1.e-12)
    # An arbitrary SU(2) choice within a Kramers doublet rotates pseudospin columns.
    v = si.vectors.copy()
    v[:, :2] = v[:, :2] @ (np.eye(2)+1j*PAULI[0])/sqrt(2)
    b = calc(replace(si, vectors=v), gauge_2e=True).hyperfine[1]
    for part in ('gauge', 'gauge_2e'):
        x, y = a.parts[part], b.parts[part]
        assert_allclose(x @ x.T, y @ y.T, atol=1.e-16, rtol=1.e-10)


def test_tiling_and_guards():
    it = model(core=True, ras=True, complex_ci=True)
    _, w = pair._spatial(it.mol, 1, it.active, it.core, GRID, np, 503)
    assert_allclose(pair._active(it.states, w, np, 1), pair._active(it.states, w, np, 2**20),
                    atol=1e-13)
    it = model(core=True, ras=True)
    with pytest.raises(ValueError, match='bare nuclear'):
        kramers.kramers_tensors(it, gauge_2e=True, gauge=it.mol.atom_charges())
    with pytest.raises(ValueError, match='boolean'):
        kramers.kramers_tensors(it, gauge_2e='no')
    for kwargs in [dict(backend='cpp'), dict(grid=(20, 73)), dict(grid=(0, 38))]:
        with pytest.raises(ValueError):
            kramers.hyperfine_gauge_2e(it, 0, **kwargs)
    with pytest.raises(ValueError, match='probe'):
        kramers.hyperfine_gauge_2e(it, -1)
    with pytest.raises(ValueError, match='core'):
        kramers.hyperfine_gauge_2e(replace(it, core=None), 0)
    with pytest.raises(ValueError, match='orthonormal'):
        kramers.hyperfine_gauge_2e(replace(it, active=it.active*2), 0)
    with it.mol.with_range_coulomb(.3), pytest.raises(NotImplementedError, match='Coulomb'):
        kramers.hyperfine_gauge_2e(it, 0)
    it.mol.max_memory = .0001
    with pytest.raises(MemoryError):
        kramers.hyperfine_gauge_2e(it, 0)
