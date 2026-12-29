"""Independent stationary, density, field and geometry tests of grid-free X-alpha."""
import numpy as np
import pytest
from pyscf import df, gto, scf

from benchmarks.triplet_grad import _polish
from electrolites import adft, multipole, rpa


def molecule(spin=0, basis='def2-svp'):
    return gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33',
                 charge=spin, spin=spin, basis=basis, verbose=0)


def solve(mol, dm=None, **opts):
    mf = adft.ADFT(mol, fit_tol=5e-13, **opts).run(
        conv_tol=1e-12, conv_tol_grad=2e-9, max_cycle=100, dm0=dm)
    assert mf.converged
    return mf


@pytest.mark.parametrize('atom,spin,alpha', [('H', 1, 2/3), ('He', 0, .77)])
def test_exact_single_gaussian(atom, spin, alpha):
    # chi = N exp(-a r^2). Its square, cube root density and 2/3 power
    # each lie exactly in their respective one-dimensional auxiliary spaces.
    a = .71
    mol = gto.M(atom=atom+' 0 0 0', basis={atom: [[0, [a, 1.]]]}, spin=spin, verbose=0)
    mf = solve(mol, auxbasis={atom: [[0, [2*a, 1.]]]}, alpha=alpha)
    n = mol.nelectron
    e1 = n * (1.5*a - 2*n*np.sqrt(2*a/np.pi))
    j = n**2*np.sqrt(a/np.pi)
    integral = (2*a/np.pi)**2*(3*np.pi/(8*a))**1.5
    x = -.75*n*(6/np.pi)**(1/3)*1.5*alpha*integral
    np.testing.assert_allclose([mf.scf_summary[k] for k in ('e1', 'coul', 'exc')],
                               [e1, j, x], atol=1e-12, rtol=0)
    assert abs(mf.e_tot-e1-j-x) < 1e-12
    np.testing.assert_allclose(mf.nuc_grad_method().kernel(), 0., atol=1e-12)
    if spin:
        empty = mf.exchange_fit()[1]
        assert empty.energy == empty.residual == 0
        assert not empty.response(np.zeros(1)).any()
        with pytest.raises(ValueError, match='empty spin'):
            empty.response(np.ones(1))


@pytest.mark.parametrize('spin,alpha', [(0, {'O': .72, 1: .77}), (1, 'HF')])
def test_unwhitened_stationarity_and_potential(spin, alpha):
    mf = solve(molecule(spin), alpha=alpha)
    f = mf.fit
    mol = mf.mol
    o = df.incore.aux_e2(mol, f.amol, intor='int3c1e')
    t = df.incore.aux_e2(f.amol, f.bmol, intor='int3c1e')
    s = f.bmol.intor('int1e_ovlp')
    dm = mf.make_rdm1()
    fac = 1 if spin else 2
    total = dm.sum(axis=0) if spin else dm
    raw = df.incore.aux_e2(mol, f.jmol)
    rho = np.einsum('ijP,ij->P', raw, total)
    vj = raw @ np.linalg.solve(f.jmol.intor('int2c2e'), rho)
    vhf = mf.get_veff(dm=dm)
    assert abs(vhf.ecoul-.5*(total*vj).sum()) < 2e-10
    weights = [.741050, .778440, .778440] if spin else [.72, .77, .77]
    scale = (1.5*np.repeat(weights, [14, 5, 5]))**(3/8)
    scaled = o * np.outer(scale, scale)[:, :, None]
    ex = 0.
    for i, fit in enumerate(mf.exchange_fit()):
        d = dm[i] if spin else dm/2
        q = np.einsum('ijk,ij->k', scaled, d)
        a, b = fit.a, fit.b
        np.testing.assert_allclose(np.einsum('ijk,j,k->i', t, a, b), q,
                                   atol=2e-12, rtol=0)
        np.testing.assert_allclose(np.einsum('ijk,i,j->k', t, a, a), s@b,
                                   atol=2e-12, rtol=0)
        ex += .75*fac*adft.CX*(a@q)
        v = vhf[i] if spin else vhf
        np.testing.assert_allclose(v-vj, adft.CX*(scaled@a), atol=2e-10, rtol=0)
        assert fit.residual <= mf.fit_tol
    assert abs(vhf.exc-ex) < 2e-11
    # SCF converged independently of fitting convergence.
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)) < 1e-7


@pytest.mark.parametrize('spin', [0, 1])
def test_density_kernel(spin):
    mf = solve(molecule(spin, 'sto-3g'), alpha={1: .78, 8: .71})
    d0 = mf.make_rdm1()
    rng = np.random.default_rng(171)
    d = rng.normal(size=d0.shape)
    d = .5*(d + d.swapaxes(-2, -1))/np.linalg.norm(d)
    vind = mf.gen_response()
    e, v = [], []
    h = 1e-5
    for dm in (d0+h*d, d0-h*d):
        v.append(mf.get_veff(dm=dm))
        e.append(mf.energy_elec(dm=dm, vhf=v[-1])[0])
    assert abs((e[0]-e[1])/(2*h) - (d*mf.get_fock(dm=d0)).sum()) < 4e-8
    np.testing.assert_allclose((v[0]-v[1])/(2*h), vind(d), atol=2e-8, rtol=0)
    batch = np.stack((d, 2j*d), axis=-3)
    got = vind(batch)
    np.testing.assert_allclose(got[..., 1, :, :], 2j*got[..., 0, :, :], atol=1e-12)
    anti = rng.normal(size=d0.shape)
    anti -= anti.swapaxes(-2, -1).copy()
    np.testing.assert_allclose(vind(anti), 0., atol=3e-12)


def test_restricted_unrestricted_and_triplet():
    mol = molecule(basis='6-31g')
    mf = solve(mol, alpha='CC')
    um = solve(mol, np.array([mf.make_rdm1()/2]*2), unrestricted=True, alpha='CC')
    assert abs(mf.e_tot-um.e_tot) < 1e-10
    np.testing.assert_allclose(mf.Gradients().kernel(), um.Gradients().kernel(), atol=4e-8)
    d = mf.make_rdm1()
    for sign in (1, -1):
        restricted = mf.gen_response(singlet=(sign == 1))(d)
        unrestricted = um.gen_response()(np.array([d/2, sign*d/2]))
        np.testing.assert_allclose(unrestricted, [restricted, sign*restricted], atol=2e-8)


@pytest.mark.parametrize('spin,alpha', [(0, 2/3), (1, {1: .75, 8: .68})])
def test_response_through_third_order(spin, alpha):
    mf = solve(molecule(spin, '6-31g'), alpha=alpha)
    _polish(mf, tol=5e-12)
    mu = multipole.moments(mf)['dipole']
    a = multipole.polarizability(mf, velocity=False)['dipole_dipole']
    b = multipole.hyperpolarizability(mf)
    np.testing.assert_allclose(b, b.transpose(2, 1, 0), atol=1e-10)
    field = np.array([.23, -.46, .71])
    h = 4e-5
    rows = []
    for sign in (1, -1):
        trial = multipole.with_field(mf, efield=sign*h*field).run(dm0=mf.make_rdm1())
        assert trial.converged
        _polish(trial, tol=5e-12)
        rows.append(np.r_[-trial.e_tot, multipole.moments(trial)['dipole'],
                          multipole.polarizability(trial, velocity=False)['dipole_dipole'].ravel()])
    expected = np.r_[mu@field, a@field, (b@field).ravel()]
    np.testing.assert_allclose((rows[0]-rows[1])/(2*h), expected, atol=5e-6, rtol=0)


@pytest.mark.parametrize('spin,opts', [(0, {}), (0, dict(alpha='HF', lmax_j=2, lmax_x=1)),
                                       (1, dict(alpha={1: .78, 'O': .685}))])
def test_gradient(spin, opts):
    mf = solve(molecule(spin), **opts)
    mol = mf.mol
    g = mf.nuc_grad_method().kernel()
    coords = mol.atom_coords()
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=2e-9)
    np.testing.assert_allclose(np.cross(coords, g).sum(axis=0), 0., atol=2e-8)
    np.testing.assert_allclose(mf.Gradients().kernel(atmlst=[2, 0]), g[[2, 0]], atol=2e-10)
    dr = np.random.default_rng(189).normal(size=coords.shape)
    dr /= np.linalg.norm(dr)
    h = .0001
    def energy(step):
        trial = mol.set_geom_(coords + step*dr, unit='Bohr', inplace=False)
        return solve(trial, mf.make_rdm1(), **opts).e_tot
    assert abs((energy(h)-energy(-h))/(2*h) - (g*dr).sum()) < 3e-8


@pytest.mark.parametrize('spin,opts', [(0, {}), (1, dict(frozen=1, exx='fit'))])
def test_rpa_relaxed_field_geometry_and_plasmon(spin, opts):
    # Element-dependent alpha exercises both factors of the chain rule.
    mol = molecule(spin, '6-31g')
    mf = solve(mol, alpha='CC')
    _polish(mf, tol=8e-12)
    args = dict(auxbasis='def2-svp-ri', nw=60, x0=2.5, **opts)
    mp = rpa.RPA(mf, **args).run()
    assert abs(mp.e_corr-mp.plasmon_energy()) < 2e-10
    ref = (scf.UHF if spin else scf.RHF)(mol)
    if opts.get('exx') == 'fit':
        ref = ref.density_fit(auxbasis=args['auxbasis'])
    assert abs(mp.e_hf-ref.energy_tot(dm=mf.make_rdm1())) < 2e-10
    gradient = mp.gradient()
    mu = mp.dip_moment()
    np.testing.assert_allclose(gradient.sum(0), 0., atol=1e-9)
    def energy(step, field):
        if field:
            trial = multipole.with_field(mf, efield=[0., 0., step]).run(dm0=mf.make_rdm1())
        else:
            coords = mol.atom_coords()
            coords[1, 2] += step
            new = mol.set_geom_(coords, unit='Bohr', inplace=False)
            trial = solve(new, mf.make_rdm1(), alpha=mf.alpha)
        assert trial.converged
        _polish(trial, tol=8e-12)
        return trial.RPA(**args).run().e_tot
    for field, expected in ((True, -mu[2]), (False, gradient[1, 2])):
        h = 6e-5 if field else 1e-4
        assert abs((energy(h, field)-energy(-h, field))/(2*h)-expected) < 6e-7


def test_printbasis_and_angular_cutoffs():
    text = ' NewAuxXGTO H\n S 2\n 1 6.0 .8\n 2 2.0 .5\n P 1\n 1 1.7 1.\n end;\n'
    parsed = adft.x_basis_from_output(text)
    mol = gto.M(atom='H 0 0 0; H 0 0 .75', basis='sto-3g', verbose=0)
    fit = adft.ADFT(mol, x_basis=parsed, lmax_j=1, lmax_x=1).fit
    assert max(fit.jmol._bas[:, gto.ANG_OF]) == 1
    for aux, factor in ((fit.amol, 1/3), (fit.bmol, 2/3)):
        assert aux.nao == 10
        assert all(aux.bas_nprim(i) == 1 for i in range(aux.nbas))
        np.testing.assert_allclose([aux.bas_exp(i)[0] for i in range(3)],
                                   [6*factor, 2*factor, 1.7])
    for bad in ('', text.replace('S 2', 'S 3'), text*2, text.replace('6.0', '-6.0')):
        with pytest.raises(ValueError):
            adft.x_basis_from_output(bad)


def test_guards_and_reset():
    mol = molecule(basis='sto-3g')
    with pytest.raises(ValueError, match='unrestricted'):
        adft.RADFT(molecule(1))
    with pytest.raises(ValueError, match='fit_backend'):
        adft.ADFT(mol, fit_backend='auto')
    for opts in (dict(lmax_x=-1), dict(alpha='bad'), dict(alpha={1: .75, 'H': .72}),
                 dict(alpha=np.nan), dict(alpha={8: 0}), dict(alpha={-1: 1})):
        with pytest.raises(ValueError):
            _ = adft.ADFT(mol, **opts).fit
    with pytest.raises(MemoryError, match='in-core'):
        _ = adft.ADFT(mol).set(max_memory=1).fit
    with pytest.raises(RuntimeError, match='exchange fit failed'):
        adft.ADFT(mol, fit_max_cycle=0).kernel()
    mf = solve(mol)
    with pytest.raises(ValueError, match='real'):
        mf.get_veff(dm=mf.make_rdm1().astype(complex))
    for method in (mf.density_fit, mf.to_gpu):
        with pytest.raises(NotImplementedError):
            method()
    trial = mol.set_geom_(mol.atom_coords()*1.07, unit='Bohr', inplace=False)
    with pytest.raises(ValueError, match='reset'):
        mf.get_veff(trial)
    old = mf.fit
    mf.reset(trial).run()
    assert mf.converged and mf.fit is not old
    assert abs(mf.e_tot - solve(trial).e_tot) < 1e-11


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_fit_tensor(spin):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA driver')
    mol = molecule(spin)
    cpu = solve(mol)
    gpu = solve(mol, fit_backend='gpu')
    assert isinstance(gpu.fit.w, cp.ndarray)
    assert abs(cpu.e_tot-gpu.e_tot) < 2e-10
    np.testing.assert_allclose(cpu.Gradients().kernel(), gpu.Gradients().kernel(), atol=5e-8)
    np.testing.assert_allclose(multipole.hyperpolarizability(cpu),
                               multipole.hyperpolarizability(gpu), atol=1e-5)
    a = cpu.RPA(auxbasis='def2-svp-ri').run()
    b = gpu.RPA(auxbasis='def2-svp-ri').run()
    assert abs(a.e_tot-b.e_tot) < 1e-8
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=1e-7)
    for method in ('TDDFT', 'TDA'):
        solvers = [getattr(ref, method)(frozen=1) for ref in (cpu, gpu)]
        if not spin and method == 'TDA':
            for td in solvers:
                td.singlet = False
        e1, e2 = (td.dense_kernel(3)[0] for td in solvers)
        np.testing.assert_allclose(e1, e2, atol=2.e-8, rtol=0)
        g1, g2 = (td.Gradients().kernel(state=1) for td in solvers)
        np.testing.assert_allclose(g1, g2, atol=1.e-7, rtol=0)


@pytest.mark.parametrize('spin,singlet,frozen', [(0, True, None), (0, False, 1),
                                                 (1, True, None), (1, True, 1)])
def test_excitation_matrices(spin, singlet, frozen):
    mf = solve(molecule(spin, '6-31g'))
    td = mf.TDDFT(frozen=frozen)
    td.singlet = singlet
    def dense(block):
        if spin:
            aa, ab, bb = block
            n = int(np.prod(aa.shape[:2]))
            m = int(np.prod(bb.shape[:2]))
            return np.block([[aa.reshape(n, n), ab.reshape(n, m)],
                             [ab.reshape(n, m).T, bb.reshape(m, m)]])
        n = int(np.prod(block.shape[:2]))
        return block.reshape(n, n)
    a, b = map(dense, td.get_ab())
    np.testing.assert_allclose(a, a.T, atol=1e-11)
    np.testing.assert_allclose(b, b.T, atol=1e-11)
    gap = np.diag(a-b)
    root = np.sqrt(gap)
    eig = np.linalg.eigvalsh(root[:, None]*(a+b)*root)
    assert eig[0] > 0
    for solver, ref in ((td, np.sqrt(eig)), (mf.TDA(frozen=frozen), np.linalg.eigvalsh(a))):
        solver.set(nstates=3, singlet=singlet, conv_tol=2e-10, max_cycle=120).run()
        assert np.all(solver.converged)
        np.testing.assert_allclose(solver.e, ref[:3], atol=5e-9, rtol=0)
        assert solver.nstates == len(solver.xy) == len(solver.converged) == 3
        if solver.solver_used == 'iterative_extra_root':
            assert not np.all(solver.initial_converged)
            assert solver.retry_residual <= solver.conv_tol
        if singlet:
            reference = solver.oscillator_strength()
            assert np.isfinite(reference).all()
        iterative = solver.Gradients().kernel(state=2)
        e, xy = solver.dense_kernel(nstates=3)
        np.testing.assert_allclose(e, ref[:3], atol=1e-10, rtol=0)
        if singlet:
            np.testing.assert_allclose(solver.oscillator_strength(), reference,
                                       atol=5e-8, rtol=0)
        for value, (x, y) in zip(e, xy):
            def flatten(t):
                return np.concatenate([v.ravel() for v in t]) if spin else t.ravel()
            u, v = flatten(x), flatten(y)
            assert abs(mf._fac * (u@u-v@v)-1) < 2e-12
            np.testing.assert_allclose(a@u + b@v, value*u, atol=2e-12, rtol=0)
            if solver is td:
                np.testing.assert_allclose(a@v + b@u, -value*v, atol=2e-12, rtol=0)
            else:
                assert not v.any()
        np.testing.assert_allclose(solver.nuc_grad_method().kernel(state=2),
                                   iterative, atol=2.e-8, rtol=0)


@pytest.mark.parametrize('order', [2, 4])
def test_numerical_hessian(order):
    mol = gto.M(atom='H 0 0 0; H .16 .05 .72', basis='6-31g', verbose=0)
    mf = solve(mol)
    solution, orig = mf.e_tot, mf.make_rdm1().copy()
    calc = mf.Hessian(order=order)
    hessian = calc.kernel()
    np.testing.assert_array_equal(mf.make_rdm1(), orig)
    assert mf.e_tot == solution and mf.mol is mol
    assert calc.max_asymmetry < 6e-6 and calc.min_overlap > .999
    np.testing.assert_allclose(hessian.sum(axis=0), 0., atol=1e-7)
    # Independent curvature from displaced energies along a mixed direction.
    dr = np.array([[.14, -.35, .22], [-.22, .11, -.74]])
    def energy(step):
        xyz = mol.atom_coords()+step*dr
        return solve(mol.set_geom_(xyz, unit='Bohr', inplace=False)).e_tot
    h = .002
    fd = (-energy(2*h)+16*energy(h)-30*solution+16*energy(-h)-energy(-2*h))/(12*h*h)
    analytic = np.einsum('ijxy,ix,jy', hessian, dr, dr)
    assert abs(fd-analytic) < (5e-6 if order == 2 else 3e-7)


@pytest.mark.parametrize('name', ['water_3', 'water_h', 'nh2', 'cation_r', 'h2'])
def test_reference_checks(name):
    import json
    from benchmarks import adft as bench
    cases = json.loads(bench.DATA.read_text())
    checks, _ = bench.compare(name, cases[name])
    for label, (error, tol) in checks.items():
        assert abs(error) <= tol, label


def test_dense_spectrum_guards():
    mf = solve(gto.M(atom='H 0 0 0;H 0 0 .76', basis='6-31g', verbose=0))
    td = mf.TDDFT()
    with pytest.raises(ValueError, match='positive integer'):
        td.dense_kernel(0)
    with pytest.raises(ValueError, match='requested'):
        td.dense_kernel(4)
    with pytest.raises(ValueError, match='empty'):
        mf.TDA(frozen=1).dense_kernel(1)
    with pytest.raises(NotImplementedError, match='symmetry'):
        mf.TDA().set(wfnsym=1).dense_kernel(1)
    with pytest.raises(MemoryError, match='max_memory'):
        mf.TDDFT().set(max_memory=0).dense_kernel(1)
    mf.mo_energy[0] = mf.mo_energy[-1]
    with pytest.raises(ValueError, match='nonpositive'):
        td.dense_kernel(1)


def test_orca_excitation_windows():
    import json
    from benchmarks import adft_excitation as bench

    archive = json.loads(bench.ARCHIVE.read_text())
    cases = list(bench.audit(archive))
    assert len(cases) == 24
    diff = []
    for name, row, fd in cases:
        error = row['gradient'][1][2]-fd
        if 'roots' not in row:
            assert abs(error) < 2e-8
            continue
        diff.append(abs(error))
        # A simple extra or missing ground-state J cannot account for this.
        dj = bench.differences(row['parts']['coulomb'])[2]
        assert abs(abs(error)-abs(dj)) > 1e-3
    assert len(diff) == 20 and min(diff) > .15 and max(diff) < .36
    archive['cases']['cation_td']['windows'][1][0] = 0
    with pytest.raises(ValueError, match='orbital window'):
        list(bench.audit(archive))


@pytest.mark.parametrize('defect', ['none', 'disabled', 'metric', 'energy', 'residual',
                                    'unconverged', 'linalg'])
def test_iterative_retry(monkeypatch, defect):
    from pyscf import lib, tdscf

    mf = solve(gto.M(atom='H .15 .8 0;H 0 .1 .12', basis='6-31g', verbose=0))
    td = mf.TDA().set(nstates=1, conv_tol=1e-9)
    expected = td.copy().dense_kernel(1)[0]
    kernel = tdscf.rhf.TDA.kernel
    calls = []

    def interrupted(self, *args, **kwargs):
        result = kernel(self, *args, **kwargs)
        calls.append(self.nstates)
        if self.nstates == 1 or defect == 'unconverged':
            self.converged[0] = False
        elif defect == 'metric':
            self.xy[-1][0][:] *= 1.2
        elif defect == 'energy':
            self.e[:] = self.e[::-1]
        elif defect == 'residual':
            self.e[-1] += .01
        elif defect == 'linalg':
            raise np.linalg.LinAlgError
        return result

    monkeypatch.setattr(tdscf.rhf.TDA, 'kernel', interrupted)
    e, xy = td.kernel(retry=defect != 'disabled')
    assert calls == ([1] if defect == 'disabled' else [1, 2])
    assert td.nstates == len(xy) == len(e) == len(td.converged) == 1
    assert not td.initial_converged[0]
    assert bool(td.converged[0]) == (defect == 'none')
    if defect == 'none':
        assert td.solver_used == 'iterative_extra_root'
        assert td.retry_residual <= td.conv_tol
        np.testing.assert_allclose(e, expected, atol=1e-10, rtol=0)
    else:
        assert td.solver_used == 'iterative'
    np.testing.assert_array_equal(lib.chkfile.load(td.chkfile, 'tddft/e'), e)
