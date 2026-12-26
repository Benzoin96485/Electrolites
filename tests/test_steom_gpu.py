"""GPU STEOM-CCSD against the CPU path, with exact and fitted integrals."""
import numpy as np
import pytest
from pyscf import cc, df, gto, scf

pytest.importorskip('cupy')


@pytest.fixture(scope='module')
def rhf():
    mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H .1 .9429 -.5876; H 0 -.9429 -.5876',
                basis='6-31g*', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)


@pytest.mark.parametrize('fitted', [False, True])
def test_matches_cpu(rhf, fitted, monkeypatch):
    from gpu4pyscf.cc import ccsd_incore
    import electrolites
    from electrolites import steom
    from electrolites.dfccsd import DFCCSD
    electrolites.patch_all()
    cpu = cc.CCSD(rhf, frozen=2)
    if fitted:
        cpu = cpu.density_fit(auxbasis=df.make_auxbasis(rhf.mol, mp2fit=True))
        gpu = DFCCSD(rhf.to_gpu(), frozen=2)
    else:
        gpu = ccsd_incore.CCSD(rhf.to_gpu(), frozen=2)
    for c in (cpu, gpu):
        c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-11, 1e-8, 200
        c.kernel()
        assert c.converged
    a, b = (steom.prepare(c, 4, othresh=.01, vthresh=.01) for c in (cpu, gpu))
    assert a.active_occ.shape == b.active_occ.shape and a.active_vir.shape == b.active_vir.shape
    errors = [abs(cpu.e_corr - gpu.e_corr), abs(a.ip.energies - b.ip.energies).max(),
              abs(a.ea.energies - b.ea.energies).max()]
    for triplet in (False, True):
        for method in ('steom', 'ih-fsmr'):
            x, y = (m.solve(4, triplet=triplet, method=method) for m in (a, b))
            errors.append(abs(x.energies - y.energies).max())
            assert np.allclose(x.active_character, y.active_character, atol=1e-6)
    f, g = steom.oscillator_strengths(cpu, a.solve(4)), steom.oscillator_strengths(gpu, b.solve(4))
    print(fitted, errors, abs(f - g).max())
    assert max(errors) < 1e-7 and np.allclose(f, g, atol=1e-6)
    p, q = (steom.properties(m, m.solve(4)) for m in (a, b))
    print('properties', abs(p.oscillator - q.oscillator).max(),
          abs(p.state_dipoles - q.state_dipoles).max())
    assert np.allclose(p.oscillator, q.oscillator, atol=1e-6)
    assert np.allclose(p.state_dipoles, q.state_dipoles, atol=1e-5)
    dense = b.solve(4)
    monkeypatch.setattr(steom, '_DENSE', 0)
    assert np.allclose(b.solve(4).energies, dense.energies, atol=1e-9, rtol=0)


def test_core_matches_cpu(rhf):
    from gpu4pyscf.cc import ccsd_incore
    import electrolites
    from electrolites import steom
    electrolites.patch_all()
    out = []
    for c in (cc.CCSD(rhf), ccsd_incore.CCSD(rhf.to_gpu())):
        c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-11, 1e-8, 200
        c.kernel()
        assert c.converged
        m = steom.prepare(c, 3, core=1)
        r = m.solve(3, valence=True)
        out.append((m.ip.energies, m.solve(3).energies, r.energies,
                    steom.properties(m, r).oscillator))
    print('core', [abs(x - y).max() for x, y in zip(*out)])
    assert all(np.allclose(x, y, atol=1e-7, rtol=0) for x, y in zip(*out))


def test_solvent_and_spin_orbit_match_cpu():
    from gpu4pyscf import scf as gscf
    from gpu4pyscf.solvent.pcm import PCM as GPCM
    from pyscf.solvent.pcm import PCM
    import electrolites
    from electrolites import solvent_corr, steom_pcm, steom_soc
    electrolites.patch_all()
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H .015 -.757 .587', basis='6-31g', verbose=0)
    out = []
    for module, model in ((scf, PCM), (gscf, GPCM)):
        s = model(mol)
        s.lebedev_order, s.surface_discretization_method = 11, 'ISWIG'
        mf = module.RHF(mol).PCM(s).run(conv_tol=1e-12, conv_tol_grad=1e-9)
        c = solvent_corr.CCSD(mf, 'ptes', frozen=1, auxbasis='def2-svp-ri')
        c.conv_tol, c.conv_tol_normt = 1e-11, 1e-8
        c.run()
        m = steom_pcm.prepare(c, active=(3, 2))
        a, b = m.solve(3), m.solve(3, triplet=True)
        o = steom_soc.mix(m, a, b)
        out.append((a.energies, b.energies, steom_pcm.shifts(m, a), steom_pcm.shifts(m, a, 1.776),
                    o.energies, o.oscillator_strengths))
    print('solvent, soc', [abs(x - y).max() for x, y in zip(*out)])
    assert all(np.allclose(x, y, atol=1e-7, rtol=0) for x, y in zip(*out))
