"""Restricted SOC-TDA and SOC-TDHF/TDDFT. Add 'pbe0' for the large-grid ORCA tests."""
from copy import copy
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import dft, fci, gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks.soc_td_bench import reference
from electrolites import qdpt, soc_td
from electrolites.isc.soc import SpinState

CM = nist.HARTREE2WAVENUMBER


def close(a, b, tol=1e-10):
    assert_allclose(a, b, rtol=0, atol=tol)


def determinant_test():
    """Realize arbitrary CIS roots in a 4-electron, 5-orbital determinant basis."""
    rng = np.random.default_rng(7051)
    n, o = 5, 2
    ne = o, o
    ci = np.zeros((10, 10))
    ci[0, 0] = 1.
    es, et = np.array([.31, .43]), np.array([.20, .29, .34])
    states = [SpinState(0, ci, ne, n, 0.)]
    inputs = []
    for spin, energies in enumerate((es, et)):
        x = rng.normal(size=(o*(n-o), len(energies)))
        x = np.linalg.qr(x)[0].T.reshape(len(energies), o, n-o)
        phase = np.exp(1j*rng.random(len(x)))
        inputs.append(x*phase[:, None, None])
        for amp, e, p in zip(x, energies, phase, strict=True):
            vec = np.zeros((10, 5 if spin else 10))
            for i, a in np.ndindex(o, n-o):
                b = fci.addons.des_b(ci, n, ne, i)
                if spin:
                    y = fci.addons.cre_a(b, n, (o, o-1), a+o)
                else:
                    alpha = fci.addons.des_a(ci, n, ne, i)
                    y = (fci.addons.cre_a(alpha, n, (o-1, o), a+o) +
                         fci.addons.cre_b(b, n, (o, o-1), a+o))/np.sqrt(2.)
                vec += amp[i, a]*y
            states.append(SpinState(spin, vec*p, (o+spin, o-spin), n, e))
    z = rng.normal(size=(3, n, n))*1e-3
    z = z-z.transpose(0, 2, 1)
    r = rng.normal(size=(3, n, n))
    r = r+r.transpose(0, 2, 1)
    s, t = inputs
    out = soc_td._assemble(es, et, s, t, s, z, r, np)
    zero = soc_td._assemble(es, et, s, t, s, z*0, r, np)
    close(zero.energies, np.sort(np.r_[0., es, et.repeat(3)]))
    for w in et:
        close(zero.oscillator_strengths[zero.energies[1:] == w], 0.)
    assert np.count_nonzero(out.oscillator_strengths > 1e-12) > len(es)
    ref = qdpt.state_interaction(states, z)
    close(out.soc, ref.soc, 1e-14)
    close(out.energies, ref.energies)
    shift = 2*np.trace(r[:, :o, :o], axis1=1, axis2=2)
    mu = ref.one_body(-r) + shift[:, None, None]*np.eye(len(out.energies))
    # Compare in the original basis to remove eigensolver phase choices.
    close(out.vectors @ out.dipoles @ out.vectors.conj().T,
          ref.vectors @ mu @ ref.vectors.conj().T)
    close(out.oscillator_strengths,
          (2./3.) * (ref.energies[1:]-ref.energies[0]) * np.sum(abs(mu[:, 0, 1:])**2, axis=0))
    rot = Rotation.from_rotvec([.3, .1, -.7]).as_matrix()
    rz, rr = [np.einsum('ab,bij->aij', rot, a) for a in (z, r)]
    turned = soc_td._assemble(es, et, s, t, s, rz, rr, np)
    close(turned.energies, out.energies)
    close(turned.oscillator_strengths, out.oscillator_strengths, 1e-9)
    print('ok  CIS determinant reference, complex phases, transition dipoles and rotation')


def components(out):
    # Recover the Cartesian magnitudes of ORCA's two reduced SOC tables
    # directly from the assembled Hamiltonian in M=+1,0,-1 order.
    ts = out.soc[5:, :5].reshape(4, 3, 5)
    plus, zero, minus = ts.transpose(1, 0, 2)
    st = np.stack([(plus-minus)/np.sqrt(2.), (plus+minus)/np.sqrt(2.), zero], axis=2)
    tt = out.soc[5:, 5:].reshape(4, 3, 4, 3)
    tt = np.einsum('iajb,cba->ijc', tt, qdpt._spin(1))/np.sqrt(2.)
    return abs(st.reshape(-1, 3))*CM, abs(tt[np.triu_indices(4)])*CM


def compare(out, ref, label, *, energy_tol=1.5e-8, soc_tol=.0052, level_tol=.009):
    st, tt = components(out)
    ds = np.max(abs(st-abs(np.array(ref['st_cm']))))
    dt = np.max(abs(tt-abs(np.array(ref['tt_cm']))))
    de = max(abs(out.spin_free[[1, 2, 3, 4, 5, 8, 11, 14]] - ref['energies']))
    dl = max(abs(out.levels_cm-ref['levels_cm']))
    df = max(abs(out.oscillator_strengths-ref['strengths']))
    print(f'{label} ORCA 7  spin-free={de:.2e} Eh  ST={ds:.2e} TT={dt:.2e}  '
          f'levels={dl:.2e} cm^-1  df={df:.2e}')
    assert de < energy_tol
    assert max(ds, dt) < soc_tol
    assert dl < level_tol
    assert df < 5e-6
    close(out.energies[0]*CM, ref['stabilization_cm'], 6e-5)
    close(out.soc, out.soc.conj().T)
    close(out.weights.sum(axis=0), 1.)
    close(out.weights.sum(axis=1), [1]*5 + [3]*4)
    close(out.dipoles, out.dipoles.conj().transpose(0, 2, 1))
    if out.metadata['tda']:
        # Check weak, intensity-borrowing lines separately.
        trip = out.weights[5:, 1:].sum(axis=0) > .5
        assert trip.sum() == 12
        close(out.oscillator_strengths[trip], np.array(ref['strengths'])[trip], 3e-9)


def check_controls():
    mf, _ = reference('h2o')
    s, t = mf.TDA(), mf.TDA()
    for td, singlet in ((s, True), (t, False)):
        td.singlet = singlet
        td.nstates = 2 if singlet else 3
        td.kernel()
        assert np.all(td.converged)
    r = soc_td.mix(s, t)
    moved = soc_td.mix(s, t, origin=[.45, -.9, .02])
    close(r.oscillator_strengths, moved.oscillator_strengths)
    close(r.dipoles, moved.dipoles)
    for td in (s, t):
        td.xy = [(a*np.exp(.3j*i), 0) for i, (a, b) in enumerate(td.xy)]
    phased = soc_td.mix(s, t)
    close(phased.energies, r.energies)
    close(phased.oscillator_strengths, r.oscillator_strengths)
    for method in ('ri1x', '1e'):
        alt = soc_td.mix(s, t, method=method)
        assert alt.metadata['method'] == method
    for key, val in [('converged', [True, False]), ('e', [-1., 1.]),
                     ('xy', None), ('nstates', 3)]:
        bad = copy(s)
        setattr(bad, key, val)
        assert_raises(ValueError, soc_td.mix, bad, t)
    bad = copy(s)
    bad.xy = [(a*1.1, b) for a, b in s.xy]
    assert_raises(ValueError, soc_td.mix, bad, t)
    bad = copy(s)
    bad.frozen = [0]
    assert_raises(NotImplementedError, soc_td.mix, bad, t)
    assert_raises(ValueError, soc_td.mix, t, s)
    other = copy(t)
    other._scf = copy(mf)
    assert_raises(ValueError, soc_td.mix, s, other)
    other = copy(t)
    other.singlet = None
    assert_raises(ValueError, soc_td.mix, s, other)
    bad = copy(t)
    bad.xy = [(a, np.zeros_like(a)) for a, _ in t.xy]
    assert_raises(ValueError, soc_td.mix, s, bad)
    assert_raises(ValueError, soc_td.mix, s, t, origin=[1, 2])
    assert_raises(ValueError, soc_td.run, mf, nroots=0)
    assert_raises(ValueError, soc_td.run, mf, solver='bad')
    assert_raises(RuntimeError, soc_td.run, mf, solver='iterative', max_cycle=1)
    uhf = scf.UHF(gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)).run()
    assert_raises(NotImplementedError, soc_td.run, uhf)
    print('ok  origin, phases, SOMF methods, unequal roots, convergence and reference guards')


def check_ks(gpu, name='h2o'):
    rhf, _ = reference(name)
    mf = dft.RKS(rhf.mol, xc='pbe0')
    mf.grids.level = 1
    mf.kernel()
    assert mf.converged
    for tda in (True, False):
        s = mf.TDA() if tda else mf.TDDFT()
        s.nstates = 3
        s.conv_tol = 1e-7
        s.kernel()
        assert np.all(s.converged)
        out = soc_td.run(mf, 3, tda=tda)
        close(out.spin_free[1:4], s.e, 1e-8)
        # Undo state mixing and check the response transition moments.
        mu = out.vectors @ out.dipoles @ out.vectors.conj().T
        close(abs(mu[:, 0, 1:4].T), abs(s.transition_dipole()), 1e-6)
        print(f'{name} PBE0 tda={tda}  singlets vs PySCF', max(abs(out.spin_free[1:4]-s.e)))
        if gpu:
            dev = soc_td.run(mf.to_gpu(), 3, tda=tda)
            print('  GPU PBE0 dE', max(abs(dev.energies-out.energies)))
            close(dev.energies, out.energies, 1e-8)
            close(dev.oscillator_strengths, out.oscillator_strengths, 1e-7)


def check_ks_orca(gpu):
    """Separate the KS diagonal error from the SOC matrix comparison."""
    path = Path(__file__).resolve().parents[1] / 'benchmarks/data/soc_td_pbe0_orca7.json'
    for name, refs in json.loads(path.read_text()).items():
        atom = refs['tda']['input'].split('xyz 0 1')[1].split('*')[0]
        mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc='pbe0')
        mf.grids.atom_grid, mf.grids.prune = (150, 974), None
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 150
        mf.kernel()
        assert mf.converged
        for tag, ref in refs.items():
            close(mf.e_tot, ref['scf_e'], 1e-7)
            r = soc_td.run(mf.to_gpu() if gpu else mf, 4, tda=tag == 'tda')
            # Independent quadratures differ even after matching the PBE
            # constants. Keep the tighter same-grid test in check_ks().
            compare(r, ref, f'{name} PBE0 {tag}', energy_tol=1e-7, level_tol=.025)
            # This second calculation isolates the off-diagonal model.
            # Keep the independent diagonal for the primary checks above.
            e = ref['energies']
            d = np.r_[0., e[:4], np.repeat(e[4:], 3)]
            w = np.linalg.eigvalsh(r.soc + np.diag(d))
            delta = (w-w[0])*CM - ref['levels_cm']
            print('  levels on the ORCA diagonal, cm^-1', max(abs(delta)))
            close(delta, 0., .0052)


def check_model(name, gpu):
    mf, refs = reference(name)
    for tag, ref in refs.items():
        tda = tag == 'tda'
        host = soc_td.run(mf, 4, tda=tda)
        assert host.metadata['solver'] == 'dense'
        tolerances = dict(energy_tol=2e-7, soc_tol=.01, level_tol=.05) if name == 'tiocl2' else {}
        compare(host, ref, f'{name} {tag}', **tolerances)
        if gpu:
            dev = soc_td.run(mf.to_gpu(), 4, tda=tda, solver='dense', somf_device='gpu')
            assert dev.metadata['backend'] == dev.metadata['somf_device'] == 'gpu'
            print('  GPU dE', max(abs(dev.energies-host.energies)),
                  'df', max(abs(dev.oscillator_strengths-host.oscillator_strengths)))
            close(dev.energies, host.energies, 1e-8)
            close(dev.oscillator_strengths, host.oscillator_strengths, 1e-8)
            if name == 'h2o':
                it = soc_td.run(mf.to_gpu(), 4, tda=tda, solver='iterative')
                close(it.energies, host.energies, 1e-8)
                close(it.oscillator_strengths, host.oscillator_strengths, 1e-8)


if __name__ == '__main__':
    gpu = 'gpu' in sys.argv[1:]
    if set(sys.argv[1:]) - {'gpu', 'pbe0'}:
        raise SystemExit('usage: python tests/test_soc_td.py [gpu] [pbe0]')
    if 'pbe0' in sys.argv[1:]:
        check_ks(gpu, 'h2co')
        check_ks_orca(gpu)
        print('large-grid PBE0 checks passed')
        sys.exit(0)
    determinant_test()
    check_controls()
    for name in ('h2o', 'h2co', 'tiocl2'):
        check_model(name, gpu)
    check_ks(gpu)
    print('all passed')
