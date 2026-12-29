"""Independent FCI spin-flip densities and larger DF-EOM-CCSD examples.

Run --h2 for exact two-electron controls, --methylene for four cc-pVTZ
geometries, or --interstate for HeH+ and CH2 transitions between targets.
All modes need a GPU for the DF-EOM-CCSD calculation.
"""
import argparse
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import df, fci, gto, lib, scf

from electrolites import ueom_sf_density as sf
from electrolites.dfuccsd import DFUCCSD


def solve(mf):
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    mc = DFUCCSD(mf.to_gpu())
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    return mc


def fitted_hamiltonian(mf):
    mol = mf.mol
    c = mf.mo_coeff
    # The fitted Hamiltonian must have the exact SCF Fock as its normal
    # ordered one-body block, just as in the DF-CCSD calculation.
    aux = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    b = c.T @ lib.unpack_tril(np.vstack(list(aux.loop()))) @ c
    eri = np.einsum('Ppq,Prs->pqrs', b, b)
    h = c.T @ mf.get_fock() @ c - 2*eri[:, :, 0, 0] + eri[:, 0, 0, :]
    return h, eri


def hydrogen(length):
    # In a common two-orbital basis each of the two polarized target
    # sectors is one-dimensional. CCSD and the SF expansion are complete.
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {length}', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    mc = solve(mf.to_uhf())
    d = sf.kernel(mc)
    h, eri = fitted_hamiltonian(mf)
    solver = fci.direct_spin1.FCI(mol)
    e0, ci = solver.kernel(h, eri, 2, (1, 1))
    e1, _ = solver.kernel(h, eri, 2, (2, 0))
    ref = solver.make_rdm1s(ci, 2, (1, 1))
    assert_allclose(d.state(), ref, rtol=0, atol=2e-9)
    assert sorted(d.pairs.delta_ms) == [-1, 1]
    assert_allclose(d.pairs.energies, e1-e0, rtol=0, atol=2e-9)
    weights = np.linalg.svd(ci, compute_uv=False)**2
    # Removing orbital 0 from the polarized determinant leaves 1.
    # Removing 1 leaves 0 with a minus sign. The overall SF phase is free.
    swap = np.array([[0., 1.], [-1., 0.]])
    for k, delta in enumerate(d.pairs.delta_ms):
        forward = swap @ (ci.T if delta == -1 else ci)
        scale = np.sum(d.dm_0k[k]*forward)
        assert_allclose(abs(scale), abs(ci[0, 0]), rtol=0, atol=2e-9)
        error = max(np.max(abs(d.dm_0k[k]-scale*forward)),
                    np.max(abs(d.dm_k0[k]-forward.T/scale)))
        assert error < 2e-9
        for side in ('0k', 'k0'):
            assert_allclose(d.nto(k, side).weights, weights, rtol=0, atol=2e-9)
        assert_allclose(d.spin_ladder(k), 0., atol=2e-9)
        assert_allclose(d.transition_product(k), 1., atol=2e-9)
        print(json.dumps(dict(r_A=length, delta_ms=int(delta), FCI_gap_Eh=e1-e0,
                              energy_error_Eh=abs(d.pairs.energies[k]-(e1-e0)),
                              density_error=error, weights=weights.tolist(),
                              norm2_0k=d.nto(k).norm2, norm2_k0=d.nto(k, 'k0').norm2,
                              product=d.transition_product(k))), flush=True)


def unpaired(d, root=None):
    """Spin-summed natural occupations and the two Head-Gordon indices."""
    c = np.linalg.cholesky(d.overlap_ao)
    density = sum(d.state(root, ao=True))
    occ = np.linalg.eigvalsh(c.T @ (.5*(density+density.T)) @ c)[::-1]
    return dict(frontier=occ[3:5].tolist(), n_u=np.minimum(occ, 2-occ).sum(),
                n_u_nl=((occ*(2-occ))**2).sum(), minimum=occ[-1], maximum=occ[0])


def methylene_cc(geometry):
    from benchmarks.ueom_sf_left import CH2

    r, angle, _ = CH2[geometry]
    x, z = r*np.sin(np.deg2rad(angle/2)), -r*np.cos(np.deg2rad(angle/2))
    atom = [('C', (0., 0., 0.)), ('H', (x, 0., z)), ('H', (-x, 0., z))]
    mol = gto.M(atom=atom, spin=2, basis='cc-pvtz', verbose=0)
    return solve(scf.UHF(mol).run(conv_tol=1e-13))


def methylene(geometry):
    d = sf.kernel(methylene_cc(geometry), 4, delta_ms=-1)
    population = d.populations()
    assert_allclose(population.sum(axis=1), [5., 3.], atol=1e-8)
    for k, energy in enumerate(d.pairs.energies):
        nk = d.populations(k)
        assert_allclose(nk.sum(axis=1), [4., 4.], atol=1e-8)
        ladder = d.spin_ladder(k)
        dd = d.ndo(k)
        for s in range(2):
            actual = dd[s].attachment - dd[s].detachment
            diff = d.difference(k)[s]
            assert_allclose(actual, .5*(diff+diff.T), atol=2e-10)
        side = {}
        for key in ('0k', 'k0'):
            nto = d.nto(k, key)
            ordered = d.transition(k, key)
            assert_allclose((nto.hole*nto.singular_values) @ nto.particle.T,
                            ordered.T if key == '0k' else ordered, atol=2e-10)
            side[key] = dict(norm2=nto.norm2, weights=nto.weights[:3].tolist())
        print(json.dumps(dict(geometry=geometry, root=k, energy_Eh=energy,
                              overlap_product=d.transition_product(k),
                              ladder=ladder, ladder_product=np.prod(ladder),
                              population_change=(nk-population).tolist(),
                              transition=side, indices=unpaired(d, k),
                              reference=unpaired(d))), flush=True)


def target_scales(mc, pairs, delta, states):
    """Project the two-electron e^T R ket onto each normalized FCI root."""
    from pyscf.cc import eom_uccsd

    spin = int(delta == -1)
    n = mc.nmo[spin]
    i, j = fci.cistring.gen_occslst(range(n), 2).T
    t = mc.t1[spin][0]
    scales = []
    for vector, ci in zip(pairs.right, states):
        singles, doubles = eom_uccsd.vector_to_amplitudes_eomsf(vector, mc.nmo, mc.nocc)
        r = singles[1-spin][0]
        # In the polarized determinant basis only R1, R2 and T1 R1 survive.
        c = np.zeros((n, n))
        c[0, 1:] = r
        c[1:, 1:] = np.outer(t, r) - np.outer(r, t) - doubles[2*spin][0, 0]
        ket = delta*c[i, j]
        scale = ket @ ci.ravel()
        assert_allclose(ket, scale*ci.ravel(), rtol=0, atol=2e-9)
        scales.append(scale)
    return scales


def heh_transitions():
    """All 15 lines between the six polarized two-electron roots per sector."""
    mol = gto.M(atom='He 0 0 0; H 0 0 .78', charge=1, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    mc = solve(mf.to_uhf())
    h, eri = fitted_hamiltonian(mf)
    solver = fci.direct_spin1.FCI(mol)
    pos = mf.mo_coeff.T @ mol.intor_symmetric('int1e_r', comp=3) @ mf.mo_coeff
    for delta, nelec in ((-1, (0, 2)), (1, (2, 0))):
        w, states = solver.kernel(h, eri, mol.nao, nelec, nroots=6)
        pairs = mc.eomsf_pairs(6, delta_ms=delta)
        scales = target_scales(mc, pairs, delta, states)
        for i in range(len(states)-1):
            lines = sf.interstate(mc, pairs, i, list(range(i+1, len(states))))
            assert_allclose(lines.gap[0], w[i+1:]-w[i], rtol=0, atol=2e-9)
            for k, excited in enumerate(states[i+1:]):
                gap = w[i+k+1]-w[i]
                fwd = np.asarray(solver.trans_rdm1s(states[i], excited, mol.nao, nelec))
                rev = np.asarray(solver.trans_rdm1s(excited, states[i], mol.nao, nelec))
                mu = -np.einsum('spq,xqp->x', fwd, pos)
                nu = -np.einsum('spq,xqp->x', rev, pos)
                fi = (2./3)*(gap)*(mu @ nu)
                # The left bra has the reciprocal scale of its paired ket.
                # Neither the density nor the dipole enters this alignment.
                a = np.array([s[0, k] for s in lines.dm_ij])
                b = np.array([s[0, k] for s in lines.dm_ji])
                scale = scales[i+k+1]/scales[i]
                density = max(abs(a-scale*fwd).max(), abs(b-rev/scale).max())
                moment = max(abs(lines.mu_ij[0, k]-scale*mu).max(),
                             abs(lines.mu_ji[0, k]-nu/scale).max())
                error = abs(lines.f_ij[0, k]-fi)
                print(json.dumps(dict(name='HeH+', delta_ms=delta, initial=i, final=i+k+1,
                                      gap_Eh=gap, gap_error_Eh=abs(lines.gap[0, k]-gap),
                                      fci_strength=fi,
                                      density_error=density, moment_error=moment,
                                      strength_error=error)), flush=True)
                if not max(density, moment, error) < 2e-8:
                    raise RuntimeError('interstate FCI check failed')


def methylene_transitions():
    mc = methylene_cc('X')
    pairs = mc.eomsf_pairs(4, delta_ms=-1)
    for i in range(3):
        final = list(range(i+1, 4))
        t = sf.interstate(mc, pairs, i, final)
        for j, k in enumerate(final):
            print(json.dumps(dict(name='CH2', initial=i, final=k, gap_Eh=t.gap[0, j],
                                  mu_ij=t.mu_ij[0, j].tolist(), mu_ji=t.mu_ji[0, j].tolist(),
                                  line_strength=t.line_strength[0, j], f=t.f_ij[0, j])),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument('--h2', action='store_true')
    run.add_argument('--methylene', action='store_true')
    run.add_argument('--interstate', action='store_true')
    args = parser.parse_args()
    if args.h2:
        for length in (.74, 1.2, 1.6):
            hydrogen(length)
    elif args.interstate:
        heh_transitions()
        methylene_transitions()
    else:
        for geometry in 'Xbac':
            methylene(geometry)
