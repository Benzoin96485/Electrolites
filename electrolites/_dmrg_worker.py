"""One isolated block2 operation. This file runs in the solver interpreter.

block2 owns process-global memory and threading state. No driver or pointer
escapes this process. The parent passes only arrays, settings and MPS files.
"""
import json
from pathlib import Path

import numpy as np


def _pdm(driver, ket, order, bra=None):
    raw = driver.get_npdm(ket, pdm_type=order, bra=bra, iprint=0)
    # block2 stores the creators first and then the annihilators in reverse.
    # PySCF pairs the spin partners in the normal-ordered tensors, and uses
    # the transposed convention for the one-particle matrix.
    axes = [j for i in range(order) for j in (i, 2*order-1-i)]
    return raw.T.copy() if order == 1 else raw.transpose(axes).copy()


def _solve(driver, settings):
    from block2 import Random

    with np.load('integrals.npz', allow_pickle=False) as inp:
        mpo = driver.get_qc_mpo(inp['h'], inp['g'], ecore=float(inp['ecore']), iprint=0)
    tags = settings['tags']
    nroots = len(tags)
    Random.rand_seed(settings['seed'])
    if settings['restart']:
        ket = driver.load_mps('KET', nroots=nroots)
        ket, _ = driver.adjust_mps(ket, dot=2)
    else:
        ket = driver.get_random_mps(tag='KET', bond_dim=settings['bonds'][0],
                                    nroots=nroots, dot=2)
    if nroots > 1:
        ket.weights = driver.bw.VectorFP(settings['weights'])
    ns = len(settings['bonds'])
    # Always carry out the requested two-site sweeps and finish with at
    # least two one-site sweeps. Use our all-root convergence check.
    driver.dmrg(mpo, ket, n_sweeps=ns, bond_dims=settings['bonds'],
                noises=settings['noises'], thrds=[settings['davidson_tol']]*ns,
                tol=0., twosite_to_onesite=settings['switch'], cutoff=settings['cutoff'],
                iprint=settings['iprint'], store_wfn_spectra=False)
    bonds, dw, energies = driver.get_dmrg_results()
    states = ([driver.copy_mps(ket, tags[0])] if nroots == 1 else
              [driver.split_mps(ket, i, tag) for i, tag in enumerate(tags)])
    ident = driver.get_identity_mpo()
    s2 = driver.get_spin_square_mpo(iprint=0)
    # Keep the final MPS expectation distinct from the lowest local
    # eigenvalue seen on a sweep, particularly before the one-site switch.
    energy = [driver.expectation(st, mpo, st) for st in states]
    spin = [driver.expectation(st, s2, st) for st in states]
    overlap = [[driver.expectation(bra, ident, st) for st in states] for bra in states]
    d1 = [_pdm(driver, st, 1) for st in states]
    d2 = [_pdm(driver, st, 2) for st in states]
    return dict(energy=energy, spin=spin, overlap=overlap, d1=d1, d2=d2,
                bonds=bonds, discarded=dw, sweeps=energies)


def _hamiltonian_transition(driver, settings, ket):
    """Fit a shifted Hamiltonian action and measure the actual fitted state."""
    from block2 import Random

    with np.load('integrals.npz', allow_pickle=False) as inp:
        op = driver.get_qc_mpo(inp['h'], inp['g'], ecore=float(inp['ecore']), iprint=0)
    Random.rand_seed(settings['seed'])
    ket, _ = driver.adjust_mps(ket, dot=2)
    dim = settings['dim']
    bra = driver.get_random_mps(tag='DYALL', bond_dim=dim, dot=2)
    driver.multiply(bra, op, ket, bra_bond_dims=[dim], n_sweeps=7, tol=0.,
                    cutoff=1.e-26, twosite_to_onesite=3, iprint=settings['iprint'])
    ident = driver.get_identity_mpo()
    norm = driver.expectation(bra, ident, bra)
    overlap = driver.expectation(bra, ident, ket)
    action = driver.expectation(bra, op, ket)
    out = {f'd{k}': _pdm(driver, ket, k, bra) for k in settings['orders']}
    return dict(norm=norm, overlap=overlap, action=action, **out)


def _csf(driver, ket, settings):
    """Tighten the threshold without asking the trie to enumerate a full CAS."""
    target, limit = settings['cutoff'], settings['max_csf']
    cutoff = target if settings['dimension'] <= limit else max(target, 1. / np.sqrt(limit))
    # The sum of the squared coefficients not seen yet bounds the number
    # of *additional* paths at the next threshold. Fail closed if this
    # sufficient bound cannot advance without exceeding the path budget.
    for _ in range(32):
        paths, coeff = driver.get_csf_coefficients(ket, cutoff=cutoff, iprint=0)
        if len(coeff) > limit:
            break
        if cutoff == target:
            return dict(paths=paths, coeff=coeff)
        if len(coeff) == limit:
            break
        missing = max(0., 1. - float(coeff @ coeff))
        lower = np.sqrt((missing + 1.e-12) / (limit - len(coeff)))
        if not lower < cutoff:
            break
        cutoff = max(target, lower)
    return dict(limited=True, threshold=cutoff)


def _evaluate(driver, settings):
    left, right = settings['left'], settings['right']
    states = {tag: driver.load_mps(tag) for tag in dict.fromkeys(left + right)}
    if settings['action'] == 'overlap':
        ident = driver.get_identity_mpo()
        return dict(overlap=[[driver.expectation(states[i], ident, states[j])
                              for j in right] for i in left])
    i, j = left[0], right[0]
    if settings['action'] == 'csf':
        return _csf(driver, states[j], settings)
    if settings['action'] == 'hamiltonian':
        return _hamiltonian_transition(driver, settings, states[j])
    bra = states[i] if i != j else None
    return {f'd{k}': _pdm(driver, states[j], k, bra) for k in settings['orders']}


def main():
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    settings = json.loads(Path('settings.json').read_text())
    driver = DMRGDriver(stack_mem=settings['stack_mem'], scratch=str(Path.cwd()),
                        n_threads=settings['threads'], n_mkl_threads=1, mpi=None,
                        symm_type=SymmetryTypes.SU2)
    driver.initialize_system(n_sites=settings['norb'], n_elec=settings['nelec'],
                             spin=settings['spin'], singlet_embedding=True)
    operation = _solve if settings['action'] == 'solve' else _evaluate
    result = operation(driver, settings)
    np.savez('result.npz', **result)


if __name__ == '__main__':
    main()
