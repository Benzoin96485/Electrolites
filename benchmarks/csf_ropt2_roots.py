"""HCN CISD root changes in CSF-ROPT2 numerical gradients, ORCA 7.0.0.

    python -m benchmarks.csf_ropt2_roots
    python -m benchmarks.csf_ropt2_roots --gpu
    python -m benchmarks.csf_ropt2_roots --write-inputs DIR
    python -m benchmarks.csf_ropt2_roots --collect DIR --output data.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import df, fci, gto, mcscf

from benchmarks.csf_ropt2 import collect, reference
from benchmarks.csf_ropt2_gradient import _gradient
from electrolites import csf_rohf, csf_ropt2
from electrolites._csf_numgrad import _overlap

DATA = Path(__file__).with_name('data')/'csf_ropt2_roots_orca7.json'
CENTERS = ('t400', 't464')
PAIRS = {'n': (0, .005), '': (1, .005), 'h': (2, .005), 'c2': (1, .0025),
         'c4': (1, .00125), 'c8': (1, .000625)}


def _triplets(mf, c, auxbasis):
    """Full M_S=1 Hamiltonian, independent of the spin-adapted excitation span."""
    mc = mcscf.CASCI(mf, 4, (3, 1))
    h, core = mc.get_h1eff(c)
    if auxbasis:
        active = c[:, mc.ncore:mc.ncore+4]
        eri = df.DF(mf.mol, auxbasis=auxbasis).ao2mo((active,)*4)
    else:
        eri = mc.get_h2eff(c)
    addr, mat = fci.direct_spin1.pspace(h, eri, 4, (3, 1), np=16)
    hamiltonian = np.empty((16, 16))
    hamiltonian[np.ix_(addr, addr)] = mat
    e, v = np.linalg.eigh(hamiltonian)
    s2 = np.array([mc.fcisolver.spin_square(x.reshape(4, 4), 4, (3, 1))[0] for x in v.T])
    mask = abs(s2-2) < 1.e-8
    if mask.sum() != 15 or abs(s2.max()-6) > 1.e-8:
        raise AssertionError('expected 15 triplets and one quintet')
    return e[mask]+core, v[:, mask].T


def point(archive, key):
    mf, ref, kw = reference(archive, key)
    row = archive['cases'][key]
    c = ref['mo_coeff']
    energies, vectors = _triplets(mf, c, kw['auxbasis'])
    shifts = energies-ref['e_tot']
    states = vectors.reshape(15, 4, 4)
    weights = (vectors @ csf_rohf.ci_vector(ref['csf']).ravel())**2
    selected = int(np.argmin(abs(shifts-row['e_internal'])))
    if abs(shifts[selected]-row['e_internal']) > 1.e-9:
        raise AssertionError(f'no root reproduces the ORCA correction at {key}')
    out = csf_ropt2.kernel(mf, ref, **kw)
    np.testing.assert_allclose(shifts, out['cisd_energies']+out['cisd_offset'],
                               atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(weights, out['cisd_weights'], atol=1.e-9, rtol=0.)
    if out['cisd_root'] != weights.argmax():
        raise AssertionError(key)
    error = max(abs(x-out['e_class'][k]) for k, x in row['e_class'].items())
    if error > 1.e-9:
        raise AssertionError(f'external mismatch at {key}')
    # Only the pure CSF density allows adding the same external energy
    # to both roots. A CISD density belongs to the selected eigenstate.
    roots = None if kw['cisd_density'] else energies[[0, 4]]+out['e_ext']
    return dict(mol=mf.mol, occupied=c[:, :9], states=states[[0, 4]],
                weights=weights[[0, 4]], roots=roots, shifts=shifts[[0, 4]],
                selected=selected, maximum=int(weights.argmax()), orca=row['e_tot'],
                external_error=error)


def fourth_order(archive):
    """Both roots from ordinary and tighter ORCA MOs and fresh CSF restarts."""
    rows = {}
    for suffix in ('p', 'm', 'c2p', 'c2m'):
        key = 't400'+suffix
        mf, ref, kw = reference(archive, key)
        restart = csf_rohf.scf(mf, ref['csf'], mo_coeff=ref['mo_coeff'], max_cycle=500,
                               conv_tol=1.e-13, conv_tol_grad=1.e-11)
        e = _triplets(mf, restart['mo_coeff'], None)[0]
        external = csf_ropt2.kernel(mf, restart, **kw)['e_ext']
        rows[suffix] = np.stack([point(archive, key)['roots'],
                                 point(archive, 'tight'+suffix)['roots'],
                                 e[[0, 4]]+external])
    outer = (rows['p']-rows['m'])/.01
    inner = (rows['c2p']-rows['c2m'])/.005
    return inner, (4*inner-outer)/3


def overlap(center, other):
    cross = gto.intor_cross('int1e_ovlp', center['mol'], other['mol'])
    m = center['occupied'].T @ cross @ other['occupied']
    return abs(np.array([[_overlap(m, 5, (3, 1), bra, ket) for ket in other['states']]
                         for bra in center['states']]))


def replay(archive, gpu=False):
    targets = np.empty((2, 3))
    for k in CENTERS:
        center = point(archive, k)
        print(k, 'center weights', center['weights'], 'ORCA root', center['selected'])
        print('atom    step   -h/+h ORCA   max weight    ORCA pair      root 0     root 4')
        for suffix, (i, step) in PAIRS.items():
            minus, plus = [point(archive, k+suffix+sign) for sign in 'mp']
            for p in (minus, plus):
                ov = overlap(center, p)
                if min(ov.diagonal()) < .999 or max(ov[0, 1], ov[1, 0]) > .001:
                    raise AssertionError('unresolved HCN root identity')
            pair = (plus['orca']-minus['orca'])/(2*step)
            d = (plus['roots']-minus['roots'])/(2*step)
            if k == 't400' and step == .005:
                targets[:, i] = d
            if i < 2 and step == .005:
                actual = archive['cases'][k]['gradient'][i][2]
                if abs(actual-pair) > 2.e-6:
                    raise AssertionError(f'{k} explicit displacement mismatch')
            print(f" {'NCH'[i]}   {step:.6f}     {minus['selected']}/{plus['selected']}"
                  f"          {minus['maximum']}/{plus['maximum']}"
                  f"    {pair:12.7f} {d[0]:11.7f} {d[1]:11.7f}", flush=True)

    _, values = fourth_order(archive)
    for label, pair in zip(('ordinary', 'tighter', 'restarted'), values):
        print(f'{label} fourth-order C z, roots 0 and 4 in Eh/bohr', pair)
    np.testing.assert_allclose(values[1], values[2], atol=1.e-6, rtol=0)
    for mode in ('exact', 'ri', 'rifc'):
        for suffix in ('r', 'd'):
            key = mode+suffix
            p = point(archive, key)
            print(f"{key:6} weights {p['weights']} ORCA root {p['selected']} "
                  f"max weight {p['maximum']} external error {p['external_error']:.3g} Eh")
            expected = 0 if mode == 'exact' else 4
            if p['selected'] != expected or p['maximum'] != expected:
                raise AssertionError(key)
    mf, ref, kw = reference(archive, 't400', gpu)
    for root, target in zip((0, 4), targets):
        result = csf_ropt2.numerical_gradient(
            mf, ref, cisd_root=root, order=2, return_info=True, cache_jk=True, **kw)
        g = result['gradient'][:, 2]
        print(f"Fixed root {root}, relaxed gradient along z {g}, "
              f"minimum overlap {result['min_overlap']:.8f}", flush=True)
        np.testing.assert_allclose(g, target, atol=2.e-6, rtol=0)
        if result['min_overlap'] < .999:
            raise AssertionError('poor HCN overlap')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write-inputs', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.output:
            parser.error('--collect requires --output')
        data = collect(args.collect)
        for key in CENTERS:
            _gradient(args.collect/key, data['cases'][key])
        args.output.write_text(json.dumps(data, separators=(',', ':'))+'\n')
        return
    data = json.loads(DATA.read_text())
    if args.write_inputs:
        for key, item in data['cases'].items():
            folder = args.write_inputs/key
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(item['deck'])
        return
    replay(data, args.gpu)


if __name__ == '__main__':
    main()
