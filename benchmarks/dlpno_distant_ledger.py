"""Compare the historical and current dipole masks in archived HFLD/LED cases."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.dipole_tail import orbital_inputs


def masks(s):
    """Reconstruct the former dot-product test with the same PAO domains."""
    opt, orb = s.opt, s.orb
    with s.mol.with_common_orig((0., 0., 0.)):
        r = s.mol.intor('int1e_r', comp=3)
    centers, ds, gaps = orbital_inputs(
        s, dict(s=orb.S, cl=orb.C_lmo, p=orb.C_pao, sp=orb.S_pao,
                fp=orb.F_pao, fl=orb.F_lmo), r)
    candidates = np.argwhere(np.triu(s.doi_ij <= opt['T_CUT_DO_IJ'], 1))
    old, new = [], []
    for i, j in candidates:
        R = np.linalg.norm(centers[i]-centers[j])
        if R < 1.e-12:
            continue
        den = gaps[i][:, None]+gaps[j]
        previous = -16/R**6*np.sum((ds[i].T@ds[j])**2/den)
        if abs(previous) <= opt['T_CUT_PRE']:
            old.append((int(i), int(j)))
        if abs(s.dip_b[i, j]) <= opt['T_CUT_PRE']:
            new.append((int(i), int(j)))
    return dict(below_doi=len(candidates), old=old, current=new,
                dipole=s.fragment_plan.pair_terms['dipole'].sum())


def closure(d, name, model):
    """Independent occupied labels, totals and fragment sums for these neutral dimers."""
    s = d.solver
    plan = s.fragment_plan
    labels = plan.lmo_fragments
    electrons = [[5, 4 if name == 'triplet' else 5],
                 [5, 5 if name == 'closed' else 4]]
    np.testing.assert_array_equal(np.bincount(labels), [4, 4])
    np.testing.assert_array_equal(np.bincount(labels[getattr(s, 'nda', s.n):], minlength=2),
                                  [int(name == 'triplet'), int(name != 'closed')])
    dip = plan.pair_terms['dipole']
    assert np.all(np.tril(dip) == 0.)
    terms = [(s.e['dipole'], dip.sum())]
    if model == 'led':
        ref = d.led.reference
        terms.extend([(d.e_tot, d.led.e_tot), (d.e_corr, d.led.e_corr),
                      (d.fragment_energies.e_corr, d.e_corr)])
        value = d.led.dispersion.sum()
    else:
        ref = d.hf_led
        value = d.dispersion.sum()
        terms.extend([(d.e_corr, value), (d.e_tot, ref.energy+d.e['reference_shift']+value)])
    np.testing.assert_array_equal(ref.electrons, electrons)
    if dip[0, 1] != 0.:
        # For these cases every interfragment pair is then distant.
        np.testing.assert_allclose(value, dip[0, 1], atol=1.e-14, rtol=0.)
    err = max(abs(a-b) for a, b in terms)
    if err > 1.e-10:
        raise AssertionError(f'{name}/{model} energy ledger differs by {err:g} Eh')
    return dict(electrons=electrons, lmo_fragments=labels.tolist(), max_closure=err)


def one(kind, name, model='projected'):
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.hfld import HFLD

    path = Path(__file__).with_name('data')/f'{kind}_orca7.json'
    case = json.loads(path.read_text())['cases'][name]
    header, *rows = case['input'].split('* xyz')[1].splitlines()
    spin = int(header.split()[1])-1
    rows = rows[:-1]
    tags = [int(re.search(r'\((\d+)\)', line)[1]) for line in rows]
    groups = [[i for i, t in enumerate(tags) if t == n] for n in sorted(set(tags))]
    mol = gto.M(atom=re.sub(r'\(\d+\)', '', ';'.join(rows)), basis='def2-svp',
                spin=spin, verbose=0)
    dm = scf.ROHF(mol).run(conv_tol=1e-11).make_rdm1() if spin else None
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 150, 1.e-12, 1.e-8
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {name}')
    opts = dict(fragments=groups, auxbasis='def2-svp-ri', MAXITER=100,
                led=True, verbose=0, uhf_stability=None)
    if kind == 'led':
        d = DLPNO_CCSD_T(mf, pno='tight', E_CONVERGENCE=1e-10,
                         R_CONVERGENCE=1e-8, **opts)
        ref = sum(case['strong_disp'])+sum(case['weak_disp'])
    else:
        d = HFLD(mf, strong_model=model, E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9, **opts)
        ref = case['dispersion']
    d.kernel()
    value = (d.led if kind == 'led' else d).dispersion.sum()
    return dict(kind=kind, model=model if kind == 'hfld' else None, case=name,
                dispersion=value, orca=ref,
                delta=value-ref, **masks(d.solver))


def distant(name, distance):
    """HFLD (default and pair domains) and LED on the same separated pair."""
    from benchmarks.dlpno_distant_audit import geometry, reference
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.hfld import HFLD

    mf = reference(name, distance, 'def2-svp')
    _, nleft, _ = geometry(name, distance)
    groups = [list(range(nleft)), list(range(nleft, mf.mol.natm))]
    opts = dict(fragments=groups, auxbasis='def2-svp-ri', MAXITER=150,
                led=True, verbose=0, E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9)
    for model in ('projected', 'pair_domain', 'led'):
        if model == 'led':
            method = DLPNO_CCSD_T(mf, triples=None, pno='normal', **opts)
        else:
            method = HFLD(mf, strong_model=model, **opts)
        method.kernel()
        total = (method.led if model == 'led' else method).dispersion.sum()
        yield dict(case=name, distance=distance, model=model, dispersion=total,
                   cutoff=method.solver.opt['T_CUT_PRE'], **masks(method.solver),
                   **closure(method, name, model))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distant', action='store_true')
    if parser.parse_args().distant:
        for label in ('closed', 'doublet', 'triplet'):
            for sep in (10, 14):
                for row in distant(label, sep):
                    print(json.dumps(row, allow_nan=False), flush=True)
    else:
        for method in ('hfld', 'led'):
            for label in ('he2', 'hydrogen', 'nehe', 'trimer', 'water', 'oh'):
                for variant in (('projected', 'pair_domain') if method == 'hfld' else ('projected',)):
                    print(json.dumps(one(method, label, variant), allow_nan=False), flush=True)
