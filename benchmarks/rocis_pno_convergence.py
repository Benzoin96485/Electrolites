"""Separate PNO truncation and virtual Fock effects on energy-ordered roots."""
from dataclasses import replace
import json

import numpy as np
from pyscf import ao2mo, scf

from electrolites import rocis
from .rocis_pno import DATA, options, reference, solve


def spectrum(row):
    mf = solve(reference(row['input']))
    opts = options(row)
    sel = opts.pop('pno')
    virtual = np.flatnonzero(mf.mo_occ == 0)
    full = rocis.analyze(mf, 8, **opts)
    report = {}
    choices = [('zero', replace(sel, cutoff=0.)), ('tight', replace(sel, cutoff=1.e-16)),
               ('paper', replace(sel, scale=1000.)), ('default', sel)]
    choices.extend((f'include_{n}', replace(sel, include_virtual=virtual[:n]))
                   for n in (2, 4, 6, 8, 10, 12))
    for key, pno in choices:
        r = rocis.analyze(mf, 8, pno=pno, **opts)
        p = r['pno']
        if key == 'zero':
            zero = r['energy_ev']
        diff = r['energy_ev']-full['energy_ev']
        report[key] = dict(before=len(virtual), rank=p['pno_rank'], retained=p['retained'],
                           first_eV=diff[0], max_eV=max(abs(diff)),
                           vs_zero_eV=max(abs(r['energy_ev']-zero)),
                           max_f=max(abs(r['f_length']-full['f_length'])),
                           shift_eV=diff.tolist(), discard=p['discarded_weight'])
    return report


def density(row):
    """Reconstruct the PNOs directly and vary the two Fock choices independently."""
    mf = solve(reference(row['input']))
    opts = options(row)
    info = rocis.matrices(mf, **opts)['pno']
    opts.pop('pno')
    c = mf.mo_coeff
    ci, cv = c[:, info['core']], c[:, info['virtual']]
    no, nv = ci.shape[1], cv.shape[1]
    g = ao2mo.general(mf.mol, (ci, cv, ci, cv), compact=False).reshape(no, nv, no, nv)
    pairs = g[np.arange(no), :, np.arange(no), :]
    dm = mf.make_rdm1()
    f = {key: mf.get_hcore()+model.get_veff(mf.mol, dm).mean(axis=0)
         for key, model in [('ref', mf), ('hf', scf.ROHF(mf.mol))]}
    core = np.diag(ci.T @ f['ref'] @ ci)[:, None, None]
    target = row['occupations']
    gaps = np.array([e for m, e in row['roots'] if m == mf.mol.spin+1])[1:]
    report = {}
    for label, matrix in f.items():
        eps = np.diag(cv.T @ matrix @ cv)
        t = pairs/(eps[:, None]+eps-2*core)
        w, u = np.linalg.eigh((t @ t.transpose(0, 2, 1)).sum(axis=0))
        pop = w[::-1]*4/no
        result = dict(raw=w[-1], first=pop[0], printed=target[0],
                      maxrel=max(abs(pop[:len(target)]/target-1)))
        # Hold rank fixed to isolate the effect of each Fock convention.
        sub = cv @ u[:, -len(target):]
        for key, recan in f.items():
            energy, q = np.linalg.eigh(sub.T @ recan @ sub)
            trial = mf.copy()
            occ = mf.mo_occ > 0
            trial.mo_coeff = np.column_stack((c[:, occ], sub @ q))
            trial.mo_occ = np.r_[mf.mo_occ[occ], np.zeros(len(target))]
            trial.mo_energy = np.r_[mf.mo_energy[occ], energy]
            r = rocis.analyze(trial, len(gaps), **opts)
            result[key+'_err_Eh'] = max(abs(r['energy']-gaps))
        report[label] = result
    return report


if __name__ == '__main__':
    data = json.loads(DATA.read_text())
    cases = [f'{group}/{m}-{method}-11' for group, method in [('basis1', 'hf'), ('series', 'b3')]
             for m in ('nh2', 'hco', 'ph2')]
    checks = ['pilot/nh2-0-0', 'pilot/ph2-0-0', 'survey/nh2-pbe-0', 'survey/ch2-b3-0']
    print(json.dumps(dict(convergence={k: spectrum(data[k]) for k in cases},
                          density={k: density(data[k]) for k in checks}), indent=2))
