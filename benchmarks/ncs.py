"""Natural chemical shielding against the printed tables of the article and of NBO 7.

    python benchmarks/ncs.py
"""
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

from electrolites.ncs import ncs

DATA = json.loads((Path(__file__).parent/'data/ncs_reference.json').read_text())


def run(ref):
    mol = gto.M(atom=ref['atom'], basis=ref['basis'], verbose=0)
    mf = scf.RHF(mol)
    if 'xc' in ref:
        mf = dft.RKS(mol, xc=ref['xc'])
        mf.grids.level = 5
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)


def iso(t):
    return np.trace(t, axis1=-2, axis2=-1)/3


def show(name, here, printed):
    print(f'  {name:20s}' + ''.join(f'{x:10.2f}' for x in np.ravel(here)) + '   |'
          + ''.join(f'{x:10.2f}' for x in np.ravel(printed)))


def article(name, groups):
    """groups maps the orbitals to the printed rows."""
    ref = DATA['article'][name]
    x = ncs(run(ref))
    o, axes = x[0].orbitals, [2, 0] if name == 'CO' else [2, 0, 1]
    print(f"{name}, diagonal {ref['columns']}: here | article")
    for c, atom in enumerate('CO'):
        print(f' {atom}')
        lewis = np.einsum('jxx->jx', x[0].lewis()[c])[:, axes]
        for row, indices in groups(o).items():
            show(row, lewis[indices].sum(axis=0), ref[atom][row])
        show('non_lewis', np.diag(x.non_lewis()[c])[axes], ref[atom]['non_lewis'])
        show('total', np.diag(x.total[c])[axes], ref[atom]['total'])


def rows(o):
    """Lewis orbitals of CO or H2CO by the names of the article."""
    def s_share(i):
        return sum(w*c[0] for w, c in zip(o.polarization(i), o.character(i)))
    lp = {a: [i for i in range(o.nlewis) if (o.kind[i], o.atoms[i]) == ('LP', (a,))]
          for a in (0, 1)}
    cr = {a: o.atoms.index((a,)) for a in (0, 1)}
    co = [i for i in range(o.nlewis) if o.atoms[i] == (0, 1)]
    sigma = [i for i in co if s_share(i) > .05]
    pi = [i for i in co if i not in sigma]
    out = {'1s(C)': [cr[0]], '1s(O)': [cr[1]], 'sigma': sigma}
    if lp[0]:
        return out | {'pi_sum': pi, 'n(C)': lp[0], 'n(O)': lp[1]}
    ch = o.atoms.index((0, 2))
    p, s = sorted(lp[1], key=s_share)
    return out | {'pi': pi, 'ns(O)': [s], 'np(O)': [p], 'CH': [ch]}


def main():
    for name in ('methylamine', 'HCN'):
        ref = DATA[name]
        x = ncs(run(ref))
        o = x[0].orbitals
        print(f'{name}, isotropic: here | NBO 7')
        for kind, value in (('lewis', x[0].lewis()), ('non_lewis', x[0].non_lewis())):
            here = iso(value).T
            if name == 'HCN':                      # printed order: pi, pi, sigma
                s = [sum(w*c[0] for w, c in zip(o.polarization(i), o.character(i)))
                     for i in range(o.nlewis)]
                here = here[[0, 1, 2, 3, *sorted((4, 5, 6), key=lambda i: s[i])]]
            print(f' {kind}')
            for i, row in enumerate(here):
                show(o.label(i) if name != 'HCN' else ref['order'][i], row, ref[kind][i])
        show('total', iso(x.total), ref['total'])
    ref = DATA['article']['CH4']
    x = ncs(run(ref), atoms=[0, 1])
    print('CH4, isotropic: here | article')
    for c, atom in enumerate('CH'):
        r, v = ref[atom], iso(x[0].lewis()[c])
        printed = [r['core'], r['CH'], r.get('other_CH', r['CH'])]
        show(f'{atom}: core, CH, CH', v[:3], printed)
        show('  non-Lewis, total', [iso(x.non_lewis()[c]), iso(x.total[c])],
             [r['non_lewis'], r['total']])
    article('CO', rows)
    article('H2CO', rows)


if __name__ == '__main__':
    main()
