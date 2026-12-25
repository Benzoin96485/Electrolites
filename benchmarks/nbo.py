"""Natural populations and NBOs against printed NBO 3.0, NBO 7 (ORCA manual) and JANPA values.

    python benchmarks/nbo.py
"""
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites import nbo

DATA = json.loads((Path(__file__).parent/'data/nbo_reference.json').read_text())


def run(ref):
    mf = scf.RHF(gto.M(atom=ref['atom'], basis=ref['basis'], charge=ref.get('charge', 0),
                       unit=ref.get('unit', 'Angstrom'), verbose=0))
    return mf.run(conv_tol=1e-11)


def show(name, value, ref):
    d = np.ravel(value) - np.ravel(ref)
    print(f'  {name:44s} largest difference {abs(d).max():.1e}')


def occupancies(o, ref):
    """Match by label. Suffixes a, b, ... number equal labels in printed order."""
    out = []
    for key in ref:
        label, _, suffix = key.partition(' a') if key.endswith(' a') else key.partition(' b')
        same = [i for i in range(len(o.kind)) if ' '.join(o.label(i).split()) == label]
        k = 1 if key.endswith(' b') else 0
        out.append(sorted(o.occupancy[same])[::-1][k])
    return out


def main():
    amine, aldehyde = DATA['methylamine'], DATA['formaldehyde']
    mf = run(amine)
    r = nbo.nbo(mf)
    o, ref = r[0], amine['nbo3']
    lewis = nbo.delete(mf, r, lewis=True)
    n_co = nbo.delete(mf, r, elements=[(o.kind.index('LP'), next(
        i for i in range(o.nlewis, len(o.kind)) if o.atoms[i] == (0, 2)))])
    print('CH3NH2 RHF/3-21G, NBO 3.0')
    show('charges', r.npa.charges, ref['charges'])
    show('core occupancies', r.npa.parts['core'][:2], ref['core'])
    show('NBO occupancies', occupancies(o, ref['occupancy']), list(ref['occupancy'].values()))
    show('energy without non-Lewis orbitals (Eh)', lewis['energy'], ref['delete_lewis'])
    print('CH3NH2 RHF/3-21G, NBO 7')
    ref = amine['nbo7']
    show('charges', r.npa.charges, ref['charges'])
    show('core occupancies', r.npa.parts['core'][:2], ref['core'])
    show('energy without non-Lewis orbitals (Eh)', lewis['energy'], ref['delete_lewis'])
    show('energy without n(N) -> CH* (Eh)', n_co['energy'], ref['delete_lp_bd'])
    print('CH2O RHF/def2-SVP, NBO 7')
    r, ref = nbo.nbo(run(aldehyde)), aldehyde['nbo7']
    o = r[0]
    show('charges', r.npa.charges, ref['charges'])
    show('core occupancies', r.npa.parts['core'][:2], ref['core'])
    show('NBO occupancies', occupancies(o, ref['occupancy']), list(ref['occupancy'].values()))
    show('E(2) n(O) -> CH* (kcal/mol)', o.second_order()[0]['energy'], ref['lp_to_ch'])
    print('JANPA 2.02 charges')
    for name, ref in DATA['janpa'].items():
        show(name, nbo.npa(run(ref)).charges, ref['npa'])


if __name__ == '__main__':
    main()
