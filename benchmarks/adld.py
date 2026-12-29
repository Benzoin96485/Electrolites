"""D3, D4 and EDA-NOCV atomic shares against stored ORCA 7.0.0 output."""
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from electrolites import adld, eda_nocv

DATA = Path(__file__).parent/'data/adld_orca7.json'


def show(name, value, ref, extra=''):
    value, ref = np.asarray(value), np.asarray(ref)
    print(f'{name:36s} sum {ref.sum():14.9f}  d(sum) {value.sum()-ref.sum():9.1e}  '
          f'max d(atom) {abs(value-ref).max():8.1e}  {extra}', flush=True)


def density_functionals(data):
    from pyscf.dispersion import dftd3, dftd4
    for system, ref in data['dft_d'].items():
        mol = gto.M(atom=ref['geometry'], basis='def2-svp', verbose=0)
        for name, atoms in ref['atoms'].items():
            version, _, atm = name.partition('+')
            cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
            d = adld.library_model(mol, cls(mol, 'pbe', version=version, atm=bool(atm)))
            show(f'{system} {name}', d.atoms, atoms)


def eda(data):
    ref = data['eda']
    frag = ref['fragments']
    mol = gto.M(atom=ref['geometry'], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe')
    mf.grids.level = 5
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError('PBE reference did not converge')
    parts = [adld.dispersion(m, atm=True) for m in _with_d4(eda_nocv.eda(mf, frag), mf)]
    show('EDA water D4', adld.difference(parts[0], parts[1:], frag).atoms, ref['d4'])


def _with_d4(res, mf):
    out = [mf] + [f['mf_own'] for f in res['fragments']]
    for m in out:
        m.disp = 'd4'
    return out


if __name__ == '__main__':
    data = json.loads(DATA.read_text())
    density_functionals(data)
    eda(data)
