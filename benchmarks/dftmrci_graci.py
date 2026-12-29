"""Selected R2016 spectra and properties compared with GRaCI.

    python benchmarks/dftmrci_graci.py --inputs DIR
    # In each case run graci calc.inp > calc.out
    python benchmarks/dftmrci_graci.py --extract DIR
    # Optional ethene rerun with only epshij changed to 1e-12_dp
    python benchmarks/dftmrci_graci.py --extract-tight OTHERDIR
    python benchmarks/dftmrci_graci.py
"""
import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np
from pyscf import dft, gto

from electrolites import dftmrci as ci
from electrolites.dftmrci_io import from_rks

DATA = Path(__file__).with_name('data') / 'dftmrci_graci.json'
REVISION = '255e2c06196709bf2f69bd7557465f32bbea2b4d'
BASIS, AUX = 'def2-svp', 'def2-svp-ri'
MOLECULES = {
    'water': 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
    'h2co': 'C 0 0 0; O 0 0 1.208; H 0 -.943 -.592; H 0 .943 -.592',
    'ethene': ('C -.671 0 0; C .671 0 0; H -1.211 .933 0; H -1.211 -.933 0; '
               'H 1.211 .81 .465; H 1.211 -.81 -.465'),
    'h4': 'H 0 0 0; H .85 0 0; H 1.23 1.75 .10; H .18 1.7 .03',
}
# Spin S, nroots, ncas, nelecas, MO energy cutoff (Eh), parameter set.
CASES = {
    'water_s': (0, 4, 4, 4, 1., 'r2016'),
    'water_t': (1, 4, 4, 4, 1., 'r2016'),
    'water_t_extended': (1, 4, 4, 4, 2., 'r2016'),
    'water_s_short': (0, 4, 4, 4, 1., 'r2016_short'),
    'h2co_s': (0, 5, 4, 4, 1., 'r2016'),
    'h2co_s_ddci2': (0, 5, 4, 4, 1., 'r2016'),
    'h2co_t_short': (1, 5, 4, 4, 1., 'r2016_short'),
    'ethene_s': (0, 5, 6, 6, 1., 'r2016'),
    'ethene_t': (1, 5, 6, 6, 1., 'r2016'),
    'ethene_t_ddci2': (1, 5, 6, 6, 1., 'r2016'),
    'h4_s': (0, 4, 4, 4, 1., 'r2016'),
    'h4_t': (1, 4, 4, 4, 1., 'r2016'),
}


def _input(key):
    geom = MOLECULES[key.split('_')[0]]
    return _template(geom, *CASES[key], ddci2=key.endswith('_ddci2'))


def _template(geom, spin, roots, ncas, nelec, cutoff, model, *, ddci2=False,
              cycles=1, extra=''):
    mol = gto.M(atom=geom, basis=BASIS, verbose=0)
    start = (mol.nelectron-nelec)//2 + 1
    ras = ' '.join(str(i) for i in range(start, start+ncas))
    atoms = geom.replace('; ', '\n ')
    return f"""$molecule section
 {atoms}
 basis = {BASIS}
 use_sym = False
 use_df = True
 ri_basis = {AUX}
$end
$scf section
 charge = 0
 mult = 1
 xc = bhlyp
 conv_tol = 1e-11
 grid_level = 3
$end
$dftmrci section
 label = valence
 mult = {2*spin+1}
 precision = double
 hamiltonian = {model}
 nstates = [{roots}]
 ras2 = [{ras}]
 ref_prune = False
 refiter = {cycles}
 ddci = {ddci2}
 diag_tol = 1e-10{extra}
 mo_cutoff = {cutoff}
$end
$transition section
 label = spectrum
 init_label = valence
 final_label = valence
 init_states = [1]
 final_states = [2:{roots}]
 print_orbitals = False
$end
"""


def _extract(folder, key):
    return _read(folder, _input(key))


def _read(folder, expected):
    assert (folder/'calc.inp').read_text() == expected
    out = (folder/'calc.out').read_text()
    assert 'DFT/MRCI Eigenstates' in out and 'Transitions, initial state' in out
    ncsf = int(re.findall(r'CSF basis dimension:\s+([0-9]+)', out)[-1])
    with h5py.File(folder/'calc.chkpt.h5') as data:
        calc = data['Dftmrci.valence']
        trans = data['Transition.spectrum']
        return dict(nmo=int(calc.attrs['nmo']), ncsf=ncsf,
                    scf=float(data['Scf.default'].attrs['energy']),
                    e_ref=calc['NUMPY.ref_ener'][0].tolist(),
                    e_tot=calc['NUMPY.energies'][...].tolist(),
                    f=trans['NUMPY.oscstr.0.f0iso_l'][...].tolist(),
                    mu=np.abs(trans['NUMPY.multipole.0.e_dipole_l'][...]).tolist())


def _native(geom):
    mol = gto.M(atom=geom, basis=BASIS, verbose=0)
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=AUX)
    mf.grids.level = 3
    mf.diis_space = 14
    return from_rks(mf.run(conv_tol=1e-11), AUX)


def replay():
    records = json.loads(DATA.read_text())
    assert records['revision'] == REVISION
    cache = {}
    for key, (spin, roots, ncas, nelec, cutoff, model) in CASES.items():
        label = key.split('_')[0]
        if label not in cache:
            cache[label] = _native(MOLECULES[label])
        info = cache[label]
        row = records['cases'][key]
        # The linked GRaCI revision freezes virtuals at 1 Eh internally
        # even if the Python layer transforms additional orbitals.
        nmo = int(np.count_nonzero(info.mo_energy <= cutoff))
        used = min(nmo, int(np.count_nonzero(info.mo_energy < 1.)))
        result = ci.kernel(info, ncas, nelec, nroots=roots, spin=spin, model=model,
                           nmo=used, ddci2=key.endswith('_ddci2'))
        dipoles = np.abs([result.dipole(0, i) for i in range(1, roots)]).T
        de_ref = np.max(np.abs(result.e_ref - row['e_ref']))
        de = np.max(np.abs(result.e_tot - row['e_tot']))
        df = np.max(np.abs(result.oscillator_strength()[1:] - row['f']))
        dmu = np.max(np.abs(dipoles - row['mu']))
        print(f'{key:18s} CSFs {result.ncsf:4d}/{row["ncsf"]:<4d} ref {de_ref:.2e}  '
              f'E {de:.2e}  f {df:.2e}  |mu| {dmu:.2e}')
        assert result.ncsf == row['ncsf'] and nmo == row['nmo']
        assert abs(info.e_tot-row['scf']) < 1e-8 and max(de_ref, de) < 2e-7
        assert df < 1e-6 and dmu < 2e-5
        if key in records.get('tight', {}):
            tight = records['tight'][key]
            dmu = np.max(np.abs(dipoles - tight['mu']))
            df = np.max(np.abs(result.oscillator_strength()[1:] - tight['f']))
            de = np.max(np.abs(result.e_tot - tight['e_tot']))
            print(f'    epshij=1e-12                     E {de:.2e}  f {df:.2e}  |mu| {dmu:.2e}')
            assert tight['ncsf'] == result.ncsf and de < 2e-8 and df < 1e-7 and dmu < 1e-7
    a, b = (records['cases'][key] for key in ('water_t', 'water_t_extended'))
    assert a['nmo'] < b['nmo'] and a['ncsf'] == b['ncsf']
    np.testing.assert_allclose(a['e_tot'], b['e_tot'], atol=1e-10, rtol=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--extract-tight', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for key in CASES:
            folder = args.inputs / key
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'calc.inp').write_text(_input(key))
    elif args.extract:
        records = {key: _extract(args.extract/key, key) for key in CASES}
        DATA.write_text(json.dumps(dict(revision=REVISION, cases=records), indent=2) + '\n')
    elif args.extract_tight:
        records = json.loads(DATA.read_text())
        records['tight'] = {k: _extract(args.extract_tight/k, k) for k in CASES
                            if k.startswith('ethene_')}
        DATA.write_text(json.dumps(records, indent=2) + '\n')
    else:
        replay()
