"""Check ORCA 7 interface files and replay a native BHLYP export.

    python benchmarks/dftmrci_orca7.py --inputs DIR
    # In each case, run orca calc.inp > calc.out
    python benchmarks/dftmrci_orca7.py --extract DIR
    python benchmarks/dftmrci_orca7.py

The standalone DFT/MRCI calculation has its own GRaCI comparison.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import dft, gto

from electrolites import dftmrci, dftmrci_io as io

DATA = Path(__file__).with_name('data') / 'dftmrci_orca7.json'
WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'
HF = 'F 0 0 0; H .38 .71 .43'
DIRECT = 'NoRI NoAutoStart VeryTightSCF'
CASES = {
    'h2': ('H 0 0 0; H 0 0 .74', 'svp', 'svp', DIRECT),
    'water': (WATER, 'svp', 'svp', DIRECT),
    'water_all': (WATER, 'svp', 'svp', DIRECT + ' NoFrozenCore'),
    'h2co': ('C 0 0 0; O 0 0 1.208; H 0 -.943 -.592; H 0 .943 -.592',
             'svp', 'svp', DIRECT),
    'hf_svp': (HF, 'svp', 'svp', ''),
    'hf_tzvp': (HF, 'tzvp', 'tzvp', ''),
    'hf_qzvp': (HF, 'qzvp', 'tzvp', ''),
}


def _input(atom, basis, aux, options):
    geom = atom.replace('; ', '\n')
    return (f'! RKS BHLYP def2-{basis} def2-{aux}/C DFTMRCI {options}\n'
            f'%maxcore 3600\n* xyz 0 1\n{geom}\n*\n')


def _extract(case, prefix):
    geom, basis, aux, options = CASES[case]
    out = prefix.with_suffix('.out').read_text()
    assert prefix.with_suffix('.inp').read_text() == _input(geom, basis, aux, options)
    assert 'ORCA TERMINATED NORMALLY' in out and 'Program Version 7.0.0' in out
    info = io.read_interface(prefix)
    assert abs(info.e_tot - float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[-1])) < 1e-10
    n, c, s = info.mol.nao, info.mo_coeff, info.overlap
    raw = prefix.with_suffix('.DFTMRCI.inp').read_text()
    sections = io._sections(raw)
    cf = io._matrix(sections['MOLECULAR_ORBITAL_COEFFICIENTS'], n, 5)
    sf = io._matrix(sections['OVERLAP_MATRIX'], n, 6)
    assert (info.auxmol is not None) == ('NoRI' not in options)
    auxbasis = f'def2-{aux}-ri'
    err = info.max_eri_error(auxbasis)
    embedded_err = info.max_eri_error() if info.auxmol is not None else None
    assert err < 2e-8 and (embedded_err or 0) < 2e-8
    # These two calculations are both Electrolites DFT/MRCI. ORCA is
    # the exporter. Only the source of the RI-C tensor changes.
    nelecas = 2 if case == 'h2' else 4
    refit = replace(info, bkji=io._fit(info.mol, info.mo_coeff, auxbasis, 'cpu'))
    a = dftmrci.kernel(info, 4, nelecas, nroots=4)
    b = dftmrci.kernel(refit, 4, nelecas, nroots=4)
    delta = np.max(np.abs(a.e_tot-b.e_tot))
    delta_f = np.max(np.abs(a.oscillator_strength()-b.oscillator_strength()))
    assert a.ncsf == b.ncsf and max(delta, delta_f) < 2e-8
    # Independently check the file writer against every numerical matrix
    # field of the untouched ORCA files, before undoing any permutations.
    with TemporaryDirectory() as tmp:
        txt, binary = io.write_interface(Path(tmp) / 'new', info)
        assert binary.read_bytes() == prefix.with_suffix('.bkji').read_bytes()
        saved = io._sections(txt.read_text())
        for key in ('MOLECULAR_ORBITAL_COEFFICIENTS', 'INDEX_ENERGY_OCC_IRREP',
                    'ONE_ELECTRON_MATRIX', 'OVERLAP_MATRIX'):
            assert saved[key] == sections[key]
        restored = io.read_interface(txt)
        np.testing.assert_allclose(restored.mo_coeff, info.mo_coeff, rtol=0, atol=1e-15)
    return dict(nmo=n, naux=info.naux, energy=info.e_tot,
                homo=float(info.mo_energy[info.nocc-1]), lumo=float(info.mo_energy[info.nocc]),
                raw_metric_max=float(np.max(np.abs(cf.T @ sf @ cf - np.eye(n)))),
                metric_max=float(np.max(np.abs(c.T @ s @ c - np.eye(n)))),
                hcore_max=float(np.max(np.abs(info.hcore - c.T @
                              (info.mol.intor('int1e_kin') + info.mol.intor('int1e_nuc')) @ c))),
                ri_max=err, embedded_ri_max=embedded_err,
                electrolites_r2016=dict(ncsf=a.ncsf, excitation_ev=a.excitation_ev.tolist(),
                                        f=a.oscillator_strength().tolist(),
                                        refit_energy_max=float(delta),
                                        refit_f_max=float(delta_f)),
                **{ext: hashlib.sha256(prefix.with_suffix(ext).read_bytes()).hexdigest()
                   for ext in ('.DFTMRCI.inp', '.bkji')})


def replay():
    records = json.loads(DATA.read_text())
    for case, (geom, basis, aux, options) in CASES.items():
        row = records[case]
        mol = gto.M(atom=geom, basis='def2-' + basis, verbose=0)
        mf = dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-11)
        info = io.from_rks(mf, f'def2-{aux}-ri', include_aux='NoRI' not in options)
        with TemporaryDirectory() as tmp:
            txt, _ = io.write_interface(Path(tmp)/'calc', info)
            data = io.read_interface(txt)
            error = data.max_eri_error(f'def2-{aux}-ri')
        delta = np.array([data.e_tot, *data.mo_energy[data.nocc-1:data.nocc+1]]) - [
            row['energy'], row['homo'], row['lumo']]
        print(f'{case:10} {data.mol.nao:3d} {data.naux:4d} '
              f'dE {delta[0]: .3e}  dHOMO {delta[1]: .3e}  dLUMO {delta[2]: .3e}  RI {error:.2e}')
        assert data.mol.nao == row['nmo'] and data.naux == row['naux']
        assert np.max(np.abs(delta)) < 3e-4 and error < 1e-8
        assert row['ri_max'] < 2e-8 and row['metric_max'] < 1e-10
        check = row['electrolites_r2016']
        assert max(check['refit_energy_max'], check['refit_f_max']) < 2e-8
    for key in ('.DFTMRCI.inp', '.bkji'):
        assert records['water'][key] == records['water_all'][key]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for key, case_data in CASES.items():
            folder = args.inputs / key
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'calc.inp').write_text(_input(*case_data))
    elif args.extract:
        rows = {key: _extract(key, args.extract/key/'calc') for key in CASES}
        DATA.write_text(json.dumps(rows, indent=2) + '\n')
    else:
        replay()
