"""ORCA 7 RHF IP/EA Dyson exports, raw coordinates and symmetry diagnostics.

Run the 28 single-process cases in new scratch directories. Reuse those
outputs with --collect. No GBW file is modified or redistributed.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from pyscf import gto
from pyscf.tools import molden

from .ac0 import _orbitals
from .local_eom import ATOM, TIGHT
from .local_eom_pair_dyson import case as host

HF = 'F 0 0 0\nH 0 0 .9168'
VERSION = '7.0.0'
DATA = Path(__file__).parent / 'data' / 'local_eom_pair_dyson_orca7.json'


def _deck(sector, method, atom, frozen, tight=True, enabled=True):
    name = {'ri': sector+'-EOM-CCSD', 'bt': 'bt-PNO-'+sector+'-EOM-CCSD',
            'local': sector+'-EOM-DLPNO-CCSD'}[method]
    controls = TIGHT if tight else 'TCutPNO 1e-5'
    if method == 'ri':
        controls = 'TrafoType trafo_ri'
    return f"""! RHF {name} def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart{'' if frozen else ' NoFrozenCore'}
%maxcore 3200
%mdci
  NRoots 3
  DTol 1e-8
  {controls}
  DoDyson {str(enabled).lower()}
end
* xyz 0 1
{atom}
*
"""


def _inputs():
    for sector in ('IP', 'EA'):
        for method in ('ri', 'bt', 'local'):
            for core in ('frozen', 'all'):
                key = '_'.join((sector, method, core))
                yield key, _deck(sector, method, ATOM, core == 'frozen')
    for system, atom in (('water', ATOM), ('hf', HF)):
        for cut in ('tight', '1e-5'):
            for core in ('frozen', 'all'):
                for toggle in ('on', 'off'):
                    key = '_'.join((system, cut, core, toggle))
                    yield key, _deck('IP', 'local', atom, core == 'frozen',
                                     cut == 'tight', toggle == 'on')


def launch(binary, scratch):
    work = Path(tempfile.mkdtemp(prefix='pair-rhf-dyson-', dir=scratch))
    print('ORCA working directory', work, flush=True)
    for key, deck in _inputs():
        folder = work/key
        folder.mkdir()
        (folder/'test.inp').write_text(deck)
        with (folder/'test.out').open('w') as fd:
            ret = subprocess.run([binary, 'test.inp'], cwd=folder, stdout=fd,
                                 stderr=subprocess.STDOUT, check=False)
        (folder/'returncode').write_text(str(ret.returncode))
        print(key, _read(folder, deck), flush=True)
    return work


def _read(folder, deck):
    if (folder/'test.inp').read_text() != deck:
        raise ValueError(f'inconsistent input in {folder}')
    text = (folder/'test.out').read_text()
    version = re.search(r'Program Version\s+([\d.]+)', text)[1]
    if version != VERSION:
        raise ValueError('expected ORCA '+VERSION)
    roots = [float(v) for v in re.findall(r'IROOT=\s*\d+:\s*([-\d.]+) au', text)]
    ok = 'ORCA TERMINATED NORMALLY' in text
    files = len(list(folder.glob('test.root*.*_DYSON.gbw')))
    rc = int((folder/'returncode').read_text())
    if len(roots) != 3 or 'The EOM iterations have converged' not in text:
        raise RuntimeError(f'missing converged EOM energies in {folder}')
    if ok:
        if rc or files != (3 if 'DoDyson true' in deck else 0):
            raise RuntimeError(f'unexpected orbital count in {folder}')
    elif (files or 'BLAS-ERROR' not in text or 'INCOMPATIBLE MATRICES' not in text
          or 'T  amplitudes  recanonicalization done' not in text
          or 'ORCA finished by error termination in MDCI' not in text):
        raise RuntimeError(f'unrecognized ORCA failure in {folder}')
    return dict(exit_code=rc, status='normal' if ok else 'BLAS-ERROR',
                exports=files, energy=roots)


def _gbw(binary, mol, path, stage):
    """Two ORCA readers, followed by independent conversion to PySCF AO order."""
    target = stage/'probe.gbw'
    shutil.copyfile(path, target)
    with (stage/'conversion.log').open('w') as fd:
        for name, args in (('orca_2mkl', ['probe', '-molden']), ('orca_2json', ['probe.gbw'])):
            subprocess.run([binary.with_name(name), *args], cwd=stage, stdout=fd,
                           stderr=subprocess.STDOUT, check=True)
    z = molden.load(str(stage/'probe.molden.input'), verbose=0)[2]
    q = _orbitals(mol, stage/'probe.json')
    delta = np.max(abs(z-q))
    if not delta < 1e-9:
        raise RuntimeError('GBW readers disagree')
    return q, delta


def _reflection(mol, axis):
    """Water in the yz plane with equivalent H centers interchanged by y -> -y."""
    labels = mol.ao_labels(fmt=False)
    r = np.zeros((mol.nao, mol.nao))
    for i, (atom, symbol, shell, component) in enumerate(labels):
        if atom and axis == 'y':
            atom = 3-atom
        j = labels.index((atom, symbol, shell, component))
        r[j, i] = -1 if component in (axis, 'xy', axis+'z') else 1
    s = mol.intor('int1e_ovlp')
    if np.max(abs(r.T @ s @ r-s)) > 1e-10:
        raise RuntimeError('inconsistent AO reflection')
    return r


def _round(x):
    return np.round(x, 9).tolist()


def _dot(x, y, s):
    return np.diag(x.T @ s @ y)


def _cos(x, y, s):
    return _round(abs(_dot(x, y, s))/np.sqrt(_dot(x, x, s)*_dot(y, y, s)))


def _analyze(stem, basis, changed, column, mol, vectors, canonical):
    s = mol.intor('int1e_ovlp')
    if np.max(abs(basis.T @ s @ basis-np.eye(mol.nao))) > 1e-7:
        raise RuntimeError('inconsistent AO basis')
    mask = np.arange(mol.nao) != column
    unchanged = max(np.max(abs(x[:, mask]-basis[:, mask])) for x in changed)
    if unchanged > 1e-9:
        raise RuntimeError('additional MO changes require separate analysis')
    raw = np.column_stack([x[:, column] for x in changed])
    diff = raw-basis[:, column, None]
    # Only the first two bright poles enter the external comparisons.
    # Branch 3 in EA can select different weak states.
    def record(x):
        n2 = _dot(x, x, s)
        data = dict(norm2=_round(n2))
        for axis in ('x', 'y'):
            r = _reflection(mol, axis)
            data[axis] = _round(_dot(x, r @ x, s)/n2)
        for tag in ('charged', 'ground'):
            y = getattr(vectors, tag+'_ao')
            data[tag] = _cos(x[:, :2], y.T, s)
        return data
    out = dict(column=column, max_other_delta=float(unchanged),
               # Rows are roots. Columns are zero-based input MOs 2..6.
               mo_2_6=_round((basis[:, 2:7].T @ s @ raw).T),
               raw=record(raw), difference=record(diff))
    if stem == 'IP_local_all':
        # A diagnostic change of occupied frame. No sign or permutation fit.
        x = canonical[:, :5] @ (basis[:, :5].T @ s @ diff)
        x += basis[:, 5:] @ (basis[:, 5:].T @ s @ diff)
        out['occupied_reinterpreted'] = record(x)
    return out


def collect(binary, work, scratch, vectors):
    cases = {k: _read(work/k, deck) for k, deck in _inputs()}
    mol = gto.M(atom=ATOM, basis='def2-svp', verbose=0)
    mismatch = 0.
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        stage = Path(tmp)
        can, _ = _gbw(binary, mol, work/'IP_ri_all'/'test.gbw', stage)
        for name, data in cases.items():
            if name[:2] not in ('IP', 'EA') or not data['exports']:
                continue
            sector = name[:2]
            folder = work/name
            files = [folder/'test.gbw', *sorted(folder.glob('test.root*.*_DYSON.gbw'))]
            orbitals, checks = zip(*[_gbw(binary, mol, f, stage) for f in files])
            mismatch = max(mismatch, *checks)
            if name == 'IP_local_all':
                shutil.copyfile(folder/'test.loc', stage/'loc.gbw')
                loc, _ = _gbw(binary, mol, stage/'loc.gbw', stage)
                data['lmoframe_max_delta'] = float(np.max(abs(loc-orbitals[0])))
            data.update(_analyze(name, orbitals[0], orbitals[1:], 4 if sector == 'IP' else 5,
                                 mol, vectors[sector], can))
    return dict(version=VERSION, water=ATOM, hf=HF, basis='def2-SVP',
                max_reader_delta=float(mismatch), cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    binary = args.orca.resolve()
    work = args.collect or launch(binary, args.scratch)
    _, vectors = host('limit')
    output = collect(binary, work, args.scratch, vectors)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
