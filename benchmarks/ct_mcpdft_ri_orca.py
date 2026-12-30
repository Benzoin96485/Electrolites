"""Reproduce the ORCA 7.0.0 RIJK rejection and accepted LiH controls."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

DATA = Path(__file__).with_name('data') / 'ct_mcpdft_ri_orca7.json'
REJECTION = 'CASDFT not yet available with RIJK integral approximation!'
MODES = dict(exact='NoRI', ri='NoRI', riJ='RIJONX', cos='RIJCOSX', rijk='RIJK def2/JK')
MODELS = {(0, 0, 0): 'exact', (0, 0, 1): 'ri', (1, 0, 1): 'riJ'}


def deck(name, mode, radius=4.4):
    aux = '' if mode == 'rijk' else ' AuxJ "def2/JK"\n AuxJK "def2/JK"\n'
    trafo = '' if mode == 'exact' else ' TrafoStep RI\n'
    return f"""! TRAH {MODES[mode]} 6-31G VeryTightSCF {name} NoFrozenCore Bohrs RefGrid
%basis
{aux} AuxC "def2/JK"
end
%casscf
{trafo} nel 2
 norb 2
 mult 1
 nroots 2
 maxiter 300
 ETol 1e-18
 GTol 1e-9
end
* xyz 0 1
 Li 0 0 0
 H 0 0 {radius:.9f}
*
"""


def probes():
    for name in ('ctLDA', 'ctPBE', 'ctPBE0'):
        yield name, name, 'rijk'
    for mode in ('exact', 'ri', 'riJ', 'cos'):
        yield 'ctPBE-' + mode, 'ctPBE', mode


def execute(path, text, reject=False):
    orca = shutil.which('orca')
    if not orca:
        raise RuntimeError('put the ORCA 7 executable on PATH')
    path.mkdir()
    (path / 'job.inp').write_text(text)
    with (path / 'job.out').open('w') as out:
        p = subprocess.run([orca, 'job.inp'], cwd=path, stdout=out, stderr=subprocess.STDOUT)
    if bool(p.returncode) != reject:
        raise RuntimeError(f'unexpected exit status {p.returncode} at {path}')
    print(path, p.returncode, flush=True)


def extract(path, name, mode, radius=4.4):
    expected = deck(name, mode, radius)
    text = (path / 'job.out').read_text()
    if (path / 'job.inp').read_text() != expected or 'Program Version 7.0.0 ' not in text:
        raise ValueError(f'unexpected input or ORCA version at {path}')
    if mode == 'rijk':
        if REJECTION not in text or 'ORCA TERMINATED NORMALLY' in text:
            raise ValueError(f'expected the explicit RIJK input rejection at {path}')
        return dict(deck=expected, error=REJECTION)
    if ('ORCA TERMINATED NORMALLY' not in text or 'CASSCF CONVERGED AFTER' not in text
            or 'TRAH MAcro' not in text or not re.search(r'final CI +\.\.\. MCPDFT', text)
            or not re.search(r'complex continuation of OTPD XC functionals +\.\.\. on', text)
            or not re.search(r'AngularGrid +\.\.\. 7 ', text)
            or ('Solve final CI-DFT eigenvalue equations' in text) != name.startswith('CI-')):
        raise ValueError(f'unexpected method or termination at {path}')
    trafo = 'EXACT' if mode == 'exact' else 'RI-MO'
    cos = 'on' if mode == 'cos' else 'off'
    if (not re.search(rf'Algorithm +\.\.\. {trafo}\b', text)
            or not re.search(rf'RIJCOSX approximation +\.\.\. {cos}', text)
            or not re.search(r'RI-JK approximation +\.\.\. off', text)
            or ('RI-approximation to the Coulomb term is turned on' in text)
            != (mode in ('riJ', 'cos'))):
        raise ValueError(f'unexpected integral flags at {path}')
    iters = re.findall(r'(-\d+\.\d+)\s+([0-9.e+-]+)\s+.*?\([^)]*MAcro\)', text)
    norm = float(iters[-1][1])
    cas = float(re.search(r'Final CASSCF energy\s+:\s+(\S+)', text)[1])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    section = text.split('MCPDFT STATES FOR BLOCK')[1].split('DENSITY MATRIX')[0]
    roots = re.findall(r'ROOT\s+(\d+):\s+E=\s+(-[\d.]+) Eh', section)
    if (not 0. <= norm < 1.e-8 or not abs(cas-final) < 1.e-9
            or [int(i) for i, _ in roots] != [0, 1]):
        raise ValueError(f'insufficient convergence or incorrect energy table at {path}')
    return dict(deck=expected, final=final, orbital_norm=norm, roots=[float(v) for _, v in roots])


def load():
    data = json.loads(DATA.read_text())
    if data['version'] != '7.0.0' or set(data['probes']) != {p for p, _, _ in probes()}:
        raise ValueError('unexpected ORCA metadata')
    for key, name, mode in probes():
        p = data['probes'][key]
        if (p['deck'] != deck(name, mode) or (mode == 'rijk' and p['error'] != REJECTION)
                or (mode != 'rijk' and (len(p['roots']) != 2 or not 0. <= p['orbital_norm'] < 1.e-8))):
            raise ValueError(f'unexpected archived control {key}')
    return data['probes']


def compare():
    from benchmarks.ct_mcpdft_ri_models import controls

    data = load()
    for model, e, values in controls():
        tag = MODELS.get(model)
        if tag:
            q = data['ctPBE-' + tag]
            yield tag, e-q['final'], values[:, 2]-q['roots']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--run', type=Path)
    task.add_argument('--collect', type=Path)
    args = parser.parse_args()
    if args.run:
        args.run.mkdir()
        for key, name, mode in probes():
            execute(args.run / key, deck(name, mode), mode == 'rijk')
    elif args.collect:
        records = {key: extract(args.collect / key, name, mode) for key, name, mode in probes()}
        DATA.write_text(json.dumps(dict(version='7.0.0', probes=records), indent=2) + '\n')
    else:
        print('Residuals in Eh against the CASSCF average and ctPBE state energies')
        for line in compare():
            print(*line)
