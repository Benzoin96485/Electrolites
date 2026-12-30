"""UHF RI-CIS(D) against ORCA 7.0.0 DCorr 4, with spin-resolved channels.

    python -m benchmarks.ucis_d --write DIR      # ORCA decks, one directory per case and scaling
    python -m benchmarks.ucis_d --read DIR       # extract after running ORCA in each directory
    python -m benchmarks.ucis_d [--gpu] [names]  # compare with benchmarks/data/ucis_d_orca7.json
"""
import argparse
import json
from pathlib import Path
import re
import resource
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from electrolites import cis_d

DATA_FILE = Path(__file__).with_name('data').joinpath('ucis_d_orca7.json')
SCALE_ORDER = ['CTss', 'CTos', 'CUss', 'CUos']
SCALING = {'full': [1, 1, 1, 1], 'scs': [.333, 1.2, .43, 1.24], 'ctss': [1, 0, 0, 0],
           'ctos': [0, 1, 0, 0], 'cuss': [0, 0, 1, 0], 'cuos': [0, 0, 0, 1]}
NROOTS = 3


def _tbu():
    """A staggered tert-butyl radical with slightly pyramidal methyl carbons (angstrom)."""
    atoms = [('C', np.zeros(3))]
    for k in range(3):
        phi = np.radians(90+120*k)
        u = np.array([np.cos(phi), np.sin(phi), -.13])
        u /= np.linalg.norm(u)
        carbon = 1.49*u
        atoms.append(('C', carbon))
        e1 = np.array([0, 0, 1.])-u[2]*u
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        for j in range(3):
            psi = np.radians(60+120*j)
            atoms.append(('H', carbon+1.09*(u/3+np.sqrt(8)/3*(np.cos(psi)*e1+np.sin(psi)*e2))))
    return '\n'.join(f'{s} {x:.6f} {y:.6f} {z:.6f}' for s, (x, y, z) in atoms)


CASES = {
    'oh': (2, 'O 0 0 0\nH 0 0 .97'),
    'nh2': (2, 'N 0 0 0\nH 0 .80 .62\nH .05 -.79 .60'),
    'ch2': (3, 'C 0 0 0\nH 0 .99 .62\nH 0 -.99 .62'),
    'water': (1, 'O 0 0 0\nH .05 .76 .60\nH 0 -.81 .56'),
    'tbu': (2, _tbu()),
}


def deck(name, tag):
    mult, atoms = CASES[name]
    scs = '' if tag == 'full' else (
        '  DoSCS true\n  SCSPar ' + ','.join(f'{c:g}' for c in SCALING[tag]) + '\n')
    return ('! UHF def2-SVP def2-SVP/C VeryTightSCF NoCOSX NoFrozenCore NoAutoStart\n'
            '%scf\n  TolE 1.e-12\n  TolG 1.e-9\n  TolErr 1.e-9\n  MaxIter 150\nend\n'
            f'%cis\n  NRoots {NROOTS}\n  MaxDim 60\n  TDA true\n  DCorr 4\n{scs}'
            '  ETol 1.e-12\n  RTol 1.e-9\nend\n'
            f'* xyz 0 {mult}\n{atoms}\n*\n')


def molecule(name):
    mult, atoms = CASES[name]
    return gto.M(atom=atoms.replace('\n', ';'), basis='def2-svp', spin=mult-1, verbose=0)


def dense(mf, nroots, td=None, frozen=None):
    """Lowest spin-conserving UHF TDA roots from the explicit A matrix on the CPU."""
    if getattr(mf, 'with_df', None) is not None:
        raise ValueError('get_ab uses conventional integrals. Use cis_d.solve_window for DF')
    from pyscf.tdscf import uhf
    cpu = mf.to_cpu() if hasattr(mf, 'to_cpu') else mf
    aa, ab, bb = uhf.get_ab(cpu, frozen=frozen)[0]
    oa, va, ob, vb = aa.shape[:2]+bb.shape[:2]
    na, nb = oa*va, ob*vb
    a = np.block([[aa.reshape(na, na), ab.reshape(na, nb)],
                  [ab.reshape(na, nb).T, bb.reshape(nb, nb)]])
    w, v = np.linalg.eigh(a)
    td = mf.TDA() if td is None else td
    td.nstates, td.e, td.converged = nroots, w[:nroots], np.ones(nroots, dtype=bool)
    if frozen is not None:
        td.frozen = frozen
    td.xy = [((v[:na, j].reshape(oa, va), v[na:, j].reshape(ob, vb)), (0, 0))
             for j in range(nroots)]
    return td


def reference(name, gpu=False, nroots=NROOTS+2):
    mf = scf.UHF(molecule(name)).run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    if gpu and mf.converged:
        # Start from the converged CPU density so that both select one solution.
        # The GPU energy of t-butyl drifts by 1e-10 Eh per cycle near 1e-9 gradients.
        dm = mf.make_rdm1()
        mf = scf.UHF(mf.mol).to_gpu()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-9, 1e-7, 200
        mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'UHF for {name} did not converge')
    return dense(mf, nroots)


def compare(name, a, data=None):
    if a['parent_fit'] != 'conventional':
        raise ValueError('these ORCA controls require conventional UHF')
    ref = (data or json.loads(DATA_FILE.read_text()))['cases'][name]
    n = len(ref['s2'])
    terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])[:n]
    errors = {'components': float(abs(terms-np.asarray(ref['components'])).max()),
              's2': float(abs(a['s2'][:n]-np.asarray(ref['s2'])).max())}
    energy = {k: np.asarray(v) for k, v in ref['excitation'].items()}
    for tag, w in energy.items():
        errors[tag] = float(abs(cis_d.rescale(a, SCALING[tag])['excitation'][:n]-w).max())
    # The four single-channel runs share the bare CIS energy.
    single = np.column_stack([energy[k.lower()] for k in SCALE_ORDER])
    cis = (single.sum(axis=1)-energy['full'])/3
    errors['bare_cis'] = float(abs(a['cis'][:n]-cis).max())
    errors['channels'] = float(abs(a['components'][:n]-(single-cis[:, None])).max())
    return errors


def write(root):
    for name in CASES:
        for tag in SCALING:
            path = Path(root, name, tag)
            path.mkdir(parents=True, exist_ok=True)
            path.joinpath('calc.inp').write_text(deck(name, tag))


def _energies(path):
    text = path.joinpath('calc.property.txt').read_text()
    block = text.split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 \[&Type "Double"\]\s+(\S+)', block)[1])
    total = block.split('&totalEnergy')[1].split('&Mult')[0]
    values = [float(v) for v in re.findall(r'^\d+\s+(\S+)$', total, re.M)]
    if len(values) != NROOTS:
        raise ValueError(f'{path}: expected {NROOTS} CIS energies')
    return [v-e0 for v in values]


def read(root):
    out = dict(version='ORCA 7.0.0', units='hartree', rows=f'UHF CIS roots 1 to {NROOTS}',
               excitation_source='calc.property.txt, totalEnergy minus e0 in the CIS block',
               scale_order=SCALE_ORDER, scaling=SCALING,
               component_order=['XE(ss)', 'XE(os)', 'XI(ss)', 'XI(os)', 'V3(ss)', 'V3(os)',
                                'T(ss)', 'T(os)', 'U(ss)', 'U(os)'],
               components_source='Unscaled components table of the scs run', cases={})
    for name in CASES:
        case = dict(input=deck(name, 'full'), excitation={})
        for tag in SCALING:
            path = Path(root, name, tag)
            text = path.joinpath('calc.out').read_text()
            if 'ORCA TERMINATED NORMALLY' not in text or path.joinpath('calc.inp').read_text() != deck(name, tag):
                raise ValueError(f'{path}: missing, failed or changed run')
            case['excitation'][tag] = _energies(path)
            if tag == 'scs':
                rows = re.findall(r'^scs\s+\d+((?:\s+-?\d+\.\d+){10})\s*$', text, re.M)
                case['components'] = [[float(v) for v in r.split()] for r in rows]
                case['s2'] = [float(v) for v in re.findall(r'^STATE\s+\d+:.*<S\*\*2> =\s+(\S+)', text, re.M)]
        out['cases'][name] = case
    return out


def run(name, gpu=False, repeats=1):
    start = perf_counter()
    td = reference(name, gpu)
    setup = perf_counter()-start
    for i in range(repeats):
        start = perf_counter()
        a = cis_d.analyze(td, auxbasis='def2-svp-ri')
        elapsed = perf_counter()-start
        row = dict(name=name, backend=a['backend'], repeat=i, nao=td.mol.nao, naux=a['naux'],
                   nelec=list(td.mol.nelec), scf_td_s=setup, correction_s=elapsed,
                   cis=a['cis'].tolist(), excitation=a['excitation'].tolist(),
                   components=a['components'].tolist(), s2=a['s2'].tolist(),
                   errors=compare(name, a), min_abs_denominator=float(a['min_abs_denominator'].min()),
                   root_residual=float(a['root_residual'].max()),
                   host_hwm_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', metavar='DIR')
    parser.add_argument('--read', metavar='DIR')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.read:
        print(json.dumps(read(args.read), indent=1))
    else:
        if args.gpu:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk')
        for name in args.names or CASES:
            run(name, args.gpu, args.repeats)
