"""H02 audit for generator rediagonalization and the NEVPT2 pair metric.

Run with python -m benchmarks.sci_audit and one of
    selection                 compare both selectors with archived spaces
    missing                   rank all single-CFG completions in water
    metric                    compare metrics with archived ORCA controls
    gpu                       CPU vs GPU for the fixed references
    inputs DIR                write the matching ORCA decks
    extract DIR               verify the new outputs and print their JSON
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import fci, gto, mcscf, mrpt, scf
from pyscf.fci import cistring

from benchmarks.sci_nevpt2 import DATA, GEOMETRY, _case, configurations, deck
from electrolites import caspt2_gpu as C
from electrolites.sci_nevpt2 import SCINEVPT2
from electrolites.selected_ci import SelectedCI, to_fci


CONTROL = DATA.with_name('sci_pair_orca7.json')
WATER = 'h2o_1e-2_true_FIC'
SHIFTED = 'O 0 0 0; H -.757 .587 0; H .757 .587 0'   # cyclic axes, swap hydrogens
THRESH = ('1e-4', '1e-5', '1.1e-6', '1e-6', '0.95e-6', '0.80e-6', '5e-7',
          '2e-7', '1e-7', '9e-8', '1e-8', '1e-9', '1e-10')
CHECKS = {
    'water': (WATER, GEOMETRY['h2o'], THRESH),
    'exchange': (WATER, SHIFTED, ('1e-6', '1e-7')),
    'tighter': ('h2o_1e-3_true_FIC', GEOMETRY['h2o'], ('1e-5', '1e-6', '1e-7')),
    'singlet': ('h2co_10_10_1_1e-2', GEOMETRY['h2co'], ('1e-5', '1e-6', '1e-7')),
    'triplet': ('h2co_10_10_3_1e-2', GEOMETRY['h2co'], ('1e-5', '1e-6', '1e-7')),
}


def inputs(root):
    for label, (name, atom, cuts) in CHECKS.items():
        base = Path(root)/label
        base.mkdir(parents=True, exist_ok=True)
        geom = '\n'.join(x.strip() for x in atom.split(';'))
        (base/'hf.inp').write_text(
            f'! RHF 6-31G ExtremeSCF NoFrozenCore\n* xyz 0 1\n{geom}\n*\n')
        for cut in cuts:
            (base/cut).mkdir(exist_ok=True)
            text = deck(name, atom)
            if cut != '1e-6':
                text = text.replace(' PTSettings\n', f' PTSettings\n   NThresh {cut}\n')
            (base/cut/'calc.inp').write_text(text)


def extract(root):
    refs = json.loads(DATA.read_text())
    result = {}
    for label, (name, atom, cuts) in CHECKS.items():
        result[label] = {}
        for cut in cuts:
            text = (Path(root)/label/cut/'calc.out').read_text()
            if 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text:
                raise ValueError(f'not a complete ORCA 7.0.0 run for {label}/{cut}')
            number = int(re.findall(r'# of active configurations\s*=\s*(\d+)', text)[-1])
            # A preceding ICE cycle may print occupations that are absent
            # from the converged space (e.g. triplet formaldehyde).
            blocks = re.split(r'STATE\s+0 MULT=', text)
            if len(blocks) < 2:
                raise ValueError(f'no converged-state printout in {label}/{cut}')
            printed = set(re.findall(r'^\s*[\d.]+\s*:\s*([012]+)\s*$', blocks[-1], re.M))
            ref = refs[name]
            if number != ref['ncfg'] or printed != set(ref['printed']):
                raise ValueError(f'{label}/{cut} has a different printed CI space: '
                                 f'{number}, {len(printed)}, {printed ^ set(ref["printed"])}')
            threshold = float(re.findall(r'NThresh \(linear dependencies\)\s*\.\.\.\s*(\S+)',
                                         text)[-1])
            if threshold != float(cut):
                raise ValueError(f'unexpected NThresh {threshold} in {label}/{cut}')
            skip, total = map(int, re.findall(r'Class TUAB .*Skipped =\s*(\d+) of\s*(\d+)',
                                              text)[-1])
            energy = float(re.findall(r'Reference\s+Energy\s*: E0 =\s*(\S+)', text)[-1])
            e2 = float(re.findall(r'Total Energy Correction\s*: dE =\s*(\S+)', text)[-1])
            vm2 = float(re.findall(r'Class Vm2_ab\s*:\s*dE =\s*(\S+)', text)[-1])
            result[label][cut] = dict(e0=energy, e2=e2, TUAB_skipped=skip, TUAB_total=total,
                                      Vm2_ab=vm2, ncfg=number, printed=len(printed))
    print(json.dumps(result, indent=2))


def _mean_field(atom):
    return scf.RHF(gto.M(atom=atom, basis='6-31g', verbose=0)).run(conv_tol=1.e-13)


def _casci(mf, name, **kwargs):
    mol, ne, no, mult, t, method = _case(name)
    ms = mult-1
    mc = mcscf.CASCI(mf, no, ((ne+ms)//2, (ne-ms)//2))
    mc.fcisolver = SelectedCI(mc.mol, tgen=t, tvar=1.e-3*t, ss=.25*ms*(ms+2),
                              conv_tol=1.e-13, **kwargs)
    mc.kernel()
    if not mc.fcisolver.converged:
        raise RuntimeError(f'CI did not converge for {name}')
    return mc


def selection():
    data = json.loads(DATA.read_text())
    scfs = {label: _mean_field(atom) for label, atom in GEOMETRY.items()}
    print('case projected(ncfg,dE/Eh) contracted(ncfg,dE/Eh) ORCA(ncfg)')
    for name, ref in data.items():
        mol, ne, no, mult, t, method = _case(name)
        if not t or no > 10 or (mol == 'h2o' and '_true_FIC' not in name):
            continue
        values = []
        for mode in (False, True):
            mc = _casci(scfs[mol], name, contracted=mode)
            values.append(f"{len(mc.ci.dets.configurations()[1]):4d} {mc.e_tot-ref['e0']:+.5e}")
        print(f"{name:27s} {'  '.join(values)}  {ref['ncfg']:4d}")
    print('H2CO CAS(8,8) singlets at TGen=0.001, TVar=1e-6')
    for weights in ([1., 1., 1.], [.75, .25, .1]):
        mc = mcscf.CASCI(scfs['h2co'], 8, 8)
        solver = mc.fcisolver = SelectedCI(mc.mol, tgen=1.e-3, tvar=1.e-6,
                                          ss=0., ss_shift=1., contracted=True,
                                          nroots=3, weights=weights)
        mc.kernel()
        if not solver.converged:
            raise RuntimeError('the three-state selection did not converge')
        overlap = [entry['generator_overlap'].min() for entry in solver.history
                   if 'generator_overlap' in entry]
        print(f'weights {weights}, E={mc.e_tot}, minimum overlap {min(overlap):.8f}')


def missing():
    """Independent all-determinant check; no SCI Hamiltonian construction."""
    mf = _mean_field(GEOMETRY['h2o'])
    mc = mcscf.CASCI(mf, 8, 8)
    h, core = mc.get_h1eff()
    strings = cistring.make_strings(range(8), 4)
    address, H = fci.direct_spin1.pspace(h, mc.get_h2eff(), 8, (4, 4), np=len(strings)**2)
    groups = {}
    for j, k in enumerate(address):
        ia, ib = divmod(int(k), len(strings))
        a, b = strings[ia], strings[ib]
        key = ''.join(str(((a >> i) & 1)+((b >> i) & 1)) for i in range(8))
        groups.setdefault(key, []).append(j)
    for name in (WATER, 'h2o_1e-3_true_FIC'):
        ref = json.loads(DATA.read_text())[name]
        space = [i for k in ref['printed'] for i in groups[k]]
        results = []
        for k in groups.keys()-set(ref['printed']):
            idx = space + groups[k]
            energy = np.linalg.eigvalsh(H[np.ix_(idx, idx)])[0] + core
            results.append((abs(float(energy)-ref['e0']), k))
        print(name, 'completions', len(results), 'best', sorted(results)[:3],
              'inferred in archive', ref['missing'])


def _pair_blocks(pt):
    """Raw S, K, v for each external pair class before any metric truncation."""
    n = pt.mc.ncas
    ec, _, ev = pt._eps
    S, K = pt._model_blocks('F')
    model = pt._subcase_list('F', n, *C._MODEL['F'])
    external = pt._subcase_list('F', n, len(ec), len(ev))
    blocks = []
    for sm, sr in zip(model, external):
        P, idx, *_ = sm.groups[0]
        ix = np.ix_(idx[:, 0], idx[:, 0])
        tr = pt._raw_transform(sm, n)[0]
        overlap = tr @ S[P, P][ix] @ tr.T
        coupling = tr @ pt._V[P][sr.groups[0][1]]
        k = tr @ K[P, P][ix] @ tr.T
        blocks.append((overlap, k, coupling, ev[sr.parts].sum(axis=1)))
    return blocks


def _pair_result(blocks, cutoff):
    """Independent projected linear solves, bypassing the production canonical solver."""
    energy = 0.
    for overlap, k, coupling, shifts in blocks:
        value, basis = np.linalg.eigh(overlap)
        basis = basis[:, value > cutoff]
        s, v = basis.T @ overlap @ basis, basis.T @ coupling
        b = basis.T @ k @ basis
        for col, shift in zip(v.T, shifts):
            energy -= float(col @ np.linalg.solve(.5*(b+b.T)+shift*s, col))
    return energy


def metric(data=CONTROL):
    control = json.loads(Path(data).read_text())
    refs = json.loads(DATA.read_text())
    print('case NThresh ranks(ORCA equiv./ordered/spin) '
          'E(Vm2_ab) ORCA/Eh  delta(ordered,spin)/Eh')
    for label, (name, atom, cuts) in CHECKS.items():
        mf = _mean_field(atom)
        ref = refs[name]
        ms = _case(name)[3]-1
        mc = _casci(mf, name, fixed=configurations(ref, ms))
        n = mc.ncas
        v = to_fci(mc.ci, n, mc.nelecas)
        dense = fci.direct_spin1.make_rdm12(v, n, mc.nelecas)[1]
        d2 = dense.transpose(0, 2, 1, 3).reshape(n*n, n*n)
        ordered, spin = (SCINEVPT2(mc, pair_basis=basis) for basis in ('ordered', 'spin'))
        ordered.kernel()
        spin.kernel()
        left_blocks, right_blocks = _pair_blocks(ordered), _pair_blocks(spin)
        so, ss = left_blocks[0][0], right_blocks[0][0]
        err = abs(so-d2).max()
        if err > 1.e-10:
            raise AssertionError(f'pair metric differs from the spin-free 2-RDM by {err}')
        wo, ws = np.linalg.eigvalsh(so), np.linalg.eigvalsh(ss)
        print(f"{label}  ncfg={ref['ncfg']}  dE0={mc.e_tot-control[label]['1e-6']['e0']:+.3e}"
              f"  |S-D2|={err:.3e}")
        if label == 'water':
            print('small eigenvalues ordered', wo[:9], 'spin', ws[:9])
            other = mcscf.CASCI(mf, n, mc.nelecas)
            other.mo_coeff, other.ci, other.e_tot = mc.mo_coeff, v, mc.e_tot
            reduced = SCINEVPT2(mc, rank='reduced')
            reduced.kernel()
            print('SC full, reduced, PySCF, ORCA CASCI_Approx=true',
                  ordered.e_corr_sc, reduced.e_corr_sc, mrpt.NEVPT(other).kernel(),
                  refs['h2o_1e-2_true_SC']['e2'])
        for t in cuts:
            cut = float(t)
            row = control[label][t]
            left, right = _pair_result(left_blocks, cut), _pair_result(right_blocks, cut)
            if cut == 1.e-6:
                err = max(abs(left-ordered.e_class['F']), abs(right-spin.e_class['F']))
                if err > 1.e-10:
                    raise AssertionError(f'direct vs canonical F solves differ by {err}')
            ext = row['TUAB_total']//(n*n)
            kept = (row['TUAB_total']-row['TUAB_skipped'])/ext
            e = row['Vm2_ab']
            print(f'{label:9s} {t:>7s} {kept:.2f} {sum(wo > cut):3d} {sum(ws > cut):3d}'
                  f'  {e:.12f}  {left-e:+.4e}  {right-e:+.4e}')


def gpu():
    """Compare each computed class on the CPU and GPU for both pair conventions."""
    from electrolites._population import host
    if C.cp is None or not C.cp.cuda.is_available():
        raise RuntimeError('GPU comparison needs a CUDA device')
    refs = json.loads(DATA.read_text())
    for label, (name, atom, _) in CHECKS.items():
        ms = _case(name)[3]-1
        mc = _casci(_mean_field(atom), name, fixed=configurations(refs[name], ms))
        for mode in ('ordered', 'spin'):
            a = SCINEVPT2(mc, pair_basis=mode)
            b = SCINEVPT2(mc, pair_basis=mode, gpu=True)
            a.kernel()
            b.kernel()
            if not all(isinstance(x, C.cp.ndarray) for x in b.amplitudes):
                raise AssertionError('amplitudes are not GPU arrays')
            diff = max(abs(a.e_class[k]-b.e_class[k]) for k in a.e_class)
            diff_sc = max(abs(a.e_class_sc[k]-b.e_class_sc[k]) for k in a.e_class_sc)
            dm = abs(a._data.strings['E',]-host(b._data.strings['E',])).max()
            print(f'{label:9s} {mode:8s} max class {diff:.3e} SC {diff_sc:.3e} 1RDM {dm:.3e}')
            if max(diff, diff_sc, dm) > 1.e-9:
                raise AssertionError('CPU/GPU comparison failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for function in (selection, missing, metric, gpu, inputs, extract):
        command = commands.add_parser(function.__name__)
        command.set_defaults(function=function)
        if function in (inputs, extract):
            command.add_argument('path')
        if function is metric:
            command.add_argument('path', nargs='?', default=CONTROL)
    args = parser.parse_args()
    if hasattr(args, 'path'):
        args.function(args.path)
    else:
        args.function()


if __name__ == '__main__':
    main()
