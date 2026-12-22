"""Extract ORCA 7 DFT/ROCIS controls, write decks or compare against ROKS."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from benchmarks.rocis_orca import _extract
from benchmarks.rocis_soc_orca import _extract as _soc


DATA = Path(__file__).with_name('data') / 'rocis_dft_orca7.json'
GROUPS = dict(pilot=102, micro=96, space=100, pairsset=120, large=84, bands=100, scalar=63,
              spinset=18)


def collect(root):
    result = {}
    for group, count in GROUPS.items():
        paths = sorted((root / group).glob('*/calc.inp'))
        if len(paths) != count:
            raise ValueError(f'expected {count} calculations in {group}')
        for path in paths:
            row = (_soc if group == 'spinset' else _extract)(path.parent)
            output = (path.parent / 'calc.out').read_text()
            e0 = re.search(r'The DFT/ROCIS corrected E0: +([-\d.]+)', output)
            if e0:
                row['dft_corrected'] = float(e0[1])
            result[group+'/'+path.parent.name] = row
    return result


def reference(deck):
    method, _, _, basis = deck.split()[1:5]
    xc = 'B3LYP5' if method == 'B3LYP' else method
    charge, mult, atom = deck.split('* xyz ')[1].split('*')[0].split(maxsplit=2)
    return atom, int(charge), int(mult)-1, basis, xc


def build(key, level=4, symmetry=False):
    from pyscf import dft, gto
    atom, charge, spin, basis, xc = key
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0, symmetry=symmetry)
    mf = dft.ROKS(mol, xc=xc)
    mf.grids.level = level
    return mf


def roks(key, level=4):
    return build(key, level).run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)


def options(deck, nmo):
    from electrolites._rocis_space import CLASSES
    win = re.search(r'OrbWin = (.+)', deck)[1]
    orbwin = tuple(min(nmo-1, int(t)) for t in win.split(','))
    disabled = re.findall(r'Do_(\w+) false', deck)
    classes = [k for k in CLASSES if k not in disabled] if disabled else None
    dftcis = tuple(map(float, re.search(r'DFTCIS_c = (.+)', deck)[1].split(',')))
    return dict(orbwin=orbwin, classes=classes, dftcis=dftcis)


def compare(mf, row, stationarity_tol=1.e-6):
    import numpy as np
    from electrolites import rocis
    opts = options(row['input'], len(mf.mo_occ))
    opts['stationarity_tol'] = stationarity_tol
    mult = mf.mol.spin+1
    ref = np.array([e for m, e in row['roots'] if m == mult])
    upper = np.array([e for m, e in row['roots'] if m == mult+2])
    report = dict(scf=mf.e_tot-row['scf'])
    try:
        result = rocis.analyze(mf, len(ref)-1, **opts)
    except ValueError as exc:
        if 'degenerate ROCIS initial state' not in str(exc):
            raise
        result = rocis.matrices(mf, **opts)
        w = np.linalg.eigvalsh(result['hamiltonian'])
        result.update(ground_shift=w[0], energy=w[1:len(ref)]-w[0])
    else:
        # Only sum unresolved final levels if both calculations are
        # degenerate. Individual eigenvectors within such a block can rotate.
        split = (np.diff(ref[1:]) > 1.e-8) | (np.diff(result['energy']) > 1.e-8)
        start = np.r_[0, 1+np.flatnonzero(split)]
        diff = result['f_length']-row['f_length']
        report.update(weight=result['reference_weight'], raw_intensity=max(abs(diff)),
                      intensity=max(abs(np.add.reduceat(diff, start))), bands=len(start))
    err = result['energy']-(ref[1:]-ref[0])
    report.update(shift=result['ground_shift'], gradient=result['orbital_residual'],
                  dimension=result['dimension'],
                  roots=len(err), energy=max(abs(err)), first=err[0])
    if upper.size:
        opts.pop('classes')
        h = rocis.matrices(mf, spin_change=1, **opts)['hamiltonian']
        high = np.linalg.eigvalsh(h)[:len(upper)]-result['ground_shift']
        report.update(higher=max(abs(high-(upper-ref[0]))), nupper=len(high))
    if 'levels' in row:
        report.update(soc(mf, row, len(ref)-1, len(upper), opts))
    return report


def soc(mf, row, n, higher, opts, *, lower=0):
    import numpy as np
    from electrolites import rocis_soc
    win = opts['orbwin']
    kwargs = dict(nroots=n, higher=higher, dftcis=opts['dftcis'], pno=opts.get('pno'),
                  somf_device='cpu',
                  stationarity_tol=opts['stationarity_tol'])
    if lower:
        kwargs.update(lower=lower, lower_space='contracted', lower_exchange='published')
    try:
        if win[:2] == (2, 4):
            result = rocis_soc.l_edge(mf, win[:2], acceptor_stop=win[3], **kwargs)
        else:
            result = rocis_soc.analyze(mf, orbwin=win, **kwargs)
    except ValueError as exc:
        if 'degenerate multiplet' not in str(exc):
            raise
        return dict(soc_excluded=str(exc))
    m = mf.mol.spin+1
    e = result['energies']
    ref = np.array(row['levels'])
    split = (np.diff(ref[m:]) > 1.e-6) | (np.diff(e[m:]) > 1.e-6)
    groups = np.r_[0, 1+np.flatnonzero(split)]
    diff = result['f_length'].reshape(m, -1).sum(axis=0)-row['strengths']
    info = dict(levels=len(e), soc_energy=max(abs(e-e[0]-ref)),
                soc_intensity=max(abs(np.add.reduceat(diff, groups))), soc_total=abs(diff.sum()))
    if 'core_hole' in result:
        info.update(closure=max(abs(result['core_hole']-result['l2_hole']-result['l3_hole'])))
    return info


def coupling(mf, zero, one):
    """Infer |H12| from two scalar roots at c3=0 and 1, with c1=c2=0."""
    import numpy as np
    from pyscf import ao2mo, scf

    def split(row):
        (_, ground), (_, e1), (_, e2) = row['roots']
        if ground != 0. or e1 <= 0.:
            raise ValueError('expected two positive scalar roots above the reference')
        return e2-e1

    observed = .5*np.sqrt(max(0., split(one)**2-split(zero)**2))
    c = mf.mo_coeff
    i, j, _, b = options(one['input'], len(mf.mo_occ))['orbwin']
    a = np.where(mf.mo_occ == 0)[0][0]
    dm = mf.make_rdm1()
    active = c[:, [i, j, a, b]]
    eri = ao2mo.kernel(mf.mol, active, compact=False).reshape((4,)*4)
    two = 2*eri[0, 2, 1, 3]-eri[0, 1, 2, 3]

    def trial(reference):
        f = mf.get_hcore()+reference.get_veff(mf.mol, dm).mean(axis=0)
        fc = c.T @ f @ c
        return abs((fc[a, b] if i == j else -fc[j, i])+two)

    return dict(inferred=observed, ks=trial(mf), hf=trial(scf.ROHF(mf.mol)))


def batch(items):
    key, rows = items
    first = next(iter(rows))
    if first.startswith('spinset/cuf2-'):
        # One real component of the d-pi hole. An unconstrained calculation
        # can converge to a different state of the linear molecule.
        mf = build(key, symmetry='D2h')
        mf.irrep_nelec = dict(Ag=16, B1g=2, B2g=(2, 1), B3g=4, B1u=10, B2u=6, B3u=6)
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=110)
    elif first == 'spinset/mn-pbe':
        mf = build(key).run(init_guess='atom', level_shift=.3, conv_tol=1.e-11,
                            conv_tol_grad=1.e-8, max_cycle=90)
    else:
        mf = roks(key)
    results = {}
    for name, row in rows.items():
        try:
            results[name] = compare(mf, row)
            if name.startswith('scalar/') and name.endswith('-o'):
                results[name].update(coupling(mf, rows[name[:-1]+'z'], row))
        except (RuntimeError, ValueError) as exc:
            results[name] = dict(error=str(exc))
    return results


def audit(data, workers):
    from multiprocessing import get_context
    groups = defaultdict(dict)
    for name, row in data.items():
        deck = row['input']
        if ('failure' not in row and ' ROKS ' in deck and 'DoDFTCIS true' in deck
                and 'DoGenROCIS false' in deck):
            groups[reference(deck)][name] = row
    with get_context('spawn').Pool(workers) as pool:
        return {k: v for result in pool.map(batch, groups.items()) for k, v in result.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--read', type=Path, help='extract decks and outputs as JSON')
    mode.add_argument('--write', type=Path, help='write input decks in new directories')
    mode.add_argument('--audit', action='store_true', help='compare high-spin DFT/ROCIS controls')
    parser.add_argument('--workers', default=1, type=int)
    args = parser.parse_args()
    if args.read:
        items = [json.dumps(k)+': '+json.dumps(v) for k, v in collect(args.read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
    elif args.write:
        for name, row in json.loads(DATA.read_text()).items():
            directory = args.write / name
            directory.mkdir(parents=True, exist_ok=False)
            (directory / 'calc.inp').write_text(row['input'])
    else:
        print(json.dumps(audit(json.loads(DATA.read_text()), args.workers), indent=2))
