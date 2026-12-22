"""Check SOC root truncation against independent solves and ORCA 7.0.0."""
import argparse
from contextlib import redirect_stdout
import json
from multiprocessing import get_context
from pathlib import Path
import re
import sys

import numpy as np

from .rocis_dft_orca import build, options, reference
from .rocis_dft_replay import _columns
from .rocis_lower import DATA as EARLIER
from .rocis_soc_orca import _extract

DATA = Path(__file__).with_name('data') / 'rocis_root_scan_orca7.json'


def collect(root):
    rows = {}
    orbitals = {}
    for group, count in [('metal', 30), ('spectrum', 12), ('sectors', 18), ('tighter', 9),
                         ('diag', 12), ('identity', 64)]:
        paths = sorted((root/group).glob('*/calc.inp'))
        if len(paths) != count:
            raise ValueError(f'expected {count} calculations in {group}')
        for p in paths:
            row = _extract(p.parent)
            if 'failure' in row:
                raise ValueError(f'failed control in {p.parent}')
            system = p.parent.name.split('-')[0]
            molden = (p.parent/'calc.molden.input').read_bytes()
            if orbitals.setdefault(system, molden) != molden:
                raise ValueError(f'changed orbitals for {system}')
            if 'DoLowerMult true' in row['input']:
                block = (p.parent/'calc.out').read_text().split('LOWER MULTIPLICITY CI')[1]
                block = block.split('DAVIDSON DONE')[0]
                row['lower_iterations'] = len(re.findall(r'\*+Iteration +\d+', block))
                if 'CONVERGENCE OF RESIDUAL NORM REACHED' in block:
                    row['lower_stop'] = 'residual'
                elif 'CONVERGENCE OF ENERGIES REACHED' in block:
                    row['lower_stop'] = 'energy'
                elif row['lower_iterations'] == 200:
                    row['lower_stop'] = 'limit'
                else:
                    raise ValueError(f'check lower-spin convergence in {p.parent}')
            for field in ('f_length', 'f_velocity', 'final'):
                row.pop(field, None)
            rows[group+'/'+p.parent.name] = row
    return rows


def _counts(row, mult):
    sizes = [sum(m == k for m, _ in row['roots']) for k in (mult, mult+2, mult-2)]
    return sizes[0]-1, sizes[1], sizes[2]


def _moment(levels, spin_free):
    """Change in centered sum of squares, with an eight-decimal rounding bound."""
    a = levels-np.mean(levels)
    b = spin_free-np.mean(spin_free)
    # Centering is an orthogonal projection. Bound the linear and
    # quadratic terms in each squared norm with |error_i| <= 5e-9.
    bound = 1.e-8*(sum(abs(a))+sum(abs(b)))+2*len(a)*(5.e-9)**2
    return a @ a-b @ b, bound


def donor_sums(rows):
    """Isolate inter-donor triplet to singlet SOC using just the printed spectra."""
    groups = sorted({key.rsplit('-', 2)[0] for key in rows if key.startswith('identity/')})
    table = {}
    for prefix in groups:
        virtuals = int(prefix.split('-')[-1])
        value = bound = 0.
        for donor in ('all', '0', '1', '2'):
            count = 3 if donor == 'all' else 1
            for lower in ('true', 'false'):
                row = rows[f'{prefix}-{donor}-{lower}']
                expected = (count*(2+5*virtuals), count*virtuals,
                            count*(2+virtuals) if lower == 'true' else 0)
                if (_counts(row, 3) != expected or max(row['last_residual']) > 1.e-8
                        or 'DFTCIS_c = .18,.20,0.0' not in row['input']):
                    raise ValueError(f'check spin sectors or convergence in {prefix}')
                roots = np.array([w for m, w in row['roots'] for _ in range(m)])
                moment, rounding = _moment(np.array(row['levels']), roots)
                sign = (1 if count == 3 else -1)*(1 if lower == 'true' else -1)
                value += sign*moment
                bound += rounding
        table[prefix] = dict(increment=value, rounding=bound, per_acceptor=value/(2+virtuals))
    return table


def _comparison(result, row, mult):
    levels = np.array(row['levels'])
    e = result['energies']-result['energies'][0]
    if len(e) != len(levels):
        raise ValueError('different SOC dimensions')
    split = (np.diff(levels[mult:]) > 1.e-6) | (np.diff(e[mult:]) > 1.e-6)
    groups = np.r_[0, 1+np.flatnonzero(split)]
    delta = result['f_length'].reshape(mult, -1).sum(axis=0)-row['strengths']
    errors = dict(level_error=max(abs(e-levels)),
                  strength_error=max(abs(np.add.reduceat(delta, groups))))
    spin_free = np.array([w for m, w in row['roots'] for _ in range(m)])
    moment, rounding = _moment(levels, spin_free)
    norm = float(np.vdot(result['soc'], result['soc']).real)
    np.testing.assert_allclose(_moment(e, result['spin_free'])[0], norm, rtol=0, atol=1.e-9)
    errors.update(orca_moment=moment, rounding=rounding, soc_norm_sq=norm)
    start = 0
    zero = next(w for m, w in row['roots'] if m == mult)
    for change, sector in result['sectors'].items():
        end = start+len(sector['coeff'])
        ref = np.array([w for m, w in row['roots'] if m == sector['multiplicity']])
        if len(ref) != end-start:
            raise ValueError('different spin-free dimensions')
        key = {0: 'same_error', 1: 'higher_error', -1: 'lower_error'}[change]
        errors[key] = max(abs(result['root_energy'][start:end]-(ref-zero)))
        start = end
    return errors


def _core_weight(mol, coeff, lo):
    """Symmetric orthogonalization, summed over the metal 2p functions."""
    mask = [atom == 0 and shell == '2p' for atom, _, shell, _ in mol.ao_labels(fmt=False)]
    w, v = np.linalg.eigh(mol.intor_symmetric('int1e_ovlp'))
    block = (v*np.sqrt(w)) @ v.T @ coeff[:, lo:lo+3]
    return float(np.min((block[mask]**2).sum(axis=0)))


def _matching_input(key, deck, candidate):
    if key.startswith('identity/'):
        return deck.replace('DoLowerMult true', 'DoLowerMult '+key.rsplit('-', 1)[1]) == candidate
    if key.startswith('diag/'):
        if key.endswith('-plus'):
            deck = deck.replace('DoLowerMult true', 'DoLowerMult false')
        return deck == candidate
    if key.startswith('sectors/'):
        mode = key.rsplit('-', 1)[1]
        if mode in ('same', 'minus'):
            deck = deck.replace('DoHigherMult true', 'DoHigherMult false')
        if mode in ('same', 'plus'):
            deck = deck.replace('DoLowerMult true', 'DoLowerMult false')
        return deck == candidate
    if key.startswith('tighter/'):
        deck = deck.replace('ETol 1.e-10', 'ETol 1.e-16')
    return re.sub(r'NRoots +\d+', '', candidate) == re.sub(r'NRoots +\d+', '', deck)


def replay(args):
    from electrolites import rocis_convergence, rocis_soc
    root, group, rows = args
    name = max((k for k in rows if k == group or k.startswith(group+'-')),
               key=lambda k: len(rows[k]['levels']))
    path = root/name
    deck = rows[name]['input']
    molden = path/'calc.molden.input'
    for key, row in rows.items():
        folder = root/key
        if ((folder/'calc.inp').read_text() != row['input']
                or 'SCF CONVERGED AFTER' not in (folder/'calc.out').read_text()
                or (folder/'calc.molden.input').read_bytes() != molden.read_bytes()
                or not _matching_input(key, deck, row['input'])):
            raise ValueError(f'unmatched inputs or orbitals in {folder}')
    mf = build(reference(deck))
    with redirect_stdout(sys.stderr):
        mf.mo_coeff, mf.mo_occ = _columns(mf.mol, molden)
    mf.e_tot = mf.energy_tot(dm=mf.make_rdm1())
    mf.converged = True
    opts = options(deck, len(mf.mo_occ))
    opts.pop('classes')
    opts.update(stationarity_tol=3.e-4, lower_space='contracted', somf_device='cpu')
    if 'SOCFlags 1,0,0,0' in deck:
        opts['method'] = '1e'
    weight = None
    if not group.startswith('full/'):
        lo = opts['orbwin'][0]
        if group.startswith('identity/') and not group.endswith('-all'):
            lo -= int(group.rsplit('-', 1)[1])
        weight = _core_weight(mf.mol, mf.mo_coeff, lo)
        if weight < .95:
            raise ValueError(f'check 2p shell in {name}')

    def solve(counts, complete=False):
        n, higher, lower = counts
        kw = dict(opts, lower_exchange='published') if lower else opts
        return rocis_soc.analyze(mf, n, higher=higher, lower=lower,
                                 complete_multiplets=complete, **kw)

    mult = mf.mol.spin+1
    counts = {key: _counts(row, mult) for key, row in rows.items()}
    largest = counts[name]
    parent = solve(largest)
    if not all(info['dimension'] == len(info['coeff']) for info in parent['sectors'].values()):
        raise ValueError('expected all spin-free roots in parent')
    start, end = min(parent['energy_ev'])-2., max(parent['energy_ev'])+2.
    grid = np.linspace(start, end, int(np.ceil((end-start)/.02))+1)
    for label, test in [('omit_lower', largest[:2]+(0,)), ('omit_higher', (largest[0], 0, largest[2]))]:
        if test not in counts.values():
            counts[label] = test
    scan = rocis_convergence.soc(parent, list(counts.values()), grid, fwhm_ev=.5)
    points = {}
    for key, pt in zip(counts, scan['points']):
        direct = solve(pt['retained'])
        check = rocis_soc.spectrum(direct, grid, fwhm_ev=.5)
        error = max(abs(direct['energies']-pt['energies']))
        difference = max(abs(check-pt['profile']))
        info = dict(requested=pt['requested'], retained=pt['retained'],
                    levels=len(pt['energies']), direct_levels=error, direct_profile=difference,
                    l1=pt['l1'], relative_l1=pt['relative_l1'], f_sum=pt['f_sum'],
                    initial_min=min(pt['initial_overlap']))
        if key in rows:
            if pt['requested'][2]:
                info['residual'] = rows[key]['last_residual'][1]
                if 'lower_stop' in rows[key]:
                    info.update(lower_stop=rows[key]['lower_stop'],
                                lower_iterations=rows[key]['lower_iterations'])
            if pt['retained'] == pt['requested']:
                info.update(_comparison(direct, rows[key], mult))
            else:
                expanded = solve(pt['requested'], complete=True)
                actual = tuple(expanded['sectors'].get(k, {}).get('retained_roots', 0)
                               for k in (0, 1, -1))
                if actual != pt['retained']:
                    raise ValueError(f'inconsistent root extension in {key}')
                np.testing.assert_allclose(expanded['energies'], direct['energies'],
                                           rtol=0, atol=1.e-10)
                np.testing.assert_allclose(rocis_soc.spectrum(expanded, grid, fwhm_ev=.5),
                                           check, rtol=0, atol=1.e-9)
                info['excluded'] = 'incomplete multiplet'
        points[key] = info
    core_norm = None
    if group.startswith('identity/') and group.endswith('-all'):
        # Evaluate the one-body operator independently of the two CI spectra.
        from electrolites import somf
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method=opts.get('method', 'exact'),
                                device='cpu')
        core = mf.mo_coeff[:, lo:lo+3]
        core_norm = float(np.linalg.norm(core.T @ z @ core)**2)
    return group, dict(gradient=parent['orbital_residual'], core_weight=weight, parent=name,
                       core_norm_sq=core_norm,
                       states=len(parent['energies']), workspace_mb=parent['workspace_mb'],
                       scan_mb=scan['workspace_mb'], points=points)


def _cases(root, earlier=None):
    cases = {}
    for name, row in json.loads(DATA.read_text()).items():
        kind, stem = name.rsplit('-', 1)[0].split('/')
        if kind in ('sectors', 'tighter'):
            kind = 'metal' if stem.endswith('-0') else 'spectrum'
        cases.setdefault(kind+'/'+stem, {})[name] = row
    for key, rows in cases.items():
        yield root, key, rows
    if earlier:
        rows = json.loads(EARLIER.read_text())
        for name in rows:
            if name.startswith('full/'):
                short = name.replace('full/', 'edges/')
                yield earlier, name, {name: rows[name], short: rows[short]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--extract', type=Path)
    mode.add_argument('--decks', type=Path)
    mode.add_argument('--donors', action='store_true', help='use only the stored ORCA spectra')
    mode.add_argument('--fixed', type=Path)
    parser.add_argument('--earlier', type=Path, help='include the paired edges and full decks')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(collect(args.extract), sort_keys=True, separators=(',', ':')))
    elif args.donors:
        print(json.dumps(donor_sums(json.loads(DATA.read_text())), indent=2))
    elif args.decks:
        for name, row in json.loads(DATA.read_text()).items():
            folder = args.decks/name
            folder.mkdir(exist_ok=False, parents=True)
            (folder/'calc.inp').write_text(row['input'])
    else:
        with get_context('spawn').Pool(args.workers) as pool:
            tasks = _cases(args.fixed, args.earlier)
            print(json.dumps(dict(pool.imap_unordered(replay, tasks)), sort_keys=True))
