"""CASCI/RASCI core spectra against ORCA 7.0.0 (docs/M4_CAS_XRAY.md).

The comparison uses ORCA's orbitals of a preceding ROHF run. The stored
data contain the input decks, orbitals, state energies and line tables.

    python -m benchmarks.cas_xray                 # replay the stored data
    python -m benchmarks.cas_xray --collect DIR   # from <system>/{scf,xas,xes,pt2}.{inp,out}
    python -m benchmarks.cas_xray --timing        # CPU, or with --gpu
"""
import argparse
import json
from itertools import islice
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.ormas import BOHR, ORDER
from electrolites import cas_xray

DATA = Path(__file__).with_name('data')/'cas_xray_orca7.json'
# core, valence (ORCA's MO numbers), valence electrons of the neutral deck
CASES = {'nh2': dict(basis='cc-pvdz', core=[0], valence=[2, 3, 4, 5, 6], nelec=5),
         'ti': dict(basis='def2-svp', core=[3, 4, 5], valence=[14, 15, 16, 17, 18], nelec=1)}
LINE = re.compile(r'^\s*(\d+)-\d\.\dA\s*->\s*(\d+)-\d\.\dA\s+(\S+)\s+\S+\s+\S+\s+(\S+)', re.M)


def molecule(deck, basis):
    header, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    xyz = [[x.split()[0], [float(y)/BOHR for y in x.split()[1:]]] for x in atoms[:atoms.index('*')]]
    return gto.M(atom=xyz, charge=charge, spin=mult-1, unit='Bohr', basis=basis, verbose=0)


def orbitals(mol, data):
    """ORCA's (orca_2json) orbitals in PySCF's AO order, with f functions."""
    mos = data['Molecule']['MolecularOrbitals']
    where = {tuple(x.split()): i for i, x in enumerate(mos['OrbitalLabels'])}
    order = dict(ORDER, f=['-3', '-2', '-1', '0', '+1', '+2', '+3'])
    rows, sign, count = [], [], {}
    for ib in range(mol.nbas):
        ia, ang = mol.bas_atom(ib), 'spdf'[mol.bas_angular(ib)]
        for _ in range(mol.bas_nctr(ib)):
            n = count[ia, ang] = count.get((ia, ang), 0)+1
            for x in order[ang]:
                rows.append(where[f'{ia}{mol.atom_symbol(ia)}', f'{n}{ang}{x}'])
                sign.append(-1. if x in ('-3', '+3') else 1.)
    c = np.array([x['MOCoefficients'] for x in mos['MOs']]).T[rows]*np.array(sign)[:, None]
    if abs(c.T @ mol.intor('int1e_ovlp') @ c-np.eye(c.shape[1])).max() > 1e-6:
        raise ValueError('the orbitals are not orthonormal')
    return c


def table(text, title):
    """Rows (i, f, energy in eV, oscillator strength) of one line table."""
    part = text[text.index(title):]
    end = re.search(r'\n\s*\n', part)
    return [[int(i), int(f), float(e), float(x)]
            for i, f, e, x in LINE.findall(part[:end.start()] if end else part)]


def read_rixs(path, *, weights=False):
    """Energies and path products from a CASSCF SOC inelastic file.

    Each path has nine real parts and nine imaginary parts in the order
    xx, xy, ..., zz. The file repeats the real xx part in place of the
    imaginary one, see rank_one. Keep the printed products unchanged.
    With weights=True also return the last column used for the direct
    plane by orca_mapspc, separately from the amplitudes.
    """
    paths, direct, energies = [], [], {}
    with path.open() as lines:
        if next(lines, '').strip() != '$casscf_socrixs' or next(lines, '').strip() != '1':
            raise ValueError('expected a single CASSCF SOC scattering block')
        n, pairs = map(int, next(lines, '').split())
        if min(n, pairs) < 1:
            raise ValueError('empty scattering block')
        poles = [float(next(lines, '')) for _ in range(n)]
        for _ in range(pairs):
            _, size, i, f, ei, ef = next(lines, '').split()
            i, f = int(i), int(f)
            if int(size) != n or min(i, f) < 0:
                raise ValueError('invalid scattering pair')
            a = np.loadtxt(islice(lines, n), ndmin=2, comments=None)
            if a.shape != (n, 20) or not np.isfinite(a).all():
                raise ValueError('invalid scattering products')
            states = a[:, 0].astype(int)
            if (not np.array_equal(states, a[:, 0]) or states.min() < 0
                    or np.unique(states).size != n
                    or (paths and not np.array_equal(states, paths[0][2]))):
                raise ValueError('inconsistent intermediate states')
            if not paths:
                energies.update(zip(states, poles))
            for k, val in ((i, float(ei)), (f, float(ef))):
                if val != energies.setdefault(k, val):
                    raise ValueError('inconsistent scattering energies')
            raw = (a[:, 1:10]+1j*a[:, 10:19]).reshape(n, 3, 3)
            paths.append((i, f, states, raw))
            if weights:
                direct.append(a[:, 19].copy())
        if next(lines, '').strip() != '-1' or any(line.strip() for line in lines):
            raise ValueError('invalid scattering block terminator')
    if not np.isfinite(list(energies.values())).all() or len({x[:2] for x in paths}) != pairs:
        raise ValueError('nonfinite energies or duplicate scattering pairs')
    e = np.array([energies.get(j, np.nan) for j in range(max(energies)+1)])
    return (e, paths, np.array(direct)) if weights else (e, paths)


def rank_one(a):
    """Restore the xx elements, using that each product has rank one."""
    b = a.copy()
    for m in b:
        # The other two rows give the outgoing/incoming directions.
        j = np.unravel_index(abs(m[1:, 1:]).argmax(), (2, 2))
        p, q = j[0]+1, j[1]+1
        if abs(m[p, q]) > 0:
            m[0, 0] = m[0, q]*m[p, 0]/m[p, q]
    return b


def root_energies(text):
    """[multiplicity, energy] of the final CI roots, for both CI codes of ORCA."""
    out = []
    for block in text[text.rindex('CAS-SCF STATES FOR BLOCK  0'):].split(
            'CAS-SCF STATES FOR BLOCK')[1:]:
        mult, n = map(int, re.search(r'MULT=\s*(\d+) NROOTS=\s*(\d+)', block).groups())
        e = re.findall(r'^(?:STATE|ROOT)\s+\d+(?: MULT\s+\d+)?:\s+E=\s*(\S+)', block, re.M)
        if len(e) < n:
            raise ValueError('incomplete list of CI roots')
        out += [[mult, float(x)] for x in e[:n]]
    return out


def collect(root):
    out = {}
    for name, case in CASES.items():
        d = root/name
        text = {k: (d/f'{k}.out').read_text() for k in ('scf', 'xas', 'xes', 'pt2')
                if (d/f'{k}.out').exists()}
        if any('ORCA TERMINATED NORMALLY' not in x or 'Program Version 7.0.0' not in x
               for x in text.values()):
            raise ValueError(f'incomplete ORCA 7 run in {name}')
        deck = (d/'scf.inp').read_text()
        mol = molecule(deck, case['basis'])
        c = orbitals(mol, json.loads((d/'scf.json').read_text()))
        ref = dict(input={k: (d/f'{k}.inp').read_text() for k in text},
                   mo=c[:, :max(case['valence'])+1].round(12).tolist())
        for k in ('xas', 'xes', 'pt2'):
            if k not in text:
                continue
            t = text[k]
            ref[k] = dict(states=root_energies(t))
            if k == 'pt2':
                part = t[t.index('NEVPT2 TOTAL ENERGIES'):]
                ref[k]['pt2'] = [float(x) for x in re.findall(
                    r'^\s*\d+:\s+\d+\s+\d+\s+\S+\s+EDIAG\[\d+\]\s+(\S+)', part, re.M)][:len(
                        ref[k]['states'])]
                continue
            ref[k]['lowest'] = float(re.findall(
                r'Lowest eigenvalue of the SOC matrix:\s*(\S+)', t)[-1])
            title = 'SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC'
            ref[k]['levels_cm'] = [float(x) for x in re.findall(
                r'^\s*\d+:\s+(\S+)\s+\S+\s+\S+\s*$',
                t[t.rindex('Eigenvalues:     cm-1'):], re.M)]
            if k == 'xes':
                title = title.replace('ABSORPTION', '  EMISSION')
            ref[k]['lines'] = core_lines(table(t, title), ref[k]['levels_cm'])
        path = d/'xas.inel.casscf.rixssoc'
        if path.exists():
            ref['rixs'] = scattering(path)
        out[name] = ref
    return out


def core_lines(lines, levels_cm):
    """[level, level, summed strength > 1e-8] of the core lines, above 100 eV."""
    label = level_index(np.array(levels_cm)/nist.HARTREE2WAVENUMBER)
    out = by_level(label, [(i, f, x) for i, f, e, x in lines if e > 100.])
    return [[int(i), int(f), float(f'{out[i, f]:.10g}')] for i, f in zip(*np.nonzero(out > 1e-8))]


def level_index(e):
    """Number of the degenerate level of each state in ascending order."""
    return np.r_[0, np.cumsum(np.diff(e) > 2e-7)].astype(int)


def total(e, products, x, gamma):
    """sum_i |sum_v product/(E_v-E_i-x-i gamma/2)|^2 for each final level (eV)."""
    out = {}
    for i, f, v, a in products:
        amp = np.einsum('vab,v->ab', a, 1/((e[v]-e[i])*nist.HARTREE2EV-x-.5j*gamma))
        key = round((e[f]-e[i])*nist.HARTREE2EV, 4)
        out[key] = out.get(key, 0.)+np.sum(abs(amp)**2)
    return [out[k] for k in sorted(out)]


def paths(e, products):
    """Gram matrices over intermediate levels, for each final level.

    G_vw = sum_if,pq A_v conj(A_w), with A_v summed over the states of
    level v, does not depend on the choice of degenerate states. Time
    reversal makes it real for an odd number of electrons.
    """
    v = products[0][2]
    level = level_index(e[v])
    final = sorted({round(e[f], 7) for _, f, _, _ in products})
    out = []
    for x in final:
        s = [np.array([a[level == k].sum(axis=0) for k in range(level.max()+1)])
             for _, f, _, a in products if round(e[f], 7) == x]
        s = np.array(s).transpose(1, 0, 2, 3).reshape(level.max()+1, -1)
        out.append(s @ s.conj().T)
    return np.array(out)


def short(a):
    """Nested list with seven digits, zero below 1e-7 of the largest value."""
    cut = 1e-7*np.max(np.abs(a))
    return [[float(f'{x:.6e}') if abs(x) > cut else 0 for x in row] for row in a]


def scattering(path):
    e, products = read_rixs(path)
    fixed = [(i, f, v, rank_one(a)) for i, f, v, a in products]
    norm = sum(np.sum(abs(a)**2, axis=(1, 2)) for _, _, _, a in fixed)
    v = products[0][2]
    x = np.unique(((e[v[np.argsort(-norm)[:200:25]]]-e[0])*nist.HARTREE2EV).round(3))
    worst = 0.
    for _, _, _, a in fixed:
        s = np.linalg.svd(a)[1]
        big = s[:, 0] > 1e-3*s[:, 0].max()
        worst = max(worst, float((s[big, 1]/s[big, 0]).max()))
    same = max(float(abs(a[:, 0, 0].real-a[:, 0, 0].imag).max()) for _, _, _, a in products)
    g = paths(e, fixed)
    return dict(incident_ev=x.tolist(), gamma_ev=.4, rank_one_residual=worst,
                xx_real_minus_imaginary=same,
                level_strength_as_written=short(np.einsum('fvv->fv', paths(e, products)).real),
                level_strength=short(np.einsum('fvv->fv', g).real),
                gram_norm=float(np.linalg.norm(g)), gram_imag=float(np.linalg.norm(g.imag)),
                total=short([total(e, fixed, w, .4) for w in x]))


def manifold(ref, name, ionized=False, space='ras', pt2=None, backend='cpu', count=None):
    case = CASES[name]
    mol = molecule(ref['input']['scf'], case['basis'])
    mf = scf.ROHF(mol)
    mf.converged = True
    occ = np.array(ref['mo'])
    # Only the leading orbitals are stored. Complete them for NEVPT2.
    ovlp = mol.intor('int1e_ovlp')
    w, v = np.linalg.eigh(ovlp)
    x = v/np.sqrt(w)
    q, r = np.linalg.qr(x.T @ ovlp @ occ, mode='complete')
    q[:, :occ.shape[1]] *= np.sign(np.diag(r))
    mo = x @ q
    roots = {0.: None, 1.: None} if ionized else {.5: None, 1.5: None}
    if pt2:
        roots = {.5: count}
    return cas_xray.states(mf, case['core'], case['valence'], case['nelec'], roots,
                           ionized=ionized, space=space, mo_coeff=mo, pt2=pt2,
                           pt2_single_cutoff=1e-6 if pt2 else None, backend=backend)


def by_level(label, rows):
    out = np.zeros((label.max()+1,)*2)
    for i, f, x in rows:
        out[label[i], label[f]] += x
    return out


def compare_rixs(r, ref):
    """Path strengths and interference. ORCA's products contain sqrt(population)."""
    e, d, hole = r['energies'], r['dipoles'], r['core_hole'] > .5
    v = np.flatnonzero(hole)
    products = [(i, k, v, np.sqrt(r['populations'][i])*np.einsum('xv,yv->vxy', d[:, k, v], d[:, v, i]))
                for i in range(2) for k in np.flatnonzero(~hole)[2:]]
    g = paths(e, products)
    mine = np.einsum('fvv->fv', g).real
    out = {f'rixs: strength per path of levels, largest difference / largest ({key})':
           abs(mine-ref[key]).max()/mine.max()
           for key in ('level_strength', 'level_strength_as_written')}
    out['rixs: rank-one residual of the restored products'] = ref['rank_one_residual']
    out['rixs: |Re xx - Im xx| in the file'] = ref['xx_real_minus_imaginary']
    out['rixs: imaginary part of the Gram matrices (here, ORCA)'] = [
        np.linalg.norm(g.imag)/np.linalg.norm(g), ref['gram_imag']/ref['gram_norm']]
    x = np.array([total(e, products, w, ref['gamma_ev']) for w in ref['incident_ev']])
    out['rixs: total map, largest difference / peak'] = abs(x-ref['total']).max()/x.max()
    return out


def compare(name, ref):
    out = {}
    for kind in ('xas', 'xes'):
        if kind not in ref:
            continue
        m = manifold(ref, name, ionized=kind == 'xes')
        mine = np.concatenate([np.sort(m.sectors[s]['energy']) for s in m.sectors])
        orca = np.array([e for _, e in ref[kind]['states']])
        out[f'{kind}: roots'] = len(orca)
        out[f'{kind}: largest root energy difference / Eh'] = abs(mine-orca).max()
        r = cas_xray.couple(m, density='all', temperature=300., initial=2)
        for method in ('exact', 'ri1x'):
            rr = r if method == 'exact' else cas_xray.couple(
                m, density='all', temperature=300., initial=2, method=method)
            out[f'{kind}: largest SOC level difference / cm-1 ({method})'] = abs(
                rr['levels_cm']-ref[kind]['levels_cm']).max()
        label = level_index(np.array(ref[kind]['levels_cm'])/nist.HARTREE2WAVENUMBER)
        want = np.zeros((label.max()+1,)*2)
        for i, f, x in ref[kind]['lines']:
            want[i, f] = x
        x = r if kind == 'xas' else cas_xray.emission(r)
        core = r['core_hole'][x['final' if kind == 'xas' else 'initial']] > .5
        strength = x['f_length' if kind == 'xas' else 'f_unweighted']
        got = by_level(label, zip(x['initial'][core], x['final'][core], strength[core]))
        out[f'{kind}: largest line strength'] = want.max()
        out[f'{kind}: largest line strength difference'] = abs(want-got).max()
        out[f'{kind}: total strength ratio'] = got.sum()/want.sum()
        if kind == 'xas' and 'rixs' in ref:
            out.update(compare_rixs(r, ref['rixs']))
    if 'pt2' in ref:
        m = manifold(ref, name, space='cas', pt2='sc-nevpt2')
        sec = m.sectors[.5]
        orca = np.array([e for _, e in ref['pt2']['states']])
        corrected = np.array(ref['pt2']['pt2'])
        # ORCA keeps the states with two core holes as well.
        mine = np.sort(sec['ci_energy'])
        pick = [int(abs(orca-e).argmin()) for e in mine]
        out['pt2: largest CI energy difference / Eh'] = abs(orca[pick]-mine).max()
        order = np.argsort(sec['ci_energy'], kind='stable')
        diff = sec['shift'][order]-(corrected-orca)[pick]
        kinds = sec['kind'][order]
        for k in ('valence', 'core'):
            out[f'pt2: {k} states, median and largest shift difference / Eh'] = [
                float(np.median(abs(diff[kinds == k]))), float(abs(diff[kinds == k]).max())]
        out['pt2: shift of the lowest valence and core state / Eh'] = [
            float(sec['shift'][sec['kind'] == k][0]) for k in ('valence', 'core')]
    return out


def timing(ref, backend):
    for rep in range(2):
        t0 = perf_counter()
        m = manifold(ref['ti'], 'ti', backend=backend)
        t1 = perf_counter()
        r = cas_xray.couple(m, temperature=300.)
        t2 = perf_counter()
        x = np.linspace(455., 480., 251)
        out = cas_xray.rixs(r, x, np.linspace(-1., 10., 111), fwhm_ev=.3, elastic=True)
        print(f"{backend} pass {rep}: states {t1-t0:.2f} s, SOC {t2-t1:.2f} s, "
              f"map {perf_counter()-t2:.2f} s, levels {len(r['energies'])}, "
              f"peak {out['total'].max():.12e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--timing', action='store_true')
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    if a.collect:
        a.data.write_text(json.dumps(collect(a.collect), separators=(',', ':'))+'\n')
    data = json.loads(a.data.read_text())
    if a.timing:
        timing(data, 'gpu' if a.gpu else 'cpu')
        return
    for name, ref in data.items():
        for k, v in compare(name, ref).items():
            text = ' '.join(f'{x:.3e}' for x in np.atleast_1d(v)) if not isinstance(v, int) else v
            print(f'{name}  {k}: {text}', flush=True)


if __name__ == '__main__':
    main()
