"""Split open-shell DLPNO-CCSD(T) energies of this work and ORCA 7.0.0 into parts.

    python -m benchmarks.dlpno_open_audit                       # tables from stored data
    python -m benchmarks.dlpno_open_audit --orca DIR EXE        # fresh ORCA runs in DIR
    python -m benchmarks.dlpno_open_audit --compute DIR         # our side, orbitals of DIR

Every variant changes one setting of TightPNO. Energies are in Hartree.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import cc, df, gto, scf

from benchmarks.dlpno_pair_ranks import project
from electrolites.dlpno.ref_rhf import _natural_spectrum
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.reference_cpu import CPUUDLPNO, rebind
from electrolites.dlpno.setup import orthocanonicalize

PATH = Path(__file__).with_name('data')/'dlpno_open_audit_orca7.json'
AUX = 'def2-svp-ri'
SYSTEMS = {
    'h2o': (0, 'O 0 0 0\nH .1 .75 .52\nH 0 -.78 .6\n'),
    'nh2': (1, 'N 0 0 0\nH 0 .802 .614\nH .1 -.803 .617\n'),
    'ch3': (1, 'C 0 0 0\nH 0 1.079 0\nH .934441 -.5395 0\nH -.934441 -.5395 0\n'),
    'ch3_bent': (1, 'C 0 0 0\nH 0 1.079 .2\nH .934 -.54 .25\nH -.93 -.55 .15\n'),
    'ch2': (2, 'C 0 0 0\nH 0 .99 .42\nH 0 -.98 .43\n'),
    'o2': (2, 'O 0 0 0\nO 0 0 1.21\n'),
}
SOMO = ['TScaleTCutPNO_SomoDomo 0']      # complete virtual space for DOMO-SOMO pairs
ITER = ['TNOScaleS 1', 'TNOScaleW 1', 'TCutIter 0']
ZERO = ['TCutPairs 0', 'TCutPreScr 0', 'TCutDOij 0', 'TCutMKN 0', 'TCutDO 0']
TNO = ['TCutTNO 1e-14']
# ORCA lines of the %mdci block and our options for the same change
VARIANTS = {
    'tight': ([], {}),
    **{f'pno{c}': ([f'TCutPNO {c}'], dict(T_CUT_PNO=float(c)))
       for c in ('1e-6', '3.33e-7', '1e-8', '1e-9', '1e-11', '0')},
    **{f'pairs{c}': ([f'TCutPairs {c}'], dict(T_CUT_PAIRS=float(c)))
       for c in ('1e-3', '1e-4', '1e-6', '0')},
    **{f'do{c}': ([f'TCutDO {c}'], dict(T_CUT_DO=float(c))) for c in ('2e-2', '1e-2', '0')},
    **{f'mkn{c}': ([f'TCutMKN {c}'], dict(T_CUT_MKN=float(c))) for c in ('1e-2', '1e-4', '0')},
    'singles0': (['TCutPNOSingles 0'], dict(T_CUT_PNO_DIAG_SCALE=0.)),
    'core1': (['TScalePNO_Core 1'], dict(T_CUT_PNO_CORE_SCALE=1.)),
    'core0': (['TScalePNO_Core 0'], dict(T_CUT_PNO_CORE_SCALE=0.)),
    **{f'tno{c}': ([f'TCutTNO {c}'], dict(T_CUT_TNO=float(c))) for c in ('1e-8', '1e-11', '1e-14')},
    'iter': (ITER, {}),
    **{f'ip0_pno{c}': (SOMO+[f'TCutPNO {c}'], None) for c in ('1e-6', '3.33e-7', '1e-7', '1e-8')},
    'fc': (['!FrozenCore'], None),
    'domains': (ZERO, None),
    'tiny': (ZERO+['TCutPNO 1e-14', 'TCutPNOSingles 0']+TNO+ITER, None),
    'zero': (ZERO+['TCutPNO 0', 'TCutPNOSingles 0']+TNO+ITER, None),
}


def deck(name, tag):
    spin, xyz = SYSTEMS[name]
    lines = VARIANTS[tag][0] if tag in VARIANTS else tag.split(';')
    method, core = 'DLPNO-CCSD(T1) def2-SVP/C TightPNO', 'NoFrozenCore'
    if lines[:1] == ['!FrozenCore']:
        core, lines = 'FrozenCore', lines[1:]
    if tag == 'canonical':
        method, lines = 'CCSD(T)', ['UseQROs true'] if spin else []
    return (f'! {"UHF" if spin else "RHF"} {method} NoRI def2-SVP ExtremeSCF {core} NoAutoStart\n'
            '%scf\n Thresh 1e-14\n TCut 1e-15\n MaxIter 250\nend\n'
            '%mdci\n STol 1e-8\n MaxIter 150\n'+''.join(f' {x}\n' for x in lines)
            + f'end\n* xyz 0 {spin+1}\n{xyz}*\n')


def native(job):
    """One serial ORCA run. The localized orbitals are exported for 'tight'."""
    root, name, tag, orca = job
    d = root/f'{name}-{re.sub("[^A-Za-z0-9.-]", "_", tag)}'
    text = deck(name, tag)
    if not (d/'test.out').exists():
        d.mkdir(parents=True)
        (d/'test.inp').write_text(text)
        with (d/'test.out').open('w') as f:
            subprocess.run([orca, 'test.inp'], cwd=d, stdout=f, stderr=subprocess.STDOUT)
        if tag == 'tight' and (d/'test.loc').exists():
            (d/'loc.gbw').write_bytes((d/'test.loc').read_bytes())
            (d/'loc.json.conf').write_text(json.dumps(
                {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S']})+'\n')
            subprocess.run([orca.parent/'orca_2json', 'loc.gbw'], cwd=d, capture_output=True)
    if (d/'test.inp').read_text() != text:
        raise ValueError(f'{d}: input mismatch')
    try:
        return name, tag, parse((d/'test.out').read_text())
    except (ValueError, RuntimeError) as err:
        print(name, tag, err, flush=True)
        return name, tag, None


def parse(text):
    if ('ORCA TERMINATED NORMALLY' not in text or 'iterations have converged' not in text
            or not re.search(r'Program Version\s+7\.0\.0', text)):
        raise RuntimeError('needs a completed and converged ORCA 7.0.0 output')

    def last(label, default=None):
        found = re.findall(r'^\s*'+re.escape(label)+r'\s*(?:\.\.\.)?\s+([-+.\de]+)', text, re.M)
        if not found and default is None:
            raise ValueError(f'missing {label}')
        return float(found[-1]) if found else default
    out = dict(ref=last('E(0)'), ccsd=last('E(CORR)(corrected)', last('E(CORR)', 0.)),
               t=last('Triples Correction (T)'), t0=last('The Total Conventional (T0) is', 0.),
               s_norm=last('Singles norm <S|S>**1/2', 0.))
    if 'E(CORR)(strong-pairs)' not in text:
        return out
    out.update(strong=last('E(CORR)(strong-pairs)'), weak=last('E(CORR)(weak-pairs)'),
               pnos=int(last('Total Number of PNOs')))
    if 'UMP2 correlation energy (PAO)' in text:
        for kind in ('PAO', 'PNO'):
            block = text.rsplit(f'UMP2 correlation energy ({kind})', 1)[1].splitlines()[1:4]
            out['ump2_'+kind.lower()] = [float(x.split('...')[1].split()[0]) for x in block]
        block = text.rsplit('Sum of total UMP2 truncation errors', 1)[1]
        out['screened'] = float(re.search(r'Pair screening \.\.\.\s+([-.\d]+)', block)[1])
        out['viab_loss'] = float(re.findall(r'Viab.*err=\s*([-.\d]+)', text)[-1])
        out['ranks'] = [int(last(f'Total Number of {k}-PNOs')) for k in ('IJ', 'IP', 'PQ')]
        kept = re.findall(r'(\d+) OF\s+(\d+) PAIRS ARE KEPT', text)[-1]
        out['pairs'] = [int(x) for x in kept]
    return out


class SemiInternal(CPUUDLPNO):
    """Diagnostic pair density that contains the beta amplitudes into the SOMOs.

    The solver builds its PNOs from amplitudes with two external indices. Here
    the same formula is traced over the full beta virtual space. With full_pq,
    pairs of two SOMOs keep their whole domain.
    """
    full_pq = False

    def _density(self, blocks, x, y):
        d = sum(.5*t @ t.T for t in blocks)
        return .5*d if x == y else d

    def _first_order(self, p):
        """First-order t(a, s) in the alpha-canonical domain of pair p."""
        x, y = self.pl.pairs[p]
        aux, paos = self.ribfs[p], self.pao[p]
        ix = np.ix_(paos, paos)
        s, metric = self.orb.S_pao[ix], self.J2c[np.ix_(aux, aux)]
        xa, ea = orthocanonicalize(s, self.Fa_pao[ix], self.opt['S_CUT'])
        xb, eb = orthocanonicalize(s, self.Fb_pao[ix], self.opt['S_CUT'])
        fa, fb, es = np.diag(self.Fa_lmo), np.diag(self.Fb_lmo), np.diag(self.Fb_ss)

        def k(i, j, c):
            left = self.qia[np.ix_(aux, [i], paos)][:, 0] @ c
            return left.T @ np.linalg.solve(metric, self.qij[np.ix_(aux, [j], self.somo_idx)][:, 0])
        dx, dy = not self.is_somo[x], not self.is_somo[y]
        out = []
        for i, j, use in ((x, y, dy), (y, x, dx)):
            if use:             # i alpha to a, j beta to s
                out.append(k(i, j, xa)/(fa[i]+fb[j]-ea[:, None]-es))
        if dx and dy and x != y:
            t = (k(x, y, xb)-k(y, x, xb))/(fb[x]+fb[y]-eb[:, None]-es)
            out.append(xa.T @ s @ xb @ t)
        return self._density(out, x, y)

    def _sc_pair(self, p, pno=None):
        if pno is None:
            return super()._sc_pair(p)
        return rebind(CPUUDLPNO._sc_pair, _natural_spectrum=lambda d, la: _natural_spectrum(
            d+self._first_order(p), la))(self, p, pno)

    def _iterated(self, p, n):
        """The same contribution from the LMP2 amplitudes, in the n old PNOs."""
        x, y = self.pl.pairs[p]
        paos, si = self.pao[p], self.so_index
        w = self.Xpno[p].T @ self.orb.S_pao[np.ix_(paos, paos)]
        wa, wb = w @ self.Xa[p], w @ self.Xb[p][:len(paos)]
        ws, na = self.Xb[p][len(paos):], self.nva(p)
        out = []
        for i, j, spin in ((x, y, 0), (y, x, 0), (x, y, 1)):
            t = self.T2.get((si.get((i, spin)), si.get((j, 1))))
            if t is not None and (spin == 0 or x != y):
                out.append((wb @ t[na:, na:] if spin else wa @ t[:na, na:]) @ ws.T)
        return self._density(out, x, y)

    def recompute_pnos(self):
        pairs = iter([p for p, (x, y) in enumerate(self.pl.pairs) if x <= y])
        rebind(CPUUDLPNO.recompute_pnos, _natural_spectrum=lambda d, la: _natural_spectrum(
            d+self._iterated(next(pairs), len(d)), la))(self)

    def _truncate(self, occ, *args):
        if self.full_pq and self._pq:
            return len(occ)
        return super()._truncate(occ, *args)

    def _pno_scale(self, x, y, opt):
        # called for each pair directly before its truncation
        self._pq = x != y and self.is_somo[x] and self.is_somo[y]
        return super()._pno_scale(x, y, opt)


class FullPQ(SemiInternal):
    full_pq = True


def mean_field(name):
    spin, xyz = SYSTEMS[name]
    mol = gto.M(atom=xyz, spin=spin, basis='def2-svp', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    if not mf.converged:
        raise RuntimeError(f'{name} UHF did not converge')
    return mf


def canonical(mf):
    """PySCF RI-UCCSD(T) of the QRO determinant in semicanonical orbitals."""
    mol = mf.mol
    c, _, _ = qro(mf)
    dm = np.stack([c[:, :n] @ c[:, :n].T for n in mol.nelec])
    vhf = mf.get_veff(mol, dm)
    fock = mf.get_hcore()+vhf
    ref = scf.UHF(mol)
    coeff, energy = np.stack([c, c]), np.zeros((2, mol.nao))
    for s, n in enumerate(mol.nelec):
        for sl in (slice(0, n), slice(n, None)):
            x = c[:, sl]
            energy[s, sl], u = np.linalg.eigh(x.T @ fock[s] @ x)
            coeff[s][:, sl] = x @ u
    ref.mo_coeff, ref.mo_energy = coeff, energy
    ref.mo_occ = np.array([np.arange(mol.nao) < n for n in mol.nelec], dtype=float)
    ref.e_tot, ref.converged = ref.energy_tot(dm=dm, vhf=vhf), True
    ref.get_veff = lambda *args, **kw: vhf
    b = df.incore.cholesky_eri(mol, auxbasis=AUX)
    ref._eri = b.T @ b
    solver = cc.UCCSD(ref)
    solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1e-11, 1e-8, 150
    solver.kernel()
    if not solver.converged:
        raise RuntimeError('canonical UCCSD did not converge')
    return dict(ref=ref.e_tot, ccsd=solver.e_corr, t=solver.ccsd_t())


def solve(job):
    """One calculation of this work. Returns the ledger of the correlation energy."""
    root, name, tag = job
    mf = mean_field(name)
    if tag == 'canonical':
        return name, tag, canonical(mf)
    opts, cls, c_lmo = {}, CPUUDLPNO, None
    triples = 't1' if tag in ('tight', 'semi') or tag.startswith('tno') else None
    if not tag.startswith('own'):
        # localized orbitals of the native run, core and valence separate
        nd, na = mf.mol.nelec[1], mf.mol.nelec[0]
        c, _, _ = qro(mf)
        blocks = [project(mf, root/f'{name}-tight', c[:, sl], sl)[0]
                  for sl in (slice(0, nd), slice(nd, na)) if sl.stop > sl.start]
        c_lmo = np.hstack(blocks)
    if tag in VARIANTS:
        opts.update(VARIANTS[tag][1])
        if 'T_CUT_PNO' in opts:
            opts['T_CUT_PNO_MP2'] = .01*opts['T_CUT_PNO']
    elif tag.startswith('nev'):
        opts.update(cc_convention='nev_doublet')
    elif tag.startswith('semi'):
        cls = FullPQ if tag.endswith('pq') else SemiInternal
        if 'pno' in tag:
            cut = float(tag.split('pno')[1].split('_')[0])
            opts.update(T_CUT_PNO=cut, T_CUT_PNO_MP2=.01*cut)
    elif tag == 'own_core1':
        opts.update(T_CUT_PNO_CORE_SCALE=1.)
    elif tag != 'own':
        raise ValueError(f'unknown variant {tag}')
    s = cls(mf, reference='qro', pno='tight', auxbasis=AUX, frozen_core=False, triples=triples,
            c_lmo=c_lmo, ensure_minimum=True, E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-8,
            MAXITER=150, **opts)
    s.kernel()
    ranks = [s.Xpno[p].shape[1] for p, (i, j) in enumerate(s.pl.pairs) if i <= j]
    out = dict(ref=s.e_ref, strong=s.e['lccsd'], ranks=ranks,
               **{k: s.e[k] for k in ('ccsd', 'weak', 'sc_lmp2', 'dipole', 'pno_trunc', 'lmp2')})
    if tag.startswith('nev'):
        out['ump2_pao'] = np.sum([v.pao for v in s.nev_pairs.values()], axis=0).tolist()
        out['ump2_pno'] = np.sum([v.pno for v in s.nev_pairs.values()], axis=0).tolist()
    if triples:
        out.update(t=s.e['t'], t0=s.e['t0'])
    return name, tag, {k: [float(x) for x in v] if isinstance(v, list) else float(v)
                       for k, v in out.items()}


OURS = ['canonical', 'own', 'own_core1', 'nev', 'semi', 'semi_pq', 'semi_pno1e-8', 'semi_pno1e-8_pq',
        *(t for t, (_, o) in VARIANTS.items() if o is not None and t not in ('iter', 'pno0', 'core0'))]


def _table(title, rows, columns):
    print('\n'+title)
    print(f'{"":14s}'+''.join(f'{c:>12s}' for c in columns))
    for name, row in rows:
        print(f'{name:14s}'+''.join(f'{"-":>12s}' if x is None else f'{x:12.2f}' for x in row))


def report(data):
    """Differences from the canonical RI limit of the same determinant in microhartree."""
    native_, ours = data['native'], data['ours']
    names = list(ours)

    def diff(source, name, tag, key='ccsd'):
        r = source[name].get(tag)
        return None if r is None or key not in r else 1e6*(r[key]-ours[name]['canonical'][key])

    def rows(source, tags, key='ccsd'):
        return [(t, [diff(source, n, t, key) for n in names]) for t in tags]
    _table('Reference energy, this work minus ORCA (1e-6 Eh)',
           [('E(0)', [1e6*(ours[n]['tight']['ref']-native_[n]['tight']['ref']) for n in names])], names)
    _table('CCSD of ORCA minus canonical RI-CCSD', rows(native_, [t for t in VARIANTS if t != 'fc']), names)
    _table('CCSD of this work minus canonical RI-CCSD', rows(ours, OURS[1:]), names)
    _table('(T) of ORCA minus canonical', rows(native_, [
        'tight', 'tno1e-8', 'tno1e-11', 'tno1e-14', 'iter', 'mkn0', 'ip0_pno1e-7', 'zero'], 't'), names)
    _table('(T) of this work minus canonical', rows(ours, [
        'tight', 'tno1e-8', 'tno1e-11', 'tno1e-14', 'semi'], 't'), names)
    parts = []
    for n in names:
        a, b = native_[n]['tight'], native_[n]['ip0_pno1e-7']
        if 'ump2_pao' in a:
            parts.append((n, [1e6*x for x in (a['strong']-b['strong'], a['weak']-b['weak'],
                                              a['ccsd']-b['ccsd'], a['viab_loss'])]))
    _table('ORCA, default minus complete DOMO-SOMO spaces', parts,
           ['strong CCSD', 'correction', 'sum', 'Viab loss'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--orca', nargs=2, type=Path)
    ap.add_argument('--compute', type=Path)
    ap.add_argument('--systems', nargs='+', default=list(SYSTEMS))
    ap.add_argument('--tags', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    data = json.loads(PATH.read_text()) if PATH.exists() else dict(native={}, ours={})
    jobs = []
    if args.orca:
        root, exe = args.orca
        section, function = 'native', native
        jobs = [(root, s, t, exe.resolve()) for s in args.systems
                for t in args.tags or [*VARIANTS, 'canonical']]
    elif args.compute:
        section, function = 'ours', solve
        jobs = [(args.compute, s, t) for s in args.systems for t in args.tags or OURS
                if t != 'nev' or SYSTEMS[s][0] == 1]
    if jobs:
        with ProcessPoolExecutor(args.workers, get_context('spawn')) as pool:
            for name, tag, r in pool.map(function, jobs):
                print(name, tag, json.dumps(r), flush=True)
                if r is not None:
                    data[section].setdefault(name, {})[tag] = r
        PATH.write_text(json.dumps(data, indent=1)+'\n')
    report(data)


if __name__ == '__main__':
    main()
