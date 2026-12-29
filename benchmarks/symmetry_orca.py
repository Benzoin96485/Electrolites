"""Point-group symmetry against ORCA 7.0.0 with UseSym.

Run without arguments on the CPU or with --gpu for the GPU4PySCF route.
--petite runs the five SCF cases and compares each cached J/K with PySCF.
--extract DIR prints the reference JSON from ORCA runs in DIR/<case>/calc.out.
The inputs are described in docs/M4_SYMMETRY.md.
"""
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites import symmetry
from electrolites._population import array_module, host

DATA = Path(__file__).with_name('data') / 'symmetry_orca7.json'
H2CO = 'C 0 0 -.6027; O 0 0 .6023; H .9432 0 -1.1897; H -.9432 0 -1.1897'
C2H4 = ('C .6695 0 0; C -.6695 0 0; H 1.2321 .9289 0; H 1.2321 -.9289 0; '
        'H -1.2321 .9289 0; H -1.2321 -.9289 0')
CH4 = ('C .0005 -.0003 .0002; H .6303 .6295 .6299; H -.6308 -.6296 .6301; '
       'H .6296 -.6304 -.6307; H -.6299 .6303 -.6294')
C2H6 = ('C -.002822 -.005082 -.001782; C -.723141 -1.252323 -.511551; '
        'H .017157 .029421 1.100049; H 1.042121 .030085 -.350586; '
        'H -.495109 .917401 -.350838; H -.743120 -1.286826 -1.613382; '
        'H -.230855 -2.174806 -.162495; H -1.768085 -1.287489 -.162747')
# geometry, charge, spin, threshold in bohr
SCF = dict(h2co=(H2CO, 0, 0, 1e-4), c2h4=(C2H4, 0, 0, 1e-4),
           h2o=('O 0 0 0; H .757 0 .587; H -.757 0 .587', 1, 1, 1e-4),
           ch4n=(CH4, 0, 0, 1e-2), c2h6=(C2H6, 0, 0, 1e-2))
# geometry, (norb, nelec), blocks in ORCA order and block-averaged weights
CAS = dict(cas_c2h4=(C2H4, (2, 2), [(3, 'B3u', 1), (1, 'Ag', 1), (1, 'B3u', 1)], [1 / 3] * 3),
           cas_h2co=(H2CO, (3, 4), [(3, 'A1', 1), (3, 'A2', 1), (1, 'A2', 1), (1, 'A1', 2)],
                     [.25, .25, .25, .125, .125]))


def extract(root):
    out = {}
    for name in (*SCF, *CAS):
        log = (Path(root) / name / 'calc.out').read_text()
        assert 'ORCA TERMINATED NORMALLY' in log
        d = dict(energy=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[-1]),
                 point_group=re.findall(r'Point group\s+\.+\s+(\S+)', log)[0])
        if name in SCF:
            xyz = re.search(r'z; au\)\n(.*?)\n\s*\n', log, re.S).group(1)
            d['coords'] = [[float(v) for v in row.split()[2:]] for row in xyz.splitlines()]
            table = log[log.rindex('ORBITAL ENERGIES\n'):]      # occupied only below
            rows = re.findall(r'^ *\d+ +([\d.]+) +(-?[\d.]+) +-?[\d.]+ +(\d+-\w+) *$', table, re.M)
            d['orbitals'] = [[float(a), float(b), c] for a, b, c in rows if float(a)]
        else:
            d['roots'] = [float(e) for e in re.findall(r'^STATE +\d+ MULT +\d+: E= +(\S+)',
                                                            log[log.rindex('CASSCF RESULTS'):], re.M)]
        out[name] = d
    return out


def distance_error(x, y):
    """Largest difference of interatomic distances, independent of the frame."""
    def d(c):
        return np.linalg.norm(c[:, None] - c, axis=2)
    return abs(d(np.asarray(x)) - d(np.asarray(y))).max()


def run_scf(name, gpu, *, petite=False):
    geo, charge, spin, threshold = SCF[name]
    mol = gto.M(atom=geo, basis='cc-pvdz', charge=charge, spin=spin, verbose=0)
    r = symmetry.symmetrize(mol, threshold)
    if gpu:
        from gpu4pyscf import scf as mod
        cls = mod.UHF if spin else mod.RHF
    else:
        cls = scf.uhf.UHF if spin else scf.hf.RHF
    mf = symmetry.adapt(cls(r.mol), petite=petite)
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{name} SCF')
    return r, mf


def run_cas(name, gpu):
    geo, space, blocks, weights = CAS[name]
    r = symmetry.symmetrize(gto.M(atom=geo, basis='cc-pvdz', verbose=0))
    if gpu:
        from gpu4pyscf import scf as mod
        from electrolites import casscf_gpu
        mf = symmetry.adapt(mod.RHF(r.mol))
        mf.conv_tol = 1e-11
        mf.kernel()
        mc = casscf_gpu.CASSCF(mf, *space, density_fit=False)
    else:
        mf = scf.RHF(r.mol).run(conv_tol=1e-11)
        mc = mcscf.CASSCF(mf, *space)
    mc = symmetry.set_roots(mc, blocks, weights)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-11, 1e-6, 150
    mc.verbose = 0
    mc.kernel()
    if not mc.converged:
        raise RuntimeError(f'{name} CASSCF')
    return mc


def check_petite(mf):
    """Cached J/K cost including the symmetry sum, after the initial build."""
    p = mf.petite_list
    dm = mf.make_rdm1()
    xp = array_module(dm)
    jd, kd = scf.hf.get_jk(mf.mol, host(dm))
    elapsed = []
    for step in range(4):
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        start = perf_counter()
        j, k = p.get_jk(dm)
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        elapsed.append(perf_counter() - start)
    err = max(abs(host(j)-jd).max(), abs(host(k)-kd).max())
    print(f'  {len(p.quartets)}/{p.nquartets} shell quartets, {p.nvalues} AO values, '
          f'{p.cache_bytes/1e6:.2f} MB, cached J/K {np.median(elapsed[1:])*1e3:.2f} ms, '
          f'max|dJK|={err:.2e}')
    assert p.multiplicity.sum() == p.nquartets
    assert err < 2.e-10


def main(gpu, *, petite=False):
    ref = json.loads(DATA.read_text())
    for name in SCF:
        r, mf = run_scf(name, gpu, petite=petite)
        d = ref[name]
        occ = [(t[1], t[3]) for t in mf.orbital_table() if t[2] > 0]
        orca = [(c, e) for _, e, c in d['orbitals']]
        # Compare by label. The order inside a degenerate shell is arbitrary.
        occ, orca = sorted(occ), sorted(orca)
        same = [a[0] for a in occ] == [b[0] for b in orca]
        de = max(abs(a[1] - b[1]) for a, b in zip(occ, orca, strict=True))
        print(f'{name:9s} {r.point_group:4s} {d["point_group"]:4s} '
              f'dE={mf.e_tot - d["energy"]:+.1e} Eh  occupied labels equal={same} '
              f'max|de|={de:.1e}  distances={distance_error(r.mol.atom_coords(), d["coords"]):.1e} bohr')
        if petite:
            assert r.point_group == d['point_group'] and same
            assert abs(mf.e_tot - d['energy']) < 2.e-9 and de < 2.e-6
            check_petite(mf)
    if petite:
        return
    for name in CAS:
        mc = run_cas(name, gpu)
        d = ref[name]
        labels = [f'{round(t["multiplicity"])}-{t["irrep"]}' for t in symmetry.ci_labels(mc)]
        err = np.array(mc.e_states) - d['roots']
        print(f'{name:9s} dE(SA)={mc.e_tot - d["energy"]:+.1e} Eh  '
              f'max|dE(root)|={abs(err).max():.1e}  {labels}')


if __name__ == '__main__':
    if '--extract' in sys.argv:
        print(json.dumps(dict(program='ORCA 7.0.0', **extract(sys.argv[-1])), indent=1))
    else:
        main('--gpu' in sys.argv, petite='--petite' in sys.argv)
