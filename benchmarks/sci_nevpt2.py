"""NEVPT2 on selected-CI references (docs/M4_SCI_NEVPT2.md).

    python benchmarks/sci_nevpt2.py orca            # stored ORCA 7.0.0 energies
    python benchmarks/sci_nevpt2.py inputs DIR      # write the ORCA inputs
    python benchmarks/sci_nevpt2.py acene 3 1e-3 1e-6 [gpu] [reduced]
    python benchmarks/sci_nevpt2.py exact 3         # complete active space, GPU

The ORCA jobs are single points at the canonical RHF orbitals (``hf.gbw``)
without orbital optimization, with TVar = 1e-3 TGen and no density truncation.
"""
import json
import pathlib
import sys
import time

import numpy as np

from pyscf import gto, mcscf, scf

from electrolites.caspt2_gpu import ORCA_NAMES
from electrolites.sci_nevpt2 import SCINEVPT2
from electrolites.selected_ci import Dets, SelectedCI

DATA = pathlib.Path(__file__).parent/'data'/'sci_nevpt2_orca7.json'
GEOMETRY = {'h2o': 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587',
            'h2co': 'O 0 0 1.205; C 0 0 0; H 0 .9429 -.5876; H 0 -.9429 -.5876'}


def _case(name):
    """(molecule, electrons, orbitals, multiplicity, tgen, rank, method) of a job."""
    x = name.split('_')
    if x[0] == 'h2o':
        t, method = x[1], x[-1]
        ne, no, mult = 8, 8, 1
    else:
        ne, no, mult = (int(k) for k in x[1:4])
        t, method = x[4], 'FIC'
    return x[0], ne, no, mult, 0. if t == 'cas' else float(t), method


def configurations(data, ms):
    """The determinants of ORCA's configurations, with 2 M_S = ms."""
    a, b = [], []
    for occ in data['printed']+[data['missing']]:
        d = sum(1 << i for i, o in enumerate(occ) if o == '2')
        s = [i for i, o in enumerate(occ) if o == '1']
        up = sum(1 << i for i in s[:(len(s)+ms)//2])
        a.append(d | up)
        b.append(d | (sum(1 << i for i in s) ^ up))
    return Dets(a, b).spin_complete()


def _report(label, mc, data, method):
    pt = SCINEVPT2(mc)
    pt.verbose = 0
    pt.kernel()
    e, cls = (pt.e_corr, pt.e_class) if method == 'FIC' else (pt.e_corr_sc, pt.e_class_sc)
    worst = max(cls, key=lambda k: abs(cls[k]-data['classes'][ORCA_NAMES[k]]))
    print(f"{label:34s} cfg {len(mc.ci.dets.configurations()[1]):5d}/{data.get('ncfg', 0):5d} "
          f"dE0 {pt.e_ref-data['e0']:9.1e} dE2 {e-data['e2']:9.1e} "
          f"dE {pt.e_ref+e-data['e0']-data['e2']:9.1e} worst {ORCA_NAMES[worst]} "
          f"{cls[worst]-data['classes'][ORCA_NAMES[worst]]:.1e}", flush=True)


def orca(largest=10):
    data, mf = json.loads(DATA.read_text()), {}
    for k, atom in GEOMETRY.items():
        mf[k] = scf.RHF(gto.M(atom=atom, basis='6-31g', verbose=0)).run(conv_tol=1e-13)
    for name, ref in data.items():
        mol, ne, no, mult, t, method = _case(name)
        if no > int(largest):
            continue
        ms = mult-1
        spin = dict(ss=.25*ms*(ms+2))
        mc = mcscf.CASCI(mf[mol], no, ((ne+ms)//2, (ne-ms)//2))
        for own in (True, False):
            if own:
                mc.fcisolver = SelectedCI(mc.mol, tgen=t, tvar=1e-3*t, **spin)
            elif 'printed' in ref:
                mc.fcisolver = SelectedCI(mc.mol, fixed=configurations(ref, ms), **spin)
            else:
                continue
            mc.fcisolver.conv_tol = 1e-13
            mc.kernel()
            _report(name if own else '  in the space of ORCA', mc, ref, method)


def deck(name, atom=None):
    mol, ne, no, mult, t, method = _case(name)
    full = t > 0 and '_false_' not in name
    ci = '' if t == 0 else (f' CIStep ICE\n ci TGen {t:g} TVar {1e-3*t:g} ETol 1e-10 '
                            'RTol 1e-10 TPrint 0 end\n')
    xyz = '\n'.join(x.strip() for x in (atom or GEOMETRY[mol]).split(';'))
    return (
        '! 6-31G NoIter MORead VeryTightSCF NoFrozenCore\n%moinp "hf.gbw"\n'
        f'%casscf\n nel {ne}\n norb {no}\n mult {mult}\n nroots 1\n ActOrbs Unchanged\n{ci}'
        f' PTMethod {method}_NEVPT2\n PTSettings\n  CASCI_Approx {str(full).lower()}\n'
        f'  D4TPre 0.0\n  D3TPre 0.0\n  D4Step {"fly" if full else "efficient"}\n end\nend\n'
        f'* xyz 0 {mult}\n{xyz}\n*\n')


def inputs(path):
    root = pathlib.Path(path)
    for name in json.loads(DATA.read_text()):
        (root/name).mkdir(parents=True, exist_ok=True)
        (root/name/'calc.inp').write_text(deck(name))


def _acene(rings):
    """The pi space of an idealized acene in cc-pVDZ (density fitting)."""
    from selected_ci import _acene as geometry
    mol = gto.M(atom=geometry(rings), basis='cc-pvdz', verbose=0, max_memory=200000)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
    s, c, m = mf.get_ovlp(), mf.mo_coeff, 4*rings+2
    odd = np.array([-1. if x[3] in ('z', 'xz', 'yz') else 1. for x in mol.ao_labels(fmt=None)])
    pi = np.flatnonzero(np.einsum('pi,p,pq,qi->i', c, odd, s, c) < 0)
    nocc = mol.nelectron//2
    act = np.append(pi[pi < nocc], pi[pi >= nocc])[:m]
    rest = np.setdiff1d(np.arange(c.shape[1]), act)
    ncore = nocc-m//2
    mc = mcscf.CASCI(mf, m, m)
    mc.mo_coeff = c[:, np.concatenate((rest[:ncore], act, rest[ncore:]))]
    return mc, m


def acene(rings, tgen, tvar, *flags):
    mc, m = _acene(int(rings))
    mc.fcisolver = SelectedCI(mc.mol, tgen=float(tgen), tvar=float(tvar), ss=0)
    mc.kernel()
    for rank in ('full', 'reduced') if 'reduced' in flags else ('full',):
        t = time.time()
        pt = SCINEVPT2(mc, rank=rank, gpu='gpu' in flags, nfrozen=m)     # m carbon atoms
        pt.verbose = 0
        pt.kernel()
        print(f'CAS({m},{m}) {rank} E {mc.e_tot:.6f} FIC {pt.e_tot:.6f} SC {pt.e_tot_sc:.6f} '
              f'determinants {pt.ndet} of {pt.n_interacting} interacting, {time.time()-t:.0f} s')
        print('  classes', {ORCA_NAMES[k]: round(v, 6) for k, v in pt.e_class.items()},
              'lowest', {ORCA_NAMES[k]: round(v, 3) for k, v in pt.lowest.items()}, flush=True)


def exact(rings):
    from electrolites import fci_gpu, fic_nevpt2_gpu
    mc, m = _acene(int(rings))
    mc.fcisolver = fci_gpu.FCISolver(mc.mol)
    mc.kernel()
    pt = fic_nevpt2_gpu.FICNEVPT2(mc, nfrozen=m)
    pt.verbose = 0
    pt.kernel()
    print(f'CAS({m},{m}) exact E {mc.e_tot:.6f} FIC {pt.e_tot:.6f} SC {pt.e_tot_sc:.6f}')


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
