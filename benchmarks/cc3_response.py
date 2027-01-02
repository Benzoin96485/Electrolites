"""CC3 response: published and ORCA controls, model comparison, timings.

    python -m benchmarks.cc3_response --quest water [--basis aug-cc-pvtz] [--gpu]
    python -m benchmarks.cc3_response --models
    python -m benchmarks.cc3_response --relaxed
    python -m benchmarks.cc3_response --residues [--gpu]
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import fci, gto, scf

from electrolites.cc3_response import CC3

DATA = Path(__file__).with_name('data') / 'cc3_response.json'
EV = 27.211386245988


def molecule(name, basis):
    record = json.loads(DATA.read_text())['quest'][name]
    return gto.M(atom=record['geometry'], spin=record['spin'], basis=basis, verbose=0,
                 max_memory=40000)


def reference(mol, **kw):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, **kw)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def quest(name, basis, device):
    """Excitation energies (eV) and length-gauge strengths next to the archive."""
    record = json.loads(DATA.read_text())['quest'][name]
    mf = reference(molecule(name, basis))
    start = perf_counter()
    cc = CC3(mf, frozen=record['frozen'], device=device)
    print(f'{name} {basis} E = {cc.e_tot:.10f}  ground {perf_counter()-start:.1f} s',
          cc.estimate, flush=True)
    for kind in (k for k in ('singlets', 'triplets', 'states') if k in record):
        start = perf_counter()
        s = getattr(cc, kind)(record[kind])
        print(f'{kind} {perf_counter()-start:.1f} s, published {record["energy_ev"][basis][kind]}')
        for k, (e, m, x) in enumerate(zip(s['energy'], s['multiplicity'], s['single_weight'])):
            f = f'{s["oscillator_strength"][k]:.5f}' if kind != 'triplets' else ''
            print(f'  {e*EV:9.4f} eV  x{m}  singles {x:.3f}  {f}', flush=True)
    print('published f', record.get('strength', {}).get(basis))
    start = perf_counter()
    a = cc.polarizability([0., .0656])
    for w, x in zip(a['frequency'], a['alpha']):
        print(f'alpha({w}) ', x.diagonal(), x.trace()/3)
    print(f'polarizability {perf_counter()-start:.1f} s')


def models():
    """CCSD, CC3, CCSDT and full CI for H6 and NH2, STO-3G."""
    from benchmarks.projected_response import solve, system
    from electrolites.projected_response import Response
    for name in ('h6', 'nh2'):
        mf, nf = system(name)
        full = Response(solve(mf, nf, 'ccsdt'))
        rows = {}
        for m in ('ccsd', 'cc3'):
            c = CC3(mf, m, frozen=nf)
            s = c.singlets(4) if c.restricted else c.states(4)
            rows[m] = (s['energy']*EV, s['oscillator_strength'],
                       c.polarizability()['alpha'].diagonal())
        j = np.linalg.eigvals(full.j)
        rows['ccsdt'] = (np.sort(j[abs(j.imag) < 1e-8].real)[:12]*EV, None,
                         full.polarizability()['alpha'].diagonal())
        cas = fci.direct_uhf if mf.mo_coeff[0].ndim == 2 else fci.direct_spin0
        rows['fci'] = (_fci(mf, nf, cas), None, None)
        print(name)
        for m, x in rows.items():
            print(f'  {m:6}', *(None if y is None else np.round(y, 4) for y in x))


def _fci(mf, nf, solver):
    from pyscf import mcscf
    n = mf.mol.nao-nf
    cls = mcscf.UCASCI if mf.mo_coeff[0].ndim == 2 else mcscf.CASCI
    mc = cls(mf, n, mf.mol.nelectron-2*nf)
    if mf.mo_coeff[0].ndim == 2:
        mc.ncore = (nf, nf)
    mc.verbose, mc.fcisolver.nroots, mc.fcisolver.conv_tol = 0, 13, 1e-10
    e = np.sort(mc.kernel()[0])
    return (e[1:]-e[0])*EV


def residues(device):
    """Residues from two distances to the first poles of water/cc-pVDZ."""
    cc = CC3(reference(molecule('water', 'cc-pvdz')), frozen=1, device=device, tol=1e-9)
    s = cc.singlets(3, tol=1e-9)
    for w, r in zip(s['energy'], s['residue']):
        out = []
        for d in (1e-3, 2e-3):
            a = cc.polarizability([w-d, w+d])['alpha']
            out.append(.5*d*(a[0]-a[1]))
        print(w, *(abs(x-r).max() for x in (*out, (4*out[0]-out[1])/3)))


def relaxed():
    """Curvature of CC3 energies with orbitals relaxed in the field, and ORCA."""
    from electrolites.cc_triples import IterativeCC
    orca = json.loads(DATA.read_text())['orca_water_ccpvdz']
    mol = molecule('water', 'cc-pvdz')
    ao, h = mol.intor('int1e_r'), mol.intor('int1e_kin')+mol.intor('int1e_nuc')

    def energy(field):
        mf = scf.RHF(mol)
        mf.get_hcore = lambda *args: h+np.einsum('x,xij->ij', field, ao)
        mf.max_cycle, mf.diis_space = 100, 12
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
        c = IterativeCC(mf, 'cc3')
        c.conv_tol, c.conv_tol_normt = 1e-13, 1e-10
        return c.run().e_tot
    e0 = energy(np.zeros(3))
    print('energy', e0, 'ORCA', orca['energy'])
    for k in range(3):
        a = []
        for step in (.005, .01):
            v = step*np.eye(3)[k]
            a.append((2*e0-energy(v)-energy(-v))/step**2)
        print('xyz'[k], *a, 'extrapolated', (4*a[0]-a[1])/3, 'ORCA', orca['alpha'][k])
    for m in ('ccsd', 'cc3'):
        c = CC3(reference(mol), m)
        print(m, 'fixed orbitals', c.polarizability()['alpha'].diagonal(),
              'ORCA CCSD', orca['ccsd_unrelaxed_alpha'] if m == 'ccsd' else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quest')
    p.add_argument('--basis', default='aug-cc-pvdz')
    p.add_argument('--gpu', action='store_true')
    for flag in ('models', 'residues', 'relaxed'):
        p.add_argument('--'+flag, action='store_true')
    a = p.parse_args()
    dev = 'gpu' if a.gpu else 'cpu'
    if a.quest:
        quest(a.quest, a.basis, dev)
    if a.models:
        models()
    if a.residues:
        residues(dev)
    if a.relaxed:
        relaxed()
