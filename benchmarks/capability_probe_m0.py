"""M0 capability probe: which electronic-structure entry points of the
Electrolites stack (``patch_all()`` + ``enable_all()`` on GPU4PySCF) run on
the GPU, which hand the object to PySCF on the CPU, and which raise.

Roadmap M0 / first-queue item 1 (`docs/Electrolites_Next_Development_Plan.md`).
Every probe goes through a public entry point on a small molecule, so a row
says what a user reaches, not what a module could do in principle.  A row is

* ``gpu``    -- ran, and no GPU4PySCF/Electrolites object called ``to_cpu()``;
* ``cpu``    -- ran, but through ``to_cpu()`` (the classes that call it are
                listed), i.e. the GPU stack delegated the work to PySCF;
* ``raises`` -- the exception type and the start of its message.

It does not check numbers: correctness is each feature's own test.  Energy,
gradient, Hessian and property support are separate rows.

    python benchmarks/capability_probe_m0.py [--json out.json] [--md out.md]
"""
import argparse
import inspect
import json
import sys
import time
import traceback
import warnings

import electrolites
electrolites.patch_all()
electrolites.enable_all(strict=False)

import numpy as np                                             # noqa: E402
import cupy as cp                                              # noqa: E402
from pyscf import gto                                          # noqa: E402
from gpu4pyscf import scf, dft                                 # noqa: E402

# ---------------------------------------------------------- to_cpu recorder
CALLS = []


def _wrap_to_cpu():
    """Wrap every ``to_cpu`` defined on a GPU4PySCF / Electrolites class so a
    probe can tell that it delegated to PySCF."""
    seen = set()
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(('gpu4pyscf', 'electrolites')):
            continue
        for cls in list(vars(mod).values()):
            if not inspect.isclass(cls) or id(cls) in seen:
                continue
            seen.add(id(cls))
            fn = cls.__dict__.get('to_cpu')
            if fn is None or not callable(fn) or getattr(fn, '_probe', 0):
                continue

            def wrapped(self, *a, _fn=fn, **k):
                CALLS.append(type(self).__name__)
                return _fn(self, *a, **k)
            wrapped._probe = 1
            setattr(cls, 'to_cpu', wrapped)


ROWS = []


def probe(area, label, fn):
    """Run ``fn`` and record gpu / cpu / raises."""
    del CALLS[:]
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            fn()
            cpu = sorted(set(CALLS))
            fb = [str(x.message) for x in w if 'cpu_fallback' in str(x.message)]
            status = 'cpu' if (cpu or fb) else 'gpu'
            detail = ', '.join(cpu) if cpu else (fb[0][:90] if fb else '')
        except Exception as exc:                      # noqa: BLE001
            status = 'raises'
            msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ''
            detail = f'{type(exc).__name__}: {msg[:110]}'
            if '--trace' in sys.argv:
                traceback.print_exc()
    dt = time.perf_counter() - t0
    ROWS.append(dict(area=area, label=label, status=status, detail=detail,
                     seconds=round(dt, 2)))
    print(f'  {status:6s} {area:10s} {label:46s} {dt:6.1f}s  {detail}',
          flush=True)
    cp.get_default_memory_pool().free_all_blocks()


# --------------------------------------------------------------- molecules
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
OH = 'O 0 0 0; H 0 0 0.97'


def m_closed(basis='def2-svp', **kw):
    return gto.M(atom=WATER, basis=basis, verbose=0, **kw)


def m_open(basis='def2-svp', **kw):
    return gto.M(atom=OH, basis=basis, spin=1, verbose=0, **kw)


def build(ref, fit='direct', solv='gas', xc='b3lyp'):
    closed = ref in ('RHF', 'RKS')
    mol = m_closed() if closed else m_open()
    mf = {'RHF': lambda: scf.RHF(mol), 'UHF': lambda: scf.UHF(mol),
          'ROHF': lambda: scf.ROHF(mol),
          'RKS': lambda: dft.RKS(mol, xc=xc), 'UKS': lambda: dft.UKS(mol, xc=xc),
          'ROKS': lambda: dft.ROKS(mol, xc=xc)}[ref]()
    if fit == 'DF':
        mf = mf.density_fit()
    if solv == 'PCM':
        mf = mf.PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.eps = 78.3553
    mf.conv_tol = 1e-10
    return mf


def _el(name):
    """electrolites.<name>, imported inside the probe (ImportError ->
    'raises' row when the module does not exist yet)."""
    import importlib
    return importlib.import_module('electrolites.' + name)


# ------------------------------------------------------------------ probes
def scf_matrix():
    for ref in ('RHF', 'UHF', 'ROHF', 'RKS', 'UKS', 'ROKS'):
        for fit in ('direct', 'DF'):
            for solv in ('gas', 'PCM'):
                tag = f'{ref}/{fit}/{solv}'
                box = {}

                def energy():
                    box['mf'] = build(ref, fit, solv).run()
                    assert box['mf'].converged
                probe('scf', f'{tag} energy', energy)
                if 'mf' not in box:
                    continue
                probe('scf', f'{tag} gradient',
                      lambda: box['mf'].nuc_grad_method().kernel())
                probe('scf', f'{tag} Hessian',
                      lambda: box['mf'].Hessian().kernel())


def functional_matrix():
    from gpu4pyscf.properties import polarizability, shielding
    from electrolites import polar_gpu
    from electrolites.nmr_uks import NMR
    for xc, kind in (('pbe', 'GGA'), ('b3lyp', 'hybrid'), ('tpss', 'mGGA'),
                     ('r2scan', 'mGGA'), ('wb97x', 'RSH'),
                     ('wb97m-v', 'RSH+VV10')):
        for ref in ('RKS', 'UKS'):
            tag = f'{ref} {xc} ({kind})'
            box = {}

            def energy():
                box['mf'] = build(ref, xc=xc).run()
            probe('xc', f'{tag} energy', energy)
            if 'mf' not in box:
                continue
            mf = box['mf']
            probe('xc', f'{tag} gradient',
                  lambda: mf.nuc_grad_method().kernel())
            probe('xc', f'{tag} Hessian', lambda: mf.Hessian().kernel())

            def tda_grad():
                td = mf.TDA().set(nstates=3)
                td.kernel()
                td.nuc_grad_method().kernel(state=1)
            probe('xc', f'{tag} TDA gradient', tda_grad)
            if ref == 'RKS':
                probe('xc', f'{tag} polarizability (G)',
                      lambda: polarizability.eval_polarizability(mf))
                probe('xc', f'{tag} NMR shielding (G)',
                      lambda: shielding.eval_shielding(mf))
            else:
                probe('xc', f'{tag} polarizability (E)',
                      lambda: polar_gpu.polarizability(mf))
                probe('xc', f'{tag} NMR shielding (E)',
                      lambda: NMR(mf).kernel())


def excited_states():
    rks = build('RKS').run()
    uks = build('UKS').run()
    roks = build('ROKS').run()
    for name, mf in (('RKS', rks), ('UKS', uks), ('ROKS', roks)):
        probe('td', f'{name} TDA energy',
              lambda: mf.TDA().set(nstates=3).kernel())
        probe('td', f'{name} TDDFT energy',
              lambda: mf.TDDFT().set(nstates=3).kernel())

    def triplet_grad():
        td = rks.TDA().set(nstates=3, singlet=False)
        td.kernel()
        td.nuc_grad_method().kernel(state=1)
    probe('td', 'RKS triplet TDA energy',
          lambda: rks.TDA().set(nstates=3, singlet=False).kernel())
    probe('td', 'RKS triplet TDA gradient', triplet_grad)

    def nac():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        nobj = td.nac_method()
        nobj.states = (0, 1)
        nobj.kernel()
    probe('td', 'RKS TDA NAC ground-excited', nac)

    def nac_ee():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        nobj = td.nac_method()
        nobj.states = (1, 2)
        nobj.kernel()
    probe('td', 'RKS TDA NAC excited-excited', nac_ee)

    def sf():
        from gpu4pyscf.tdscf.uks import SpinFlipTDA
        td = SpinFlipTDA(uks)
        td.extype = 1
        td.collinear = 'mcol'
        td.nstates = 3
        td.kernel()
    probe('td', 'UKS spin-flip TDA energy (mcol)', sf)

    def nto():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        td.get_nto(state=1, verbose=0)
    probe('analysis', 'RKS TDA get_nto', nto)

    def nto_u():
        td = uks.TDA().set(nstates=3)
        td.kernel()
        td.get_nto(state=1, verbose=0)
    probe('analysis', 'UKS TDA get_nto', nto_u)

    def nto_dev(mf, kind):
        from electrolites import nto_gpu
        td = getattr(mf, kind)().set(nstates=3)
        td.kernel()
        nto_gpu.get_nto(td, 1, verbose=0)
        nto_gpu.transition_dm(td, 1)
    probe('analysis', 'RKS TDDFT nto_gpu.get_nto + transition_dm (E)',
          lambda: nto_dev(rks, 'TDDFT'))
    probe('analysis', 'UKS TDDFT nto_gpu.get_nto + transition_dm (E)',
          lambda: nto_dev(uks, 'TDDFT'))

    def td_analyze():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        td.analyze(verbose=0)
    probe('analysis', 'RKS TDA analyze', td_analyze)

    def ecd():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        td.transition_magnetic_dipole()
    probe('td', 'RKS TDA transition magnetic dipole', ecd)

    def adc_props():
        from electrolites import adc_gpu
        hf = build('RHF').run()
        a = adc_gpu.RADC(hf)
        a.method_type = 'ee'
        a.compute_properties = True
        a.kernel(nroots=2)
    probe('td', 'RHF ADC(2) EE with properties', adc_props)

    def adc_ip_props():
        from electrolites import adc_gpu
        hf = build('RHF').run()
        adc_gpu.RADC(hf, method_type='ip', compute_properties=True).kernel(2)
    probe('td', 'RHF ADC(2) IP with spectroscopic factors', adc_ip_props)

    def ecd_r():
        td = rks.TDA().set(nstates=3)
        td.kernel()
        _el('ecd').rotatory_strengths(td, verbose=0)
    probe('td', 'RKS TDA ECD rotatory strengths (ecd, E)', ecd_r)

    def dscf():
        uks = build('UKS').run()
        _el('delta_scf').excite(uks, [('a', 'HOMO', 'LUMO')], verbose=0)
    probe('td', 'UKS ΔSCF IMOM HOMO->LUMO (delta_scf, E)', dscf)


def properties():
    from gpu4pyscf.properties import ir, raman
    from electrolites import polar_gpu, ir_uks, raman_uks
    from electrolites.ssc_gpu import SSC
    rks = build('RKS').run()
    uks = build('UKS').run()
    rhf = build('RHF').run()
    uhf = build('UHF').run()
    probe('prop', 'RKS mulliken_pop', lambda: rks.mulliken_pop(verbose=0))
    probe('prop', 'UKS mulliken_pop', lambda: uks.mulliken_pop(verbose=0))
    probe('analysis', 'RKS analyze', lambda: rks.analyze(verbose=0))
    probe('analysis', 'UKS analyze', lambda: uks.analyze(verbose=0))
    probe('prop', 'UKS mulliken_spin_pop', lambda: uks.mulliken_spin_pop(
        verbose=0))
    probe('prop', 'RKS mulliken_meta (pop)', lambda: rks.pop(verbose=0))
    probe('prop', 'UKS Löwdin + Mayer (population.analyze, E)',
          lambda: _el("population").analyze(uks, verbose=0))
    probe('prop', 'RKS FOD (fod.fod, E)',
          lambda: _el("fod").fod(build("RKS", xc="tpss"), verbose=0))
    probe('prop', 'RKS dip_moment', lambda: rks.dip_moment(verbose=0))
    probe('prop', 'UKS dip_moment', lambda: uks.dip_moment(verbose=0))
    probe('prop', 'UKS spin_square', lambda: uks.spin_square())
    probe('prop', 'RKS hyperpolarizability (E)',
          lambda: polar_gpu.hyperpolarizability(rks))
    probe('prop', 'UKS hyperpolarizability (E)',
          lambda: polar_gpu.hyperpolarizability(uks))
    probe('prop', 'RKS IR (G)',
          lambda: ir.eval_ir_freq_intensity(rks, rks.Hessian()))
    probe('prop', 'UKS IR (E)',
          lambda: ir_uks.eval_ir_freq_intensity(uks, uks.Hessian()))
    probe('prop', 'RKS Raman (G)',
          lambda: raman.eval_raman_intensity(rks))
    probe('prop', 'UKS Raman (E)',
          lambda: raman_uks.eval_raman_intensity(uks))
    probe('prop', 'RKS spin-spin coupling (E)', lambda: SSC(rks).kernel())
    probe('prop', 'RHF stability (E)', lambda: rhf.stability())
    probe('prop', 'UHF stability (E)', lambda: uhf.stability())
    probe('prop', 'UKS EFG (efg_hfc.efg, E)',
          lambda: _el('efg_hfc').efg(uks, verbose=0))
    probe('prop', 'UKS FC+SD hyperfine (efg_hfc.hfc, E)',
          lambda: _el('efg_hfc').hfc(uks, verbose=0))

    def bs():
        from pyscf import gto
        from gpu4pyscf import scf
        mol = gto.M(atom='H 0 0 -1.625; He 0 0 0; H 0 0 1.625', spin=2,
                    basis='def2-svp', verbose=0)
        _el('broken_symmetry').broken_symmetry(scf.UHF(mol), [2], verbose=0)
    probe('prop', 'UHF broken-symmetry J (E)', bs)
    probe('analysis', 'UKS UNO / UCO / QRO (active_space, E)',
          lambda: (_el('active_space').uno(uks), _el('active_space').uco(uks),
                   _el('active_space').qro(uks)))
    probe('analysis', 'UKS AVAS on QROs (active_space.avas, E)',
          lambda: _el('active_space').avas(uks, ['O 2p'], verbose=0))
    for what in ('g-tensor', 'ZFS', 'magnetizability'):
        attr = {'g-tensor': 'GTensor', 'ZFS': 'ZFS',
                'magnetizability': 'Magnetizability'}[what]

        def look(attr=attr):
            fn = getattr(uks, attr, None)
            if fn is None:
                raise AttributeError(f'no {attr} on the GPU UKS object')
            fn().kernel()
        probe('prop', f'UKS {what}', look)


def hamiltonians():
    def finite_nucleus():
        mol = m_closed(nucmod={'O': 'G'})
        dft.RKS(mol, xc='b3lyp').run()
    probe('ham', 'finite nucleus (Gaussian, O) energy', finite_nucleus)

    def x2c(fn):
        mol = gto.M(atom='Br 0 0 0; H 0 0 1.41', basis='cc-pvdz-dk', verbose=0)
        mf = dft.RKS(mol, xc='pbe').x2c1e()
        mf.run()
        if fn == 'grad':
            from electrolites import x2c_grad
            x2c_grad.Gradients(mf).kernel()
    probe('ham', 'sfX2C1e RKS energy', lambda: x2c('e'))
    probe('ham', 'sfX2C1e RKS gradient (E)', lambda: x2c('grad'))

    def ecp(fn):
        mol = gto.M(atom='I 0 0 0; H 0 0 1.61', basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc='pbe').run()
        if fn == 'grad':
            mf.nuc_grad_method().kernel()
        elif fn == 'hess':
            mf.Hessian().kernel()
    probe('ham', 'ECP (I, def2) energy', lambda: ecp('e'))
    probe('ham', 'ECP (I, def2) gradient', lambda: ecp('grad'))
    probe('ham', 'ECP (I, def2) Hessian', lambda: ecp('hess'))

    def smd():
        mol = m_closed()
        mf = dft.RKS(mol, xc='b3lyp').SMD()
        mf.with_solvent.solvent = 'water'
        mf.run()
        mf.nuc_grad_method().kernel()
    probe('ham', 'SMD RKS energy + gradient', smd)


def correlated():
    def dfump2():
        uhf = build('UHF', 'DF').run()
        from gpu4pyscf.mp import dfump2 as m
        m.DFUMP2(uhf).kernel()
    probe('corr', 'DF-UMP2 energy (G)', dfump2)

    def dfmp2_u_grad():
        uhf = build('UHF', 'DF').run()
        from gpu4pyscf.mp import dfump2 as m
        mp = m.DFUMP2(uhf)
        mp.kernel()
        mp.nuc_grad_method().kernel()
    probe('corr', 'DF-UMP2 gradient', dfmp2_u_grad)

    def dlpno_mp2(ref, grad=False):
        DLPNO_MP2 = _el('dlpno_mp2').DLPNO_MP2
        mf = build(ref).run()
        d = DLPNO_MP2(mf, auxbasis='def2-svp-ri', verbose=0)
        d.kernel()
        if grad:
            d.nuc_grad_method().kernel()
    probe('corr', 'standalone DLPNO-MP2 RHF energy (E)',
          lambda: dlpno_mp2('RHF'))
    probe('corr', 'standalone DLPNO-MP2 RHF gradient (E)',
          lambda: dlpno_mp2('RHF', True))
    probe('corr', 'standalone DLPNO-MP2 ROHF energy (E)',
          lambda: dlpno_mp2('ROHF'))
    probe('corr', 'standalone DLPNO-MP2 UHF->QRO energy (E)',
          lambda: dlpno_mp2('UHF'))

    def uccsd():
        from gpu4pyscf import cc
        uhf = build('UHF').run()
        cc.ccsd_incore.CCSD(uhf).kernel()
    probe('corr', 'UCCSD on a UHF reference', uccsd)


SECTIONS = dict(scf=scf_matrix, xc=functional_matrix, td=excited_states,
                prop=properties, ham=hamiltonians, corr=correlated)


def to_markdown(rows):
    out = ['| area | probe | status | detail |', '|---|---|---|---|']
    for r in rows:
        det = r['detail'].replace('|', '\\|')
        out.append(f"| {r['area']} | {r['label']} | **{r['status']}** | "
                   f"{det} |")
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sections', default=','.join(SECTIONS))
    ap.add_argument('--json')
    ap.add_argument('--md')
    ap.add_argument('--trace', action='store_true')
    args = ap.parse_args()
    import importlib
    for name in ('gpu4pyscf.properties.polarizability',
                 'gpu4pyscf.properties.shielding', 'gpu4pyscf.properties.ir',
                 'gpu4pyscf.properties.raman', 'gpu4pyscf.mp.dfump2',
                 'gpu4pyscf.cc.ccsd_incore', 'gpu4pyscf.tdscf.uks',
                 'electrolites.polar_gpu', 'electrolites.nmr_uks',
                 'electrolites.ssc_gpu', 'electrolites.adc_gpu',
                 'electrolites.dlpno_ccsd_t'):
        importlib.import_module(name)
    _wrap_to_cpu()
    dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    import gpu4pyscf
    import pyscf
    print(f'# {dev}; GPU4PySCF {gpu4pyscf.__version__}, PySCF '
          f'{pyscf.__version__}; features {len(electrolites.enabled())}')
    for s in args.sections.split(','):
        SECTIONS[s]()
        _wrap_to_cpu()        # modules imported by this section
    counts = {k: sum(r['status'] == k for r in ROWS)
              for k in ('gpu', 'cpu', 'raises')}
    print(f'# {len(ROWS)} probes: {counts}')
    if args.json:
        json.dump(dict(device=dev, rows=ROWS), open(args.json, 'w'), indent=1)
    if args.md:
        open(args.md, 'w').write(to_markdown(ROWS))


if __name__ == '__main__':
    main()
