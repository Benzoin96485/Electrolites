"""Check EFG and contact slopes with independently perturbed MP2 energies."""
import argparse
import json

import numpy as np

from electrolites import mp2_efg
from .mp2_ri_motion import _diff, direction
from .mp2_ssc import AXIS, MODELS, SPIN, _integrals, energy, ri, system


def operators(m, atom):
    """Use dipolar integrals and the AO values at a moving point."""
    pos = m.atom_coord(atom)
    ao = m.eval_gto('GTOval', pos[None])[0]
    rho = np.outer(ao, ao)
    # The spin-dipolar kernel is half the traceless Hessian of 1/r.
    # The EFG from the electrons has the opposite sign.
    with m.with_rinv_origin(pos):
        raw = m.intor('int1e_sa01sp', 12).reshape(3, 4, m.nao, m.nao)[:, :3]
    part = np.einsum('i,j,ijpq->pq', AXIS, SPIN, raw)
    electronic = part+part.T+(8*np.pi/3)*(AXIS @ SPIN)*rho
    return electronic, rho, point_nuclei(m, atom)


def point_nuclei(m, atom):
    pos = m.atom_coord(atom)
    nuclear = 0.
    for i, r in enumerate(m.atom_coords()-pos):
        if i != atom:
            length = np.linalg.norm(r)
            u = r/length
            nuclear += m.atom_charge(i)*(3*(u @ SPIN)*(u @ AXIS)-AXIS @ SPIN)/length**3
    return nuclear


def check(model='scs', label='water', frozen=1, *, step=.003, probe=.0004, gpu=False,
          integrals=operators, width='point'):
    method, auxbasis, os, ss = MODELS[model]
    m = system(label)
    mf = ri.solve(m, method=method)
    atom = 0
    kw = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    v = direction(m)
    result, = mp2_efg.gradients(mf.to_gpu() if gpu else mf, [atom], directions=v,
                                probe=width, **kw)

    def evaluate(t):
        moved = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        ref = mf if not t else ri.solve(moved, method=method, seed=mf.make_rdm1())
        h, *eri = _integrals(ref, auxbasis)
        electronic, rho, nuclear = integrals(moved, atom)

        def derivative(op):
            def field(q):
                return energy(ref, h+q*op, *eri, frozen)

            ehf, eos, ess = _diff(field, probe)
            return ehf+os*eos+ss*ess

        return derivative(electronic), derivative(rho), nuclear

    out = dict(model=model, label=label, frozen=frozen, step=step, probe=probe, gpu=gpu)
    for prefix, values in [('', evaluate(0.)), ('d', _diff(evaluate, step))]:
        for key, target in zip(('V_el', 'rho0', 'V_nuc'), values, strict=True):
            x = result[prefix+key]
            if prefix:
                x = x[0]
            projected = x if key == 'rho0' else AXIS @ x @ SPIN
            out[prefix+key] = float(abs(projected-target))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=MODELS, default='scs')
    cli.add_argument('--label', default='water')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, gpu=args.gpu), allow_nan=False))
