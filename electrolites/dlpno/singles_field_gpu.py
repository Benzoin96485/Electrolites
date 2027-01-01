"""Reaction field of the singles in the device CCSD equations (dlpno_pcm.py).

The residual is linear in a one-electron operator at fixed amplitudes. The
classes below add the T1-dressed singles potential to the residual of the
unchanged gas-phase solvers, with the contraction plans of these solvers.
"""
import numpy as np
import cupy as cp

from ..dlpno_pcm import _Solvated
from .ccsd_gpu import CCSDGPU
from .ragged import ChainPlan, Layout, Ragged, op
from .reference_cpu import rebind
from .rhf import DLPNO
from .uccsd_vec import UCCSDGPUv
from .uhf import UDLPNO

_CHUNK = 1 << 28


class _PairBlocks:
    """Batched projection of the potential on the pairs of one spin.

    rows[r] are the LMOs of the occupied rows of item r on ``ov``, and
    virtual[q] the pair of item q on ``vv``.
    """

    def __init__(self, coupling, s, pairs, rows, ov, virtual=(), vv=None):
        self.ov, self.vv, self.jobs = ov, vv, []
        for layout, items, lmos in ((ov, pairs, rows), (vv, virtual, None)):
            if layout is None:
                continue
            spaces = [coupling.space(p, s) for p in items]
            sizes = np.array([len(cols) for cols, _ in spaces], dtype=np.int64)
            for g, members in enumerate(layout.members):
                if not len(members):
                    continue
                pr, pc = layout.shapes[g]
                order = members[np.argsort(sizes[members], kind='stable')]
                start = 0
                while start < len(order):
                    stop = len(order)
                    while True:
                        width = int(sizes[order[start:stop]].max())
                        if stop-start == 1 or 8*(stop-start)*width*(width+pc) <= _CHUNK:
                            break
                        stop = start+(stop-start+1)//2
                    part = order[start:stop]
                    cols = np.zeros((len(part), width), dtype=np.int64)
                    c = np.zeros((len(part), width, pc))
                    occ, mask = (None, None) if lmos is None else (
                        np.zeros((len(part), pr), dtype=np.int64), np.zeros((len(part), pr, 1)))
                    for r, q in enumerate(part):
                        index, x = spaces[q]
                        cols[r, :len(index)] = index
                        c[r, :len(index), :x.shape[1]] = x
                        if lmos is not None:
                            occ[r, :len(lmos[q])], mask[r, :len(lmos[q])] = lmos[q], 1.
                    self.jobs.append((lmos is None, g, cp.asarray(layout.slot[part]), cols, c, occ, mask))
                    start = stop

    def __call__(self, v):
        ov, vv = Ragged(self.ov), None if self.vv is None else Ragged(self.vv)
        for virtual, g, slot, cols, c, occ, mask in self.jobs:
            cols, c = cp.asarray(cols), cp.asarray(c)
            if virtual:
                x = cp.matmul(v[2][cols[:, :, None], cols[:, None, :]], c)
                vv.data[g][slot] = cp.matmul(c.transpose(0, 2, 1), x)
            else:
                x = v[1][cp.asarray(occ)[:, :, None], cols[:, None, :]]
                ov.data[g][slot] = cp.matmul(x, c)*cp.asarray(mask)
        return ov, vv


def _rows(lists):
    """Flattened (item, position, value) of a list of index lists."""
    n = [len(x) for x in lists]
    item = np.repeat(np.arange(len(lists)), n)
    row = np.concatenate([np.arange(k) for k in n]) if n else np.zeros(0, np.int64)
    value = np.concatenate([np.asarray(x, np.int64) for x in lists]) if n else row
    return item, row, value


class ClosedCCSD(CCSDGPU):

    def _prepare(self):
        ref, n, pairs = self.ref, self.n, np.arange(self.npair)
        self.blocks = _PairBlocks(ref.coupling, 0, pairs, ref.lmos, self.LN, pairs, self.LP)
        self.first = _PairBlocks(ref.coupling, 0, pairs, [[i] for i in self.pi],
                                 Layout(np.ones(self.npair, np.int64), self.nv))
        dii, i = self.dii, np.arange(n)
        own = np.array([ref.lmo_pos[p][k] for k, p in enumerate(dii)], dtype=np.int64)
        self.q_vo = ChainPlan(self.LT1, i, [op(self.LN, dii, True, row=own)])
        self.q_vv = ChainPlan(self.LT1, i, [op(self.LP, dii), op(self.LT1, i)])
        item, row, k = _rows([ref.lmos[p] for p in dii])
        self.q_oo = ChainPlan(self.LT1, item, [op(self.LN, dii[item], True, row=row)])
        self.q_index = cp.asarray(k*n+item)

    def residuals(self):
        R1, R = super().residuals()
        coupling = self.ref.coupling
        if not coupling.scale:
            return R1, R
        if not hasattr(self, 'blocks'):
            self._prepare()
        v = [cp.asarray(x) for x in coupling.blocks([t.ravel() for t in self.T1.to_list()])]
        T, T1, S, tn = self.T, self.T1, self.S, self.last['Tn']
        ov, vv = self.blocks(v)
        self.p_g1.run(vv, [tn, ov], alpha=-1.)
        row, fkc = self.first(v)[0], Ragged(self.LV)
        for g, m in enumerate(row.layout.members):
            # one row per pair, stored as a column on LV
            for h in np.unique(self.LV.group[m]):
                q = np.where(self.LV.group[m] == h)[0]
                fkc.data[h][cp.asarray(self.LV.slot[m[q]]), :, 0] = row.data[g][cp.asarray(q), 0]
        # singles
        self.q_vo.run(R1, [ov])
        self.q_vv.run(R1, [vv, T1])
        self.q_oo.run(R1, [tn], w=v[0].ravel()[self.q_index], alpha=-1.)
        Tt = T*2.-T.T()
        self.p_r1c.run(R1, [S, Tt, fkc])
        # doubles
        foo = v[0].copy()
        cp.add.at(foo.ravel(), cp.asarray(self.pi*self.n+self.pj),
                  self._scal(self.p_fkj.run(Ragged(self.L11), [ov, T1])))
        new = Ragged(self.LP)
        self.p_rg.run(new, [S, T, S], w=foo.ravel()[self.rg_f], alpha=-1.)
        new = new+self.swapT(new)
        for g in range(self.LP.ngroups):
            t, f = T.data[g], vv.data[g]
            new.data[g] += cp.matmul(t, f.transpose(0, 2, 1))+cp.matmul(f, t)
        return R1, R+self.masked(new, self.iterated)


class OpenCCSD(UCCSDGPUv):

    def _prepare(self):
        u, lmo = self.u, self.lmo
        pair = self.cmap[self.dii]
        self.blocks, self.q = [], []
        keys = self.fkc_reg.keys
        for s in (0, 1):
            rows = [[lmo[i] for i in self.rows[c][s]] for c in self.canon_sp]
            self.blocks.append(_PairBlocks(u.coupling, s, self.canon_sp, rows, self.LTn[s],
                                           self.strong_c, self.LF[s]))
            strong = np.array([self.cpos[c] for c in self.strong_c], dtype=np.int64)
            ln, lf = self.LTn[s], self.LF[s]
            own = np.where(self.spin == s)[0]
            c = np.array([self.cpos[p] for p in pair[own]], dtype=np.int64)
            f = np.array([self.fvpos[p] for p in pair[own]], dtype=np.int64)
            r = np.array([self.rows[p][s].index(i) for p, i in zip(pair[own], own)], dtype=np.int64)
            item, row, k = _rows([[lmo[i] for i in self.rows[p][s]] for p in pair[own]])
            fk = np.array([i for i, (occ, p) in enumerate(keys) if self.spin[occ] == s], dtype=np.int64)
            cf = np.array([self.cpos[self.cmap[keys[i][1]]] for i in fk], dtype=np.int64)
            rf = np.array([self.rows[self.cmap[keys[i][1]]][s].index(keys[i][0]) for i in fk],
                          dtype=np.int64)
            self.q.append(dict(
                dress=ChainPlan(lf, np.arange(len(strong)), [op(ln, strong, True), op(ln, strong)]),
                vo=ChainPlan(self.LT1, own, [op(ln, c, True, row=r)]),
                vv=ChainPlan(self.LT1, own, [op(lf, f), op(self.LT1, own)]),
                oo=ChainPlan(self.LT1, own[item], [op(ln, c[item], True, row=row)]),
                index=cp.asarray(k*u.n+lmo[own[item]]),
                fk=ChainPlan(self.LFk, fk, [op(ln, cf, True, row=rf)])))
        foo = np.array([lmo[i]*u.n+lmo[j] for i, j in self.Freg.keys], dtype=np.int64)
        self.foo_index = cp.asarray(foo)

    def residuals(self, T, T1):
        R1, R = super().residuals(T, T1)
        u = self.u
        if not u.coupling.scale:
            return R1, R
        if not hasattr(self, 'blocks'):
            self._prepare()
        v = [cp.asarray(x) for x in u.coupling.blocks([t.ravel() for t in T1.to_list()])]
        tn, oo = self.last['Tn'], v[0].ravel()
        st = self.stores(T, T1)
        fpp, fk = oo[self.foo_index], Ragged(self.LFk)
        st['Fv'], st['Fk'] = [], fk
        for s, q in enumerate(self.q):
            ov, vv = self.blocks[s](v)
            q['dress'].run(vv, [tn[s], ov], alpha=-1.)
            q['vo'].run(R1, [ov])
            q['vv'].run(R1, [vv, T1])
            q['oo'].run(R1, [tn[s]], w=oo[q['index']], alpha=-1.)
            q['fk'].run(fk, [ov])
            lay, plan, sel, entries = self.fbt[s]
            fpp[sel] += entries(plan.run(Ragged(lay), [ov, T1]))
            st['Fv'].append(vv)
        if self.p_r1c.n:
            self.p_r1c.run(R1, st, w=self.r1c.fd('w'))
        if self.p_e1.n:
            self.p_e1.run(R, st)
            self.p_e2.run(R, st)
        if self.p_rg.n:
            self.p_rg.run(R, st, w=fpp[self.rg_f]*self.rg.fd('w'))
        return R1, R


class _Closed(DLPNO):
    lccsd_iterations = rebind(DLPNO.lccsd_iterations, CCSDGPU=ClosedCCSD)


class _Open(UDLPNO):
    lccsd_iterations = rebind(UDLPNO.lccsd_iterations, UCCSDGPU=OpenCCSD)


class DeviceClosed(_Solvated, _Closed):
    pass


class DeviceOpen(_Solvated, _Open):
    pass
