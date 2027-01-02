"""Spin-orbital CCSD and CC3 residuals in an external one-electron field.

All equations use T1-dressed integrals, X^ = exp(-T1) X exp(T1). Orbitals
are ordered alpha, beta within the occupied and within the virtual space.
The triples are never part of the unknowns. They follow from

    (D3 - w) T3 + <mu3|[U^,T2] + [X^,T3] + [[X^,T2],T2]/2|0> = 0

in batches of occupied triples, for each spin case i<j<k (or i<j, k).

Orbitals that follow a perturbation enter through changes of the three-index
factors and of the oo and vv Fock blocks (cc3_relaxed.py).

Third derivatives (cc3_quadratic.py) use the triples of the first-order
multipliers. The second-order triples then drop out of the Lagrangian.
"""
import numpy as np

from ._cc3_graph import (_SPLIT, Constant, Leaf, Node, Program, accumulate, add_rows,
                         contract)
from ._population import array_module

_CYCLES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
_SPINS = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1))


def antisymmetrize(t):
    """Projector on tensors antisymmetric in both index pairs."""
    t = t-t.swapaxes(0, 1)
    return .25*(t-t.swapaxes(2, 3))


def _ladder_integrals(b, nocc):
    """(ac|bd) as [ab, cd] for the spin pairs of the virtual orbitals."""
    v = [x[n:, n:] for x, n in zip(b, nocc)]
    out = {}
    for s, t in ((0, 0), (0, 1), (1, 1)):
        if s == t == 1 and v[1] is v[0]:
            continue
        x, y = v[s], v[t]
        g = x.reshape(-1, x.shape[2]) @ y.reshape(-1, y.shape[2]).T
        g = g.reshape(x.shape[:2]+y.shape[:2]).transpose(0, 2, 1, 3)
        out[s, t] = array_module(g).ascontiguousarray(g).reshape(len(x)*len(y), -1)
    return out


class _Pair(Constant):
    """v - v' for v = A B, with v' the exchange of two axes. A constant of
    the ground state. Its changes follow from those of the factors."""

    def __init__(self, script, a, b, order):
        self.script, self.factors, self.order = script, (a, b), order
        self.parts = {'': self._value('')}

    def _value(self, part):
        a, b = self.factors
        out = None
        for p, q in _SPLIT[part]:
            x, y = a.get(p), b.get(q)
            if x is not None and y is not None:
                v = contract(self.script, x, y)
                out = v if out is None else out+v
        return None if out is None else out-out.transpose(self.order)

    def get(self, part):
        if part not in self.parts:
            self.parts[part] = self._value(part)
        return self.parts[part]


class _Ladder:
    """sum_cd (ac|bd) t_ij^cd with bare integrals, its own transpose."""
    constant = False

    def __init__(self, program, t2, integrals, virtual, bvv, restricted, batch):
        self.t2, self.integrals, self.virtual = t2, integrals, virtual
        self.bvv, self.restricted, self.batch = bvv, restricted, batch
        self.parts = {}
        program.append(self)

    def _apply(self, t):
        out = 0*t
        o2 = t.shape[0]*t.shape[1]
        for s, a in enumerate(self.virtual):
            for r, b in enumerate(self.virtual):
                x = t[:, :, a, b]
                key = (s, r) if s <= r else (r, s)
                g = self.integrals.get(key, self.integrals[0, 0])
                if s > r:
                    x = x.swapaxes(2, 3)
                y = (x.reshape(o2, -1) @ g).reshape(x.shape)
                out[:, :, a, b] = y if s <= r else y.swapaxes(2, 3)
        return out

    def _changed(self, part, t):
        """The same sum with changed integrals, for antisymmetric t."""
        xp, out = array_module(t), 0*t
        o2 = t.shape[0]*t.shape[1]
        for s, r in ((0, 0), (0, 1), (1, 1)):
            a, b = self.virtual[s], self.virtual[r]
            na, nb = a.stop-a.start, b.stop-b.start
            if s == r == 1 and self.restricted or min(na, nb) == 0:
                continue
            x = t[:, :, a, b].reshape(o2, -1).T
            pairs = [(self.bvv.get(p), self.bvv.get(q)) for p, q in _SPLIT[part]]
            pairs = [(p[a, a], q[b, b].reshape(nb*nb, -1).T) for p, q in pairs]
            step = max(1, int(self.batch/(24.*na*nb*nb)))
            for start in range(0, na, step):
                sel = slice(start, min(na, start+step))
                g = sum(p[sel].reshape(-1, p.shape[2]) @ q for p, q in pairs)
                g = g.reshape(-1, na, nb, nb).transpose(0, 2, 1, 3)
                y = xp.ascontiguousarray(g).reshape(-1, na*nb) @ x
                out[:, :, a, b][:, :, sel] = y.T.reshape(*t.shape[:2], -1, nb)
            if s != r:
                out[:, :, b, a] = -out[:, :, a, b].swapaxes(2, 3)
        if self.restricted:
            a, b = self.virtual
            n = t.shape[0]//2
            out[:, :, b, b] = xp.roll(out[:, :, a, a], (n, n), (0, 1))
        return out

    def get(self, part):
        if part not in self.parts:
            t = self.t2.get(part)
            out = None if t is None else self._apply(t)
            for p, q in _SPLIT[part]:
                if p and self.bvv.get(p) is not None and self.t2.get(q) is not None:
                    v = self._changed(p, self.t2.get(q))
                    out = v if out is None else out+v
            self.parts[part] = out
        return self.parts[part]

    def push(self, bar, bars, parts=('',)):
        if 'x' in parts and self.bvv.get('x') is not None:
            raise NotImplementedError('transpose with moving orbitals')
        for p, v in bar.items():
            accumulate(bars, self.t2, self._apply(v), p)


class _Gather(Leaf):
    """Rows and spin blocks of an outer tensor for one batch of triples."""

    def __init__(self, outer, rows, blocks, part=None):
        self.outer, self.rows, self.blocks = outer, rows, tuple(blocks)
        self.only, self.parts = part, {}

    def get(self, part):
        if self.only is not None and part != self.only:
            return None
        if part not in self.parts:
            a = self.outer.get(part)
            self.parts[part] = None if a is None else a[(*self.rows, *self.blocks)]
        return self.parts[part]

    def scatter(self, bar, bars):
        store, ref = bars.setdefault(self.outer, {}), self.outer.get('')
        for p, v in bar.items():
            a = store.get(p)
            if a is None:
                a = array_module(ref).zeros(ref.shape, v.dtype)
            elif a.dtype != v.dtype:
                a = a.astype(np.result_type(a, v))
            store[p] = a
            view = a[(*(slice(None),)*len(self.rows), *self.blocks)]
            if self.rows:
                add_rows(view, self.rows, v)
            else:
                view += v


class _Divide:
    """T3 of a batch from its source, with the frequency in the denominator."""
    constant = False

    def __init__(self, program, source, gap, freq, stored, extra, power=1):
        self.source, self.gap, self.freq = source, gap, freq
        self.parts, self.extra, self.power = dict(stored), extra, power
        program.append(self)

    def get(self, part):
        if part not in self.parts:
            w = self.source.get(part)
            extra = self.extra(part)
            if extra is not None:
                w = extra if w is None else w+extra
            if w is not None:
                d = self.gap-self.freq.get(part, 0.)
                w = -w/d if self.power == 1 else w/d**2
            self.parts[part] = w
        return self.parts[part]

    def multiplier(self, bar, part):
        """The cotangent of the source, which is the triples multiplier."""
        return -bar/(self.gap-self.freq.get('bar'+part, 0.))

    def push(self, bar, bars, parts=('',)):
        for p, v in bar.items():
            accumulate(bars, self.source, self.multiplier(v, p), p)


class _Pick:
    """One of the outputs of a node with several."""
    constant = False

    def __init__(self, program, node, which):
        self.node, self.which, self.parts = node, which, {}
        program.append(self)

    def get(self, part):
        out = self.node.get(part)
        return None if out is None else out[self.which]

    def push(self, bar, bars, parts=('',)):
        bars.setdefault(self.node, {})[self.which] = bar


class Triples:
    """Contributions of T3 to the singles and doubles residuals."""
    constant = False

    def __init__(self, program, eq, leaves, batch):
        self.eq, self.leaves, self.batch = eq, leaves, batch
        self.parts, self.freq, self.store = {}, {}, {}
        self.skip = ()          # parts of T3 to leave out of the outputs
        self.adjoint = None     # ground-state triples multipliers
        self.record = None      # receives the perturbed triples multipliers
        xp, ev = eq.xp, eq.eps[1]
        self.blocks = []
        for spins in _SPINS[:2] if eq.restricted else _SPINS:
            ranges = [range(eq.occ[s].start, eq.occ[s].stop) for s in spins]
            idx = [(i, j, k) for i in ranges[0] for j in ranges[1] for k in ranges[2]
                   if (spins[0] != spins[1] or i < j) and (spins[1] != spins[2] or j < k)]
            virtual = [eq.vir[s] for s in spins]
            if not idx or min(v.stop-v.start for v in virtual) == 0:
                continue
            idx = np.array(idx).T
            table, sign = np.zeros((eq.no,)*3, int), np.zeros((eq.no,)*3)
            for p, parity in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1),
                              ((1, 0, 2), -1), ((0, 2, 1), -1), ((2, 1, 0), -1)):
                where = tuple(idx[n] for n in p)
                table[where], sign[where] = np.arange(idx.shape[1]), parity
            e = [ev[v] for v in virtual]
            gap = e[0][:, None, None]+e[1][None, :, None]+e[2][None, None, :]
            self.blocks.append((spins, xp.asarray(idx), virtual, gap,
                                xp.asarray(table), xp.asarray(sign)))
        self.size = sum(b[1].shape[1]*b[3].size for b in self.blocks)
        program.append(self)

    def _batches(self, block):
        n = self.blocks[block][1].shape[1]
        step = max(1, int(self.batch/(8.*40*self.blocks[block][3].size)))
        for start in range(0, n, step):
            yield slice(start, min(n, start+step))

    def _replaced(self, block, sel):
        """Rows of T3 with occupied index i at ``pos`` replaced by m of its spin."""
        spins, index, _, _, table, sign = self.blocks[block]
        idx = [x[sel] for x in index]
        for pos in range(3):
            o = self.eq.occ[spins[pos]]
            for m in range(o.start, o.stop):
                rows = [*idx]
                rows[pos] = self.eq.xp.full_like(idx[pos], m)
                rows = tuple(rows)
                yield m, idx[pos], sign[rows], table[rows]

    def _one_body(self, block, sel, xo, xv, t3):
        """[X,T3] for a batch. With transposed xo and xv, its transpose."""
        t, new = t3[sel], 0.
        for v, script in zip(self.blocks[block][2], ('ad,ndbc->nabc', 'bd,nadc->nabc',
                                                     'cd,nabd->nabc')):
            new = new+contract(script, xv[v, v], t)
        for m, i, sign, row in self._replaced(block, sel):
            new = new-(sign*xo[m, i])[:, None, None, None]*t3[row]
        return new

    def _density(self, block, sel, left, bars):
        """Cotangents of X^ in left.[X^,T3] for the ground-state T3."""
        eq, xp = self.eq, self.eq.xp
        t3, a = self.store[''][block], left[block][sel]
        doo, dvv = (xp.zeros((n, n), a.dtype) for n in (eq.no, eq.nv))
        for v, script in zip(self.blocks[block][2], ('nabc,ndbc->ad', 'nabc,nadc->bd',
                                                     'nabc,nabd->cd')):
            dvv[v, v] += contract(script, a, t3[sel])
        for m, i, sign, row in self._replaced(block, sel):
            w = -sign*(a*t3[row]).reshape(len(a), -1).sum(axis=1)
            add_rows(doo[m], (i,), w)
        accumulate(bars, self.leaves['xoo'], doo)
        accumulate(bars, self.leaves['xvv'], dvv)

    def _build(self, block, sel, power=1):
        """The program of one batch: leaves, T3 and the output nodes."""
        eq, lv = self.eq, self.leaves
        spins, index, virtual, gap, table, sign = self.blocks[block]
        idx = [x[sel] for x in index]
        prog, gathers = Program(), []

        def take(outer, rows, blocks, part=None):
            g = _Gather(outer, rows, blocks, part)
            gathers.append(g)
            return g
        terms = []
        for p, q, r in _CYCLES:
            for a, b, c in _CYCLES:
                la, lb, lc = ('abc'[x] for x in (a, b, c))
                va, vb, vc = (virtual[x] for x in (a, b, c))
                s = spins[q]+spins[r]-spins[a]
                if s in (0, 1):
                    terms.append((1., f'n{la}e,ne{lb}{lc}->nabc',
                                  take(lv['t2'], (idx[q], idx[r]), (va, eq.vir[s])),
                                  take(lv['vvvo'], (idx[p],), (eq.vir[s], vb, vc))))
                s = spins[b]+spins[c]-spins[p]
                if s in (0, 1) and eq.occ[s].stop > eq.occ[s].start:
                    terms.append((-1., f'nm{lb}{lc},nm{la}->nabc',
                                  take(lv['t2'], (idx[p],), (eq.occ[s], vb, vc)),
                                  take(lv['vooo'], (idx[q], idx[r]), (eq.occ[s], va))))
        source = Node(prog, *terms)
        d3 = gap-sum(eq.eps[0][x] for x in idx)[:, None, None, None]

        def external(part):
            """<mu3|[X^,T3]|0> with the stored triples."""
            out = None
            for p, q in _SPLIT[part]:
                xo, xv = lv['xoo'].get(p), lv['xvv'].get(p)
                if xo is None or q and q not in self.store:
                    continue
                v = self._one_body(block, sel, xo, xv, self.store[q][block])
                out = v if out is None else out+v
            return out

        stored = {p: x[block][sel] for p, x in self.store.items()}
        stored.update(dict.fromkeys(self.skip))
        t3 = _Divide(prog, source, d3, self.freq, {} if power == 2 else stored,
                     external, power)
        # The derivative of the folded Jacobian only involves T3's response.
        part = '' if power == 2 else None
        outputs = []
        views = _CYCLES[:1] if len(set(spins)) == 1 else _CYCLES
        for p, q, r in _CYCLES:
            for x, y, z in views:
                lx, ly, lz = ('abc'[w] for w in (x, y, z))
                vx, vy, vz = (virtual[w] for w in (x, y, z))
                if spins[x] == spins[p]:
                    g = take(lv['oovv'], (idx[q], idx[r]), (vy, vz), part)
                    outputs.append(('r1', (idx[p],), (vx,), Node(
                        prog, (.5, f'n{ly}{lz},nabc->n{lx}', g, t3))))
                terms = []
                if spins[z] == spins[p]:
                    f = take(lv['fov'], (idx[p],), (vz,), part)
                    terms = [(.5, f'n{lz},nabc->n{lx}{ly}', f, t3)]
                    outputs.append(('r2', (idx[q], idx[r]), (vx, vy), Node(prog, *terms)))
                s = spins[y]+spins[z]-spins[p]
                if s in (0, 1):
                    w = take(lv['ovvv'], (idx[p],), (eq.vir[s], vy, vz), part)
                    outputs.append(('r2', (idx[q], idx[r]), (vx, eq.vir[s]), Node(
                        prog, (.5, f'ne{ly}{lz},nabc->n{lx}e', w, t3))))
                s = spins[q]+spins[r]-spins[z]
                if s in (0, 1) and eq.occ[s].stop > eq.occ[s].start:
                    w = take(lv['ooov'], (idx[q], idx[r]), (eq.occ[s], vz), part)
                    outputs.append(('r2', (idx[p],), (eq.occ[s], vx, vy), Node(
                        prog, (.5, f'nm{lz},nabc->nm{lx}{ly}', w, t3))))
        return prog, gathers, t3, outputs

    def _shapes(self):
        o, v = self.eq.no, self.eq.nv
        return dict(r1=(o, v), r2=(o, o, v, v))

    def keep(self, part):
        """T3 of ``part`` for all triples, by spin case."""
        out = []
        for m, (_, index, _, gap, *_) in enumerate(self.blocks):
            full = None
            for sel in self._batches(m):
                t = self._build(m, sel)[2].get(part)
                if t is None:
                    t = self.eq.xp.zeros((len(index[0][sel]),)+gap.shape)
                if full is None:
                    full = self.eq.xp.empty((index.shape[1],)+gap.shape, t.dtype)
                full[sel] = t
            out.append(full)
        return out

    def get(self, part):
        if part not in self.parts:
            if part == '' and '' not in self.store:
                self.store[''] = self.keep('')
            self.parts[part] = self.evaluate(part)
        return self.parts[part]

    def evaluate(self, part, power=1):
        xp, out = self.eq.xp, {}
        for m in range(len(self.blocks)):
            for sel in self._batches(m):
                for kind, rows, blocks, node in self._build(m, sel, power)[3]:
                    v = node.get(part)
                    if v is None:
                        continue
                    a = out.get(kind)
                    if a is None:
                        a = xp.zeros(self._shapes()[kind], v.dtype)
                    elif a.dtype != v.dtype:
                        a = a.astype(np.result_type(a, v))
                    out[kind] = a
                    add_rows(a[(*(slice(None),)*len(rows), *blocks)], rows, v)
        if self.eq.restricted:
            sign = self.eq.parity.get(part, 1)
            out = {k: v+sign*self.eq.flip(v) for k, v in out.items()}
        return {k: out.get(k) for k in ('r1', 'r2')}

    def _outer(self, bar, outputs, prog, parts):
        """Cotangents of one batch after the steps that produce the outputs."""
        inner = {}
        for kind, rows, blocks, node in outputs:
            for p, v in bar.get(kind, {}).items():
                accumulate(inner, node, v[(*rows, *blocks)], p)
        for *_, node in reversed(outputs):
            if node in inner:
                node.push(inner.pop(node), inner, parts)
        return inner

    def multipliers(self, bar):
        """Triples multipliers at zero frequency for all triples, by spin case."""
        bar = {k: {'': v['']} for k, v in bar.items()}
        out = []
        for m, (_, index, _, gap, *_) in enumerate(self.blocks):
            full = self.eq.xp.zeros((index.shape[1],)+gap.shape)
            for sel in self._batches(m):
                prog, _, t3, outputs = self._build(m, sel)
                inner = self._outer(bar, outputs, prog, ('',))
                if t3 in inner:
                    full[sel] = t3.multiplier(inner[t3][''], '')
            out.append(full)
        return out

    def push(self, bar, bars, parts=('',)):
        """Transpose. Along x also with the field in the triples equation."""
        local, record = {}, self.record
        x = [self.leaves[k].get('x') if 'x' in parts else None for k in ('xoo', 'xvv')]
        if x[0] is not None and self.adjoint is None:
            self.adjoint = self.multipliers(bar)
        for m in range(len(self.blocks)):
            for sel in self._batches(m):
                prog, gathers, t3, outputs = self._build(m, sel)
                inner = self._outer(bar, outputs, prog, parts)
                if x[0] is not None:
                    self._density(m, sel, self.adjoint, local)
                    accumulate(inner, t3, self._one_body(m, sel, x[0].T, x[1].T,
                                                         self.adjoint[m]), 'x')
                if record is not None:
                    v = t3.multiplier(inner[t3]['x'], 'x')
                    if record[m] is None:
                        shape = (self.blocks[m][1].shape[1],)+v.shape[1:]
                        record[m] = self.eq.xp.zeros(shape, v.dtype)
                    record[m][sel] = v
                    continue
                prog.transpose(inner, parts)
                for g in gathers:
                    if g in inner and not g.outer.constant:
                        g.scatter(inner[g], local)
        sign = self.eq.parity.get('bar', 1)
        for node, values in local.items():
            for p, v in values.items():
                accumulate(bars, node, v+sign*self.eq.flip(v) if self.eq.restricted else v, p)

    def source_products(self, part, lefts):
        """l3.(source of T3 in ``part``) for several sets of triples multipliers."""
        total = [0.]*len(lefts)
        for m in range(len(self.blocks)):
            for sel in self._batches(m):
                t3 = self._build(m, sel)[2]
                w, extra = t3.source.get(part), t3.extra(part)
                if extra is not None:
                    w = extra if w is None else w+extra
                if w is not None:
                    for n, a in enumerate(lefts):
                        total[n] = total[n]+(a[m][sel]*w).sum()
        # The other spin cases of a closed shell contribute the same.
        return [(2 if self.eq.restricted else 1)*complex(x) for x in total]


class Equations:
    """Residuals E, R1, R2 of CCSD or CC3 as one differentiable program.

    Doubles carry the metric 1/4, so that <L|R> = L1.R1 + L2.R2/4.
    """

    def __init__(self, factors, triples=True, batch=1e9):
        f, xp = factors, factors.xp
        self.xp, self.restricted = xp, f.restricted
        two = 2 if f.restricted else 1
        eps, b, nocc = f.eps*two, f.B*two, f.nocc*two
        nvir = [len(e)-n for e, n in zip(eps, nocc)]
        self.no, self.nv = sum(nocc), sum(nvir)
        self.occ = slice(0, nocc[0]), slice(nocc[0], self.no)
        self.vir = slice(0, nvir[0]), slice(nvir[0], self.nv)
        self.parity = {}
        eo = xp.concatenate([e[:n] for e, n in zip(eps, nocc)])
        ev = xp.concatenate([e[n:] for e, n in zip(eps, nocc)])
        self.eps = eo, ev
        naux = b[0].shape[2]
        boo = xp.zeros((self.no, self.no, naux))
        bov = xp.zeros((self.no, self.nv, naux))
        bvv = xp.zeros((self.nv, self.nv, naux))
        for x, n, o, v in zip(b, nocc, self.occ, self.vir):
            boo[o, o], bov[o, v], bvv[v, v] = x[:n, :n], x[:n, n:], x[n:, n:]
        self.d1 = ev[None]-eo[:, None]
        self.d2 = self.d1[:, None, :, None]+self.d1[None, :, None, :]
        so = xp.asarray(np.repeat([0, 1], nocc))
        sv = xp.asarray(np.repeat([0, 1], nvir))
        self.m1 = so[:, None] == sv[None]
        m2 = so[:, None]+so[None, :]
        self.m2 = m2[:, :, None, None] == (sv[:, None]+sv[None, :])[None, None]
        ladder = _ladder_integrals(b, nocc)
        self._build(boo, bov, bvv, ladder, triples, batch)

    def _build(self, boo, bov, bvv, ladder, triples, batch):
        boo, bov, bvv = map(Constant, (boo, bov, bvv))
        self.factors = dict(oo=boo, ov=bov, vv=bvv)
        oovv = _Pair('iaP,jbP->ijab', bov, bov, (0, 1, 3, 2))
        ovvv = _Pair('bcP,kdP->kbcd', bvv, bov, (0, 1, 3, 2))
        ooov = _Pair('kcP,ljP->kljc', bov, boo, (1, 0, 2, 3))
        self.pairs = oovv, ovvv, ooov
        foo, fvv = (Constant(self.xp.diag(e)) for e in self.eps)
        self.t1, self.t2 = t1, t2 = Leaf(), Leaf()
        self.field = {k: Leaf() for k in ('oo', 'ov', 'vo', 'vv')}
        x = self.field
        self.program = prog = Program()

        def node(*terms):
            return Node(prog, *terms)
        # T1-dressed factors
        oo = node((1., 'kiP->kiP', boo), (1., 'kcP,ic->kiP', bov, t1))
        vv = node((1., 'acP->acP', bvv), (-1., 'ka,kcP->acP', t1, bov))
        vo = node((1., 'iaP->iaP', bov), (1., 'acP,ic->iaP', bvv, t1),
                  (-1., 'ka,kiP->iaP', t1, oo))
        # Mean field of T1, then dressed Fock blocks with the external field
        z = node((1., 'kc,kcP->P', t1, bov))
        mo = node((1., 'kdP,ld->klP', bov, t1))
        mv = node((1., 'adP,ld->alP', bvv, t1))
        gov = node((1., 'klcd,ld->kc', oovv, t1))
        fov = node((1., 'kc->kc', gov), (1., 'kc->kc', x['ov']))
        bare = node((1., 'ac->ac', fvv), (1., 'ac->ac', x['vv']), (1., 'acP,P->ac', bvv, z),
                    (-1., 'alP,lcP->ac', mv, bov))
        hoo = node((1., 'kj->kj', foo), (1., 'kj->kj', x['oo']), (1., 'kjP,P->kj', boo, z),
                   (-1., 'klP,ljP->kj', mo, boo), (1., 'kc,jc->kj', fov, t1))
        hvv = node((1., 'ac->ac', bare), (-1., 'ka,kc->ac', t1, fov))
        hvo = node((1., 'ia->ia', x['vo']), (1., 'iaP,P->ia', bov, z),
                   (-1., 'alP,liP->ia', mv, boo), (1., 'ac,ic->ia', bare, t1),
                   (-1., 'ka,ki->ia', t1, hoo))
        # Singles and doubles
        y = node((1., 'ikcd,kdP->icP', t2, bov))
        r1 = [(1., 'ia->ia', hvo), (1., 'ikac,kc->ia', t2, fov),
              (1., 'acP,icP->ia', vv, y), (-1., 'kiP,kaP->ia', oo, y)]
        woo = node((1., 'kj->kj', hoo), (1., 'kcP,jcP->kj', bov, y))
        wvv = node((1., 'ac->ac', hvv), (-1., 'kaP,kcP->ac', y, bov))
        q = node((.5, 'klcd,ijcd->klij', oovv, t2))
        wz = node((-.5, 'kbcd,ijcd->kbij', ovvv, t2))
        tau = node((.25, 'ka,lb->klab', t1, t1), (.125, 'klab->klab', t2))
        woooo = node((.25, 'kiP,ljP->klij', oo, oo))
        ring = node((1., 'kcP,jbP->kcjb', bov, vo), (-1., 'kjP,bcP->kcjb', oo, vv),
                    (.5, 'klcd,jlbd->kcjb', oovv, t2))
        lad = _Ladder(prog, t2, ladder, self.vir, bvv, self.restricted, batch)
        core = [(.5, 'iaP,jbP->ijab', vo, vo), (.5, 'ijac,bc->ijab', t2, wvv),
                (-.5, 'ikab,kj->ijab', t2, woo), (.25, 'ijab->ijab', lad),
                (-.5, 'ka,kbij->ijab', t1, wz), (1., 'klab,klij->ijab', tau, q),
                (1., 'klab,klij->ijab', t2, woooo), (1., 'ikac,kcjb->ijab', t2, ring)]
        self.triples = None
        if triples:
            xoo = node((1., 'kj->kj', x['oo']), (1., 'kc,jc->kj', x['ov'], t1))
            xvv = node((1., 'ac->ac', x['vv']), (-1., 'ka,kc->ac', t1, x['ov']))
            u = node((1., 'beP,icP->iebc', vv, vo))
            vvvo = node((1., 'iebc->iebc', u), (-1., 'iecb->iebc', u),
                        (-1., 'le,libc->iebc', x['ov'], t2))
            u = node((1., 'mjP,kaP->jkma', oo, vo))
            vooo = node((1., 'jkma->jkma', u), (-1., 'kjma->jkma', u))
            dovvv = node((1., 'kbcd->kbcd', ovvv), (-1., 'lb,lkcd->kbcd', t1, oovv))
            dooov = node((1., 'kljc->kljc', ooov), (1., 'jd,klcd->kljc', t1, oovv))
            self.triples = Triples(prog, self, dict(
                t2=t2, vvvo=vvvo, vooo=vooo, ovvv=dovvv, ooov=dooov, fov=fov,
                oovv=oovv, xoo=xoo, xvv=xvv), batch)
            r1.append((1., 'ia->ia', _Pick(prog, self.triples, 'r1')))
            core.append((1., 'ijab->ijab', _Pick(prog, self.triples, 'r2')))
        self.r1 = node(*r1)
        core = node(*core)
        half = node((1., 'ijab->ijab', core), (-1., 'jiab->ijab', core))
        self.r2 = node((1., 'ijab->ijab', half), (-1., 'ijba->ijab', half))
        self.energy = node((1., 'kc,kc->', x['ov'], t1), (.5, 'kc,kc->', gov, t1),
                           (.25, 'ijab,ijab->', oovv, t2))

    def flip(self, a):
        """Exchange alpha and beta of a closed-shell tensor."""
        for axis, n in enumerate(a.shape):
            a = self.xp.roll(a, n//2, axis)
        return a

    # ------------------------------------------------------- evaluations
    def set_ground(self, t1, t2):
        self.program.clear_parts()
        if self.triples is not None:
            self.triples.store.clear()
            self.triples.adjoint = None
        self.t1.parts, self.t2.parts = {'': t1}, {'': t2}

    def residual(self):
        r1, r2 = self.r1.get(''), self.r2.get('')
        return float(self.energy.get('')), r1*self.m1, r2*self.m2

    def _operators(self, part, field=None, factors=None):
        """Changes of the one-electron operator and of the three-index factors."""
        for k, leaf in self.field.items():
            leaf.parts[part] = None if field is None else field[k]
        for k, leaf in self.factors.items():
            leaf.parts[part] = None if factors is None else factors[k]
        for pair in self.pairs:
            pair.parts.pop(part, None)
            pair.parts.pop('xy', None)

    def _direction(self, part, freq, vector=None, field=None, parity=1, factors=None):
        """Assign one perturbation: amplitudes, external field, moving orbitals."""
        t1, t2 = (None, None) if vector is None else vector
        self.t1.parts[part], self.t2.parts[part] = t1, t2
        self._operators(part, field, factors)
        self.parity[part] = parity
        mixed = [p for p in _SPLIT if len(p) > 1 and part in p]
        for p in mixed:
            self.parity[p] = int(np.prod([self.parity.get(c, 1) for c in p]))
        if self.triples is not None:
            self.triples.freq[part] = freq
            self.triples.store.pop(part, None)
        self.program.clear_parts(part, *mixed)

    def first(self, freq, vector=None, field=None, parity=1, factors=None):
        """(dE, dR1, dR2) at a frequency: Jacobian action and/or field source."""
        self._direction('x', freq, vector, field, parity, factors)
        e = self.energy.get('x')
        out = (0. if e is None else e), self.r1.get('x')*self.m1, self.r2.get('x')*self.m2
        self.program.clear_parts('x', 'xy')
        return out

    def transpose(self, freq, left, parity=1, energy=False):
        """L J(freq) in the same metric, plus the energy gradient if asked."""
        l1, l2 = left
        bars = {self.r1: {'': l1*self.m1}, self.r2: {'': .25*l2*self.m2}}
        if energy:
            bars[self.energy] = {'': self.xp.ones(())}
        if self.triples is not None:
            self.triples.freq['bar'] = freq
        self.parity['bar'] = parity
        self.r1.get(''), self.r2.get(''), self.energy.get('')
        bars = self.program.transpose(bars)
        return bars[self.t1]['']*self.m1, 4*antisymmetrize(bars[self.t2][''])*self.m2

    def triples_overlap(self, freq, left, vector, parity=1):
        """L3.R3 of eigenvectors, from the derivative of the folded Jacobian."""
        if self.triples is None:
            return 0.
        self._direction('x', freq, vector, None, parity)
        out = self.triples.evaluate('x', power=2)
        self.program.clear_parts('x', 'xy')
        total = 0.
        if out['r1'] is not None:
            total = total+float((left[0]*out['r1']).sum())
        if out['r2'] is not None:       # antisymmetrization gives 4 x 1/4
            total = total+float((left[1]*out['r2']).sum())
        return total

    def leg(self, freq, vector, field=None, parity=1, factors=None):
        """A perturbation with its triples, for repeated use in ``second``."""
        store = None
        if self.triples is not None:
            self._direction('x', freq, vector, field, parity, factors)
            store = self.triples.keep('x')
            self.program.clear_parts('x', 'xy')
        return freq, vector, field, parity, factors, store

    def gradient(self, left, leg):
        """Amplitude gradient of the change of E + L.R along ``leg``.

        The gradient belongs to amplitudes of the opposite frequency.
        """
        bars = self._changed_bars(left, leg)
        out = self.program.transpose(bars, ('', 'x'))
        self._direction('x', 0.)
        return out[self.t1]['x']*self.m1, 4*antisymmetrize(out[self.t2]['x'])*self.m2

    def _changed_bars(self, left, leg, change=None):
        """Attach the leg and return the multipliers and their change."""
        self._attach('x', leg)
        self.parity['bar'] = 1
        if self.triples is not None:
            self.triples.freq.update(bar=0., barx=-leg[0])
        bars = {self.r1: {'': left[0]*self.m1}, self.r2: {'': .25*left[1]*self.m2},
                self.energy: {'': self.xp.ones(())}}
        if change is not None:
            bars[self.r1]['x'] = change[0]*self.m1
            bars[self.r2]['x'] = .25*change[1]*self.m2
        return bars

    def triples_multipliers(self, left, leg, change):
        """Triples part of the first-order multipliers ``change`` of a leg."""
        tr = self.triples
        if tr is None:
            return None
        bars = self._changed_bars(left, leg, change)
        tr.record = [None]*len(tr.blocks)
        try:
            for node in reversed(self.program[self.program.index(tr)+1:]):
                bar = bars.pop(node, None)
                if bar is not None:
                    node.push(bar, bars, ('', 'x'))
            tr.push(bars[tr], {}, ('', 'x'))
            return tr.record
        finally:
            tr.record = None
            self._direction('x', 0.)

    def _mixed(self, part, left, energy=True):
        """L.R (and E) in a mixed part without the second-order triples."""
        total = 0.
        if energy and self.energy.get(part) is not None:
            total = total+self.energy.get(part)
        for weight, a, node in zip((1., .25), left, (self.r1, self.r2)):
            r = node.get(part)
            if r is not None:
                total = total+weight*(a*r).sum()
        return total

    def attach(self, **legs):
        """Set the directions x, y, z for ``pair`` and ``third``."""
        for part, leg in legs.items():
            self._attach(part, leg)

    def release(self):
        for p in 'xyz':
            self._direction(p, 0.)

    def _first_order_triples(self, evaluate):
        tr = self.triples
        if tr is None:
            return evaluate()
        tr.skip = 'xy', 'xz', 'yz'
        try:
            return evaluate()
        finally:
            tr.skip = ()

    def pair(self, lefts):
        """l.R^xy for first-order multipliers (l1, l2, l3) of a third direction."""
        def evaluate():
            out = [complex(self._mixed('xy', a[:2], energy=False)) for a in lefts]
            if self.triples is not None:
                more = self.triples.source_products('xy', [a[2] for a in lefts])
                out = [a+b for a, b in zip(out, more)]
            return out
        return self._first_order_triples(evaluate)

    def third(self, left):
        """d3 (E + L.R) / dx dy dz at fixed first-order triples."""
        return self._first_order_triples(lambda: complex(self._mixed('xyz', left)))

    def _attach(self, part, leg):
        *leg, store = leg
        self._direction(part, *leg)
        if store is not None:
            self.triples.store[part] = store

    def second(self, left, x, legs, mixed=None):
        """d2 (E + L.R) / dx dy for one leg x and several legs y.

        mixed(n) returns the second-order changes (field, factors) for leg n.
        """
        out = []
        self._attach('x', x)
        for n, y in enumerate(legs):
            self._attach('y', y)
            if mixed is not None:
                self._operators('xy', *mixed(n))
            total = 0.
            e, r1, r2 = (v.get('xy') for v in (self.energy, self.r1, self.r2))
            if e is not None:
                total = total+e
            if r1 is not None:
                total = total+(left[0]*r1).sum()
            if r2 is not None:
                total = total+.25*(left[1]*r2).sum()
            out.append(complex(total))
        for p in ('x', 'y'):
            self._direction(p, 0.)
        self._operators('xy')
        return out
