"""Scratch exact extraction of PNO local integral algebra; no reference driver imports."""
from types import SimpleNamespace,FunctionType
import numpy as np
from . import reverse as ad
from .overlap_plan import subset_positions
def union(*lists):
    if not lists:
        return np.zeros(0, int)
    return np.unique(np.concatenate([np.asarray(l, dtype=int) for l in lists]))

def inverse_sqrt_solver(a):
    inverse = ad.sym_power(a, -.5)
    return lambda x: (inverse@x.reshape(len(a), -1)).reshape(x.shape)

def _pno_pair_integrals(self, p):
        """One pair's integral outputs, without mutating the driver."""
        pl, orb = self.pl, self.orb
        i, j = pl.pairs[p]
        outputs = {}
        q = pl.ji[p]
        aux, paos, lm, X = self.ribfs[p], self.pao[p], self.lmos[p], self.X[p]
        na, nl, nv = len(aux), len(lm), X.shape[1]
        q_pair = self.qij[aux, i, j]
        q_io = self.qij[np.ix_(aux, [i], lm)][:, 0]
        q_jo = self.qij[np.ix_(aux, [j], lm)][:, 0]
        q_iv = self.qia[np.ix_(aux, [i], paos)][:, 0] @ X
        q_jv = self.qia[np.ix_(aux, [j], paos)][:, 0] @ X
        q_ov = self.qia[np.ix_(aux, lm, paos)] @ X
        q_vv = lib.einsum('ua,Quv,vb->Qab', X, self.qab[np.ix_(aux, paos, paos)], X)
        A = self.J2c[np.ix_(aux, aux)]
        cho = scipy.linalg.cho_factor(A)
        q_io_c = scipy.linalg.cho_solve(cho, q_io)
        q_jo_c = scipy.linalg.cho_solve(cho, q_jo)
        q_iv_c = scipy.linalg.cho_solve(cho, q_iv)
        q_jv_c = scipy.linalg.cho_solve(cho, q_jv)
        ih = _sym_inv_sqrt_solver(A)
        q_pair, q_io, q_jo, q_iv, q_jv, q_ov, q_vv = map(
            ih, (q_pair, q_io, q_jo, q_iv, q_jv, q_ov, q_vv))
        if self.strong[p]:
            ext = su.union(paos, *[self.dom.lmo_paos[k] for k in lm])
            q_vvp = lib.einsum('ua,Quv->Qav', X, self.qab[np.ix_(aux, paos, ext)])
            Kio = (q_io_c.T @ q_vvp.reshape(na, -1)).reshape(nl, nv, len(ext))
            Kjo = (q_jo_c.T @ q_vvp.reshape(na, -1)).reshape(nl, nv, len(ext))
            q_ovx = self.qia[np.ix_(aux, lm, ext)]
            Koviv = (q_ovx.reshape(na, -1).T @ q_iv_c).reshape(nl, len(ext), nv)
            Kovjv = (q_ovx.reshape(na, -1).T @ q_jv_c).reshape(nl, len(ext), nv)
            Jp, Kp, Jq, Kq = [], [], [], []
            for kk, k in enumerate(lm):
                kj, ik = pl.ij[k, j], pl.ij[i, k]
                pos_kj = subset_positions(ext, self.pao[kj])
                pos_ik = subset_positions(ext, self.pao[ik])
                Jp.append(Kio[kk][:, pos_kj] @ self.X[kj])
                Kp.append((self.X[kj].T @ Koviv[kk][pos_kj]).T)
                Jq.append(Kjo[kk][:, pos_ik] @ self.X[ik])
                Kq.append((self.X[ik].T @ Kovjv[kk][pos_ik]).T)
            outputs['J_ikac', p], outputs['K_iakc', p] = Jp, Kp
            if q != p:
                outputs['J_ikac', q], outputs['K_iakc', q] = Jq, Kq
        outputs['K_mibj', p] = q_io.T @ q_jv
        outputs['J_ijmb', p] = q_pair @ q_ov.reshape(na, -1)
        outputs['J_ijmb', p] = outputs['J_ijmb', p].reshape(nl, nv)
        outputs['K_ivvv', p] = q_iv.T @ q_vv.reshape(na, -1)
        if q != p:
            outputs['K_mibj', q] = q_jo.T @ q_iv
            outputs['J_ijmb', q] = outputs['J_ijmb', p]
            outputs['K_ivvv', q] = q_jv.T @ q_vv.reshape(na, -1)
        if self.strong[p]:
            outputs['iQk', p], outputs['iQa', p] = q_io, q_iv
            outputs['Qma', p], outputs['Qab', p] = q_ov, q_vv
            if q != p:
                outputs['iQk', q], outputs['iQa', q] = q_jo, q_jv
                outputs['Qma', q], outputs['Qab', q] = q_ov, q_vv
        K = self.K[p]
        outputs['L_iajb', p] = 2 * K - K.T
        if q != p:
            outputs['L_iajb', q] = outputs['L_iajb', p].T
        return outputs

def _flatten_pair(outputs):
    flat,seen,layout=[],{},[]
    for key,value in outputs.items():
        sequence=isinstance(value,list)
        indices=[]
        for item in value if sequence else [value]:
            token=id(item)
            if token not in seen:seen[token]=len(flat);flat.append(item)
            indices.append(seen[token])
        layout.append((key,sequence,indices))
    return tuple(flat),layout

def evaluator(xp=np):
    names=dict(np=ad.Numpy(xp),lib=SimpleNamespace(einsum=ad.einsum),
               su=SimpleNamespace(union=union),scipy=SimpleNamespace(linalg=ad.scipy_linalg),
               _sym_inv_sqrt_solver=inverse_sqrt_solver,subset_positions=subset_positions)
    return FunctionType(_pno_pair_integrals.__code__,dict(_pno_pair_integrals.__globals__,**names))
