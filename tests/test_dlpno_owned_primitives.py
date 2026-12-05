"""Primitive ownership: independent FD, reentrant VJPs, aliases and selection."""
import numpy as np
import pytest
from electrolites.dlpno import reverse as ad


def calculation(case,x,y,xp):
 if case=='multiply':return x*y+x*x
 if case=='divide':return x/y+x/x
 if case in ('matmul','batch_matmul','dot','leftvector','rightvector'):return x@y
 if case=='unary':return -x+xp.sqrt(x)+xp.square(x)+xp.absolute(x)
 if case=='shared':return x*x+x*x.T+x.T
 raise AssertionError(case)


@pytest.mark.parametrize('backend',['numpy','cupy'])
@pytest.mark.parametrize('asynchronous',[False,True])
@pytest.mark.parametrize('case',['multiply','divide','matmul','batch_matmul','dot','leftvector','rightvector','unary','shared'])
def test_primitive_ownership(case,backend,asynchronous,monkeypatch):
 xp=np if backend=='numpy' else pytest.importorskip('cupy')
 monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE',str(int(asynchronous)))
 rng=np.random.default_rng(872)
 shapes={'multiply':((4,3),(1,3)),'divide':((4,3),(1,3)),'matmul':((4,3),(3,2)),
 'batch_matmul':((2,4,3),(1,3,2)),'dot':((3,),(3,)),'leftvector':((3,),(2,3,4)),
 'rightvector':((2,4,3),(3,)),'unary':((4,3),(1,3)),'shared':((3,3),(3,3))}
 a,b=[rng.uniform(.5,1.5,size=s) for s in shapes[case]]
 host=lambda x:np.asarray(x) if backend=='numpy' else xp.asnumpy(x)
 expected=calculation(case,a,b,np);seed=rng.normal(size=expected.shape);directions=[rng.normal(size=t.shape) for t in (a,b)]
 all_bars=[]
 for owned in [False,True]:
  monkeypatch.setattr(ad,'_OWNED_PRIMITIVE_COTANGENTS',owned)
  x,y=ad.Variable(xp.asarray(a.copy())),ad.Variable(xp.asarray(b.copy()))
  output=calculation(case,x,y,np);np.testing.assert_allclose(host(output.v),expected,rtol=1e-13,atol=1e-13)
  graph=ad.Linearization([output],[x,y]);z=xp.asarray(seed.copy());bars=graph([z]);original=[host(v).copy() for v in bars]
  assert (graph.last_statistics['adopted_elements']>0)==owned
  again=graph([.37*z])
  for v,g in zip(again,original):np.testing.assert_allclose(host(v),.37*g,rtol=1e-12,atol=1e-12)
  for v,g in zip(bars,original):np.testing.assert_array_equal(host(v),g)
  chosen=ad.Linearization([output],[y],boundary=[x,y])([z]);np.testing.assert_allclose(host(chosen[0]),original[1],rtol=1e-12,atol=1e-12)
  np.testing.assert_array_equal(host(z),seed);np.testing.assert_array_equal(host(x.v),a);np.testing.assert_array_equal(host(y.v),b)
  h=1e-5
  ep=np.sum(calculation(case,a+h*directions[0],b+h*directions[1],np)*seed)
  em=np.sum(calculation(case,a-h*directions[0],b-h*directions[1],np)*seed)
  fd=(ep-em)/(2*h);analytic=sum(np.sum(g*d) for g,d in zip(original,directions));assert abs(fd-analytic)<2e-7,(fd,analytic)
  # Returned arrays remain independent of new sweeps and primals.
  bars[0][...]=91
  final=graph([z],release_graph=True,release_inputs=True)
  for v,g in zip(final,original):np.testing.assert_allclose(host(v),g,rtol=1e-12,atol=1e-12)
  assert x.v is y.v is None
  all_bars.append(original)
 for first,second in zip(*all_bars):np.testing.assert_allclose(first,second,rtol=1e-12,atol=1e-12)

@pytest.mark.parametrize('owned',[False,True])
@pytest.mark.parametrize('asynchronous',[False,True])
def test_cupy_captured_primitive_vjp(owned,asynchronous,monkeypatch):
 import cupy as cp
 from electrolites.dlpno.cuda_graph_replay import Replay
 monkeypatch.setattr(ad,'_OWNED_PRIMITIVE_COTANGENTS',owned)
 monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE',str(int(asynchronous)))
 rng=np.random.default_rng(198);a=rng.normal(size=(7,5));b=rng.normal(size=(5,3))
 stream=cp.cuda.Stream(non_blocking=True);saved=[]
 with stream:
  x,y=ad.Variable(cp.asarray(a)),ad.Variable(cp.asarray(b));t=x@y;graph=ad.Linearization([t*t],[x,y])
  replay=Replay(lambda seeds:graph(seeds),[cp.zeros((7,3))],memory_bytes=32<<20)
  try:
   for i in range(4):
    seed=rng.normal(size=(7,3));result=replay([cp.asarray(seed)]);g=2*seed*(a@b);gold=[g@b.T,a.T@g]
    for v,w in zip(result,gold):np.testing.assert_allclose(cp.asnumpy(v),w,atol=1e-11,rtol=1e-12)
    saved.append((result,gold))
  finally:replay.release()
  assert replay.statistics['live_bytes']==replay.statistics['reserved_bytes']==0
  for result,gold in saved:
   for v,w in zip(result,gold):np.testing.assert_allclose(cp.asnumpy(v),w,atol=1e-11,rtol=1e-12)
  np.testing.assert_array_equal(cp.asnumpy(x.v),a);np.testing.assert_array_equal(cp.asnumpy(y.v),b)
