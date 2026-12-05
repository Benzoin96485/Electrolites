"""Independent equations and FD for fused common-left indexing."""
import numpy as np
import cupy as cp
import pytest
from electrolites.dlpno import reverse as ad
from electrolites.dlpno.adjoint import host
from electrolites.dlpno import overlap_indexing_gpu as indexing
from electrolites.dlpno.triples_overlap_adjoint_gpu import common_left_batch


def layout(value,kind):
    if kind=='C':return cp.asarray(value,order='C')
    if kind=='F':return cp.asarray(value,order='F')
    if kind=='broadcast':return cp.broadcast_to(cp.asarray(value[:1]),value.shape)
    n,m=value.shape
    parent=cp.empty((2*n,3*m),dtype=cp.float64)
    view=parent[1::2,2::3][::-1,::-1];view[...]=cp.asarray(value)
    return view


@pytest.mark.parametrize('kind',['C','F','strided','broadcast'])
@pytest.mark.parametrize('mask',range(1,16))
def test_unique_gpu_sources_against_cpu_and_fd(monkeypatch,kind,mask):
    monkeypatch.setenv('DLPNO_OVERLAP_FUSED_INDEXING','1')
    rng=np.random.default_rng(9307)
    values=[layout(rng.normal(size=s),kind) for s in [(7,9),(7,5),(6,4),(4,5)]]
    raw=[cp.asnumpy(x) for x in values];leaves=[ad.Variable(x) for x in values]
    positions=(np.array([8,1,4,2,6,0]),np.array([7,3,1,5]))
    weights=[rng.normal(size=(5,4)),rng.normal(size=(5,5))]
    plans=[];original=indexing.make_plan
    def record(*args):
        p=original(*args);plans.append(p);assert p is not None;return p
    monkeypatch.setattr(indexing,'make_plan',record)
    def equations(xs):return [xs[1].T@xs[0][:,pos]@b for pos,b in zip(positions,xs[2:])]
    outputs=common_left_batch(leaves[0],leaves[1],leaves[2:],positions,reuse_workspace=False)
    exact=[ad.Variable(x.copy()) for x in raw];oracle=equations(exact)
    selected=[i for i in range(4) if mask&(1<<i)]
    expected=ad.Linearization(oracle,[exact[i] for i in selected],boundary=exact)(weights)
    graph=ad.Linearization(outputs,[leaves[i] for i in selected],boundary=leaves)
    seeds=[cp.asarray(w) for w in weights];actual=graph(seeds)
    for x,y in zip(outputs,equations(raw)):np.testing.assert_allclose(host(x),y,rtol=1e-12,atol=2e-11)
    for x,y in zip(actual,expected):np.testing.assert_allclose(host(x),host(y),rtol=1e-12,atol=2e-10)
    repeated=graph([.37*x for x in seeds])
    for x,y in zip(repeated,actual):np.testing.assert_allclose(host(x),.37*host(y),rtol=1e-12,atol=2e-10)
    direction=[rng.normal(size=x.shape) if i in selected else np.zeros_like(x) for i,x in enumerate(raw)]
    norm=np.sqrt(sum(np.sum(x*x) for x in direction));direction=[x/norm for x in direction]
    def energy(xs):return sum(np.sum(y*w) for y,w in zip(equations(xs),weights))
    h=1e-5;finite=(energy([x+h*v for x,v in zip(raw,direction)])-energy([x-h*v for x,v in zip(raw,direction)]))/(2*h)
    analytic=sum(np.sum(host(x)*direction[i]) for i,x in zip(selected,actual));assert abs(analytic-finite)<2e-7
    consumed=graph(seeds,release_graph=True,release_inputs=True)
    for x,y in zip(consumed,expected):np.testing.assert_allclose(host(x),host(y),rtol=1e-12,atol=2e-10)
    assert len(plans)==1 and plans[0].metadata_bytes<=sum(x.nbytes for x in values[2:])


@pytest.mark.parametrize('kind',['C','F','strided'])
def test_unique_aliases_and_checkpoint_replay(monkeypatch,kind):
    monkeypatch.setenv('DLPNO_OVERLAP_FUSED_INDEXING','1')
    rng=np.random.default_rng(9308);raw=[rng.normal(size=s) for s in [(7,9),(7,5),(4,5)]]
    leaves=[ad.Variable(layout(x,kind)) for x in raw];m,a,b=leaves
    positions=(np.array([8,1,4,2,6,0,3]),np.array([7,3,1,5]),np.array([6,5,4,3,2,1,0]))
    weights=[rng.normal(size=(5,5)) for _ in positions]
    outputs,_=ad.checkpoint(lambda:common_left_batch(m,a,(a,b,a),positions,reuse_workspace=True))
    loss=sum(np.sum(y*w) for y,w in zip(outputs,weights))
    exact=[ad.Variable(x.copy()) for x in raw];em,ea,eb=exact
    oracle=sum(np.sum((ea.T@em[:,pos]@x)*w) for pos,x,w in zip(positions,(ea,eb,ea),weights))
    expected=ad.gradients(oracle,exact);graph=ad.Linearization([loss],leaves)
    actual=graph([cp.asarray(1.)]);consumed=graph([cp.asarray(1.)],release_graph=True,release_inputs=True)
    for x,y,z in zip(actual,expected,consumed):
        np.testing.assert_allclose(host(x),host(y),rtol=1e-12,atol=2e-10)
        np.testing.assert_allclose(host(z),host(y),rtol=1e-12,atol=2e-10)
    assert all(x.v is None for x in leaves)


@pytest.mark.parametrize('kind',['C','F','strided'])
def test_packed_gather_outputs_disjoint_and_primal_immutable(kind):
    rng=np.random.default_rng(9309);xs=[layout(rng.normal(size=s),kind) for s in [(6,4),(4,5)]]
    pos=(np.array([8,1,4,2,6,0]),np.array([7,3,1,5]));offsets=np.array([0,4,9])
    plan=indexing.make_plan(xs,pos,offsets,(True,True));assert plan is not None
    gold=np.zeros((9,9))
    for x,p,a,b in zip(xs,pos,offsets[:-1],offsets[1:]):gold[p,a:b]=cp.asnumpy(x)
    np.testing.assert_array_equal(cp.asnumpy(plan.embedded(9,9)),gold)
    bar=layout(rng.normal(size=(9,9)),kind);saved=cp.asnumpy(bar);blocks=plan.gather(bar)
    for block,p,a,b in zip(blocks,pos,offsets[:-1],offsets[1:]):
        assert block.flags.c_contiguous
        np.testing.assert_array_equal(cp.asnumpy(block),saved[p,a:b])
    assert blocks[0].data.ptr+blocks[0].nbytes<=blocks[1].data.ptr
    other=cp.asnumpy(blocks[1]);blocks[0].fill(123.)
    np.testing.assert_array_equal(cp.asnumpy(blocks[1]),other)
    np.testing.assert_array_equal(cp.asnumpy(bar),saved)


def test_plan_declines_repeated_host_zero_rank_and_metadata_over_budget():
    x=cp.ones((6,4),dtype=cp.float64);pos=(np.arange(6),)
    assert indexing.make_plan((x,),pos,(0,4),(False,)) is None
    assert indexing.make_plan((np.ones((6,4)),),pos,(0,4),(True,)) is None
    assert indexing.make_plan((cp.empty((6,0)),),pos,(0,0),(True,)) is None
    assert indexing.make_plan((cp.ones((6,1)),),pos,(0,1),(True,)) is None


def test_feature_off_uses_existing_path(monkeypatch):
    monkeypatch.delenv('DLPNO_OVERLAP_FUSED_INDEXING',raising=False)
    def fail(*args):raise AssertionError('Disabled fusion built metadata')
    monkeypatch.setattr(indexing,'make_plan',fail)
    m=ad.Variable(cp.eye(9));a=ad.Variable(cp.ones((9,5)));b=ad.Variable(cp.ones((6,4)))
    out=common_left_batch(m,a,(b,),(np.arange(6),))
    np.testing.assert_array_equal(host(out[0]),np.full((5,4),6.))
