"""Bounded GPU replay of complete local source graphs.

Recipes and immutable FP64 input snapshots live on the host. Each worker
rebuilds one local region, checks its outputs against the original forward
bytes, evaluates every requested source cotangent, then releases the graph.
A bounded LRU cache can retain immutable device inputs between regions.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
import numpy as np
import cupy as cp
from . import reverse as ad
from .resident_shared_store_gpu import _Bank, _Region, _Store, _local, host_budget_bytes


@dataclass
class _Recipe:
    spec: dict
    keys: tuple
    shapes: tuple
    digest: str


def _packed(region):
    pieces=[ad.primal(x).ravel() for x in region.outputs]
    return cp.asnumpy(cp.concatenate(pieces)) if pieces else np.empty(0,dtype=np.float64)


def _digest(value):
    return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


class CheckpointStore(_Store):
    def __init__(self):
        super().__init__()
        self.primal_only_forward=os.environ.get('DLPNO_RESIDENT_PRIMAL_FORWARD','0')=='1'
        self.inputs=OrderedDict()
        self.host_inputs={}
        self.host_bytes=0
        self.host_limit=host_budget_bytes()
        self.cached_bytes=0
        limit=_local.pool.get_limit()
        requested=int(os.environ.get('DLPNO_RESIDENT_INPUT_CACHE_MIB','1024'))<<20
        if not 0<=requested<=limit//2:
            raise ValueError('Resident input cache must fit within half the private device budget')
        self.cache_limit=requested
        self.selective_graph_cache=os.environ.get('DLPNO_RESIDENT_SELECTIVE_GRAPH_CACHE','0')=='1'
        self.graphs=OrderedDict()
        self.graph_cache_limit=int(os.environ.get('DLPNO_RESIDENT_GRAPH_CACHE_MIB','0'))<<20
        if not 0<=self.graph_cache_limit<=limit//4:
            raise ValueError('Resident graph cache must fit within a quarter of the private device budget')
        self.statistics.update(graph_cache_limit_bytes=self.graph_cache_limit,
            graph_cache_hits=0,graph_cache_admissions=0,graph_cache_evictions=0,
            graph_cache_pressure_retries=0,graph_cache_peak_pool_bytes=0,
            verified_cached_regions=0,reverse_cached_records=0,
            selective_graph_cache=self.selective_graph_cache,forward_cache_bypassed=0)
        self.read_cache_limit=int(os.environ.get('DLPNO_RESIDENT_READ_CACHE_MIB','0'))<<20
        if not 0<=self.read_cache_limit<=limit//8:
            raise ValueError('Deferred read cache must fit within one eighth of the private budget')
        self.statistics.update(device_read_cache_limit_bytes=self.read_cache_limit,
            device_read_cache_bytes=0,device_read_cache_evictions=0,
            device_read_cache_peak_before_trim_bytes=0)
        cotangent_mib=int(os.environ.get('DLPNO_RESIDENT_COTANGENT_CACHE_MIB','0'))
        self.cotangent_limit=cotangent_mib<<20
        if not 0<=self.cotangent_limit<=limit//8:
            raise ValueError('Device cotangent cache must fit within one eighth of the private budget')
        self.statistics['device_cotangent_cache_limit_bytes']=self.cotangent_limit
        self.statistics.update(checkpointed_graphs=True,host_input_bytes=0,
            device_input_cache_limit_bytes=requested,device_input_cache_bytes=0,
            device_input_uploads=0,device_input_upload_bytes=0,input_evictions=0,
            region_replays=0,verified_replays=0,retained_graphs=0,zero_energy_batches_skipped=0,
            largest_region_pool_bytes=0,forward_checksums=True,
            primal_only_forward=self.primal_only_forward,primal_only_forward_regions=0,
            primal_only_forward_records=0,reverse_traced_records=0)

    def _drop_cached(self,key):
        region,reads=self.graphs.pop(key)
        region.release();reads.clear()
        self.statistics['graph_cache_evictions']+=1
        self.statistics['retained_graphs']=len(self.graphs)

    def _evict_graphs(self):
        for key in list(self.graphs):self._drop_cached(key)

    def _retain_region(self,key,region):
        if not self.graph_cache_limit:return False
        # Count actual live storage, including input leaves and gathers.
        # Never interpret logical AD node sizes as allocated device memory.
        while self.graphs and _local.pool.used_bytes()>self.graph_cache_limit:
            self._drop_cached(next(iter(self.graphs)))
        if _local.pool.used_bytes()>self.graph_cache_limit:return False
        self.graphs[key]=(region,{k:self.reads[k] for k in region.read_keys})
        self.statistics['retained_graphs']=len(self.graphs)
        self.statistics['graph_cache_admissions']+=1
        self.statistics['graph_cache_peak_pool_bytes']=max(
            self.statistics['graph_cache_peak_pool_bytes'],_local.pool.used_bytes())
        return True

    def _new_region(self,spec,keys,*,recording=True):
        for attempt in range(2):
            try:
                self._activate(keys)
                return _Region(spec,_Bank(self,keys,recording=recording))
            except cp.cuda.memory.OutOfMemoryError:
                if attempt or not self.graphs:raise
                self._evict_graphs();self.reads.clear();self._trim()
                self.statistics['graph_cache_pressure_retries']+=1
            _local.pool.free_all_blocks()
        raise AssertionError('Unreachable local graph retry')

    def _acquire_region(self,key):
        recipe=self.regions[key]
        cached=self.graphs.pop(key,None)
        self.statistics['retained_graphs']=len(self.graphs)
        if cached is None:
            region=self._new_region(recipe.spec,recipe.keys)
            self.statistics['region_replays']+=1
            return region,True
        region,reads=cached
        self.reads.update(reads);reads.clear()
        self.statistics['graph_cache_hits']+=1
        return region,False

    def _trim(self,keep=()):
        keep=set(keep)
        for key in list(self.inputs):
            if self.cached_bytes<=self.cache_limit:break
            if key not in keep:
                leaf=self.inputs.pop(key);self.cached_bytes-=leaf.size*8
                self.statistics['input_evictions']+=1
        self.statistics['device_input_cache_bytes']=self.cached_bytes

    def _activate(self,keys):
        keep=set(keys)
        # Reserve space for all current operands before any upload. A single
        # region may exceed the cache target, but never the hard pool limit.
        incoming=sum(self.host_inputs[k][0].nbytes for k in keep if k not in self.inputs)
        target=max(0,self.cache_limit-incoming)
        for key in list(self.inputs):
            if self.cached_bytes<=target:break
            if key not in keep:
                leaf=self.inputs.pop(key);self.cached_bytes-=leaf.size*8
                self.statistics['input_evictions']+=1
        for key in dict.fromkeys(keys):
            if key in self.inputs:self.inputs.move_to_end(key);continue
            value,flag=self.host_inputs[key]
            self.inputs[key]=ad.Variable(cp.asarray(value),tracked=flag)
            self.cached_bytes+=value.nbytes
            self.statistics['device_input_uploads']+=1
            self.statistics['device_input_upload_bytes']+=value.nbytes
        self.statistics['device_input_cache_bytes']=self.cached_bytes

    def _clear_region(self,region):
        if region is not None:region.release()
        if self.read_cache_limit:
            # Gather leaves have no parents and refer to immutable canonical
            # snapshots. Evict only between regions: active reverse boundaries
            # must always remain available until their cotangents are reduced.
            live=sum(leaf.size*8 for _,leaf in self.reads.values())
            self.statistics['device_read_cache_peak_before_trim_bytes']=max(
                self.statistics['device_read_cache_peak_before_trim_bytes'],live)
            for key in list(self.reads):
                if live<=self.read_cache_limit:break
                _,leaf=self.reads.pop(key);live-=leaf.size*8
                self.statistics['device_read_cache_evictions']+=1
            self.statistics['device_read_cache_bytes']=live
        else:self.reads.clear()
        self._trim()

    def build(self,new_inputs,tasks):
        for key,value,flag in new_inputs:
            if key in self.host_inputs:raise RuntimeError('Immutable input uploaded twice to one worker')
            if self.host_bytes+value.nbytes>self.host_limit:
                raise MemoryError('Checkpoint source host inputs exceed their explicit budget')
            # Inline workers also need a snapshot: later parent mutations or
            # consuming graph sweeps cannot alter a replay's primal values.
            from .host_input_snapshots import HostSnapshot
            if isinstance(value,HostSnapshot):
                value=value.open()
                self.statistics['mapped_host_input_bytes']=self.statistics.get('mapped_host_input_bytes',0)+value.nbytes
                self.statistics['mapped_host_input_count']=self.statistics.get('mapped_host_input_count',0)+1
            else:
                value=np.array(value,copy=True);value.flags.writeable=False
            self.host_inputs[key]=(value,flag);self.host_bytes+=value.nbytes
            self.statistics['input_uploads']+=1;self.statistics['input_upload_bytes']+=value.nbytes
        self.statistics['host_input_bytes']=self.host_bytes
        rows=[];pieces=[];offset=0
        for key,spec,input_keys in tasks:
            if key in self.regions:raise RuntimeError('Duplicate checkpoint region identifier')
            region=None
            try:
                # This is a storage hint, never permission to omit a VJP.
                # A later reverse still rebuilds the full graph and verifies its digest.
                bypass=self.selective_graph_cache and bool(spec.get('prescreen_cache_hint',False))
                recording=(not self.primal_only_forward or bool(self.graph_cache_limit)) and not bypass
                if bypass:self.statistics['forward_cache_bypassed']+=1
                region=self._new_region(spec,input_keys,recording=recording)
                if not recording:
                    self.statistics['primal_only_forward_regions']+=1
                    self.statistics['primal_only_forward_records']+=region.statistics['records']
                value=_packed(region)
                statistics=dict(region.statistics,retained_device_bytes=0,checkpointed=True,
                    forward_region_pool_bytes=_local.pool.used_bytes())
                self.statistics['largest_region_pool_bytes']=max(self.statistics['largest_region_pool_bytes'],_local.pool.used_bytes())
                self.regions[key]=_Recipe(spec,tuple(input_keys),region.shapes,_digest(value))
                rows.append((key,offset,offset+value.size,region.shapes,region.layout,statistics))
                pieces.append(value);offset+=value.size
                if recording and self._retain_region(key,region):
                    statistics['retained_in_graph_cache']=True
                    region=None
            finally:self._clear_region(region)
        packed=np.concatenate(pieces) if pieces else np.empty(0,dtype=np.float64)
        self.statistics['forward_host_bytes']+=packed.nbytes;self.statistics['forward_transfers']+=bool(pieces)
        return packed,rows

    def reverse(self,tasks,needed_keys,consume):
        # A resident stage has one packed output. A nonzero screened term
        # in one task must not trigger a replay of every other T0 batch.
        # Keep omitted recipes intact for a later, differently seeded VJP.
        active=[]
        for key,seed in tasks:
            if self.regions[key].spec.get('energy_only') and not np.any(seed):
                self.statistics['zero_energy_batches_skipped']+=1
                if consume:
                    if key in self.graphs:self._drop_cached(key)
                    del self.regions[key]
            else:
                active.append((key,seed))
        tasks=active
        if self.cotangent_limit:
            return self._reverse_cached(tasks,needed_keys,consume)
        needed_keys=set(needed_keys);accumulated={}
        for key,seed in tasks:
            recipe=self.regions[key];region=None;bars=None;direct={}
            try:
                region,replayed=self._acquire_region(key)
                value=_packed(region)
                if region.shapes!=recipe.shapes or _digest(value)!=recipe.digest:
                    raise RuntimeError('Checkpoint replay changed its forward outputs or discrete subspace')
                del value
                self.statistics['verified_replays' if replayed else 'verified_cached_regions']+=1
                self.statistics['reverse_traced_records' if replayed else 'reverse_cached_records']+=region.statistics['records']
                self.statistics['largest_region_pool_bytes']=max(self.statistics['largest_region_pool_bytes'],_local.pool.used_bytes())
                # Every inner replay is consumed. The host recipe survives a
                # reusable outer VJP, including selected-input sweeps.
                bars=region.reverse(seed,needed_keys,True)
                self._accumulate_bars(bars,needed_keys,accumulated)
                if consume:del self.regions[key]
            except BaseException as error:
                context=dict(region=int(key),kind=recipe.spec.get('kind','triples_sources'),
                    pool_used_bytes=_local.pool.used_bytes(),pool_reserved_bytes=_local.pool.total_bytes(),
                    pool_limit_bytes=_local.pool.get_limit(),replay_count=self.statistics['region_replays'])
                self.statistics['last_failed_region']=context
                error.add_note('Checkpoint source reverse context: '+str(context))
                raise
            finally:
                bars=None;direct.clear();self._clear_region(region)
        return [(key,accumulated[key] if key in accumulated else np.zeros_like(self.host_inputs[key][0])) for key in sorted(needed_keys)]

    def _cotangent_groups(self,bars,needed_keys):
        # Record views symbolically. Reshaping/indexing is delayed until the
        # corresponding input is reduced, so the plan owns no extra arrays.
        groups={}
        for (kind,index),bar in bars:
            if kind=='input':
                groups.setdefault(index,[]).append((bar,None,None,None))
                continue
            descriptor,_=self.reads[index]
            for source,shape,(local,output) in zip(descriptor.sources,descriptor.source_shapes,descriptor.parts):
                if source in needed_keys:
                    groups.setdefault(source,[]).append((bar,descriptor.cartesian_shape,local,output))
        return groups

    def _requires_chunking(self,groups):
        sizes=[self.host_inputs[key][0].nbytes for key in groups]
        # Split free blocks can remain reserved while another fragment is
        # live. They do not guarantee space for a new packed allocation.
        # Start from reserved bytes, bound the reduced arrays and packed
        # output, and allow reshape/index temporaries plus pool rounding.
        largest_bar=max((bar.nbytes for parts in groups.values()
            for bar,_,_,_ in parts),default=0)
        projected=(_local.pool.total_bytes()+2*sum(sizes)
            +max(sizes,default=0)+2*largest_bar+512*(2*len(sizes)+3))
        self.statistics['largest_legacy_pack_estimated_bytes']=max(
            self.statistics.get('largest_legacy_pack_estimated_bytes',0),projected)
        limit=_local.pool.get_limit()
        return bool(limit and projected>limit)

    def _accumulate_chunked(self,groups,accumulated):
        count=0;transferred=0;value=None;reduced=None
        try:
            for index in sorted(groups):
                # Contributions retain their original order for each input;
                # no bar, seed, canonical primal or sibling view is mutated.
                reduced=None
                for bar,cartesian,local,output in groups[index]:
                    value=bar if cartesian is None else bar.reshape(cartesian)[output]
                    if local is None:
                        if reduced is None:reduced=value.copy()
                        else:reduced+=value
                    else:
                        if reduced is None:
                            reduced=cp.zeros(self.host_inputs[index][0].shape,dtype=cp.float64)
                        cp.add.at(reduced,local,value)
                    value=None
                self.statistics['largest_chunked_group_bytes']=max(
                    self.statistics.get('largest_chunked_group_bytes',0),reduced.nbytes)
                self.statistics['largest_chunked_pool_bytes']=max(
                    self.statistics.get('largest_chunked_pool_bytes',0),_local.pool.used_bytes())
                host=cp.asnumpy(reduced);reduced=None
                if index in accumulated:accumulated[index]+=host
                else:accumulated[index]=host
                count+=1;transferred+=host.nbytes
            self.statistics['chunked_reverse_regions']=self.statistics.get('chunked_reverse_regions',0)+1
            self.statistics['chunked_reverse_transfers']=self.statistics.get('chunked_reverse_transfers',0)+count
            self.statistics['reverse_host_bytes']+=transferred
            self.statistics['reverse_transfers']+=count
        finally:
            value=reduced=None

    def _legacy_pack_has_headroom(self,bars):
        # All canonical source arrays are immutable host registrations. Their
        # total bounds the reduced arrays, optional ravel copies and packed
        # result without walking every deferred-gather descriptor. Keep two
        # complete bar volumes for simultaneous reshape/index temporaries,
        # allocation rounding and fixed headroom. This is intentionally loose;
        # an inconclusive bound takes the precise grouping path below.
        total=getattr(self,'host_bytes',0)
        limit=_local.pool.get_limit()
        if not total or not limit:return False
        projected=(_local.pool.total_bytes()+4*total
            +2*sum(bar.nbytes for _,bar in bars)
            +512*(4*len(self.host_inputs)+2*len(bars))+(16<<20))
        self.statistics['largest_fast_guard_estimated_bytes']=max(
            self.statistics.get('largest_fast_guard_estimated_bytes',0),projected)
        return projected<=limit

    def _accumulate_bars(self,bars,needed_keys,accumulated):
        chunked=os.environ.get('DLPNO_RESIDENT_COTANGENT_CHUNKED','0')=='1'
        groups=None
        if chunked:
            fast=(os.environ.get('DLPNO_RESIDENT_COTANGENT_FAST_GUARD','0')=='1'
                and self._legacy_pack_has_headroom(bars))
            if fast:
                self.statistics['cotangent_group_plans_skipped']=self.statistics.get('cotangent_group_plans_skipped',0)+1
            else:
                self.statistics['cotangent_group_plans_built']=self.statistics.get('cotangent_group_plans_built',0)+1
                groups=self._cotangent_groups(bars,needed_keys)
                if self._requires_chunking(groups):
                    self._accumulate_chunked(groups,accumulated)
                    return
        direct={};value=bar=None;pack_failed=False
        try:
            def add(index,value):
                if index in direct:direct[index]+=value
                else:direct[index]=value.copy()
            for (kind,index),bar in bars:
                if kind=='input':add(index,bar);continue
                descriptor,_=self.reads[index];bar=bar.reshape(descriptor.cartesian_shape)
                for source,shape,(local,output) in zip(descriptor.sources,descriptor.source_shapes,descriptor.parts):
                    if source not in needed_keys:continue
                    value=bar[output]
                    if local is None:add(source,value)
                    else:
                        if source not in direct:direct[source]=cp.zeros(shape,dtype=cp.float64)
                        cp.add.at(direct[source],local,value)
            indices=sorted(direct);offsets=np.cumsum([0]+[direct[i].size for i in indices])
            packed=cp.asnumpy(cp.concatenate([direct[i].ravel() for i in indices])) if indices else np.empty(0,dtype=np.float64)
        except cp.cuda.memory.OutOfMemoryError as error:
            if not chunked:raise
            # Live-byte estimates cannot guarantee a contiguous allocation in
            # a split pool. No host contribution has been committed yet.
            self.statistics['pack_oom_fallbacks']=self.statistics.get('pack_oom_fallbacks',0)+1
            self.statistics['last_pack_oom']=dict(error=str(error),
                pool_used_bytes=_local.pool.used_bytes(),pool_reserved_bytes=_local.pool.total_bytes())
            # CuPy's concatenate traceback can retain its temporary input
            # views. Release it before retrying from the immutable bars.
            error.__traceback__=None
            pack_failed=True
        finally:
            direct.clear();value=bar=None
        if pack_failed:
            _local.pool.free_all_blocks()
            if groups is None:
                self.statistics['cotangent_group_plans_built']=self.statistics.get('cotangent_group_plans_built',0)+1
                groups=self._cotangent_groups(bars,needed_keys)
            self._accumulate_chunked(groups,accumulated)
            self.statistics['pack_oom_recoveries']=self.statistics.get('pack_oom_recoveries',0)+1
            return
        self.statistics['reverse_host_bytes']+=packed.nbytes
        self.statistics['reverse_transfers']+=bool(indices)
        for index,a,b in zip(indices,offsets[:-1],offsets[1:]):
            value=packed[a:b].reshape(self.host_inputs[index][0].shape)
            if index in accumulated:accumulated[index]+=value
            else:accumulated[index]=value.copy()

    def _region_cotangents(self,key,seed,needed_keys):
        """Return owned small bars; reduce oversized regions through the host.

        The current region is uncommitted until its device reduction succeeds.
        A bounded host reduction first flushes earlier device contributions.
        This preserves per-source order and makes replay retries unambiguous.
        """
        recipe=self.regions[key];region=None;bars=None;direct={};success=False
        value=bar=None
        try:
            region,replayed=self._acquire_region(key)
            value=_packed(region)
            if region.shapes!=recipe.shapes or _digest(value)!=recipe.digest:
                raise RuntimeError('Checkpoint replay changed its forward outputs or discrete subspace')
            value=None
            self.statistics['verified_replays' if replayed else 'verified_cached_regions']+=1
            self.statistics['reverse_traced_records' if replayed else 'reverse_cached_records']+=region.statistics['records']
            self.statistics['largest_region_pool_bytes']=max(
                self.statistics['largest_region_pool_bytes'],_local.pool.used_bytes())
            bars=region.reverse(seed,needed_keys,True)
            cache=self._current_cotangents;groups=None
            fast=(os.environ.get('DLPNO_RESIDENT_COTANGENT_FAST_GUARD','0')=='1'
                and self._legacy_pack_has_headroom(bars))
            if fast:
                self.statistics['cotangent_group_plans_skipped']=self.statistics.get('cotangent_group_plans_skipped',0)+1
            else:
                self.statistics['cotangent_group_plans_built']=self.statistics.get('cotangent_group_plans_built',0)+1
                groups=self._cotangent_groups(bars,needed_keys)
                if self._requires_chunking(groups):
                    self._cached_region_committing=True
                    cache.flush()
                    self._accumulate_chunked(groups,cache.host)
                    self.statistics['device_cotangent_host_regions']=self.statistics.get('device_cotangent_host_regions',0)+1
                    success=True
                    return direct
            failed=False
            try:
                def add(index,value):
                    if index in direct:direct[index]+=value
                    else:direct[index]=value.copy()
                for (kind,index),bar in bars:
                    if kind=='input':add(index,bar);continue
                    descriptor,_=self.reads[index];bar=bar.reshape(descriptor.cartesian_shape)
                    for source,shape,(local,output) in zip(descriptor.sources,descriptor.source_shapes,descriptor.parts):
                        if source not in needed_keys:continue
                        value=bar[output]
                        if local is None:add(source,value)
                        else:
                            if source not in direct:direct[source]=cp.zeros(shape,dtype=cp.float64)
                            cp.add.at(direct[source],local,value)
            except cp.cuda.memory.OutOfMemoryError as error:
                self.statistics['pack_oom_fallbacks']=self.statistics.get('pack_oom_fallbacks',0)+1
                self.statistics['last_pack_oom']=dict(error=str(error),
                    pool_used_bytes=_local.pool.used_bytes(),pool_reserved_bytes=_local.pool.total_bytes())
                error.__traceback__=None;failed=True
            finally:
                value=bar=None
                if failed:direct.clear()
            if failed:
                # No contribution from this region was committed. Flush the
                # preceding cache before the bounded host path; an exception
                # there must propagate, never replay a partially added region.
                self._cached_region_committing=True
                cache.flush();_local.pool.free_all_blocks()
                if groups is None:
                    self.statistics['cotangent_group_plans_built']=self.statistics.get('cotangent_group_plans_built',0)+1
                    groups=self._cotangent_groups(bars,needed_keys)
                self._accumulate_chunked(groups,cache.host)
                self.statistics['pack_oom_recoveries']=self.statistics.get('pack_oom_recoveries',0)+1
                self.statistics['device_cotangent_host_regions']=self.statistics.get('device_cotangent_host_regions',0)+1
            success=True
            return direct
        finally:
            bars=None;value=bar=None
            if not success:direct.clear()
            self._clear_region(region)

    def _reverse_cached(self,tasks,needed_keys,consume):
        from .device_cotangents_gpu import DeviceCotangents
        needed_keys=set(needed_keys)
        cache=DeviceCotangents(self.cotangent_limit,self.statistics)
        self._current_cotangents=cache
        try:
            for key,seed in tasks:
                while True:
                    retry=False;self._cached_region_committing=False
                    try:
                        direct=self._region_cotangents(key,seed,needed_keys)
                    except cp.cuda.memory.OutOfMemoryError as error:
                        if self._cached_region_committing or not cache.live:raise
                        # Never retry after starting a host commit: even
                        # the preceding cache flush could fail part-way.
                        error.__traceback__=None;retry=True
                    if retry:
                        cache.flush();_local.stream.synchronize()
                        _local.pool.free_all_blocks(stream=_local.stream)
                        self.statistics['device_cotangent_memory_retries']+=1
                        continue
                    break
                try:
                    for index in sorted(direct):cache.add(index,direct[index])
                finally:direct.clear()
                if consume:del self.regions[key]
            cache.flush()
            return [(key,cache.host[key] if key in cache.host else
                np.zeros_like(self.host_inputs[key][0])) for key in sorted(needed_keys)]
        except BaseException as error:
            recipe=self.regions.get(key)
            context=dict(region=int(key),kind=(recipe.spec.get('kind','triples_sources') if recipe is not None else 'consumed_region'),
                pool_used_bytes=_local.pool.used_bytes(),pool_reserved_bytes=_local.pool.total_bytes(),
                pool_limit_bytes=_local.pool.get_limit(),replay_count=self.statistics['region_replays'])
            self.statistics['last_failed_region']=context
            error.add_note('Cached checkpoint source reverse context: '+str(context))
            raise
        finally:
            cache.discard();self._current_cotangents=None
            self._cached_region_committing=False

    def discard(self,keys):
        for key in keys:self.regions.pop(key,None)

    def close(self):
        self._evict_graphs()
        self.regions.clear();self.reads.clear();self.inputs.clear();self.host_inputs.clear()
        self.statistics['device_read_cache_bytes']=0
        self.cached_bytes=self.host_bytes=0
        self.statistics.update(device_input_cache_bytes=0,host_input_bytes=0,mapped_host_input_bytes=0)
