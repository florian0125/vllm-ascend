"""Actual dispatcher with a test-only ACL DSO; run in an isolated process."""
import ctypes
import os
import numpy as np
import _native_dispatch_fixture as fixture
from _vllm_ascend_lrc import NativeCpuDispatcher, NativeHostPlanner, Policy

acl=ctypes.CDLL('libascendcl.so');acl.fake_order_size.restype=ctypes.c_size_t
acl.fake_order_at.argtypes=[ctypes.c_size_t];acl.fake_order_at.restype=ctypes.c_size_t
addr=lambda x:x.ctypes.data
sources=[np.full((4,64),13,dtype=np.uint8),np.full((4,64),29,dtype=np.uint8)]
for field in sources:
 for e in range(4):field[e]+=e
destinations=[np.zeros((1,64),dtype=np.uint8) for _ in sources]
poll_cpu, completion_cpu, dma_cpu = sorted(os.sched_getaffinity(0))[:3]
engine=NativeCpuDispatcher(fixture.api(),1,2,poll_cpu,completion_cpu)
engine.configure_dma(dma_cpu,3)
layer=engine.add_dma_layer([[addr(x[e]) for e in range(4)] for x in sources],[[addr(x[0])] for x in destinations],[64,64],4,1)
owners=[]
def channel(e,prefetch=False,dependency=None):
 flag=np.zeros(1,np.uint32);ids=np.array([[e]],np.int64);weights=np.ones((1,1),np.float32)
 mapping=np.array([0,-1,-1,-1],np.int32);dmapping=mapping.copy();ready=np.zeros(1,np.uint64);done=np.zeros(1,np.uint64)
 state=Policy(1,4,32,.9,1.,.5,.3,.01,False)
 planner=NativeHostPlanner(4,1,0,2,3,1,state,[0.]*4)
 task=fixture.task();taskaddr=fixture.address(task)
 if prefetch:
  args=(addr(flag),addr(ids),addr(weights),addr(mapping),addr(ready),1,1,0,8,4,1,planner)
  index=engine.add_prefetch(*args) if dependency is None else engine.add_prefetch_after(*args,dependency)
 else:index=engine.add(addr(flag),taskaddr,(fixture.entry(),taskaddr),addr(ids),addr(weights),addr(mapping),addr(done),addr(ready),1,1,0,8,4,planner)
 engine.bind_dma_channel(index,layer,addr(dmapping),dmapping.nbytes)
 result=(index,flag,ids,weights,mapping,dmapping,ready,done,state,planner,task)
 owners.append(result);return result
try:
 demand=channel(2);prefetch=channel(3,True,demand[0])
 engine.set_dma_capture(True)
 # Intentionally advance prefetch first: this generation must still wait for demand.
 prefetch[1][0]=1;demand[1][0]=1
 assert fixture.wait_value_holding_gil(addr(prefetch[6]),1),'DMA required Python/GIL'
 assert fixture.wait_value_holding_gil(addr(demand[7]),1)
 assert demand[5].tolist()==[-1,-1,0,-1];assert prefetch[5].tolist()==[-1,-1,-1,0]
 for src,dst in zip(sources,destinations):assert np.array_equal(src[3],dst[0])
 engine.set_dma_capture(False)
 assert engine.dma_stats()==(2,2,4),engine.dma_stats()
 order=[acl.fake_order_at(i) for i in range(acl.fake_order_size())]
 assert order.index(addr(demand[6]))<order.index(addr(prefetch[6]))
 engine.set_dma_capture(False);records=engine.dma_timings();assert records[-1]=={'written':2,'dropped':0}
 for record in records[:-1]:
  times=[record[k] for k in ('cpp_enqueue_ns','cpp_dequeue_ns','first_copy_call_enter_ns','expert_fields_return_ns','mapping_return_ns','ready_record_return_ns')]
  assert times==sorted(times),record
  assert 'python_resume_ns' not in record
 print('GIL_HELD_DMA_WEIGHTS_SCALE_MAPPING_FIFO_READY_OK',records,flush=True)
 # Resident-only demand uses the existing independent zero-transfer ready path.
 demand[6][0]=0;demand[7][0]=0;demand[1][0]=2
 assert fixture.wait_value_holding_gil(addr(demand[6]),1)
 assert fixture.wait_value_holding_gil(addr(demand[7]),1)
 assert engine.dma_stats()==(2,2,4)
 try:engine.next_weight();raise AssertionError('Python stole a native DMA job')
 except RuntimeError as e:assert 'disabled' in str(e)
 # Invalid pointer/table is rejected on cold registration before any submission.
 for args in (([[0]*4],[[1]],[64],4,1),([[1]*4],[[1]],[0],4,1),([],[],[],4,1)):
  try:engine.add_dma_layer(*args);raise AssertionError('bad table accepted')
  except ValueError:pass
 # Queue one final transfer, then close while the poll thread is still active.
 demand[2][0,0]=1;demand[3].fill(1);demand[6][0]=0;demand[7][0]=0;demand[1][0]=3
 assert fixture.wait_holding_gil(demand[10],3)
 engine.close();engine.close()
 assert demand[6][0]==1 and demand[7][0]==1
 assert engine.dma_stats()==(3,3,6)
 print('ZERO_TRANSFER_VALIDATION_CLOSE_DRAIN_IDEMPOTENT_OK',engine.stats(),engine.dma_stats(),flush=True)
finally:engine.close()


def check_npu_only():
    poll_cpu, dma_cpu = sorted(os.sched_getaffinity(0))[:2]
    dispatcher = NativeCpuDispatcher(None, 0, 2, poll_cpu, -1)
    dispatcher.configure_dma(dma_cpu, 3)
    try:
        planner = NativeHostPlanner(4, 2, 0, 0, 1, 0, None, [0.0] * 4)
        target = np.zeros((2, 64), dtype=np.uint8)
        dma_layer = dispatcher.add_dma_layer(
            [[addr(sources[0][eid]) for eid in range(4)]],
            [[addr(target[slot]) for slot in range(2)]],
            [64], 4, 2,
        )
        pf_target = np.zeros_like(target)
        pf_dma_layer = dispatcher.add_dma_layer(
            [[addr(sources[0][eid]) for eid in range(4)]],
            [[addr(pf_target[slot]) for slot in range(2)]],
            [64], 4, 2,
        )
        flag = np.zeros(1, dtype=np.uint32)
        ids = np.array([[2, 3]], dtype=np.int32)
        weights = np.ones((1, 2), dtype=np.float32)
        mapping = np.full(4, -1, dtype=np.int32)
        device_mapping = mapping.copy()
        ready = np.zeros(1, dtype=np.uint64)
        channel_args = (
            addr(flag), addr(ids), addr(weights), addr(mapping), addr(ready),
            1, 2, 0, 4, 4, planner,
        )
        demand = dispatcher.add_npu_demand(*channel_args)
        dispatcher.bind_dma_channel(demand, dma_layer, addr(device_mapping), device_mapping.nbytes)

        pf_flag = flag.copy()
        pf_ids = np.array([[1]], dtype=np.int32)
        pf_weights = np.ones((1, 1), dtype=np.float32)
        pf_mapping = mapping.copy()
        pf_device_mapping = pf_mapping.copy()
        pf_ready = ready.copy()
        expected_demand = np.array([1], dtype=np.uint32)
        prefetch = dispatcher.add_prefetch_for_generation(
            addr(pf_flag), addr(pf_ids), addr(pf_weights), addr(pf_mapping), addr(pf_ready),
            1, 1, 0, 4, 4, 1, planner, demand, addr(expected_demand),
        )
        dispatcher.bind_dma_channel(prefetch, pf_dma_layer, addr(pf_device_mapping), pf_device_mapping.nbytes)

        # Publish prefetch first so the test exercises the demand dependency.
        order_start = acl.fake_order_size()
        pf_flag[0] = 1
        flag[0] = 1
        assert fixture.wait_value_holding_gil(addr(pf_ready), 1)
        assert ready[0] == 1
        assert ids.tolist() == [[2, 3]]
        assert weights.tolist() == [[1.0, 1.0]]
        assert device_mapping.tolist() == [-1, -1, 0, 1]
        assert pf_device_mapping.tolist() == [-1, 0, -1, -1]
        np.testing.assert_array_equal(target, sources[0][[2, 3]])
        np.testing.assert_array_equal(pf_target[0], sources[0][1])
        order = [acl.fake_order_at(i) for i in range(order_start, acl.fake_order_size())]
        assert order.index(addr(ready)) < order.index(addr(pf_ready))

        # Replay with resident routes: the DMA queue signals ready without
        # writing the mapping or creating a CPU task.
        ready[0] = 0
        flag[0] = 2
        assert fixture.wait_value_holding_gil(addr(ready), 1)
        # No prediction for demand 2. Prefetch 2 belongs to demand 3.
        pf_ready[0] = 0
        ready[0] = 0
        expected_demand[0] = 3
        order_start = acl.fake_order_size()
        pf_flag[0] = 2
        flag[0] = 3
        assert fixture.wait_value_holding_gil(addr(pf_ready), 1)
        order = [acl.fake_order_at(i) for i in range(order_start, acl.fake_order_size())]
        assert order.index(addr(ready)) < order.index(addr(pf_ready))
        dispatcher.close()
        assert dispatcher.demand_stats() == (3, 2)
        assert dispatcher.prefetch_stats() == (2, 1)
        assert dispatcher.dma_stats() == (2, 3, 3)
        assert dispatcher.stats() == (0, 0)
    finally:
        dispatcher.close()


check_npu_only()


def check_mixed_cpu_dispatch():
    """Drive eager and fixed replay channels against the same logical layer."""
    from types import SimpleNamespace

    engine = NativeCpuDispatcher(fixture.api(), 1, 2, poll_cpu, completion_cpu)
    try:
        engine.configure_dma(dma_cpu, 3)
        sources = np.arange(1, 5, dtype=np.float32).reshape(4, 1)
        slots = sources[[0, 3]].copy()
        live = np.array([0, -1, -1, 1], dtype=np.int32)
        layer = engine.add_dma_layer([[addr(row) for row in sources]], [[addr(row) for row in slots]], [4], 4, 2)
        state = Policy(1, 4, 2, .9, 1., .5, .3, .01, False)
        planner = NativeHostPlanner(4, 2, 0, 2, 3, 1, state, [0.] * 4)

        def channel(capacity, eager):
            c = SimpleNamespace(flag=np.zeros(1, np.uint32), rows=np.array([capacity], np.int32),
                                ready=np.zeros(1, np.uint64), done=np.zeros(1, np.uint64),
                                ids=np.zeros((capacity, 3), np.int32), weights=np.zeros((capacity, 3), np.float32),
                                inputs=np.zeros(capacity, np.float32), output=np.zeros(capacity, np.float32),
                                mapping=live.copy(), task=fixture.task())
            fixture.set_scalar_experts(c.task, addr(c.rows), 3, addr(c.ids), addr(c.weights), addr(c.inputs), addr(c.output))
            task = fixture.address(c.task)
            optional = (addr(c.rows),) if eager else ()
            index = engine.add(addr(c.flag), task, (fixture.entry(), task), addr(c.ids), addr(c.weights),
                               addr(c.mapping), addr(c.done), addr(c.ready), capacity, 3, 0, 4, 4, planner, *optional)
            engine.bind_dma_channel(index, layer, addr(live), live.nbytes)
            return c

        eager, replay = channel(4, True), channel(2, False)
        steps = [(eager, 4), (eager, 1), (replay, 2), (replay, 2), (eager, 0), (eager, 3)]
        for step, (c, n) in enumerate(steps, 1):
            c.rows[0] = n
            routes = [0, *np.flatnonzero(live < 0)]
            c.mapping[:] = live
            c.ids[:] = 3
            c.ids[:n] = routes
            c.weights[:] = [.5, .25, .25]
            c.inputs[:] = step + np.arange(len(c.inputs))
            c.output.fill(-99)
            c.ready[0] = c.done[0] = 0
            initial_step = state.step(0)
            assert fixture.publish_and_wait_holding_gil(
                addr(c.flag), int(c.flag[0]) + 1, addr(c.ready), addr(c.done))
            assert state.step(0) == initial_step + n
            assert (c.ids[n:] == 3).all() and (c.output[n:] == -99).all()
            if n:
                assert (c.ids[:n] >= 0).sum() == n  # One CPU expert per row.
                npu = sum(slots[live[e], 0] * w for e, w in zip(routes, [.5, .25, .25]) if live[e] >= 0)
                expected = sum((e + 1) * w for e, w in zip(routes, [.5, .25, .25]))
                np.testing.assert_array_equal(c.output[:n] + npu * c.inputs[:n], expected * c.inputs[:n])
        assert engine.stats() == (len(steps), len(steps))
        assert engine.dma_stats()[0] == 5
        print("EAGER_VARIABLE_AND_FIXED_REPLAY_MIXED_GIL_HELD_OUTPUT_OK", engine.stats(), flush=True)
    finally:
        engine.close()


check_mixed_cpu_dispatch()
