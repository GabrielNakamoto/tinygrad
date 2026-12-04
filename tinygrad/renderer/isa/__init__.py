import itertools, heapq
from typing import Callable
from tinygrad.dtype import DType, AddrSpace, dtypes
from tinygrad.uop.ops import UOp, Ops, PatternMatcher
from tinygrad.renderer import Renderer

def physical_reg(u:UOp) -> UOp|None:
  from tinygrad.renderer.isa.rdna3 import physical_reg as rdna3_reg
  from tinygrad.renderer.isa.x86 import physical_reg as x86_reg
  return r if (r:=rdna3_reg(u)) is not None else x86_reg(u)

def vreg(slot:int, dtype:DType, choices:tuple[UOp, ...], name:str="vreg", shape=()) -> tuple[UOp, ...]:
  return UOp.param(slot, dtype, shape, name=name, addrspace=AddrSpace.REG), UOp(Ops.STACK, src=choices)

class IselContext:
  def __init__(self, sink:UOp|None=None):
    self.reg_n = itertools.count()
    # register buffers indexed at runtime can't be split into one register per element
    self.indexed_regs = {u.src[0].without_after for u in sink.toposort() if u.op is Ops.INDEX and u.addrspace is AddrSpace.REG
                         and (u.src[1].src[0] if u.src[1].op is Ops.CAST else u.src[1]).op is not Ops.CONST} if sink is not None else set()
  def vreg(self, dtype:DType, choices:tuple[UOp, ...], shape=()): return vreg(next(self.reg_n), dtype, choices, shape=shape)

# the registers an ins defines exist in the src of NATIVE, with additional definitions in an AFTER
def regs(u:UOp) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG: return (r,) if (r:=physical_reg(u)) is not None else ()
  if u.op is not Ops.CALL: return ()
  src = u.body.src[0]
  return src.src if src.op is Ops.AFTER else (src,)

def vdef(u:UOp) -> UOp|None:
  # a BITCAST or CAST that survives isel is no instruction, it reads the register of its source
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST}: return vdef(u.src[0])
  if u.op is Ops.PARAM and u.addrspace is AddrSpace.REG: return u
  operands = regs(u)
  return operands[0] if operands and operands[0].addrspace is AddrSpace.REG else None

def rdef(u:UOp) -> UOp|None: return physical_reg(p) if (p:=vdef(u)) is not None else None

def register_choices(u:UOp) -> dict[UOp, tuple[UOp, ...]]:
  operands = regs(u)
  return {p:(r,) if (r:=physical_reg(p)) is not None else operands[i+1].src
          for i,p in enumerate(operands) if p.op in (Ops.PARAM, Ops.BUFFER) and p.addrspace is AddrSpace.REG}

# list schedule each straight line block: issue the first ready instruction in program order, stall only when none is ready
# fences (control flow, side effects, physical registers) stay in place and bound the blocks
def is_fence(u:UOp) -> bool:
  if u.op in (Ops.CAST, Ops.BITCAST, Ops.CONST, Ops.AFTER): return False
  return u.op is not Ops.CALL or u.dtype is dtypes.void or any(physical_reg(p) is not None for p in register_choices(u))

def schedule_block(block:list[UOp], latency:Callable[[UOp], int]) -> list[UOp]:
  pos = {u:i for i,u in enumerate(block)}
  deps: list[set[int]] = [{pos[s] for s in u.src if s in pos} for u in block]
  last_def: dict[UOp, int] = {}
  readers: dict[UOp, list[int]] = {}
  # a virtual register defined in place orders after its earlier readers and definition
  for i,u in enumerate(block):
    for v in {v for s in u.src if (v:=vdef(s)) is not None}:
      if v in last_def: deps[i].add(last_def[v])
      readers.setdefault(v, []).append(i)
    for v in register_choices(u):
      deps[i].update(j for j in readers.get(v, []) + ([last_def[v]] if v in last_def else []) if j != i)
      last_def[v], readers[v] = i, []
  succs: list[list[int]] = [[] for _ in block]
  for i,d in enumerate(deps):
    for j in d: succs[j].append(i)
  indeg, ready_at = [len(d) for d in deps], [0]*len(block)
  waiting, avail, out, t = [(0, i) for i in range(len(block)) if not deps[i]], list[int](), list[UOp](), 0
  heapq.heapify(waiting)
  while waiting or avail:
    while waiting and waiting[0][0] <= t: heapq.heappush(avail, heapq.heappop(waiting)[1])
    if not avail:
      t = waiting[0][0]
      continue
    out.append(u:=block[i:=heapq.heappop(avail)])
    issue, lat = t, latency(u)
    t += lat > 0
    for j in succs[i]:
      ready_at[j], indeg[j] = max(ready_at[j], issue+lat), indeg[j]-1
      if indeg[j] == 0: heapq.heappush(waiting, (ready_at[j], j))
  assert len(out) == len(block)
  return out

def list_schedule(uops:list[UOp], latency:Callable[[UOp], int]) -> list[UOp]:
  out, block = list[UOp](), list[UOp]()
  for u in uops:
    if is_fence(u):
      out += schedule_block(block, latency) + [u]
      block = []
    else: block.append(u)
  return out + schedule_block(block, latency)

class LinearContext:
  def __init__(self, ren:'ISARenderer'): self.ren, self.stack_size = ren, 0
  def insert_linearized(self, uops:list[UOp]) -> list[UOp]: return uops
  def schedule(self, uops:list[UOp]) -> list[UOp]: return uops
  def assign_spill_slot(self, r:UOp) -> int: raise NotImplementedError("arch specific")

class ISARenderer(Renderer):
  pre_isel_matcher: PatternMatcher
  isel_matcher: PatternMatcher
  pre_regalloc_matcher: PatternMatcher
  post_regalloc_matcher: PatternMatcher
  linear_ctx_type: type[LinearContext] = LinearContext

  def is_two_address(self, x:UOp) -> bool: return False
  def spill(self, spill_slot:int, x:UOp) -> UOp: raise NotImplementedError("arch specific")
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: raise NotImplementedError("arch specific")
