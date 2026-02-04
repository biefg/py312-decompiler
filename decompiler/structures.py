"""
Control Flow Structure Detection

Detects high-level control structures from CFG:
- Loops (for, while)
- Conditionals (if/elif/else)
- Try/Except blocks
- With statements

Uses dominator analysis via NetworkX.
"""

import dis
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple, Union
from enum import Enum, auto

try:
    import networkx as nx
except ImportError:
    nx = None

from .cfg import BasicBlock, CFG, EdgeType


class LoopType(Enum):
    """Types of loop structures."""
    FOR = auto()
    WHILE = auto()
    WHILE_TRUE = auto()  # Infinite loop with break


class ConditionType(Enum):
    """Types of conditional structures."""
    IF = auto()
    IF_ELSE = auto()
    IF_ELIF = auto()
    IF_ELIF_ELSE = auto()
    TERNARY = auto()


@dataclass
class Loop:
    """
    Detected loop structure.

    Attributes:
        header: Block that contains the loop condition
        body_blocks: Set of block IDs in the loop body
        back_edge_source: Block that jumps back to header
        exit_block: Block after the loop
        loop_type: FOR, WHILE, or WHILE_TRUE
        iterator: Expression for iteration (for loops)
        condition: Loop condition expression
    """
    header: BasicBlock
    body_blocks: Set[int] = field(default_factory=set)
    back_edge_source: Optional[BasicBlock] = None
    exit_block: Optional[BasicBlock] = None
    loop_type: LoopType = LoopType.WHILE
    iterator: Optional[str] = None
    condition: Optional[str] = None
    nested_loops: List['Loop'] = field(default_factory=list)

    @property
    def all_blocks(self) -> Set[int]:
        """Get all block IDs including header."""
        return self.body_blocks | {self.header.id}


@dataclass
class Conditional:
    """
    Detected conditional structure.

    Attributes:
        condition_block: Block containing the if condition
        true_blocks: Blocks in the true branch
        false_blocks: Blocks in the false branch (else/elif)
        merge_block: Block where branches reunite
        condition_type: Type of conditional
        elif_chains: List of (condition_block, body_blocks) for elifs
    """
    condition_block: BasicBlock
    true_blocks: Set[int] = field(default_factory=set)
    false_blocks: Set[int] = field(default_factory=set)
    merge_block: Optional[BasicBlock] = None
    condition_type: ConditionType = ConditionType.IF
    elif_chains: List[Tuple[BasicBlock, Set[int]]] = field(default_factory=list)
    condition: Optional[str] = None
    nested_conditionals: List['Conditional'] = field(default_factory=list)


@dataclass
class TryExcept:
    """
    Detected try/except structure.

    Attributes:
        try_blocks: Blocks in the try body
        except_handlers: List of (handler_block, exception_type, body_blocks)
        else_blocks: Blocks in the else clause (if present)
        finally_blocks: Blocks in the finally clause (if present)
    """
    try_blocks: Set[int] = field(default_factory=set)
    except_handlers: List[Tuple[BasicBlock, Optional[str], Set[int]]] = field(default_factory=list)
    else_blocks: Set[int] = field(default_factory=set)
    finally_blocks: Set[int] = field(default_factory=set)
    entry_block: Optional[BasicBlock] = None


@dataclass
class StructureTree:
    """
    Hierarchical structure representation.

    Structures can be nested within each other.
    """
    structures: List[Union[Loop, Conditional, TryExcept]] = field(default_factory=list)
    block_to_structure: Dict[int, Union[Loop, Conditional, TryExcept]] = field(default_factory=dict)


class StructureDetector:
    """
    Detects control flow structures from a CFG.

    Uses dominator analysis to find:
    1. Loops (via back edges)
    2. Conditionals (via 2-successor blocks)
    3. Try/Except (via exception table)
    """

    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.loops: List[Loop] = []
        self.conditionals: List[Conditional] = []
        self.try_excepts: List[TryExcept] = []
        self.dominators: Dict[int, int] = {}  # block -> immediate dominator
        self.post_dominators: Dict[int, int] = {}  # block -> immediate post-dominator

    def detect_all(self) -> StructureTree:
        """
        Detect all control flow structures.

        Returns:
            StructureTree with all detected structures
        """
        if nx is None or self.cfg.graph is None:
            return StructureTree()

        # Compute dominators
        self._compute_dominators()

        # Detect structures in order
        self._detect_loops()
        self._detect_conditionals()
        self._detect_try_excepts()

        # Build structure tree
        tree = StructureTree(
            structures=self.loops + self.conditionals + self.try_excepts
        )

        # Map blocks to structures
        for loop in self.loops:
            for block_id in loop.all_blocks:
                tree.block_to_structure[block_id] = loop
        for cond in self.conditionals:
            for block_id in cond.true_blocks | cond.false_blocks | {cond.condition_block.id}:
                if block_id not in tree.block_to_structure:
                    tree.block_to_structure[block_id] = cond
        for te in self.try_excepts:
            for block_id in te.try_blocks:
                if block_id not in tree.block_to_structure:
                    tree.block_to_structure[block_id] = te

        return tree

    def _compute_dominators(self):
        """Compute immediate dominators using NetworkX."""
        graph = self.cfg.graph
        if graph is None or self.cfg.entry_block is None:
            return

        # Forward dominators
        try:
            self.dominators = nx.immediate_dominators(graph, self.cfg.entry_block.id)
        except (nx.NetworkXError, KeyError):
            self.dominators = {}

        # Post-dominators (reverse graph from exit)
        # Use the first exit block as the exit point
        if self.cfg.exit_blocks:
            reverse_graph = graph.reverse()
            exit_id = self.cfg.exit_blocks[0].id
            try:
                self.post_dominators = nx.immediate_dominators(reverse_graph, exit_id)
            except (nx.NetworkXError, KeyError):
                self.post_dominators = {}

    def _detect_loops(self):
        """
        Detect loops via back edges.

        A back edge is an edge A -> B where B dominates A.
        B is the loop header, A is the loop tail.
        """
        graph = self.cfg.graph
        if graph is None:
            return

        self.loops = []

        # Find back edges
        for u, v in graph.edges():
            # Check if v dominates u (back edge)
            if self._dominates(v, u):
                # Found a loop: v is header, u is tail
                header = self.cfg.blocks.get(v)
                tail = self.cfg.blocks.get(u)

                if header and tail:
                    loop = self._build_loop(header, tail)
                    self.loops.append(loop)

        # Sort loops by header offset (outer loops first)
        self.loops.sort(key=lambda l: l.header.start_offset)

        # Detect nested loops
        for i, outer in enumerate(self.loops):
            for inner in self.loops[i+1:]:
                if inner.header.id in outer.body_blocks:
                    outer.nested_loops.append(inner)

    def _dominates(self, a: int, b: int) -> bool:
        """Check if block a dominates block b."""
        if a == b:
            return True
        current = b
        while current in self.dominators:
            idom = self.dominators[current]
            if idom == a:
                return True
            if idom == current:  # Reached root
                break
            current = idom
        return False

    def _build_loop(self, header: BasicBlock, tail: BasicBlock) -> Loop:
        """
        Build loop structure from header and tail blocks.

        Collects all blocks that can reach the tail without
        going through the back edge.
        """
        loop = Loop(
            header=header,
            back_edge_source=tail,
        )

        # Determine loop type based on header instruction
        header_last = header.last_instruction
        if header_last:
            if header_last.opname == 'FOR_ITER':
                loop.loop_type = LoopType.FOR
            elif header_last.opname in ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                                         'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE'):
                loop.loop_type = LoopType.WHILE
            elif header_last.opname in ('JUMP_BACKWARD', 'JUMP_FORWARD'):
                loop.loop_type = LoopType.WHILE_TRUE

        # Find exit block (where FOR_ITER/conditional jumps to on exit)
        for succ in header.successors:
            edge_type = header.edge_types.get(succ.id)
            if edge_type in (EdgeType.EXHAUSTED, EdgeType.FALSE):
                loop.exit_block = succ
                break

        # Collect body blocks (all blocks between header and tail that loop back)
        loop.body_blocks = self._collect_loop_body(header, tail)

        return loop

    def _collect_loop_body(self, header: BasicBlock, tail: BasicBlock) -> Set[int]:
        """Collect all blocks in the loop body using reverse DFS from tail."""
        body = set()
        worklist = [tail]

        while worklist:
            block = worklist.pop()
            if block.id == header.id:
                continue  # Don't go past header
            if block.id in body:
                continue

            body.add(block.id)

            # Add predecessors to worklist
            for pred in block.predecessors:
                if pred.id not in body:
                    worklist.append(pred)

        return body

    def _detect_conditionals(self):
        """
        Detect if/elif/else structures.

        A conditional starts at a block with exactly 2 successors
        where the edges are TRUE/FALSE.
        """
        self.conditionals = []

        for block in self.cfg.blocks.values():
            # Skip blocks in detected loops (will be handled within loop)
            if any(block.id in loop.all_blocks for loop in self.loops):
                # But still detect conditionals inside loop bodies
                pass

            # Check for conditional branch
            if len(block.successors) == 2:
                edge_types = [block.edge_types.get(s.id) for s in block.successors]

                # Must have TRUE/FALSE edges (not loop edges)
                if EdgeType.TRUE in edge_types and EdgeType.FALSE in edge_types:
                    cond = self._build_conditional(block)
                    if cond:
                        self.conditionals.append(cond)

        # Sort by offset
        self.conditionals.sort(key=lambda c: c.condition_block.start_offset)

    def _build_conditional(self, condition_block: BasicBlock) -> Optional[Conditional]:
        """Build conditional structure from a condition block."""
        cond = Conditional(condition_block=condition_block)

        # Find true and false branches
        true_succ = None
        false_succ = None
        for succ in condition_block.successors:
            edge_type = condition_block.edge_types.get(succ.id)
            if edge_type == EdgeType.TRUE:
                true_succ = succ
            elif edge_type == EdgeType.FALSE:
                false_succ = succ

        if not true_succ or not false_succ:
            return None

        # Find merge point (post-dominator of both branches)
        merge_block = self._find_merge_point(true_succ, false_succ)
        cond.merge_block = merge_block

        # Collect true branch blocks
        cond.true_blocks = self._collect_branch_blocks(true_succ, merge_block)

        # Collect false branch blocks
        cond.false_blocks = self._collect_branch_blocks(false_succ, merge_block)

        # Determine condition type
        if not cond.false_blocks:
            cond.condition_type = ConditionType.IF
        elif self._is_elif_chain(false_succ):
            # Check for elif chain
            cond.condition_type = ConditionType.IF_ELIF
            cond.elif_chains = self._collect_elif_chain(false_succ, merge_block)
            if cond.elif_chains and cond.elif_chains[-1][1]:
                cond.condition_type = ConditionType.IF_ELIF_ELSE
        else:
            cond.condition_type = ConditionType.IF_ELSE

        return cond

    def _find_merge_point(self, true_block: BasicBlock, false_block: BasicBlock) -> Optional[BasicBlock]:
        """Find where true and false branches merge."""
        # Use post-dominator if available
        if self.post_dominators:
            # Find common post-dominator
            true_pdom = self.post_dominators.get(true_block.id)
            false_pdom = self.post_dominators.get(false_block.id)

            if true_pdom == false_pdom and true_pdom is not None:
                return self.cfg.blocks.get(true_pdom)

        # Fallback: find first block reachable from both branches
        true_reachable = self._get_reachable(true_block)
        false_reachable = self._get_reachable(false_block)

        common = true_reachable & false_reachable
        if common:
            # Return the one with smallest offset
            return self.cfg.blocks.get(min(common))

        return None

    def _get_reachable(self, start: BasicBlock) -> Set[int]:
        """Get all blocks reachable from start via DFS."""
        reachable = set()
        worklist = [start]

        while worklist:
            block = worklist.pop()
            if block.id in reachable:
                continue
            reachable.add(block.id)

            for succ in block.successors:
                if succ.id not in reachable:
                    worklist.append(succ)

        return reachable

    def _collect_branch_blocks(self, start: BasicBlock, merge: Optional[BasicBlock]) -> Set[int]:
        """Collect all blocks in a branch up to the merge point."""
        blocks = set()
        worklist = [start]
        merge_id = merge.id if merge else None

        while worklist:
            block = worklist.pop()
            if merge_id and block.id == merge_id:
                continue
            if block.id in blocks:
                continue

            blocks.add(block.id)

            for succ in block.successors:
                if succ.id not in blocks:
                    worklist.append(succ)

        return blocks

    def _is_elif_chain(self, block: BasicBlock) -> bool:
        """Check if a block starts an elif chain."""
        if len(block.successors) != 2:
            return False
        edge_types = [block.edge_types.get(s.id) for s in block.successors]
        return EdgeType.TRUE in edge_types and EdgeType.FALSE in edge_types

    def _collect_elif_chain(self, start: BasicBlock, final_merge: Optional[BasicBlock]) -> List[Tuple[BasicBlock, Set[int]]]:
        """Collect all elif conditions and their bodies."""
        chain = []
        current = start

        while current and self._is_elif_chain(current):
            # Find true branch (elif body)
            body_start = None
            next_elif = None
            for succ in current.successors:
                edge_type = current.edge_types.get(succ.id)
                if edge_type == EdgeType.TRUE:
                    body_start = succ
                elif edge_type == EdgeType.FALSE:
                    next_elif = succ

            if body_start:
                body = self._collect_branch_blocks(body_start, final_merge)
                chain.append((current, body))

            current = next_elif

        # If there's a remaining block, check if it's a real else body
        if current and current.id != (final_merge.id if final_merge else None):
            # Check if block only contains a return (common exit point, not else)
            real_instrs = [i for i in current.instructions if i.opname != 'CACHE']
            is_return_only = (
                len(real_instrs) == 1 and
                real_instrs[0].opname in ('RETURN_CONST', 'RETURN_VALUE')
            ) or (
                len(real_instrs) == 2 and
                real_instrs[0].opname in ('LOAD_GLOBAL', 'LOAD_NAME', 'LOAD_FAST', 'LOAD_CONST') and
                real_instrs[1].opname == 'RETURN_VALUE'
            )
            if not is_return_only:
                # This block has real code, it's the else body
                else_body = self._collect_branch_blocks(current, final_merge)
                chain.append((current, else_body))

        return chain

    def _detect_try_excepts(self):
        """Detect try/except structures from exception table."""
        self.try_excepts = []

        # Group exception entries by try range
        try_ranges: Dict[Tuple[int, int], List[Tuple[int, int, bool]]] = {}
        for start, end, target, depth, lasti in self.cfg.exception_entries:
            key = (start, end)
            if key not in try_ranges:
                try_ranges[key] = []
            try_ranges[key].append((target, depth, lasti))

        for (start, end), handlers in try_ranges.items():
            te = TryExcept()

            # Find entry block
            te.entry_block = self.cfg.get_block_at_offset(start)

            # Collect try blocks
            for block in self.cfg.blocks.values():
                if start <= block.start_offset < end:
                    te.try_blocks.add(block.id)

            # Collect exception handlers
            for target, depth, lasti in handlers:
                handler_block = self.cfg.blocks.get(target)
                if handler_block:
                    # Try to determine exception type from handler code
                    exc_type = self._get_exception_type(handler_block)
                    # Collect handler body (simplified - just the handler block for now)
                    body = {handler_block.id}
                    te.except_handlers.append((handler_block, exc_type, body))

            self.try_excepts.append(te)

    def _get_exception_type(self, handler_block: BasicBlock) -> Optional[str]:
        """Try to extract exception type from handler block."""
        # Look for CHECK_EXC_MATCH or similar patterns
        for instr in handler_block.instructions:
            if instr.opname == 'CHECK_EXC_MATCH':
                # The exception type should be on the stack before this
                # Would need stack simulation to get the actual type
                return None
            elif instr.opname == 'LOAD_GLOBAL' and instr.argval:
                # Common pattern: LOAD_GLOBAL ExceptionType; CHECK_EXC_MATCH
                return instr.argval
        return None


def dump_structures(detector: StructureDetector) -> str:
    """Dump detected structures for debugging."""
    lines = []

    lines.append(f"=== Loops ({len(detector.loops)}) ===")
    for loop in detector.loops:
        lines.append(f"  {loop.loop_type.name} at {loop.header.id}")
        lines.append(f"    Body: {sorted(loop.body_blocks)}")
        if loop.exit_block:
            lines.append(f"    Exit: {loop.exit_block.id}")
        if loop.nested_loops:
            lines.append(f"    Nested: {[l.header.id for l in loop.nested_loops]}")

    lines.append(f"\n=== Conditionals ({len(detector.conditionals)}) ===")
    for cond in detector.conditionals:
        lines.append(f"  {cond.condition_type.name} at {cond.condition_block.id}")
        lines.append(f"    True: {sorted(cond.true_blocks)}")
        lines.append(f"    False: {sorted(cond.false_blocks)}")
        if cond.merge_block:
            lines.append(f"    Merge: {cond.merge_block.id}")

    lines.append(f"\n=== Try/Except ({len(detector.try_excepts)}) ===")
    for te in detector.try_excepts:
        lines.append(f"  Try blocks: {sorted(te.try_blocks)}")
        for handler, exc_type, body in te.except_handlers:
            lines.append(f"    Handler at {handler.id}: {exc_type or 'bare except'}")

    return "\n".join(lines)
