"""
Control Flow Graph Construction for Python 3.12 Bytecode

Handles:
- Basic block identification (leaders)
- Edge construction (fall-through, jumps, conditionals)
- CACHE instruction handling
- Exception table parsing
"""

import dis
import types
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple
from enum import Enum, auto

try:
    import networkx as nx
except ImportError:
    nx = None  # Graceful degradation


class EdgeType(Enum):
    """Types of edges between basic blocks."""
    FALL = auto()        # Sequential fall-through
    JUMP = auto()        # Unconditional jump
    TRUE = auto()        # Conditional branch - true
    FALSE = auto()       # Conditional branch - false
    EXHAUSTED = auto()   # FOR_ITER loop exhausted
    NEXT = auto()        # FOR_ITER continue
    EXCEPTION = auto()   # Exception handler


@dataclass
class BasicBlock:
    """
    A basic block in the CFG.

    Contains a sequence of instructions with a single entry point
    and single exit point. No branches occur within a block.
    """
    id: int
    start_offset: int
    end_offset: int
    instructions: List[dis.Instruction] = field(default_factory=list)
    successors: List['BasicBlock'] = field(default_factory=list)
    predecessors: List['BasicBlock'] = field(default_factory=list)
    edge_types: Dict[int, EdgeType] = field(default_factory=dict)  # block_id -> type
    is_entry: bool = False
    is_exit: bool = False
    is_exception_handler: bool = False
    exception_target_depth: int = 0  # For try/except matching

    @property
    def last_instruction(self) -> Optional[dis.Instruction]:
        """Get the last non-CACHE instruction in this block."""
        for instr in reversed(self.instructions):
            if instr.opname != 'CACHE':
                return instr
        return None

    @property
    def first_instruction(self) -> Optional[dis.Instruction]:
        """Get the first non-CACHE instruction."""
        for instr in self.instructions:
            if instr.opname != 'CACHE':
                return instr
        return None

    def __repr__(self) -> str:
        first = self.first_instruction
        opname = first.opname if first else "EMPTY"
        return f"Block({self.id}, {self.start_offset}-{self.end_offset}, {opname})"

    def __hash__(self) -> int:
        return self.id


@dataclass
class CFG:
    """
    Control Flow Graph representation.

    Contains all basic blocks and provides graph operations
    via networkx for dominator analysis.
    """
    blocks: Dict[int, BasicBlock] = field(default_factory=dict)  # offset -> block
    entry_block: Optional[BasicBlock] = None
    exit_blocks: List[BasicBlock] = field(default_factory=list)
    exception_entries: List[Tuple[int, int, int, int, bool]] = field(default_factory=list)
    _graph: Optional['nx.DiGraph'] = None

    @property
    def graph(self) -> Optional['nx.DiGraph']:
        """Get or build NetworkX graph for algorithms."""
        if self._graph is None and nx is not None:
            self._graph = nx.DiGraph()
            for block in self.blocks.values():
                self._graph.add_node(block.id)
                for succ in block.successors:
                    edge_type = block.edge_types.get(succ.id, EdgeType.FALL)
                    self._graph.add_edge(block.id, succ.id, type=edge_type)
        return self._graph

    def get_block_at_offset(self, offset: int) -> Optional[BasicBlock]:
        """Find the block containing the given offset."""
        for block in self.blocks.values():
            if block.start_offset <= offset <= block.end_offset:
                return block
        return None

    def block_by_start(self, offset: int) -> Optional[BasicBlock]:
        """Get block that starts at the given offset."""
        return self.blocks.get(offset)


class CFGBuilder:
    """
    Builds a Control Flow Graph from Python 3.12 bytecode.

    Strategy:
    1. Find leaders (block start points)
    2. Create blocks between leaders
    3. Build edges based on instruction types
    4. Parse exception table for try/except handlers
    """

    # Jump instructions and their edge behavior
    UNCONDITIONAL_JUMPS = {'JUMP_FORWARD', 'JUMP_BACKWARD', 'JUMP_BACKWARD_NO_INTERRUPT'}
    CONDITIONAL_JUMPS = {'POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                         'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE',
                         'JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP'}
    RETURN_OPS = {'RETURN_VALUE', 'RETURN_CONST'}  # RETURN_GENERATOR is preamble, not exit
    RAISE_OPS = {'RAISE_VARARGS', 'RERAISE'}

    # Python 3.12 CACHE counts per instruction
    CACHE_COUNTS = {
        'LOAD_GLOBAL': 4,
        'LOAD_ATTR': 9,
        'STORE_ATTR': 4,
        'LOAD_SUPER_ATTR': 9,
        'CALL': 3,
        'CALL_KW': 3,
        'BINARY_OP': 1,
        'COMPARE_OP': 1,
        'BINARY_SUBSCR': 1,
        'STORE_SUBSCR': 1,
        'UNPACK_SEQUENCE': 1,
        'FOR_ITER': 1,
        'LOAD_METHOD': 9,
        'SEND': 1,
        'TO_BOOL': 3,
        'CONTAINS_OP': 1,
    }

    def __init__(self):
        self.instructions: List[dis.Instruction] = []
        self.offset_to_idx: Dict[int, int] = {}
        self.leaders: Set[int] = set()
        self.blocks: Dict[int, BasicBlock] = {}
        self.exception_handlers: List[Tuple[int, int, int, int, bool]] = []

    def build_cfg(self, code: types.CodeType) -> CFG:
        """
        Build CFG from a code object.

        Args:
            code: Python code object

        Returns:
            CFG with blocks and edges constructed
        """
        # Get instructions (including CACHE)
        self.instructions = list(dis.get_instructions(code))

        # Build offset -> index mapping
        self.offset_to_idx = {instr.offset: i for i, instr in enumerate(self.instructions)}

        # Parse exception table
        self._parse_exception_table(code)

        # Find leaders
        self._find_leaders()

        # Create blocks
        self._create_blocks()

        # Build edges
        self._build_edges()

        # Build CFG object
        cfg = CFG(
            blocks=self.blocks,
            exception_entries=self.exception_handlers,
        )

        # Set entry/exit blocks
        if self.blocks:
            min_offset = min(self.blocks.keys())
            cfg.entry_block = self.blocks[min_offset]
            cfg.entry_block.is_entry = True

            for block in self.blocks.values():
                if not block.successors:
                    cfg.exit_blocks.append(block)
                    block.is_exit = True

        return cfg

    def _parse_exception_table(self, code: types.CodeType):
        """Parse co_exceptiontable for try/except handlers."""
        self.exception_handlers = []

        # Python 3.11+ exception table format
        try:
            if hasattr(dis, '_parse_exception_table'):
                for entry in dis._parse_exception_table(code):
                    # entry: ExceptionTableEntry(start, end, target, depth, lasti)
                    self.exception_handlers.append((
                        entry.start, entry.end, entry.target,
                        entry.depth, entry.lasti
                    ))
        except (AttributeError, TypeError):
            pass  # Older Python or no exception table

    def _find_leaders(self):
        """
        Find all block leaders (block start points).

        Leaders are:
        1. First instruction (offset 0)
        2. Jump targets
        3. Instructions after jumps/returns
        4. Exception handler targets
        """
        self.leaders = set()

        if not self.instructions:
            return

        # Rule 1: First instruction
        self.leaders.add(0)

        for i, instr in enumerate(self.instructions):
            # Skip CACHE instructions
            if instr.opname == 'CACHE':
                continue

            opname = instr.opname

            # Rule 2 & 3: Jump targets and instructions after jumps
            if opname in self.UNCONDITIONAL_JUMPS:
                # Target is a leader
                if instr.argval is not None:
                    self.leaders.add(instr.argval)
                # Next instruction is a leader (if exists)
                next_offset = self._next_real_offset(instr.offset)
                if next_offset is not None:
                    self.leaders.add(next_offset)

            elif opname in self.CONDITIONAL_JUMPS:
                # Target is a leader
                if instr.argval is not None:
                    self.leaders.add(instr.argval)
                # Fall-through is also a leader
                next_offset = self._next_real_offset(instr.offset)
                if next_offset is not None:
                    self.leaders.add(next_offset)

            elif opname == 'FOR_ITER':
                # Target (exhausted) is a leader
                if instr.argval is not None:
                    self.leaders.add(instr.argval)
                # Continue (next) is also a leader
                next_offset = self._next_real_offset(instr.offset)
                if next_offset is not None:
                    self.leaders.add(next_offset)

            elif opname in self.RETURN_OPS | self.RAISE_OPS:
                # Next instruction is a leader (unreachable but still valid)
                next_offset = self._next_real_offset(instr.offset)
                if next_offset is not None:
                    self.leaders.add(next_offset)

        # Rule 4: Exception handler targets
        for start, end, target, depth, lasti in self.exception_handlers:
            self.leaders.add(target)

    def _next_real_offset(self, current_offset: int) -> Optional[int]:
        """Get the offset of the next non-CACHE instruction."""
        idx = self.offset_to_idx.get(current_offset)
        if idx is None:
            return None

        for i in range(idx + 1, len(self.instructions)):
            instr = self.instructions[i]
            if instr.opname != 'CACHE':
                return instr.offset
        return None

    def _create_blocks(self):
        """Create basic blocks from leaders."""
        self.blocks = {}

        if not self.leaders:
            return

        # Sort leaders to process in order
        sorted_leaders = sorted(self.leaders)

        for i, start_offset in enumerate(sorted_leaders):
            # Determine end offset (start of next block or end of code)
            if i + 1 < len(sorted_leaders):
                # Find the offset just before the next leader
                next_leader = sorted_leaders[i + 1]
                end_offset = self._offset_before(next_leader)
            else:
                # Last block - goes to end of instructions
                end_offset = self.instructions[-1].offset if self.instructions else start_offset

            # Collect instructions in this block
            block_instrs = []
            for instr in self.instructions:
                if start_offset <= instr.offset <= end_offset:
                    block_instrs.append(instr)

            # Create block
            block = BasicBlock(
                id=start_offset,  # Use start offset as ID
                start_offset=start_offset,
                end_offset=end_offset,
                instructions=block_instrs,
            )

            # Check if this is an exception handler
            for start, end, target, depth, lasti in self.exception_handlers:
                if target == start_offset:
                    block.is_exception_handler = True
                    block.exception_target_depth = depth
                    break

            self.blocks[start_offset] = block

    def _offset_before(self, target_offset: int) -> int:
        """Get the last instruction offset before target_offset."""
        prev_offset = 0
        for instr in self.instructions:
            if instr.offset >= target_offset:
                return prev_offset
            prev_offset = instr.offset
        return prev_offset

    def _build_edges(self):
        """Build edges between basic blocks based on control flow."""
        for block in self.blocks.values():
            last = block.last_instruction
            if last is None:
                continue

            opname = last.opname

            if opname in self.UNCONDITIONAL_JUMPS:
                # Single edge to jump target
                target_block = self.blocks.get(last.argval)
                if target_block:
                    self._add_edge(block, target_block, EdgeType.JUMP)

            elif opname in {'POP_JUMP_IF_FALSE', 'POP_JUMP_IF_NONE'}:
                # False branch to target, true falls through
                target_block = self.blocks.get(last.argval)
                fall_offset = self._next_real_offset(last.offset)
                fall_block = self.blocks.get(fall_offset) if fall_offset else None

                if target_block:
                    self._add_edge(block, target_block, EdgeType.FALSE)
                if fall_block:
                    self._add_edge(block, fall_block, EdgeType.TRUE)

            elif opname in {'POP_JUMP_IF_TRUE', 'POP_JUMP_IF_NOT_NONE'}:
                # True branch to target, false falls through
                target_block = self.blocks.get(last.argval)
                fall_offset = self._next_real_offset(last.offset)
                fall_block = self.blocks.get(fall_offset) if fall_offset else None

                if target_block:
                    self._add_edge(block, target_block, EdgeType.TRUE)
                if fall_block:
                    self._add_edge(block, fall_block, EdgeType.FALSE)

            elif opname in {'JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP'}:
                # Short-circuit evaluation - both paths
                target_block = self.blocks.get(last.argval)
                fall_offset = self._next_real_offset(last.offset)
                fall_block = self.blocks.get(fall_offset) if fall_offset else None

                edge_true = EdgeType.TRUE if 'TRUE' in opname else EdgeType.FALSE
                edge_false = EdgeType.FALSE if 'TRUE' in opname else EdgeType.TRUE

                if target_block:
                    self._add_edge(block, target_block, edge_true)
                if fall_block:
                    self._add_edge(block, fall_block, edge_false)

            elif opname == 'FOR_ITER':
                # Exhausted to target, continue to next
                target_block = self.blocks.get(last.argval)
                fall_offset = self._next_real_offset(last.offset)
                fall_block = self.blocks.get(fall_offset) if fall_offset else None

                if target_block:
                    self._add_edge(block, target_block, EdgeType.EXHAUSTED)
                if fall_block:
                    self._add_edge(block, fall_block, EdgeType.NEXT)

            elif opname in self.RETURN_OPS | self.RAISE_OPS:
                # No successors - exit block
                pass

            else:
                # Fall through to next block
                fall_offset = self._next_real_offset(block.end_offset)
                if fall_offset:
                    fall_block = self.blocks.get(fall_offset)
                    if fall_block:
                        self._add_edge(block, fall_block, EdgeType.FALL)

        # Add exception edges
        for start, end, target, depth, lasti in self.exception_handlers:
            handler_block = self.blocks.get(target)
            if handler_block:
                # Find all blocks in the try range
                for block in self.blocks.values():
                    if start <= block.start_offset < end:
                        self._add_edge(block, handler_block, EdgeType.EXCEPTION)

    def _add_edge(self, from_block: BasicBlock, to_block: BasicBlock, edge_type: EdgeType):
        """Add an edge between two blocks."""
        if to_block not in from_block.successors:
            from_block.successors.append(to_block)
            to_block.predecessors.append(from_block)
        from_block.edge_types[to_block.id] = edge_type


def dump_cfg(cfg: CFG, include_instructions: bool = False) -> str:
    """
    Dump CFG to string for debugging.

    Args:
        cfg: CFG to dump
        include_instructions: Whether to include instruction listing

    Returns:
        String representation of CFG
    """
    lines = []
    lines.append(f"CFG: {len(cfg.blocks)} blocks")
    lines.append(f"Entry: {cfg.entry_block.id if cfg.entry_block else 'None'}")
    lines.append(f"Exits: {[b.id for b in cfg.exit_blocks]}")
    lines.append("")

    for offset in sorted(cfg.blocks.keys()):
        block = cfg.blocks[offset]
        flags = []
        if block.is_entry:
            flags.append("ENTRY")
        if block.is_exit:
            flags.append("EXIT")
        if block.is_exception_handler:
            flags.append("HANDLER")

        lines.append(f"Block {block.id} ({block.start_offset}-{block.end_offset}) {' '.join(flags)}")

        if include_instructions:
            for instr in block.instructions:
                if instr.opname != 'CACHE':
                    lines.append(f"  {instr.offset:4d}  {instr.opname:20s} {str(instr.argval)[:30]}")

        if block.successors:
            succ_str = ", ".join(
                f"{s.id}({block.edge_types.get(s.id, EdgeType.FALL).name})"
                for s in block.successors
            )
            lines.append(f"  -> {succ_str}")
        lines.append("")

    return "\n".join(lines)
