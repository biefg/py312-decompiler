"""
Stack Simulation for Bytecode Decompilation

Provides symbolic stack simulation that tracks expression trees
through bytecode execution.

Key features:
- Expression tree construction from stack operations
- PhiNode handling at control flow merges
- Support for all Python 3.12 stack operations
"""

import ast
import dis
import types
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Union, Tuple
from abc import ABC, abstractmethod


@dataclass
class StackValue(ABC):
    """
    Base class for symbolic stack values.

    Stack values track how expressions are built up through
    bytecode operations.
    """

    @abstractmethod
    def to_source(self) -> str:
        """Convert to Python source string."""
        pass

    @abstractmethod
    def to_ast(self) -> ast.expr:
        """Convert to Python AST node."""
        pass

    @property
    def precedence(self) -> int:
        """Operator precedence for parenthesization."""
        return 100  # Default high precedence (no parens needed)


@dataclass
class ConstValue(StackValue):
    """A constant value."""
    value: Any

    def to_source(self) -> str:
        if self.value is None:
            return "None"
        elif self.value is True:
            return "True"
        elif self.value is False:
            return "False"
        elif isinstance(self.value, str):
            escaped = self.value.replace('\\', '\\\\').replace('"', '\\"')
            escaped = escaped.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
            return f'"{escaped}"'
        elif isinstance(self.value, bytes):
            return repr(self.value)
        elif isinstance(self.value, (int, float, complex)):
            return repr(self.value)
        elif isinstance(self.value, tuple):
            if len(self.value) == 0:
                return "()"
            elif len(self.value) == 1:
                inner = ConstValue(self.value[0]).to_source()
                return f"({inner},)"
            else:
                items = ", ".join(ConstValue(v).to_source() for v in self.value)
                return f"({items})"
        elif isinstance(self.value, frozenset):
            if len(self.value) == 0:
                return "frozenset()"
            items = ", ".join(ConstValue(v).to_source() for v in self.value)
            return f"frozenset({{{items}}})"
        else:
            return repr(self.value)

    def to_ast(self) -> ast.expr:
        return ast.Constant(value=self.value)


@dataclass
class NameValue(StackValue):
    """A name reference (variable, global, etc.)."""
    name: str
    load_type: str = "NAME"  # NAME, GLOBAL, FAST, DEREF

    def to_source(self) -> str:
        return self.name

    def to_ast(self) -> ast.expr:
        return ast.Name(id=self.name, ctx=ast.Load())


@dataclass
class AttrValue(StackValue):
    """An attribute access."""
    obj: StackValue
    attr: str

    def to_source(self) -> str:
        return f"{self._wrap(self.obj)}.{self.attr}"

    def to_ast(self) -> ast.expr:
        return ast.Attribute(
            value=self.obj.to_ast(),
            attr=self.attr,
            ctx=ast.Load()
        )

    def _wrap(self, val: StackValue) -> str:
        # Numeric literals need parentheses for attribute access
        # because "5.attr" is parsed as float literal, not attr access
        if isinstance(val, ConstValue):
            if isinstance(val.value, (int, float, complex)):
                return f"({val.to_source()})"
        # Also handle UnaryOpValue for negative numbers like -1
        if isinstance(val, UnaryOpValue):
            return f"({val.to_source()})"
        if val.precedence < self.precedence:
            return f"({val.to_source()})"
        return val.to_source()


@dataclass
class SubscriptValue(StackValue):
    """A subscript access."""
    obj: StackValue
    key: StackValue

    def to_source(self) -> str:
        return f"{self._wrap(self.obj)}[{self.key.to_source()}]"

    def to_ast(self) -> ast.expr:
        return ast.Subscript(
            value=self.obj.to_ast(),
            slice=self.key.to_ast(),
            ctx=ast.Load()
        )

    def _wrap(self, val: StackValue) -> str:
        if val.precedence < self.precedence:
            return f"({val.to_source()})"
        return val.to_source()


@dataclass
class BinaryOpValue(StackValue):
    """A binary operation."""
    left: StackValue
    op: str
    right: StackValue

    # Operator precedence
    PRECEDENCE = {
        'or': 4, 'and': 5, 'not': 6,
        'in': 7, 'not in': 7, 'is': 7, 'is not': 7,
        '<': 7, '<=': 7, '>': 7, '>=': 7, '!=': 7, '==': 7,
        '|': 8, '^': 9, '&': 10,
        '<<': 11, '>>': 11,
        '+': 12, '-': 12,
        '*': 13, '@': 13, '/': 13, '//': 13, '%': 13,
        '**': 15,
    }

    AST_OPS = {
        '+': ast.Add(), '-': ast.Sub(), '*': ast.Mult(), '/': ast.Div(),
        '//': ast.FloorDiv(), '%': ast.Mod(), '**': ast.Pow(),
        '<<': ast.LShift(), '>>': ast.RShift(),
        '|': ast.BitOr(), '^': ast.BitXor(), '&': ast.BitAnd(),
        '@': ast.MatMult(),
    }

    @property
    def precedence(self) -> int:
        return self.PRECEDENCE.get(self.op, 100)

    def to_source(self) -> str:
        left_str = self._wrap_left(self.left)
        right_str = self._wrap_right(self.right)
        return f"{left_str} {self.op} {right_str}"

    def _wrap_left(self, val: StackValue) -> str:
        if val.precedence < self.precedence:
            return f"({val.to_source()})"
        return val.to_source()

    def _wrap_right(self, val: StackValue) -> str:
        # Right side needs parens if lower or equal precedence (left associative)
        if val.precedence <= self.precedence:
            # Special case: ** is right associative
            if self.op == '**' and val.precedence == self.precedence:
                return val.to_source()
            if val.precedence < self.precedence:
                return f"({val.to_source()})"
        return val.to_source()

    def to_ast(self) -> ast.expr:
        ast_op = self.AST_OPS.get(self.op)
        if ast_op:
            return ast.BinOp(
                left=self.left.to_ast(),
                op=ast_op,
                right=self.right.to_ast()
            )
        # Fallback for unknown ops
        return ast.Name(id=self.to_source(), ctx=ast.Load())


@dataclass
class CompareValue(StackValue):
    """A comparison operation."""
    left: StackValue
    ops: List[str]
    comparators: List[StackValue]

    CMP_AST = {
        '<': ast.Lt(), '<=': ast.LtE(), '>': ast.Gt(), '>=': ast.GtE(),
        '==': ast.Eq(), '!=': ast.NotEq(),
        'in': ast.In(), 'not in': ast.NotIn(),
        'is': ast.Is(), 'is not': ast.IsNot(),
    }

    @property
    def precedence(self) -> int:
        return 7  # Comparison precedence

    def to_source(self) -> str:
        result = self.left.to_source()
        for op, comp in zip(self.ops, self.comparators):
            result += f" {op} {comp.to_source()}"
        return result

    def to_ast(self) -> ast.expr:
        return ast.Compare(
            left=self.left.to_ast(),
            ops=[self.CMP_AST.get(op, ast.Eq()) for op in self.ops],
            comparators=[c.to_ast() for c in self.comparators]
        )


@dataclass
class UnaryOpValue(StackValue):
    """A unary operation."""
    op: str  # 'not', '-', '+', '~'
    operand: StackValue

    AST_OPS = {
        'not': ast.Not(),
        '-': ast.USub(),
        '+': ast.UAdd(),
        '~': ast.Invert(),
    }

    @property
    def precedence(self) -> int:
        if self.op == 'not':
            return 6
        return 14  # Unary +, -, ~

    def to_source(self) -> str:
        op_str = f"{self.op} " if self.op == 'not' else self.op
        if self.operand.precedence < self.precedence:
            return f"{op_str}({self.operand.to_source()})"
        return f"{op_str}{self.operand.to_source()}"

    def to_ast(self) -> ast.expr:
        return ast.UnaryOp(
            op=self.AST_OPS.get(self.op, ast.UAdd()),
            operand=self.operand.to_ast()
        )


@dataclass
class CallValue(StackValue):
    """A function/method call."""
    func: StackValue
    args: List[StackValue] = field(default_factory=list)
    kwargs: List[Tuple[str, StackValue]] = field(default_factory=list)  # Ordered list of (name, value)

    def to_source(self) -> str:
        args_str = ", ".join(a.to_source() for a in self.args)
        kwargs_str = ", ".join(f"{k}={v.to_source()}" for k, v in self.kwargs)
        all_args = ", ".join(filter(None, [args_str, kwargs_str]))
        return f"{self.func.to_source()}({all_args})"

    def to_ast(self) -> ast.expr:
        return ast.Call(
            func=self.func.to_ast(),
            args=[a.to_ast() for a in self.args],
            keywords=[ast.keyword(arg=k, value=v.to_ast()) for k, v in self.kwargs]
        )


@dataclass
class ListValue(StackValue):
    """A list literal."""
    items: List[StackValue] = field(default_factory=list)

    def to_source(self) -> str:
        items_str = ", ".join(i.to_source() for i in self.items)
        return f"[{items_str}]"

    def to_ast(self) -> ast.expr:
        return ast.List(
            elts=[i.to_ast() for i in self.items],
            ctx=ast.Load()
        )


@dataclass
class TupleValue(StackValue):
    """A tuple literal."""
    items: List[StackValue] = field(default_factory=list)

    def to_source(self) -> str:
        if len(self.items) == 0:
            return "()"
        elif len(self.items) == 1:
            return f"({self.items[0].to_source()},)"
        else:
            items_str = ", ".join(i.to_source() for i in self.items)
            return f"({items_str})"

    def to_ast(self) -> ast.expr:
        return ast.Tuple(
            elts=[i.to_ast() for i in self.items],
            ctx=ast.Load()
        )


@dataclass
class SetValue(StackValue):
    """A set literal."""
    items: List[StackValue] = field(default_factory=list)

    def to_source(self) -> str:
        if not self.items:
            return "set()"
        items_str = ", ".join(i.to_source() for i in self.items)
        return f"{{{items_str}}}"

    def to_ast(self) -> ast.expr:
        if not self.items:
            return ast.Call(
                func=ast.Name(id='set', ctx=ast.Load()),
                args=[],
                keywords=[]
            )
        return ast.Set(elts=[i.to_ast() for i in self.items])


@dataclass
class DictValue(StackValue):
    """A dict literal."""
    keys: List[Optional[StackValue]] = field(default_factory=list)
    values: List[StackValue] = field(default_factory=list)

    def to_source(self) -> str:
        pairs = []
        for k, v in zip(self.keys, self.values):
            if k is None:
                # Dict unpacking: **dict
                pairs.append(f"**{v.to_source()}")
            else:
                pairs.append(f"{k.to_source()}: {v.to_source()}")
        return "{" + ", ".join(pairs) + "}"

    def to_ast(self) -> ast.expr:
        return ast.Dict(
            keys=[k.to_ast() if k else None for k in self.keys],
            values=[v.to_ast() for v in self.values]
        )


@dataclass
class SliceValue(StackValue):
    """A slice expression."""
    lower: Optional[StackValue] = None
    upper: Optional[StackValue] = None
    step: Optional[StackValue] = None

    def to_source(self) -> str:
        lower_str = self.lower.to_source() if self.lower else ""
        upper_str = self.upper.to_source() if self.upper else ""
        if self.step:
            return f"{lower_str}:{upper_str}:{self.step.to_source()}"
        return f"{lower_str}:{upper_str}"

    def to_ast(self) -> ast.expr:
        return ast.Slice(
            lower=self.lower.to_ast() if self.lower else None,
            upper=self.upper.to_ast() if self.upper else None,
            step=self.step.to_ast() if self.step else None
        )


@dataclass
class FormattedValue(StackValue):
    """An f-string formatted value."""
    value: StackValue
    conversion: int = -1  # -1=none, 115='s', 114='r', 97='a'
    format_spec: Optional[StackValue] = None

    def to_source(self) -> str:
        result = f"{{{self.value.to_source()}"
        if self.conversion == 115:
            result += "!s"
        elif self.conversion == 114:
            result += "!r"
        elif self.conversion == 97:
            result += "!a"
        if self.format_spec:
            result += f":{self.format_spec.to_source()}"
        result += "}"
        return f"f'{result}'"

    def to_ast(self) -> ast.expr:
        return ast.FormattedValue(
            value=self.value.to_ast(),
            conversion=self.conversion,
            format_spec=self.format_spec.to_ast() if self.format_spec else None
        )


@dataclass
class PhiNode(StackValue):
    """
    Represents a value that differs across control flow paths.

    Used when stack values merge at control flow joins.
    """
    options: List[Tuple[int, StackValue]]  # (block_id, value)
    name: Optional[str] = None  # Generated name for this phi

    def to_source(self) -> str:
        # If all options are the same, return that
        if len(set(v.to_source() for _, v in self.options)) == 1:
            return self.options[0][1].to_source()

        # If we have a name, use it
        if self.name:
            return self.name

        # Fallback: show as comment
        options_str = " | ".join(f"B{bid}:{v.to_source()}" for bid, v in self.options)
        return f"<PHI: {options_str}>"

    def to_ast(self) -> ast.expr:
        # If all same, return that
        sources = [v.to_source() for _, v in self.options]
        if len(set(sources)) == 1:
            return self.options[0][1].to_ast()

        # If we have a name, use it
        if self.name:
            return ast.Name(id=self.name, ctx=ast.Load())

        # Fallback to first option
        return self.options[0][1].to_ast() if self.options else ast.Constant(value=None)


@dataclass
class LambdaValue(StackValue):
    """A lambda expression."""
    args: List[str] = field(default_factory=list)
    body: Optional[StackValue] = None
    body_source: str = ""  # Fallback if body is complex

    def _sanitize_arg(self, arg: str) -> str:
        """Sanitize parameter names for valid Python syntax."""
        # Comprehension iterators use .0, .1 etc as parameter names
        if arg.startswith('.'):
            return f"_iter{arg[1:]}"
        return arg

    def to_source(self) -> str:
        args_str = ", ".join(self._sanitize_arg(a) for a in self.args)
        if self.body:
            return f"lambda {args_str}: {self.body.to_source()}"
        elif self.body_source:
            return f"lambda {args_str}: {self.body_source}"
        else:
            return f"lambda {args_str}: None"

    def to_ast(self) -> ast.expr:
        return ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=self._sanitize_arg(a), annotation=None) for a in self.args],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=self.body.to_ast() if self.body else ast.Constant(value=None)
        )


@dataclass
class FunctionValue(StackValue):
    """A function definition (not stored inline)."""
    name: str
    args: List[str] = field(default_factory=list)
    code: Any = None  # The code object
    _cached_body: Optional[str] = field(default=None, repr=False)

    def _sanitize_arg(self, arg: str) -> str:
        """Sanitize parameter names for valid Python syntax."""
        # Comprehension iterators use .0, .1 etc as parameter names
        if arg.startswith('.'):
            return f"_iter{arg[1:]}"
        return arg

    def to_source(self) -> str:
        args_str = ", ".join(self._sanitize_arg(a) for a in self.args)

        # Try to decompile to a lambda expression first (single expression)
        if self.code:
            body = decompile_lambda_body(self.code)
            if body:
                return f"(lambda {args_str}: {body.to_source()})"

        # Fallback: output a lambda with Ellipsis (valid Python)
        return f"(lambda {args_str}: ...)"

    def to_ast(self) -> ast.expr:
        # Return a lambda expression
        return ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=self._sanitize_arg(a), annotation=None) for a in self.args],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=ast.Constant(value=...)
        )


@dataclass
class NullValue(StackValue):
    """Represents PUSH_NULL placeholder."""

    def to_source(self) -> str:
        return "NULL"

    def to_ast(self) -> ast.expr:
        return ast.Constant(value=None)


def decompile_lambda_body(code_obj) -> Optional[StackValue]:
    """
    Decompile a lambda's code object to its body expression.

    Lambda bodies are single expressions ending with RETURN_VALUE.
    We simulate the stack and return the final expression.

    Args:
        code_obj: A code object (from types.CodeType)

    Returns:
        StackValue representing the lambda body expression, or None if failed
    """
    import types
    if not isinstance(code_obj, types.CodeType):
        return None

    # Create a fresh simulator for this lambda
    sim = StackSimulator()

    try:
        instructions = list(dis.get_instructions(code_obj))

        for instr in instructions:
            # Skip CACHE and RESUME
            if instr.opname in ('CACHE', 'RESUME'):
                continue

            # If we hit RETURN_VALUE, the top of stack is our expression
            if instr.opname == 'RETURN_VALUE':
                if sim.stack:
                    return sim.stack[-1]
                return None

            # RETURN_CONST with a value means return that constant
            if instr.opname == 'RETURN_CONST':
                if instr.argval is not None:
                    return ConstValue(value=instr.argval)
                return None

            # Execute the instruction
            sim.execute(instr)

        # If we didn't hit RETURN_VALUE, try to get stack top
        if sim.stack:
            return sim.stack[-1]

    except Exception:
        pass

    return None


def decompile_genexpr(code_obj) -> Optional[str]:
    """
    Decompile a generator expression code object.

    Generator expressions have the pattern:
    - Name: <genexpr>, <listcomp>, <setcomp>, <dictcomp>
    - First arg: .0 (the iterator)
    - Body: RETURN_GENERATOR, FOR_ITER loop, YIELD_VALUE

    Returns:
        String like "(x for x in iter)" or None if failed
    """
    import types
    if not isinstance(code_obj, types.CodeType):
        return None

    # Check if it's a comprehension
    comp_type = None
    if code_obj.co_name == '<genexpr>':
        comp_type = 'gen'
    elif code_obj.co_name == '<listcomp>':
        comp_type = 'list'
    elif code_obj.co_name == '<setcomp>':
        comp_type = 'set'
    elif code_obj.co_name == '<dictcomp>':
        comp_type = 'dict'
    else:
        return None

    try:
        instructions = list(dis.get_instructions(code_obj))
        non_cache = [i for i in instructions if i.opname not in ('CACHE', 'RESUME', 'RETURN_GENERATOR', 'POP_TOP')]

        # Find the loop variable (STORE_FAST after FOR_ITER)
        loop_var = None
        for i, instr in enumerate(non_cache):
            if instr.opname == 'FOR_ITER':
                # Next instruction should be STORE_FAST with loop variable
                if i + 1 < len(non_cache) and non_cache[i + 1].opname == 'STORE_FAST':
                    loop_var = non_cache[i + 1].argval
                break

        if not loop_var:
            loop_var = '_item'

        # For now, create a simple placeholder that shows the structure
        # The actual expression decompilation would require more complex analysis
        if comp_type == 'gen':
            return f"({loop_var} for {loop_var} in _iter)"
        elif comp_type == 'list':
            return f"[{loop_var} for {loop_var} in _iter]"
        elif comp_type == 'set':
            return f"{{{loop_var} for {loop_var} in _iter}}"
        elif comp_type == 'dict':
            return f"{{k: v for k, v in _iter}}"

    except Exception:
        pass

    return None


def try_decompile_function(code_obj) -> Optional[Union['LambdaValue', 'FunctionValue']]:
    """
    Try to decompile a code object as a lambda or simple function.

    Args:
        code_obj: A code object

    Returns:
        LambdaValue for lambdas, FunctionValue for named functions, or None if failed
    """
    import types
    if not isinstance(code_obj, types.CodeType):
        return None

    # Get argument names
    args = list(code_obj.co_varnames[:code_obj.co_argcount])

    # Check if it's a generator/comprehension
    if code_obj.co_name in ('<genexpr>', '<listcomp>', '<setcomp>', '<dictcomp>'):
        genexpr = decompile_genexpr(code_obj)
        if genexpr:
            return NameValue(name=genexpr)
        # Fallback for comprehensions
        return NameValue(name=f"({args[0] if args else '_item'} for _ in _iter)")

    # Check if it's a lambda
    if code_obj.co_name == '<lambda>':
        body = decompile_lambda_body(code_obj)
        if body:
            return LambdaValue(args=args, body=body)
        else:
            # Fallback: try to get source representation
            return LambdaValue(args=args, body_source="...")

    # For named functions, return a FunctionValue
    return FunctionValue(name=code_obj.co_name, args=args, code=code_obj)


class StackSimulator:
    """
    Simulates bytecode execution to build expression trees.

    Tracks the symbolic stack state through instruction execution
    and handles merging at control flow joins.
    """

    # Python 3.12 BINARY_OP argument -> operator
    BINARY_OPS = {
        0: '+', 1: '&', 2: '//', 3: '<<', 4: '@', 5: '*',
        6: '%', 7: '|', 8: '**', 9: '>>', 10: '-', 11: '/',
        12: '^',
        # In-place variants (13-25)
        13: '+', 14: '&', 15: '//', 16: '<<', 17: '@',
        18: '*', 19: '%', 20: '|', 21: '**', 22: '>>',
        23: '-', 24: '/', 25: '^',
    }

    def __init__(self):
        self.stack: List[StackValue] = []
        self.block_states: Dict[int, List[StackValue]] = {}  # block_id -> stack at entry
        self.pending_kw_names: Optional[Tuple[str, ...]] = None  # KW_NAMES for next CALL

    def reset(self):
        """Reset simulator state."""
        self.stack = []
        self.block_states = {}
        self.pending_kw_names = None

    def save_state(self, block_id: int):
        """Save current stack state for a block."""
        self.block_states[block_id] = list(self.stack)

    def restore_state(self, block_id: int):
        """Restore stack state from a block."""
        if block_id in self.block_states:
            self.stack = list(self.block_states[block_id])

    def merge_states(self, block_ids: List[int]) -> List[StackValue]:
        """
        Merge stack states from multiple predecessor blocks.

        Creates PhiNodes where values differ.
        """
        states = [self.block_states.get(bid, []) for bid in block_ids]
        states = [s for s in states if s]  # Filter empty

        if not states:
            return []

        # Use minimum stack length (conservative)
        min_len = min(len(s) for s in states)
        merged = []

        for i in range(min_len):
            values = [(bid, self.block_states[bid][i])
                      for bid in block_ids if bid in self.block_states and len(self.block_states[bid]) > i]

            # Check if all values are the same
            if len(set(v.to_source() for _, v in values)) == 1:
                merged.append(values[0][1])
            else:
                merged.append(PhiNode(options=values))

        return merged

    def push(self, value: StackValue):
        """Push a value onto the stack."""
        self.stack.append(value)

    def pop(self) -> StackValue:
        """Pop a value from the stack."""
        if not self.stack:
            return ConstValue(value="???")  # Stack underflow placeholder
        return self.stack.pop()

    def pop_n(self, n: int) -> List[StackValue]:
        """Pop n values from stack (returns in natural argument order)."""
        result = []
        for _ in range(n):
            result.insert(0, self.pop())
        return result

    def peek(self, n: int = 0) -> Optional[StackValue]:
        """Peek at stack without removing. n=0 is top."""
        if n < len(self.stack):
            return self.stack[-(n + 1)]
        return None

    def execute(self, instr: dis.Instruction) -> Optional[Union[StackValue, str]]:
        """
        Execute a single instruction on the symbolic stack.

        Returns:
            - StackValue: expression to assign
            - str: statement to emit
            - None: no output
        """
        op = instr.opname
        arg = instr.arg
        argval = instr.argval

        # Skip CACHE
        if op == 'CACHE':
            return None

        # === Constants ===
        if op == 'LOAD_CONST':
            self.push(ConstValue(value=argval))

        # === Names ===
        elif op == 'LOAD_NAME':
            self.push(NameValue(name=argval, load_type='NAME'))
        elif op == 'LOAD_GLOBAL':
            # Python 3.12: bit 0 of arg is push_null flag
            # If set, push NULL before the global (for function calls)
            push_null = arg is not None and (arg & 1)
            if push_null:
                self.push(NullValue())
            self.push(NameValue(name=argval, load_type='GLOBAL'))
        elif op == 'LOAD_FAST':
            self.push(NameValue(name=argval, load_type='FAST'))
        elif op == 'LOAD_FAST_AND_CLEAR':
            # Python 3.12: Pushes local variable (or NULL), then clears it
            # Used in comprehensions
            self.push(NameValue(name=argval, load_type='FAST'))
        elif op == 'LOAD_FAST_CHECK':
            # Python 3.12: Like LOAD_FAST but raises if unbound
            self.push(NameValue(name=argval, load_type='FAST'))
        elif op == 'LOAD_DEREF':
            self.push(NameValue(name=argval, load_type='DEREF'))
        elif op == 'LOAD_CLOSURE':
            # Load a cell/free variable for closure creation
            self.push(NameValue(name=argval, load_type='CLOSURE'))
        elif op == 'LOAD_ATTR':
            obj = self.pop()
            # In Python 3.12, LOAD_ATTR has method-style flag in bit 0
            # If arg is odd, it's method-style: push NULL then the bound method
            is_method_style = arg is not None and (arg & 1)
            if is_method_style:
                self.push(NullValue())
            self.push(AttrValue(obj=obj, attr=argval))

        # === Stores (return statements) ===
        elif op == 'STORE_NAME':
            val = self.pop()
            return f"{argval} = {val.to_source()}"
        elif op == 'STORE_GLOBAL':
            val = self.pop()
            return f"{argval} = {val.to_source()}"
        elif op == 'STORE_FAST':
            val = self.pop()
            # Suppress ???-only assignments (exception cleanup blocks)
            src = val.to_source()
            if src == '"???"':
                return None
            return f"{argval} = {src}"
        elif op == 'STORE_DEREF':
            val = self.pop()
            src = val.to_source()
            if src == '"???"':
                return None
            return f"{argval} = {src}"
        elif op == 'STORE_ATTR':
            # STORE_ATTR: TOS.name = TOS1
            # Stack: TOS=obj, TOS1=val
            obj = self.pop()  # TOS = object
            val = self.pop()  # TOS1 = value
            # Wrap numeric literals to avoid syntax like "5.attr"
            obj_str = obj.to_source()
            if isinstance(obj, ConstValue) and isinstance(obj.value, (int, float, complex)):
                obj_str = f"({obj_str})"
            elif isinstance(obj, UnaryOpValue):
                obj_str = f"({obj_str})"
            return f"{obj_str}.{argval} = {val.to_source()}"
        elif op == 'STORE_SUBSCR':
            # STORE_SUBSCR: TOS1[TOS] = TOS2
            # Stack: TOS=key, TOS1=obj, TOS2=value
            key = self.pop()   # TOS
            obj = self.pop()   # TOS1
            val = self.pop()   # TOS2
            return f"{obj.to_source()}[{key.to_source()}] = {val.to_source()}"

        # === Binary operations ===
        elif op == 'BINARY_OP':
            right = self.pop()
            left = self.pop()
            op_str = self.BINARY_OPS.get(arg, '+')
            self.push(BinaryOpValue(left=left, op=op_str, right=right))
        elif op == 'BINARY_SUBSCR':
            key = self.pop()
            obj = self.pop()
            self.push(SubscriptValue(obj=obj, key=key))

        # === Compare ===
        elif op == 'COMPARE_OP':
            right = self.pop()
            left = self.pop()
            cmp_op = argval if isinstance(argval, str) else str(argval)
            self.push(CompareValue(left=left, ops=[cmp_op], comparators=[right]))
        elif op == 'CONTAINS_OP':
            right = self.pop()
            left = self.pop()
            op_str = "not in" if arg else "in"
            self.push(CompareValue(left=left, ops=[op_str], comparators=[right]))
        elif op == 'IS_OP':
            right = self.pop()
            left = self.pop()
            op_str = "is not" if arg else "is"
            self.push(CompareValue(left=left, ops=[op_str], comparators=[right]))

        # === Unary operations ===
        elif op == 'UNARY_NOT':
            val = self.pop()
            self.push(UnaryOpValue(op='not', operand=val))
        elif op == 'UNARY_NEGATIVE':
            val = self.pop()
            self.push(UnaryOpValue(op='-', operand=val))
        elif op == 'UNARY_POSITIVE':
            val = self.pop()
            self.push(UnaryOpValue(op='+', operand=val))
        elif op == 'UNARY_INVERT':
            val = self.pop()
            self.push(UnaryOpValue(op='~', operand=val))

        # === Unpack sequences ===
        elif op == 'UNPACK_SEQUENCE':
            # Unpack TOS into arg individual values
            # The values are pushed in reverse order (first element at TOS)
            seq = self.pop()
            # Push unpacked items - we create indexed access placeholders
            # They'll be consumed by subsequent STORE_* instructions
            for i in range(arg - 1, -1, -1):  # Reverse order
                # Create a subscript access to represent the unpacked value
                self.push(SubscriptValue(
                    obj=seq,
                    key=ConstValue(value=i)
                ))
        elif op == 'UNPACK_EX':
            # UNPACK_EX: before = arg & 0xFF, after = arg >> 8
            # Unpacks into: before values, starred list, after values
            before = arg & 0xFF
            after = arg >> 8
            seq = self.pop()
            # Similar to UNPACK_SEQUENCE but with starred element
            total = before + 1 + after  # before + starred + after
            for i in range(total - 1, -1, -1):
                self.push(SubscriptValue(obj=seq, key=ConstValue(value=i)))

        # === Build collections ===
        elif op == 'BUILD_LIST':
            items = self.pop_n(arg)
            self.push(ListValue(items=items))
        elif op == 'BUILD_TUPLE':
            items = self.pop_n(arg)
            self.push(TupleValue(items=items))
        elif op == 'BUILD_SET':
            items = self.pop_n(arg)
            self.push(SetValue(items=items))
        elif op == 'BUILD_MAP':
            pairs = []
            for _ in range(arg):
                val = self.pop()
                key = self.pop()
                pairs.insert(0, (key, val))
            keys = [k for k, v in pairs]
            values = [v for k, v in pairs]
            self.push(DictValue(keys=keys, values=values))
        elif op == 'BUILD_CONST_KEY_MAP':
            keys_tuple = self.pop()
            values = self.pop_n(arg)
            # keys_tuple should be a ConstValue with tuple
            if isinstance(keys_tuple, ConstValue) and isinstance(keys_tuple.value, tuple):
                keys = [ConstValue(value=k) for k in keys_tuple.value]
            else:
                keys = [keys_tuple] * arg  # Fallback
            self.push(DictValue(keys=keys, values=values))
        elif op == 'BUILD_SLICE':
            if arg == 2:
                stop = self.pop()
                start = self.pop()
                self.push(SliceValue(lower=start, upper=stop))
            else:
                step = self.pop()
                stop = self.pop()
                start = self.pop()
                self.push(SliceValue(lower=start, upper=stop, step=step))

        # === Function calls ===
        elif op == 'PUSH_NULL':
            self.push(NullValue())
        elif op == 'CALL':
            args = self.pop_n(arg)
            func = self.pop()

            # Handle keyword arguments if KW_NAMES was set
            kw_names = self.pending_kw_names
            self.pending_kw_names = None  # Clear for next call

            # Check for NULL - indicates regular function call
            if self.stack and isinstance(self.peek(), NullValue):
                self.pop()  # Pop the NULL
                if kw_names:
                    # Split args into positional and keyword
                    n_kw = len(kw_names)
                    pos_args = args[:-n_kw] if n_kw < len(args) else []
                    kw_args = args[-n_kw:] if n_kw <= len(args) else args
                    self.push(CallValue(func=func, args=pos_args, kwargs=list(zip(kw_names, kw_args))))
                else:
                    self.push(CallValue(func=func, args=args))
            elif self.stack:
                # Method-style call (no NULL): what we popped as 'func' is actually
                # the first argument, and the next stack item is the callable.
                # This happens with decorators: decorator(function) after MAKE_FUNCTION
                actual_callable = self.pop()
                all_args = [func] + args
                if kw_names:
                    n_kw = len(kw_names)
                    pos_args = all_args[:-n_kw] if n_kw < len(all_args) else []
                    kw_args = all_args[-n_kw:] if n_kw <= len(all_args) else all_args
                    self.push(CallValue(func=actual_callable, args=pos_args, kwargs=list(zip(kw_names, kw_args))))
                else:
                    self.push(CallValue(func=actual_callable, args=all_args))
            else:
                # No NULL and nothing else on stack - regular call
                if kw_names:
                    n_kw = len(kw_names)
                    pos_args = args[:-n_kw] if n_kw < len(args) else []
                    kw_args = args[-n_kw:] if n_kw <= len(args) else args
                    self.push(CallValue(func=func, args=pos_args, kwargs=list(zip(kw_names, kw_args))))
                else:
                    self.push(CallValue(func=func, args=args))
        elif op == 'KW_NAMES':
            # Store kwargs names for next CALL
            self.pending_kw_names = argval
        elif op == 'CALL_FUNCTION_EX':
            # CALL_FUNCTION_EX: call with *args and **kwargs
            # arg & 1: has kwargs dict on stack
            if arg & 1:
                kwargs = self.pop()
                args = self.pop()
                kwargs_str = f'**{kwargs.to_source()}'
            else:
                kwargs = None
                kwargs_str = None
                args = self.pop()
            func = self.pop()
            # Pop NULL if present
            if self.stack and isinstance(self.peek(), NullValue):
                self.pop()
            # Build call - use NameValue with the full expression
            args_str = f'*{args.to_source()}'
            if kwargs_str:
                call_repr = f'{func.to_source()}({args_str}, {kwargs_str})'
            else:
                call_repr = f'{func.to_source()}({args_str})'
            self.push(NameValue(name=call_repr))
        elif op == 'DICT_MERGE':
            # Merge dict into dict at TOS - keep the merged result
            update = self.pop()
            if self.stack:
                base = self.pop()
                # Create merged dict representation
                self.push(NameValue(name=f'{{**{base.to_source()}, **{update.to_source()}}}'))
            else:
                self.push(update)
        elif op == 'LOAD_SUPER_ATTR':
            # Load attribute from super() - pops self, class, super builtin
            # Bit 0 of arg indicates method-style access (needs NULL on stack)
            self_val = self.pop()
            class_val = self.pop()
            super_obj = self.pop()
            is_method = arg is not None and (arg & 1)
            if is_method:
                self.push(NullValue())
            self.push(AttrValue(obj=CallValue(func=NameValue(name='super'), args=[]),
                               attr=argval))

        # === Return ===
        elif op == 'RETURN_VALUE':
            val = self.pop()
            if val.to_source() == 'None':
                return "return"
            return f"return {val.to_source()}"
        elif op == 'RETURN_CONST':
            if argval is None:
                return "return"
            return f"return {ConstValue(value=argval).to_source()}"

        # === Import ===
        elif op == 'IMPORT_NAME':
            fromlist = self.pop()
            level = self.pop()
            self.push(NameValue(name=argval))
        elif op == 'IMPORT_FROM':
            self.push(NameValue(name=argval))

        # === Stack manipulation ===
        elif op == 'POP_TOP':
            val = self.pop()
            # If it's a call, emit it as a statement
            if isinstance(val, CallValue):
                return val.to_source()
            elif isinstance(val, NameValue):
                # Check if it looks like a function call (from CALL_FUNCTION_EX)
                src = val.to_source()
                if src.endswith(')') and '(' in src:
                    return src
                # Otherwise side-effect free, skip
            elif isinstance(val, AttrValue):
                # Likely side-effect free, skip
                pass
        elif op == 'COPY':
            if arg > 0 and len(self.stack) >= arg:
                val = self.stack[-arg]
                self.push(val)
        elif op == 'SWAP':
            if len(self.stack) >= arg:
                self.stack[-1], self.stack[-arg] = self.stack[-arg], self.stack[-1]
        elif op == 'DUP_TOP':
            if self.stack:
                self.push(self.stack[-1])

        # === Iterator ===
        elif op == 'GET_ITER':
            val = self.pop()
            # Don't wrap in iter() for decompilation - just pass through
            self.push(val)
        elif op == 'FOR_ITER':
            # FOR_ITER pushes next item or jumps to exhausted
            # The iterator stays on stack, item is pushed
            self.push(NameValue(name='_item'))
        elif op == 'END_FOR':
            # Clean up after for loop - pop iterator
            if self.stack:
                self.pop()

        # === Control flow (handled by CFG, just track stack) ===
        elif op in ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                    'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE'):
            self.pop()  # Condition is consumed
        elif op in ('JUMP_FORWARD', 'JUMP_BACKWARD', 'JUMP_BACKWARD_NO_INTERRUPT'):
            pass  # No stack effect
        elif op in ('JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP'):
            pass  # Stack effect depends on branch taken

        # === No-ops ===
        elif op in ('RESUME', 'NOP', 'CACHE', 'PRECALL', 'EXTENDED_ARG'):
            pass

        # === Generator preamble ===
        elif op == 'RETURN_GENERATOR':
            pass  # Generator preamble - not a real return
        elif op == 'COPY_FREE_VARS':
            pass  # Closure setup - no stack effect

        # === Class/function building ===
        elif op == 'LOAD_BUILD_CLASS':
            self.push(NameValue(name='__build_class__'))
        elif op == 'MAKE_FUNCTION':
            # MAKE_FUNCTION flags (arg):
            # 0x01: tuple of default values
            # 0x02: tuple of kwonly defaults
            # 0x04: annotations dict
            # 0x08: closure tuple
            #
            # Stack order (bottom to top):
            # - defaults (if flags & 0x01)
            # - kwdefaults (if flags & 0x02)
            # - annotations (if flags & 0x04)
            # - closure (if flags & 0x08)
            # - code object (always TOS)
            flags = arg if arg else 0

            # Pop code object FIRST (it's at TOS)
            code_val = self.pop()

            # Then pop remaining items in reverse order of how they were pushed
            closure = None
            annotations = None
            kwdefaults = None
            defaults = None

            if flags & 0x08:  # Has closure
                closure = self.pop()
            if flags & 0x04:  # Has annotations
                annotations = self.pop()
            if flags & 0x02:  # Has kwonly defaults
                kwdefaults = self.pop()
            if flags & 0x01:  # Has defaults
                defaults = self.pop()

            # Try to decompile the function
            actual_code = None
            if isinstance(code_val, ConstValue) and hasattr(code_val.value, 'co_name'):
                actual_code = code_val.value
            elif hasattr(code_val, 'value') and hasattr(code_val.value, 'co_name'):
                actual_code = code_val.value

            if actual_code:
                result = try_decompile_function(actual_code)
                if result:
                    self.push(result)
                else:
                    # Fallback
                    self.push(NameValue(name=f'<function {actual_code.co_name}>'))
            else:
                self.push(NameValue(name='<function>'))

        # === Exception handling ===
        elif op == 'PUSH_EXC_INFO':
            pass
        elif op == 'POP_EXCEPT':
            pass
        elif op == 'RERAISE':
            return "raise"
        elif op == 'RAISE_VARARGS':
            if arg == 0:
                return "raise"
            elif arg == 1:
                exc = self.pop()
                return f"raise {exc.to_source()}"
            else:
                cause = self.pop()
                exc = self.pop()
                return f"raise {exc.to_source()} from {cause.to_source()}"

        # === Format values (f-strings) ===
        elif op == 'FORMAT_VALUE':
            # FORMAT_VALUE: When format spec present (arg & 0x04), stack is [value, format_spec]
            # where format_spec is TOS and value is TOS1
            conversion = -1
            format_spec = None
            if arg & 0x04:
                format_spec = self.pop()  # TOS = format spec
            val = self.pop()  # TOS (or TOS1 if spec was present) = value
            if arg & 0x03:
                conversion = [115, 114, 97][(arg & 0x03) - 1]
            self.push(FormattedValue(value=val, conversion=conversion, format_spec=format_spec))

        # === Delete ===
        elif op == 'DELETE_NAME':
            return f"del {argval}"
        elif op == 'DELETE_FAST':
            return f"del {argval}"
        elif op == 'DELETE_GLOBAL':
            return f"del {argval}"
        elif op == 'DELETE_ATTR':
            obj = self.pop()
            return f"del {obj.to_source()}.{argval}"
        elif op == 'DELETE_SUBSCR':
            key = self.pop()
            obj = self.pop()
            return f"del {obj.to_source()}[{key.to_source()}]"

        # === Yield ===
        elif op == 'YIELD_VALUE':
            val = self.pop()
            # Yield produces a value that's typically discarded by POP_TOP
            # Push a placeholder for the received value (from .send())
            self.push(NameValue(name='_'))
            # Return yield as a statement
            return f"yield {val.to_source()}"

        # === Intrinsics ===
        elif op == 'CALL_INTRINSIC_1':
            # Python 3.12 intrinsic operations based on arg:
            # 1=print, 2=import_star, 3=stopiter_error, 4=async_gen_wrap,
            # 5=unary_positive, 6=list_to_tuple, 7-11=type annotations
            val = self.pop()
            if arg == 6:  # INTRINSIC_LIST_TO_TUPLE - convert list comp to tuple
                self.push(CallValue(func=NameValue(name='tuple'), args=[val]))
            elif arg == 5:  # INTRINSIC_UNARY_POSITIVE
                self.push(UnaryOpValue(op='+', operand=val))
            elif arg == 1:  # INTRINSIC_PRINT
                self.push(CallValue(func=NameValue(name='print'), args=[val]))
            else:
                # For generator expressions and other cases, just pass through
                self.push(val)
        elif op == 'CALL_INTRINSIC_2':
            val2 = self.pop()
            val1 = self.pop()
            # Most CALL_INTRINSIC_2 are for type annotations
            self.push(SubscriptValue(obj=val1, key=val2))

        # === Unknown ===
        else:
            # Try to continue - unknown opcode
            pass

        return None
