"""
AST Code Generation for Decompiled Bytecode

Converts CFG with detected structures into Python AST,
then uses ast.unparse() to generate source code.

Handles:
- Control flow structure reconstruction
- Proper indentation and formatting
- Nested code objects (functions, classes)
"""

import ast
import dis
import types
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Union, Any, Tuple
from io import StringIO

from .cfg import BasicBlock, CFG, CFGBuilder, EdgeType, dump_cfg
from .structures import (
    Loop, Conditional, TryExcept, StructureTree,
    StructureDetector, LoopType, ConditionType, dump_structures
)
from .stack import StackSimulator, StackValue, ConstValue, NameValue


# ==============================================================================
# Nested Code Object Decompilation
# ==============================================================================

def decompile_nested_code(code_obj: types.CodeType, indent: int = 0) -> str:
    """
    Recursively decompile a nested code object (function/class body).

    Args:
        code_obj: The code object to decompile
        indent: Base indentation level (number of 4-space indents)

    Returns:
        Indented source code string

    Raises:
        ValueError: If decompilation produces invalid AST
    """
    # Use ASTCodeGenerator (defined later) to decompile
    generator = ASTCodeGenerator(verbose=False)
    source = generator.generate(code_obj)

    # Validate that the output is valid Python
    try:
        ast.parse(source)
    except SyntaxError:
        # If nested code doesn't produce valid AST, raise to trigger fallback
        raise ValueError("Nested code produced invalid AST")

    # Apply indentation
    indent_str = "    " * indent
    lines = source.split('\n')
    indented_lines = []

    for line in lines:
        # Skip empty lines or just add indent to non-empty
        if line.strip():
            indented_lines.append(indent_str + line)
        elif indented_lines:  # Keep blank lines in middle, not at end
            indented_lines.append("")

    # Remove trailing empty lines
    while indented_lines and not indented_lines[-1].strip():
        indented_lines.pop()

    return '\n'.join(indented_lines)


# ==============================================================================
# Pattern Detection for Common Bytecode Sequences
# ==============================================================================

class PatternMatcher:
    """
    Detects common bytecode patterns and generates appropriate source.

    Patterns detected:
    - Import statements (import X, from X import Y)
    - Class definitions
    - Function definitions
    - Augmented attribute assignments (obj.attr op= value)
    - Comprehensions
    """

    # Augmented assignment operators (BINARY_OP arg 13-25)
    AUGMENTED_OPS = {
        13: '+=', 14: '&=', 15: '//=', 16: '<<=', 17: '@=',
        18: '*=', 19: '%=', 20: '|=', 21: '**=', 22: '>>=',
        23: '-=', 24: '/=', 25: '^=',
    }

    @staticmethod
    def detect_augmented_attr_assignment(instructions: List[dis.Instruction], start_idx: int,
                                          simulator: 'StackSimulator') -> Optional[Tuple[str, int]]:
        """
        Detect augmented attribute assignment pattern: obj.attr op= value

        Pattern:
        LOAD_FAST/NAME/GLOBAL  obj
        COPY                   1
        LOAD_ATTR              attr
        ... value computation ...
        BINARY_OP              13-25 (augmented ops)
        SWAP                   2
        STORE_ATTR             attr

        Returns: (assignment_statement, instructions_consumed) or None
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx

        # Skip CACHE
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with LOAD_FAST, LOAD_NAME, or LOAD_GLOBAL
        if instructions[i].opname not in ('LOAD_FAST', 'LOAD_NAME', 'LOAD_GLOBAL'):
            return None

        obj_name = instructions[i].argval
        load_idx = i
        i += 1

        # Skip CACHE, find COPY 1
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions):
            return None
        if instructions[i].opname != 'COPY' or instructions[i].arg != 1:
            return None
        i += 1

        # Skip CACHE, find LOAD_ATTR
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions):
            return None
        if instructions[i].opname != 'LOAD_ATTR':
            return None
        attr_name = instructions[i].argval
        i += 1

        # Now scan forward to find BINARY_OP (13-25), SWAP 2, STORE_ATTR
        # Track depth to handle nested expressions
        value_start = i
        depth = 0
        binary_op_idx = None
        op_code = None

        while i < len(instructions):
            instr = instructions[i]

            if instr.opname == 'CACHE':
                i += 1
                continue

            # Track nesting
            if instr.opname in ('CALL', 'BUILD_LIST', 'BUILD_TUPLE', 'BUILD_SET', 'BUILD_MAP'):
                pass  # These consume and produce, roughly balanced

            # Found augmented BINARY_OP?
            if instr.opname == 'BINARY_OP' and instr.arg in PatternMatcher.AUGMENTED_OPS:
                # Check if followed by SWAP 2 and STORE_ATTR
                j = i + 1
                while j < len(instructions) and instructions[j].opname == 'CACHE':
                    j += 1

                if j < len(instructions) and instructions[j].opname == 'SWAP' and instructions[j].arg == 2:
                    k = j + 1
                    while k < len(instructions) and instructions[k].opname == 'CACHE':
                        k += 1

                    if k < len(instructions) and instructions[k].opname == 'STORE_ATTR':
                        store_attr = instructions[k].argval
                        # Verify it's storing to the same attribute
                        if store_attr == attr_name:
                            binary_op_idx = i
                            op_code = instr.arg
                            i = k + 1  # Move past STORE_ATTR
                            break

            i += 1

            # Safety limit
            if i - value_start > 100:
                return None

        if binary_op_idx is None:
            return None

        # Now we need to compute the value expression
        # Simulate the instructions between LOAD_ATTR and BINARY_OP
        value_instrs = []
        for idx in range(value_start, binary_op_idx):
            instr = instructions[idx]
            if instr.opname != 'CACHE':
                value_instrs.append(instr)

        # Use a fresh simulator to compute the value
        from .stack import StackSimulator
        value_sim = StackSimulator()

        try:
            for instr in value_instrs:
                value_sim.execute(instr)

            if value_sim.stack:
                value_expr = value_sim.stack[-1].to_source()
            else:
                value_expr = "???"
        except Exception:
            value_expr = "???"

        # Build the augmented assignment
        op_str = PatternMatcher.AUGMENTED_OPS[op_code]
        stmt = f"{obj_name}.{attr_name} {op_str} {value_expr}"

        return (stmt, i - start_idx)

    @staticmethod
    def detect_import_pattern(instructions: List[dis.Instruction], start_idx: int) -> Optional[Tuple[str, int]]:
        """
        Detect import patterns.

        Returns: (import_statement, instructions_consumed) or None
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx

        # Skip CACHE
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        instr = instructions[i]

        # Pattern: LOAD_CONST 0, LOAD_CONST fromlist, IMPORT_NAME module
        if instr.opname == 'LOAD_CONST' and instr.argval == 0:
            # Look for import pattern
            j = i + 1
            # Skip CACHE
            while j < len(instructions) and instructions[j].opname == 'CACHE':
                j += 1

            if j >= len(instructions):
                return None

            if instructions[j].opname == 'LOAD_CONST':
                fromlist = instructions[j].argval
                j += 1
                # Skip CACHE
                while j < len(instructions) and instructions[j].opname == 'CACHE':
                    j += 1

                if j < len(instructions) and instructions[j].opname == 'IMPORT_NAME':
                    module_name = instructions[j].argval
                    j += 1

                    # Skip CACHE
                    while j < len(instructions) and instructions[j].opname == 'CACHE':
                        j += 1

                    if j < len(instructions):
                        next_op = instructions[j].opname

                        # from X import Y pattern
                        if next_op == 'IMPORT_FROM':
                            names = []
                            while j < len(instructions) and instructions[j].opname == 'IMPORT_FROM':
                                names.append(instructions[j].argval)
                                j += 1
                                # Skip CACHE and STORE (STORE_NAME, STORE_FAST, STORE_DEREF for closures)
                                while j < len(instructions) and instructions[j].opname in ('CACHE', 'STORE_NAME', 'STORE_FAST', 'STORE_DEREF'):
                                    j += 1

                            # Skip POP_TOP
                            if j < len(instructions) and instructions[j].opname == 'POP_TOP':
                                j += 1

                            if names:
                                stmt = f"from {module_name} import {', '.join(names)}"
                                return (stmt, j - start_idx)

                        # import X pattern (STORE_NAME/STORE_FAST follows IMPORT_NAME)
                        elif next_op in ('STORE_NAME', 'STORE_FAST'):
                            alias = instructions[j].argval
                            j += 1
                            if alias == module_name:
                                stmt = f"import {module_name}"
                            else:
                                stmt = f"import {module_name} as {alias}"
                            return (stmt, j - start_idx)

        return None

    @staticmethod
    def detect_class_pattern(instructions: List[dis.Instruction], start_idx: int,
                            code: types.CodeType) -> Optional[Tuple[str, int]]:
        """
        Detect class definition pattern.

        Patterns:
        1. PUSH_NULL, LOAD_BUILD_CLASS, LOAD_CONST <code>, MAKE_FUNCTION, LOAD_CONST name, ...bases..., [KW_NAMES], CALL, STORE_NAME
        2. LOAD_BUILD_CLASS, LOAD_CONST <code>, MAKE_FUNCTION, LOAD_CONST name, ...bases..., CALL, STORE_NAME (no PUSH_NULL)
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Track start for consumed count
        start_i = i

        # Optional PUSH_NULL
        if instructions[i].opname == 'PUSH_NULL':
            i += 1
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1

        # Require LOAD_BUILD_CLASS
        if i >= len(instructions) or instructions[i].opname != 'LOAD_BUILD_CLASS':
            return None
        i += 1

        # Skip CACHE, find LOAD_CONST (code object)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'LOAD_CONST':
            return None
        class_code = instructions[i].argval  # Code object for class body
        i += 1

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find LOAD_CONST (class name)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'LOAD_CONST':
            return None
        class_name = instructions[i].argval
        i += 1

        # Collect base classes and keyword args (LOAD_NAME/LOAD_GLOBAL until CALL)
        bases = []
        kwargs = []  # List of (name, value) for keyword args
        kw_names = None

        while i < len(instructions):
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1
            if i >= len(instructions):
                break
            instr = instructions[i]

            if instr.opname in ('LOAD_NAME', 'LOAD_GLOBAL'):
                bases.append(instr.argval)
                i += 1
            elif instr.opname == 'LOAD_CONST':
                # Could be a keyword argument value
                i += 1
            elif instr.opname == 'KW_NAMES':
                # Keyword argument names
                kw_names = instr.argval
                i += 1
            elif instr.opname == 'CALL':
                i += 1
                break
            else:
                break

        # Handle decorated classes: there may be additional CALL instructions
        # for decorator application before STORE_NAME
        decorators = []
        while i < len(instructions):
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1
            if i >= len(instructions):
                break

            if instructions[i].opname == 'CALL':
                # Additional decorator application
                i += 1
            elif instructions[i].opname == 'STORE_NAME':
                # Found the store - we're done
                break
            else:
                # Unexpected instruction
                break

        # Verify we found STORE_NAME or STORE_FAST (for local classes)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        stored_name = instructions[i].argval
        i += 1

        # Build class definition with recursive body decompilation
        bases_str = ", ".join(bases) if bases else ""

        # Try to decompile the class body recursively
        try:
            if hasattr(class_code, 'co_name'):
                body = decompile_nested_code(class_code, indent=1)
                # Filter out __module__ and __qualname__ boilerplate
                body_lines = []
                for line in body.split('\n'):
                    stripped = line.strip()
                    if stripped.startswith('__module__') or stripped.startswith('__qualname__'):
                        continue
                    if stripped == 'return':
                        continue
                    body_lines.append(line)
                body = '\n'.join(body_lines)

                if body.strip():
                    if bases_str:
                        stmt = f"class {class_name}({bases_str}):\n{body}"
                    else:
                        stmt = f"class {class_name}:\n{body}"
                else:
                    if bases_str:
                        stmt = f"class {class_name}({bases_str}):\n    pass"
                    else:
                        stmt = f"class {class_name}:\n    pass"
            else:
                raise ValueError("No code object")
        except Exception:
            if bases_str:
                stmt = f"class {class_name}({bases_str}):\n    pass  # TODO: decompile class body"
            else:
                stmt = f"class {class_name}:\n    pass  # TODO: decompile class body"

        return (stmt, i - start_idx)

    @staticmethod
    def detect_simple_decorator_pattern(instructions: List[dis.Instruction], start_idx: int,
                                        code: types.CodeType) -> Optional[Tuple[str, int]]:
        """
        Detect simple decorator pattern: @decorator (without call or attribute)

        Pattern: LOAD_NAME decorator, [defaults building], LOAD_CONST <code>, MAKE_FUNCTION, CALL 0, STORE_NAME
        Output:  @decorator
                 def name(...):
                     body
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with LOAD_NAME/LOAD_FAST (the decorator)
        if instructions[i].opname not in ('LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL'):
            return None

        decorator_name = instructions[i].argval
        start_i = i
        i += 1

        # Now scan forward: skip default args building, find LOAD_CONST <code>
        func_code = None
        search_limit = i + 25

        while i < len(instructions) and i < search_limit:
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1
            if i >= len(instructions):
                return None

            instr = instructions[i]

            # Found code object?
            if instr.opname == 'LOAD_CONST' and hasattr(instr.argval, 'co_name'):
                func_code = instr.argval
                i += 1
                break
            # Skip defaults building
            elif instr.opname in ('LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL', 'LOAD_ATTR',
                                  'LOAD_CONST', 'BUILD_TUPLE', 'BUILD_LIST'):
                i += 1
            # Any CALL before code object means this isn't a simple decorator
            elif instr.opname == 'CALL':
                return None
            else:
                return None

        if func_code is None:
            return None

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find CALL 0 (decorator application)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'CALL':
            return None
        if instructions[i].arg != 0:
            return None
        i += 1

        # Skip CACHE, find STORE_NAME/STORE_FAST
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        stored_name = instructions[i].argval
        i += 1

        # Build function
        func_name = func_code.co_name
        args = list(func_code.co_varnames[:func_code.co_argcount])
        args_str = ", ".join(args)

        try:
            body = decompile_nested_code(func_code, indent=1)
            if body.strip():
                stmt = f"@{decorator_name}\ndef {func_name}({args_str}):\n{body}"
            else:
                stmt = f"@{decorator_name}\ndef {func_name}({args_str}):\n    pass"
        except Exception:
            stmt = f"@{decorator_name}\ndef {func_name}({args_str}):\n    pass  # body failed"

        return (stmt, i - start_i)

    @staticmethod
    def detect_method_decorator_pattern(instructions: List[dis.Instruction], start_idx: int,
                                        code: types.CodeType) -> Optional[Tuple[str, int]]:
        """
        Detect method decorator with arguments: @obj.method(args)

        Pattern: LOAD_NAME obj, LOAD_ATTR method, args..., CALL n, defaults..., LOAD_CONST <code>, MAKE_FUNCTION, CALL 0, STORE_NAME
        Output:  @obj.method(args)
                 def name(...):
                     body
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with LOAD_NAME/LOAD_FAST/LOAD_GLOBAL
        if instructions[i].opname not in ('LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL'):
            return None

        obj_name = instructions[i].argval
        start_i = i
        i += 1

        # Skip CACHE, find LOAD_ATTR
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'LOAD_ATTR':
            return None
        method_name = instructions[i].argval
        i += 1

        # Use stack simulation to collect decorator arguments
        from .stack import StackSimulator
        sim = StackSimulator()

        kw_names = None
        dec_call_found = False
        func_code = None

        while i < len(instructions):
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1
            if i >= len(instructions):
                return None

            instr = instructions[i]

            if instr.opname == 'KW_NAMES':
                kw_names = instr.argval
                i += 1
                continue

            if instr.opname == 'CALL' and not dec_call_found:
                # This is the decorator call (obj.method(args))
                dec_call_found = True
                i += 1
                continue

            if dec_call_found:
                # After decorator call, look for function code
                if instr.opname == 'LOAD_CONST' and hasattr(instr.argval, 'co_name'):
                    func_code = instr.argval
                    i += 1
                    break
                elif instr.opname in ('LOAD_CONST', 'LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL',
                                      'LOAD_ATTR', 'BUILD_TUPLE'):
                    # Skip defaults building
                    i += 1
                else:
                    return None
            else:
                # Collect decorator arguments
                sim.execute(instr)
                i += 1

            # Safety limit
            if i - start_i > 40:
                return None

        if func_code is None:
            return None

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find CALL 0
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'CALL':
            return None
        if instructions[i].arg != 0:
            return None
        i += 1

        # Skip CACHE, find STORE
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        stored_name = instructions[i].argval
        i += 1

        # Build decorator string
        dec_args = [v.to_source() for v in sim.stack] if sim.stack else []
        if kw_names and dec_args:
            n_kw = len(kw_names)
            pos_args = dec_args[:-n_kw] if n_kw < len(dec_args) else []
            kw_args = dec_args[-n_kw:] if n_kw <= len(dec_args) else dec_args
            args_parts = list(pos_args)
            args_parts.extend(f"{k}={v}" for k, v in zip(kw_names, kw_args))
            decorator_call = f"{obj_name}.{method_name}({', '.join(args_parts)})"
        elif dec_args:
            decorator_call = f"{obj_name}.{method_name}({', '.join(dec_args)})"
        else:
            decorator_call = f"{obj_name}.{method_name}()"

        # Build function
        func_name = func_code.co_name
        args = list(func_code.co_varnames[:func_code.co_argcount])
        args_str = ", ".join(args)

        try:
            body = decompile_nested_code(func_code, indent=1)
            if body.strip():
                stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n{body}"
            else:
                stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n    pass"
        except Exception:
            stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n    pass  # body failed"

        return (stmt, i - start_i)

    @staticmethod
    def detect_decorated_function_pattern(instructions: List[dis.Instruction], start_idx: int,
                                          code: types.CodeType) -> Optional[Tuple[str, int]]:
        """
        Detect decorated function pattern (property setters, decorators).

        Pattern: LOAD_NAME X, LOAD_ATTR decorator, LOAD_CONST <code>, MAKE_FUNCTION, CALL, STORE_NAME X
        Output:  @X.decorator
                 def X(...):
                     body
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with LOAD_NAME or LOAD_FAST (for the object being decorated)
        if instructions[i].opname not in ('LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL'):
            return None

        base_name = instructions[i].argval
        start_i = i
        i += 1

        # Skip CACHE, find LOAD_ATTR (the decorator method like 'setter')
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'LOAD_ATTR':
            return None
        decorator_attr = instructions[i].argval
        i += 1

        # Skip CACHE, find LOAD_CONST (code object)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'LOAD_CONST':
            return None
        func_code = instructions[i].argval
        if not hasattr(func_code, 'co_name'):
            return None
        i += 1

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find CALL
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'CALL':
            return None
        i += 1

        # Skip CACHE, find STORE_NAME/STORE_FAST (should match base_name)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        stored_name = instructions[i].argval
        i += 1

        # Build decorated function definition
        func_name = func_code.co_name
        args = list(func_code.co_varnames[:func_code.co_argcount])
        args_str = ", ".join(args)

        # Try to decompile the function body recursively
        try:
            body = decompile_nested_code(func_code, indent=1)
            if body.strip():
                stmt = f"@{base_name}.{decorator_attr}\ndef {func_name}({args_str}):\n{body}"
            else:
                stmt = f"@{base_name}.{decorator_attr}\ndef {func_name}({args_str}):\n    pass"
        except Exception:
            stmt = f"@{base_name}.{decorator_attr}\ndef {func_name}({args_str}):\n    pass  # body decompilation failed"

        return (stmt, i - start_i)

    @staticmethod
    def detect_parameterized_decorator_pattern(instructions: List[dis.Instruction], start_idx: int,
                                                code: types.CodeType, simulator: 'StackSimulator') -> Optional[Tuple[str, int]]:
        """
        Detect parameterized decorator pattern: @decorator(args)

        Pattern: PUSH_NULL, LOAD_NAME, args..., KW_NAMES?, CALL n, LOAD_CONST defaults?, LOAD_CONST <code>, MAKE_FUNCTION, CALL 0, STORE_NAME
        Output:  @decorator(args)
                 def name(...):
                     body
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with PUSH_NULL
        if instructions[i].opname != 'PUSH_NULL':
            return None
        start_i = i
        i += 1

        # Skip CACHE, find LOAD_NAME/LOAD_GLOBAL (decorator function)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('LOAD_NAME', 'LOAD_GLOBAL', 'LOAD_FAST'):
            return None
        decorator_name = instructions[i].argval
        i += 1

        # Use stack simulation to get decorator arguments
        # Reset simulator to track this specific call
        from .stack import StackSimulator
        sim = StackSimulator()
        sim.push(NameValue(name=decorator_name))  # Decorator function

        kw_names = None
        call_arg_count = 0

        while i < len(instructions):
            while i < len(instructions) and instructions[i].opname == 'CACHE':
                i += 1
            if i >= len(instructions):
                return None

            instr = instructions[i]

            if instr.opname == 'KW_NAMES':
                kw_names = instr.argval
                i += 1
                continue

            if instr.opname == 'CALL':
                call_arg_count = instr.arg
                j = i + 1

                # Skip CACHE
                while j < len(instructions) and instructions[j].opname == 'CACHE':
                    j += 1

                # There might be default argument building before the code object
                # Pattern: LOAD_*, BUILD_TUPLE, LOAD_CONST <code>
                # Skip until we find LOAD_CONST with code object
                found_code = False
                search_limit = j + 20  # Safety limit

                while j < len(instructions) and j < search_limit:
                    while j < len(instructions) and instructions[j].opname == 'CACHE':
                        j += 1
                    if j >= len(instructions):
                        break

                    instr_j = instructions[j]

                    if instr_j.opname == 'LOAD_CONST' and hasattr(instr_j.argval, 'co_name'):
                        # Found code object
                        func_code = instr_j.argval
                        found_code = True
                        i = j + 1
                        break
                    elif instr_j.opname in ('LOAD_NAME', 'LOAD_FAST', 'LOAD_GLOBAL', 'LOAD_ATTR',
                                            'LOAD_CONST', 'BUILD_TUPLE', 'BUILD_LIST'):
                        # Skip default argument building
                        j += 1
                    else:
                        # Unexpected instruction - not this pattern
                        break

                if not found_code:
                    return None

                break

            # Execute instruction to build up decorator arguments on stack
            sim.execute(instr)
            i += 1

            # Safety limit
            if i - start_i > 20:
                return None
        else:
            return None

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find CALL 0 (decorator application)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'CALL':
            return None
        if instructions[i].arg != 0:
            return None  # Should be CALL 0 for decorator application
        i += 1

        # Skip CACHE, find STORE_NAME
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        stored_name = instructions[i].argval
        i += 1

        # Get decorator arguments from stack (should have: decorator, arg1, arg2, ...)
        # The decorator function and its arguments are on the simulated stack
        dec_args = []
        if sim.stack:
            # Stack has: [decorator_func, arg1, arg2, ...]
            for val in sim.stack[1:]:  # Skip decorator function itself
                dec_args.append(val.to_source())

        # Build decorator call string
        if kw_names and dec_args:
            n_kw = len(kw_names)
            pos_args = dec_args[:-n_kw] if n_kw < len(dec_args) else []
            kw_args = dec_args[-n_kw:] if n_kw <= len(dec_args) else dec_args
            args_parts = list(pos_args)
            args_parts.extend(f"{k}={v}" for k, v in zip(kw_names, kw_args))
            decorator_call = f"{decorator_name}({', '.join(args_parts)})"
        elif dec_args:
            decorator_call = f"{decorator_name}({', '.join(dec_args)})"
        else:
            decorator_call = f"{decorator_name}()"

        # Build function definition
        func_name = func_code.co_name
        args = list(func_code.co_varnames[:func_code.co_argcount])
        args_str = ", ".join(args)

        try:
            body = decompile_nested_code(func_code, indent=1)
            if body.strip():
                stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n{body}"
            else:
                stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n    pass"
        except Exception:
            stmt = f"@{decorator_call}\ndef {func_name}({args_str}):\n    pass  # body failed"

        return (stmt, i - start_i)

    @staticmethod
    def detect_function_pattern(instructions: List[dis.Instruction], start_idx: int,
                                code: types.CodeType) -> Optional[Tuple[str, int]]:
        """
        Detect function definition pattern.

        Pattern: LOAD_CONST <code>, MAKE_FUNCTION, STORE_NAME
        (Note: class methods have PUSH_NULL before)
        """
        if start_idx >= len(instructions):
            return None

        i = start_idx
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1

        if i >= len(instructions):
            return None

        # Must start with LOAD_CONST (code object)
        if instructions[i].opname != 'LOAD_CONST':
            return None

        func_code = instructions[i].argval
        # Check it's a code object
        if not hasattr(func_code, 'co_name'):
            return None

        start_i = i
        i += 1

        # Skip CACHE, find MAKE_FUNCTION
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname != 'MAKE_FUNCTION':
            return None
        i += 1

        # Skip CACHE, find STORE_NAME or STORE_FAST (for local functions)
        while i < len(instructions) and instructions[i].opname == 'CACHE':
            i += 1
        if i >= len(instructions) or instructions[i].opname not in ('STORE_NAME', 'STORE_FAST'):
            return None
        func_name = instructions[i].argval
        i += 1

        # Build function definition with recursive body decompilation
        # Get argument names from code object
        args = list(func_code.co_varnames[:func_code.co_argcount])
        args_str = ", ".join(args)

        # Try to decompile the function body recursively
        try:
            body = decompile_nested_code(func_code, indent=1)
            if body.strip():
                stmt = f"def {func_name}({args_str}):\n{body}"
            else:
                stmt = f"def {func_name}({args_str}):\n    pass"
        except Exception:
            stmt = f"def {func_name}({args_str}):\n    pass  # TODO: decompile function body"

        return (stmt, i - start_idx)


@dataclass
class DecompileContext:
    """Context passed during decompilation."""
    code: types.CodeType
    cfg: CFG
    structures: StructureTree
    indent: int = 0
    in_loop: bool = False
    in_class: bool = False
    processed_blocks: Set[int] = field(default_factory=set)


class ASTCodeGenerator:
    """
    Generates Python source code from CFG and detected structures.

    Strategy:
    1. Process blocks in topological order
    2. Recognize structure patterns and emit appropriate constructs
    3. Use StackSimulator to convert linear sequences to expressions
    4. Handle nested code objects recursively
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.output = StringIO()
        self.indent_level = 0
        self.indent_str = "    "
        self.simulator = StackSimulator()

    def generate(self, code: types.CodeType) -> str:
        """
        Generate source code from a code object.

        Args:
            code: Python code object to decompile

        Returns:
            Generated Python source code
        """
        self.output = StringIO()
        self.indent_level = 0
        self.simulator.reset()

        # Build CFG
        cfg_builder = CFGBuilder()
        cfg = cfg_builder.build_cfg(code)

        if self.verbose:
            print(dump_cfg(cfg, include_instructions=True))

        # Detect structures
        detector = StructureDetector(cfg)
        structures = detector.detect_all()

        if self.verbose:
            print(dump_structures(detector))

        # Create context
        ctx = DecompileContext(
            code=code,
            cfg=cfg,
            structures=structures,
        )

        # Add module docstring if present
        if code.co_consts and isinstance(code.co_consts[0], str):
            doc = code.co_consts[0]
            if not doc.startswith('<') and len(doc) > 1:
                self.writeline(f'"""{doc}"""')
                self.writeline()

        # Process starting from entry block
        if cfg.entry_block:
            self._process_block(cfg.entry_block, ctx)

        return self.output.getvalue()

    def write(self, text: str):
        """Write text to output."""
        self.output.write(text)

    def writeline(self, text: str = ""):
        """Write an indented line."""
        if text:
            self.write(self.indent_str * self.indent_level + text)
        self.write("\n")

    def _is_jump_only_block(self, block: BasicBlock) -> bool:
        """Check if block contains only jump instructions (no real statements)."""
        jump_ops = {'JUMP_FORWARD', 'JUMP_BACKWARD', 'JUMP_BACKWARD_NO_INTERRUPT'}
        for instr in block.instructions:
            if instr.opname == 'CACHE':
                continue
            if instr.opname not in jump_ops:
                return False
        return True

    def _process_block(self, block: BasicBlock, ctx: DecompileContext):
        """
        Process a basic block and its control flow successors.

        Recognizes patterns and emits appropriate constructs.
        """
        if block.id in ctx.processed_blocks:
            return
        ctx.processed_blocks.add(block.id)

        # Check if this block starts a detected structure
        structure = ctx.structures.block_to_structure.get(block.id)

        if isinstance(structure, Loop) and structure.header.id == block.id:
            self._emit_loop(structure, ctx)
            # Process exit block after loop
            if structure.exit_block and structure.exit_block.id not in ctx.processed_blocks:
                self._process_block(structure.exit_block, ctx)
            return

        if isinstance(structure, Conditional) and structure.condition_block.id == block.id:
            self._emit_conditional(structure, ctx)
            # Process merge block after conditional
            if structure.merge_block and structure.merge_block.id not in ctx.processed_blocks:
                self._process_block(structure.merge_block, ctx)
            return

        if isinstance(structure, TryExcept) and structure.entry_block and structure.entry_block.id == block.id:
            self._emit_try_except(structure, ctx)
            return

        # Process block instructions
        self._emit_block_instructions(block, ctx)

        # Process successors
        for succ in block.successors:
            edge_type = block.edge_types.get(succ.id)
            # Skip exception edges for now
            if edge_type == EdgeType.EXCEPTION:
                continue
            if succ.id not in ctx.processed_blocks:
                self._process_block(succ, ctx)

    def _emit_block_instructions(self, block: BasicBlock, ctx: DecompileContext):
        """Emit code for a basic block's instructions."""
        instructions = block.instructions
        i = 0

        while i < len(instructions):
            instr = instructions[i]

            if instr.opname == 'CACHE':
                i += 1
                continue

            # Try pattern matching first
            import_result = PatternMatcher.detect_import_pattern(instructions, i)
            if import_result:
                stmt, consumed = import_result
                self.writeline(stmt)
                i += consumed
                continue

            # Try class pattern
            class_result = PatternMatcher.detect_class_pattern(instructions, i, ctx.code)
            if class_result:
                stmt, consumed = class_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try simple decorator pattern (@decorator)
            simple_dec_result = PatternMatcher.detect_simple_decorator_pattern(instructions, i, ctx.code)
            if simple_dec_result:
                stmt, consumed = simple_dec_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try decorated function pattern (property setters, etc.)
            decorated_result = PatternMatcher.detect_decorated_function_pattern(instructions, i, ctx.code)
            if decorated_result:
                stmt, consumed = decorated_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try parameterized decorator pattern (@decorator(args))
            param_dec_result = PatternMatcher.detect_parameterized_decorator_pattern(instructions, i, ctx.code, self.simulator)
            if param_dec_result:
                stmt, consumed = param_dec_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try method decorator pattern (@obj.method(args))
            method_dec_result = PatternMatcher.detect_method_decorator_pattern(instructions, i, ctx.code)
            if method_dec_result:
                stmt, consumed = method_dec_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try function pattern
            func_result = PatternMatcher.detect_function_pattern(instructions, i, ctx.code)
            if func_result:
                stmt, consumed = func_result
                for line in stmt.split('\n'):
                    self.writeline(line)
                i += consumed
                continue

            # Try augmented attribute assignment pattern (obj.attr op= value)
            if instr.opname in ('LOAD_FAST', 'LOAD_NAME', 'LOAD_GLOBAL'):
                aug_result = PatternMatcher.detect_augmented_attr_assignment(instructions, i, self.simulator)
                if aug_result:
                    stmt, consumed = aug_result
                    self.writeline(stmt)
                    i += consumed
                    continue

            # Fall back to stack simulation
            result = self.simulator.execute(instr)

            if isinstance(result, str):
                # Statement to emit
                self._emit_statement(result, instr, ctx)

            i += 1

    def _emit_statement(self, stmt: str, instr: dis.Instruction, ctx: DecompileContext):
        """Emit a statement, handling imports specially."""
        # Skip module-level return None
        if instr.opname == 'RETURN_CONST' and instr.argval is None:
            # Module-level return None is implicit, don't emit
            return
        if instr.opname == 'RETURN_VALUE' and stmt == "return":
            # Bare return at module level
            return

        # Detect import patterns
        if instr.opname == 'IMPORT_NAME':
            # Look ahead for IMPORT_FROM pattern
            pass  # Handled by STORE_NAME after import

        elif instr.opname in ('STORE_NAME', 'STORE_GLOBAL', 'STORE_FAST'):
            # Check if this is assigning an imported module
            if stmt.startswith(f"{instr.argval} = "):
                rhs = stmt[len(f"{instr.argval} = "):]
                # Simplify import assignments
                if rhs == instr.argval:
                    # from X import Y -> Y = Y (skip the assignment)
                    return

        self.writeline(stmt)

    def _emit_loop(self, loop: Loop, ctx: DecompileContext):
        """Emit a loop structure."""
        ctx.processed_blocks.add(loop.header.id)

        if loop.loop_type == LoopType.FOR:
            self._emit_for_loop(loop, ctx)
        else:
            self._emit_while_loop(loop, ctx)

    def _emit_for_loop(self, loop: Loop, ctx: DecompileContext):
        """Emit a for loop."""
        # Get iterator from stack (set up before loop)
        iterator = self.simulator.peek()
        iterator_str = iterator.to_source() if iterator else "???"

        # Get loop variable from first instructions in body
        # Handle both simple (STORE_NAME) and tuple unpacking (UNPACK_SEQUENCE + STOREs)
        loop_vars = []
        skip_instrs = 0  # Number of instructions to skip in body (already consumed as loop var)

        if loop.body_blocks:
            first_body = min(loop.body_blocks)
            body_block = ctx.cfg.blocks.get(first_body)
            if body_block:
                instrs = [i for i in body_block.instructions if i.opname != 'CACHE']

                if instrs and instrs[0].opname == 'UNPACK_SEQUENCE':
                    # Tuple unpacking: for a, b in items
                    unpack_count = instrs[0].arg
                    skip_instrs = 1  # Skip UNPACK_SEQUENCE

                    # Collect the unpacked variable names
                    for i in range(1, min(unpack_count + 1, len(instrs))):
                        if instrs[i].opname in ('STORE_NAME', 'STORE_FAST'):
                            loop_vars.append(instrs[i].argval)
                            skip_instrs += 1
                        else:
                            break

                elif instrs and instrs[0].opname in ('STORE_NAME', 'STORE_FAST'):
                    # Simple loop variable
                    loop_vars.append(instrs[0].argval)
                    skip_instrs = 1

        loop_var = ", ".join(loop_vars) if loop_vars else "item"
        self.writeline(f"for {loop_var} in {iterator_str}:")
        self.indent_level += 1

        # Track output length to detect if body produced any statements
        output_before = self.output.tell()

        # Process body blocks, skipping the loop variable assignment instructions
        old_in_loop = ctx.in_loop
        ctx.in_loop = True

        first_body_id = min(loop.body_blocks) if loop.body_blocks else None
        for block_id in sorted(loop.body_blocks):
            if block_id not in ctx.processed_blocks:
                block = ctx.cfg.blocks.get(block_id)
                if block:
                    # Check if this block starts a nested conditional
                    # (can't use block_to_structure since loops override conditionals)
                    nested_cond = None
                    for struct in ctx.structures.structures:
                        if isinstance(struct, Conditional) and struct.condition_block.id == block_id:
                            nested_cond = struct
                            break

                    if nested_cond:
                        # Emit nested conditional, skipping loop var if first body block
                        skip_in_cond = skip_instrs if block_id == first_body_id else 0
                        self._emit_conditional(nested_cond, ctx, skip_in_cond)
                    elif block_id == first_body_id:
                        # Skip loop variable instructions for the first body block
                        self._emit_block_instructions_skip(block, ctx, skip_instrs)
                    else:
                        self._emit_block_instructions(block, ctx)
                    ctx.processed_blocks.add(block_id)

        ctx.in_loop = old_in_loop

        # If body was empty or produced no statements, add pass
        output_after = self.output.tell()
        if not loop.body_blocks or output_after == output_before:
            self.writeline("pass")

        self.indent_level -= 1

    def _emit_block_instructions_skip(self, block: BasicBlock, ctx: DecompileContext, skip: int):
        """Emit block instructions, skipping the first N non-CACHE instructions."""
        instructions = block.instructions
        i = 0
        skipped = 0

        while i < len(instructions):
            instr = instructions[i]

            if instr.opname == 'CACHE':
                i += 1
                continue

            # Skip first N instructions
            if skipped < skip:
                skipped += 1
                i += 1
                continue

            # Try pattern matching first
            import_result = PatternMatcher.detect_import_pattern(instructions, i)
            if import_result:
                stmt, consumed = import_result
                self.writeline(stmt)
                i += consumed
                continue

            # Try augmented attribute assignment pattern (obj.attr op= value)
            if instr.opname in ('LOAD_FAST', 'LOAD_NAME', 'LOAD_GLOBAL'):
                aug_result = PatternMatcher.detect_augmented_attr_assignment(instructions, i, self.simulator)
                if aug_result:
                    stmt, consumed = aug_result
                    self.writeline(stmt)
                    i += consumed
                    continue

            # Fall back to stack simulation
            result = self.simulator.execute(instr)

            if isinstance(result, str):
                self._emit_statement(result, instr, ctx)

            i += 1

    def _emit_while_loop(self, loop: Loop, ctx: DecompileContext):
        """Emit a while loop."""
        # Get condition from header
        condition = "True"  # Default for infinite loops

        header_last = loop.header.last_instruction
        if header_last and header_last.opname in ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE'):
            # Condition was popped - try to get from stack
            cond_val = self.simulator.peek()
            if cond_val:
                condition = cond_val.to_source()
                if header_last.opname == 'POP_JUMP_IF_TRUE':
                    # Loop continues while condition is False
                    condition = f"not ({condition})"

        self.writeline(f"while {condition}:")
        self.indent_level += 1

        # Process body blocks
        old_in_loop = ctx.in_loop
        ctx.in_loop = True

        for block_id in sorted(loop.body_blocks):
            if block_id not in ctx.processed_blocks:
                block = ctx.cfg.blocks.get(block_id)
                if block:
                    self._emit_block_instructions(block, ctx)
                    ctx.processed_blocks.add(block_id)

        ctx.in_loop = old_in_loop
        self.indent_level -= 1

        if not loop.body_blocks:
            self.writeline("pass")

    def _emit_conditional(self, cond: Conditional, ctx: DecompileContext, skip: int = 0):
        """Emit a conditional structure. Skip first N non-CACHE instructions if specified."""
        ctx.processed_blocks.add(cond.condition_block.id)

        # Get condition from the block
        condition = "True"
        cond_last = cond.condition_block.last_instruction
        if cond_last:
            # Process instructions with pattern matching (same as _emit_block_instructions)
            # BUT stop BEFORE the POP_JUMP_* instruction to capture the condition
            instructions = cond.condition_block.instructions
            jump_ops = ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                       'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE')
            i = 0
            skipped = 0
            while i < len(instructions):
                instr = instructions[i]

                if instr.opname == 'CACHE':
                    i += 1
                    continue

                # Skip first N instructions (e.g., loop variable in nested conditional)
                if skipped < skip:
                    skipped += 1
                    i += 1
                    continue

                # STOP before the jump instruction - capture condition first
                if instr.opname in jump_ops:
                    # The condition should be on top of stack now
                    cond_val = self.simulator.peek()
                    if cond_val:
                        condition = cond_val.to_source()
                        self.simulator.pop()  # Remove it

                        # POP_JUMP_IF_TRUE: jump target is TRUE edge, condition used as-is
                        # POP_JUMP_IF_FALSE: fall-through is TRUE edge, condition used as-is
                        # POP_JUMP_IF_NONE: fall-through (TRUE edge) is when NOT None
                        if instr.opname == 'POP_JUMP_IF_NONE':
                            condition = f"{condition} is not None"
                        # POP_JUMP_IF_NOT_NONE: jump target (TRUE edge) is when NOT None
                        elif instr.opname == 'POP_JUMP_IF_NOT_NONE':
                            condition = f"{condition} is not None"
                    break  # Don't process the jump itself

                # Try augmented attribute assignment pattern
                if instr.opname in ('LOAD_FAST', 'LOAD_NAME', 'LOAD_GLOBAL'):
                    aug_result = PatternMatcher.detect_augmented_attr_assignment(instructions, i, self.simulator)
                    if aug_result:
                        stmt, consumed = aug_result
                        self.writeline(stmt)
                        i += consumed
                        continue

                # Fall back to stack simulation
                result = self.simulator.execute(instr)
                if isinstance(result, str):
                    self.writeline(result)

                i += 1

        # Save stack state - both branches need same starting stack
        self.simulator.save_state(cond.condition_block.id)

        self.writeline(f"if {condition}:")
        self.indent_level += 1

        # Track output to detect empty branches (e.g., conditional expressions)
        output_before = self.output.tell()

        # Process true branch
        for block_id in sorted(cond.true_blocks):
            if block_id not in ctx.processed_blocks:
                block = ctx.cfg.blocks.get(block_id)
                if block:
                    self._emit_block_instructions(block, ctx)
                    ctx.processed_blocks.add(block_id)

        # Add pass if true branch produced no output
        output_after = self.output.tell()
        if not cond.true_blocks or output_after == output_before:
            self.writeline("pass")

        self.indent_level -= 1

        # Process elif chains
        for elif_block, elif_body in cond.elif_chains:
            if elif_block.id not in ctx.processed_blocks:
                # Restore stack state from branch point
                self.simulator.restore_state(cond.condition_block.id)

                # Get elif condition - similar to main if condition capture
                elif_cond = "True"
                ctx.processed_blocks.add(elif_block.id)

                # Process elif block instructions to capture condition
                elif_instructions = elif_block.instructions
                jump_ops = ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                           'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE')
                ei = 0
                while ei < len(elif_instructions):
                    einstr = elif_instructions[ei]

                    if einstr.opname == 'CACHE':
                        ei += 1
                        continue

                    # STOP before the jump instruction - capture condition
                    if einstr.opname in jump_ops:
                        econd_val = self.simulator.peek()
                        if econd_val:
                            elif_cond = econd_val.to_source()
                            self.simulator.pop()

                            # POP_JUMP_IF_NONE: fall-through (TRUE edge) is when NOT None
                            if einstr.opname == 'POP_JUMP_IF_NONE':
                                elif_cond = f"{elif_cond} is not None"
                            # POP_JUMP_IF_NOT_NONE: jump target (TRUE edge) is when NOT None
                            elif einstr.opname == 'POP_JUMP_IF_NOT_NONE':
                                elif_cond = f"{elif_cond} is not None"
                        break

                    # Execute instruction to build up condition
                    result = self.simulator.execute(einstr)
                    if isinstance(result, str):
                        self.writeline(result)

                    ei += 1

                # If condition couldn't be captured, treat as else block
                if elif_cond == "True":
                    self.writeline("else:")
                else:
                    self.writeline(f"elif {elif_cond}:")
                self.indent_level += 1

                # Track output to detect empty elif branches
                output_before = self.output.tell()

                for block_id in sorted(elif_body):
                    if block_id not in ctx.processed_blocks:
                        block = ctx.cfg.blocks.get(block_id)
                        if block:
                            self._emit_block_instructions(block, ctx)
                            ctx.processed_blocks.add(block_id)

                # Add pass if elif branch produced no output
                output_after = self.output.tell()
                if not elif_body or output_after == output_before:
                    self.writeline("pass")

                self.indent_level -= 1

        # Process else branch (false blocks not in elif chains)
        else_blocks = cond.false_blocks - {b.id for b, _ in cond.elif_chains}
        else_blocks -= {body_id for _, body in cond.elif_chains for body_id in body}

        # Check if else_blocks only contain jumps (no real statements)
        has_real_else = False
        for block_id in else_blocks:
            block = ctx.cfg.blocks.get(block_id)
            if block and not self._is_jump_only_block(block):
                has_real_else = True
                break

        if else_blocks and has_real_else and cond.condition_type in (ConditionType.IF_ELSE, ConditionType.IF_ELIF_ELSE):
            # Restore stack state from branch point
            self.simulator.restore_state(cond.condition_block.id)

            self.writeline("else:")
            self.indent_level += 1

            # Track output to detect empty branches (e.g., conditional expressions)
            output_before = self.output.tell()

            for block_id in sorted(else_blocks):
                if block_id not in ctx.processed_blocks:
                    block = ctx.cfg.blocks.get(block_id)
                    if block:
                        self._emit_block_instructions(block, ctx)
                        ctx.processed_blocks.add(block_id)

            # Add pass if else branch produced no output
            output_after = self.output.tell()
            if output_after == output_before:
                self.writeline("pass")

            self.indent_level -= 1
        else:
            # Mark jump-only blocks as processed
            for block_id in else_blocks:
                ctx.processed_blocks.add(block_id)

    def _emit_try_except(self, te: TryExcept, ctx: DecompileContext):
        """Emit a try/except structure."""
        self.writeline("try:")
        self.indent_level += 1

        # Process try blocks
        for block_id in sorted(te.try_blocks):
            if block_id not in ctx.processed_blocks:
                block = ctx.cfg.blocks.get(block_id)
                if block:
                    self._emit_block_instructions(block, ctx)
                    ctx.processed_blocks.add(block_id)

        if not te.try_blocks:
            self.writeline("pass")

        self.indent_level -= 1

        # Process except handlers
        for handler_block, exc_type, body_blocks in te.except_handlers:
            ctx.processed_blocks.add(handler_block.id)

            if exc_type:
                self.writeline(f"except {exc_type}:")
            else:
                self.writeline("except:")

            self.indent_level += 1

            for block_id in sorted(body_blocks):
                if block_id not in ctx.processed_blocks:
                    block = ctx.cfg.blocks.get(block_id)
                    if block:
                        self._emit_block_instructions(block, ctx)
                        ctx.processed_blocks.add(block_id)

            if not body_blocks:
                self.writeline("pass")

            self.indent_level -= 1

        # Process else blocks
        if te.else_blocks:
            self.writeline("else:")
            self.indent_level += 1
            for block_id in sorted(te.else_blocks):
                if block_id not in ctx.processed_blocks:
                    block = ctx.cfg.blocks.get(block_id)
                    if block:
                        self._emit_block_instructions(block, ctx)
                        ctx.processed_blocks.add(block_id)
            self.indent_level -= 1

        # Process finally blocks
        if te.finally_blocks:
            self.writeline("finally:")
            self.indent_level += 1
            for block_id in sorted(te.finally_blocks):
                if block_id not in ctx.processed_blocks:
                    block = ctx.cfg.blocks.get(block_id)
                    if block:
                        self._emit_block_instructions(block, ctx)
                        ctx.processed_blocks.add(block_id)
            self.indent_level -= 1


def decompile_code(code: types.CodeType, verbose: bool = False) -> str:
    """
    Decompile a code object to Python source.

    Args:
        code: Python code object
        verbose: Whether to print debug info

    Returns:
        Generated Python source code
    """
    generator = ASTCodeGenerator(verbose=verbose)
    return generator.generate(code)
