#!/usr/bin/env python3
"""
Python 3.12 Bytecode Decompiler

Custom decompiler for Python 3.12 .pyc files since existing tools (uncompyle6, decompyle3)
don't support Python 3.12 bytecode (magic number 3531).

Architecture:
- CFG-based decompilation for control flow reconstruction
- Stack simulation for expression building
- Structure detection for loops/conditionals/try-except
- Fallback to linear decompilation for simple code

Usage:
    python pyc_decompiler_312.py <file.pyc>
    python pyc_decompiler_312.py <directory> -o <output_dir>
    python pyc_decompiler_312.py <file.pyc> --cfg  # Force CFG mode
    python pyc_decompiler_312.py <file.pyc> --linear  # Force linear mode
"""

import ast
import dis
import marshal
import struct
import sys
import types
from pathlib import Path
from io import StringIO
from dataclasses import dataclass, field
from typing import Any, List, Dict, Optional, Tuple, Set

# Python 3.12 magic numbers
PYTHON_312_MAGIC = 3531  # cpython-312
PYTHON_311_MAGIC = 3495  # cpython-311


def load_pyc(filepath: Path, verbose: bool = False) -> types.CodeType:
    """Load a .pyc file and return its code object."""
    with open(filepath, 'rb') as f:
        # Read header (16 bytes in Python 3.12)
        magic = f.read(4)
        magic_num = struct.unpack('<H', magic[:2])[0]

        if magic_num not in (PYTHON_312_MAGIC, PYTHON_311_MAGIC):
            if verbose:
                print(f"Warning: Unexpected magic number {magic_num}, expected {PYTHON_312_MAGIC}")

        # Skip rest of header
        # Python 3.7+: 4 bytes flags + 8 bytes (timestamp + size OR hash)
        f.read(12)

        # Read code object
        code = marshal.load(f)

        if not isinstance(code, types.CodeType):
            raise ValueError(f"Expected code object, got {type(code)}")

        return code


# ==============================================================================
# CFG-Based Decompiler (New)
# ==============================================================================

def decompile_cfg(code: types.CodeType, verbose: bool = False) -> str:
    """
    Decompile using CFG-based approach with structure detection.

    This is the new decompilation pipeline that handles control flow.
    """
    try:
        from decompiler import ASTCodeGenerator
        generator = ASTCodeGenerator(verbose=verbose)
        return generator.generate(code)
    except ImportError as e:
        if verbose:
            print(f"CFG decompiler import error: {e}")
        raise
    except Exception as e:
        if verbose:
            print(f"CFG decompilation error: {e}")
        raise


# ==============================================================================
# Linear Decompiler (Original, Fallback)
# ==============================================================================

@dataclass
class StackItem:
    """Represents an item on the symbolic stack during decompilation."""
    value: str
    type_hint: str = "unknown"
    is_name: bool = False
    is_const: bool = False
    priority: int = 0


class LinearDecompiler:
    """
    Linear bytecode decompiler (original implementation).

    Handles simple linear code well but struggles with control flow.
    Used as fallback when CFG decompiler fails.
    """

    BINARY_OPS = {
        0: '+', 1: '&', 2: '//', 3: '<<', 4: '@', 5: '*',
        6: '%', 7: '|', 8: '**', 9: '>>', 10: '-', 11: '/',
        12: '^', 13: '+', 14: '&', 15: '//', 16: '<<', 17: '@',
        18: '*', 19: '%', 20: '|', 21: '**', 22: '>>', 23: '-',
        24: '/', 25: '^',
    }

    INPLACE_OPS = {
        13: '+=', 14: '&=', 15: '//=', 16: '<<=', 17: '@=',
        18: '*=', 19: '%=', 20: '|=', 21: '**=', 22: '>>=',
        23: '-=', 24: '/=', 25: '^=',
    }

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.output = StringIO()
        self.indent_level = 0
        self.indent_str = "    "
        self.stack: List[StackItem] = []

    def write(self, text: str):
        self.output.write(text)

    def writeline(self, text: str = ""):
        if text:
            self.write(self.indent_str * self.indent_level + text)
        self.write("\n")

    def push(self, value: str, **kwargs):
        self.stack.append(StackItem(value=value, **kwargs))

    def pop(self) -> str:
        if not self.stack:
            return "???"
        return self.stack.pop().value

    def pop_n(self, n: int) -> List[str]:
        result = []
        for _ in range(n):
            result.insert(0, self.pop())
        return result

    def peek(self) -> Optional[StackItem]:
        return self.stack[-1] if self.stack else None

    def decompile(self, code: types.CodeType, is_module: bool = True) -> str:
        """Decompile a code object to source."""
        self.output = StringIO()
        self.stack = []

        if is_module:
            if code.co_consts and isinstance(code.co_consts[0], str):
                doc = code.co_consts[0]
                if not doc.startswith('<') and len(doc) > 1:
                    self.writeline(f'"""{doc}"""')
                    self.writeline()

        self._process_code(code)
        return self.output.getvalue()

    def _process_code(self, code: types.CodeType):
        """Process all instructions in code object."""
        for instr in dis.get_instructions(code):
            self._handle_instruction(instr, code)

    def _handle_instruction(self, instr: dis.Instruction, code: types.CodeType):
        """Handle a single bytecode instruction."""
        op = instr.opname
        arg = instr.arg
        argval = instr.argval

        # Skip CACHE
        if op == 'CACHE':
            return

        # Constants
        if op == 'LOAD_CONST':
            self.push(self._format_const(argval), is_const=True)

        # Names
        elif op in ('LOAD_NAME', 'LOAD_GLOBAL', 'LOAD_FAST', 'LOAD_DEREF'):
            self.push(argval, is_name=True)
        elif op == 'LOAD_ATTR':
            obj = self.pop()
            self.push(f"{obj}.{argval}")

        # Stores
        elif op in ('STORE_NAME', 'STORE_GLOBAL', 'STORE_FAST', 'STORE_DEREF'):
            val = self.pop()
            self.writeline(f"{argval} = {val}")
        elif op == 'STORE_ATTR':
            val = self.pop()
            obj = self.pop()
            self.writeline(f"{obj}.{argval} = {val}")
        elif op == 'STORE_SUBSCR':
            val = self.pop()
            key = self.pop()
            obj = self.pop()
            self.writeline(f"{obj}[{key}] = {val}")

        # Delete
        elif op in ('DELETE_NAME', 'DELETE_FAST', 'DELETE_GLOBAL'):
            self.writeline(f"del {argval}")
        elif op == 'DELETE_ATTR':
            obj = self.pop()
            self.writeline(f"del {obj}.{argval}")
        elif op == 'DELETE_SUBSCR':
            key = self.pop()
            obj = self.pop()
            self.writeline(f"del {obj}[{key}]")

        # Binary operations
        elif op == 'BINARY_OP':
            right = self.pop()
            left = self.pop()
            op_str = self.BINARY_OPS.get(arg, '+')
            self.push(f"{left} {op_str} {right}")
        elif op == 'BINARY_SUBSCR':
            key = self.pop()
            obj = self.pop()
            self.push(f"{obj}[{key}]")

        # Compare
        elif op == 'COMPARE_OP':
            right = self.pop()
            left = self.pop()
            cmp_op = argval if isinstance(argval, str) else str(argval)
            self.push(f"{left} {cmp_op} {right}")
        elif op == 'CONTAINS_OP':
            right = self.pop()
            left = self.pop()
            op_str = "not in" if arg else "in"
            self.push(f"{left} {op_str} {right}")
        elif op == 'IS_OP':
            right = self.pop()
            left = self.pop()
            op_str = "is not" if arg else "is"
            self.push(f"{left} {op_str} {right}")

        # Unary operations
        elif op == 'UNARY_NOT':
            val = self.pop()
            self.push(f"not {val}")
        elif op == 'UNARY_NEGATIVE':
            val = self.pop()
            self.push(f"-{val}")
        elif op == 'UNARY_POSITIVE':
            val = self.pop()
            self.push(f"+{val}")
        elif op == 'UNARY_INVERT':
            val = self.pop()
            self.push(f"~{val}")

        # Build collections
        elif op == 'BUILD_LIST':
            items = self.pop_n(arg)
            self.push(f"[{', '.join(items)}]")
        elif op == 'BUILD_TUPLE':
            items = self.pop_n(arg)
            if len(items) == 1:
                self.push(f"({items[0]},)")
            else:
                self.push(f"({', '.join(items)})")
        elif op == 'BUILD_SET':
            items = self.pop_n(arg)
            if items:
                self.push(f"{{{', '.join(items)}}}")
            else:
                self.push("set()")
        elif op == 'BUILD_MAP':
            items = []
            for _ in range(arg):
                val = self.pop()
                key = self.pop()
                items.insert(0, f"{key}: {val}")
            self.push(f"{{{', '.join(items)}}}")
        elif op == 'BUILD_CONST_KEY_MAP':
            keys = self.pop()
            vals = self.pop_n(arg)
            if keys.startswith('(') and keys.endswith(')'):
                key_list = [k.strip() for k in keys[1:-1].split(',') if k.strip()]
            else:
                key_list = [keys]
            pairs = [f"{k}: {v}" for k, v in zip(key_list, vals)]
            self.push(f"{{{', '.join(pairs)}}}")
        elif op == 'BUILD_STRING':
            parts = self.pop_n(arg)
            self.push(' + '.join(parts))
        elif op == 'BUILD_SLICE':
            if arg == 2:
                stop = self.pop()
                start = self.pop()
                self.push(f"{start}:{stop}")
            else:
                step = self.pop()
                stop = self.pop()
                start = self.pop()
                self.push(f"{start}:{stop}:{step}")

        # Function calls
        elif op == 'PUSH_NULL':
            self.push("NULL")
        elif op == 'CALL':
            nargs = arg
            args = self.pop_n(nargs)
            func = self.pop()
            if self.stack and self.peek() and self.peek().value == "NULL":
                self.pop()
            self.push(f"{func}({', '.join(args)})")

        # Return
        elif op in ('RETURN_VALUE', 'RETURN_CONST'):
            if op == 'RETURN_CONST':
                val = self._format_const(argval)
            else:
                val = self.pop()
            if val != 'None':
                self.writeline(f"return {val}")
            else:
                self.writeline("return")

        # Import
        elif op == 'IMPORT_NAME':
            fromlist = self.pop()
            level = self.pop()
            self.push(f"__import__('{argval}')")
        elif op == 'IMPORT_FROM':
            self.push(argval)

        # Pop
        elif op == 'POP_TOP':
            val = self.pop()
            if val and val != "NULL" and '(' in val:
                self.writeline(val)

        # Control flow (simplified - just emit marker comments)
        elif op == 'POP_JUMP_IF_FALSE':
            cond = self.pop()
            self.writeline(f"if {cond}:")
            self.indent_level += 1
        elif op == 'POP_JUMP_IF_TRUE':
            cond = self.pop()
            self.writeline(f"if not {cond}:")
            self.indent_level += 1
        elif op in ('JUMP_FORWARD', 'JUMP_BACKWARD'):
            if self.indent_level > 0:
                self.indent_level -= 1

        # Iterator
        elif op == 'GET_ITER':
            val = self.pop()
            self.push(f"iter({val})")
        elif op == 'FOR_ITER':
            pass  # Complex - handled by CFG

        # Stack ops
        elif op == 'COPY':
            if self.stack and arg <= len(self.stack):
                val = self.stack[-arg].value
                self.push(val)
        elif op == 'SWAP':
            if len(self.stack) >= arg:
                self.stack[-1], self.stack[-arg] = self.stack[-arg], self.stack[-1]

        # Exception handling
        elif op == 'RERAISE':
            self.writeline("raise")
        elif op == 'RAISE_VARARGS':
            if arg == 0:
                self.writeline("raise")
            elif arg == 1:
                exc = self.pop()
                self.writeline(f"raise {exc}")
            else:
                cause = self.pop()
                exc = self.pop()
                self.writeline(f"raise {exc} from {cause}")

        # Class/function
        elif op == 'LOAD_BUILD_CLASS':
            self.push("__build_class__")
        elif op == 'MAKE_FUNCTION':
            # Simplified - just push placeholder
            self.pop()  # code object
            self.push("<function>")

        # No-ops
        elif op in ('RESUME', 'NOP', 'EXTENDED_ARG', 'PRECALL',
                    'PUSH_EXC_INFO', 'POP_EXCEPT', 'KW_NAMES'):
            pass

        # Unknown
        else:
            if self.verbose:
                print(f"Unknown opcode: {op} (arg={arg})")

    def _format_const(self, val: Any) -> str:
        """Format a constant value as Python source."""
        if val is None:
            return "None"
        elif val is True:
            return "True"
        elif val is False:
            return "False"
        elif isinstance(val, str):
            escaped = val.replace('\\', '\\\\').replace('"', '\\"')
            escaped = escaped.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
            return f'"{escaped}"'
        elif isinstance(val, bytes):
            return repr(val)
        elif isinstance(val, (int, float, complex)):
            return repr(val)
        elif isinstance(val, tuple):
            if len(val) == 0:
                return "()"
            elif len(val) == 1:
                return f"({self._format_const(val[0])},)"
            else:
                return f"({', '.join(self._format_const(v) for v in val)})"
        elif isinstance(val, frozenset):
            if len(val) == 0:
                return "frozenset()"
            return f"frozenset({{{', '.join(self._format_const(v) for v in val)}}})"
        elif isinstance(val, types.CodeType):
            return f"<code object {val.co_name}>"
        else:
            return repr(val)


def decompile_linear(code: types.CodeType, verbose: bool = False) -> str:
    """Decompile using linear approach (fallback)."""
    decompiler = LinearDecompiler(verbose=verbose)
    return decompiler.decompile(code)


# ==============================================================================
# Hybrid Decompiler (Combines Both)
# ==============================================================================

def has_control_flow(code: types.CodeType) -> bool:
    """Check if code has control flow that requires CFG analysis."""
    for instr in dis.get_instructions(code):
        if instr.opname in ('POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE',
                            'POP_JUMP_IF_NONE', 'POP_JUMP_IF_NOT_NONE',
                            'JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP',
                            'FOR_ITER'):
            return True
    return False


def decompile_hybrid(code: types.CodeType, verbose: bool = False,
                     force_cfg: bool = False, force_linear: bool = False) -> str:
    """
    Hybrid decompiler that chooses the best approach.

    - Uses CFG for code with control flow
    - Uses linear for simple code
    - Falls back to linear if CFG fails
    """
    if force_linear:
        return decompile_linear(code, verbose)

    if force_cfg or has_control_flow(code):
        try:
            result = decompile_cfg(code, verbose)
            # Validate the result parses
            ast.parse(result)
            return result
        except Exception as e:
            if verbose:
                print(f"CFG decompilation failed, falling back to linear: {e}")
            return decompile_linear(code, verbose)
    else:
        return decompile_linear(code, verbose)


# ==============================================================================
# Public API
# ==============================================================================

def decompile_pyc(filepath: Path, verbose: bool = False,
                  mode: str = "hybrid") -> str:
    """
    Decompile a .pyc file to Python source.

    Args:
        filepath: Path to .pyc file
        verbose: Print debug info
        mode: "hybrid", "cfg", or "linear"

    Returns:
        Decompiled Python source code
    """
    code = load_pyc(filepath, verbose)

    if mode == "cfg":
        return decompile_cfg(code, verbose)
    elif mode == "linear":
        return decompile_linear(code, verbose)
    else:
        return decompile_hybrid(code, verbose)


def decompile_directory(input_dir: Path, output_dir: Path,
                        verbose: bool = False, mode: str = "hybrid") -> dict:
    """Decompile all .pyc files in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    stats = {"success": 0, "failed": 0, "valid_ast": 0, "errors": []}

    pyc_files = list(input_dir.rglob("*.pyc"))
    print(f"Found {len(pyc_files)} .pyc files")

    for pyc_file in pyc_files:
        try:
            # Calculate paths
            rel_path = pyc_file.relative_to(input_dir)
            out_path = output_dir / rel_path.with_suffix('.py')
            out_path.parent.mkdir(parents=True, exist_ok=True)

            # Decompile
            source = decompile_pyc(pyc_file, verbose=verbose, mode=mode)

            # Check if output is valid Python
            try:
                ast.parse(source)
                stats["valid_ast"] += 1
            except SyntaxError:
                pass

            # Write output
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(f"# Decompiled from: {pyc_file.name}\n")
                f.write(f"# Python 3.12 bytecode (mode: {mode})\n\n")
                f.write(source)

            stats["success"] += 1
            if verbose:
                print(f"  OK: {rel_path}")

        except Exception as e:
            stats["failed"] += 1
            stats["errors"].append((str(pyc_file), str(e)))
            if verbose:
                print(f"  FAIL: {rel_path} - {e}")

    return stats


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Python 3.12 Bytecode Decompiler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  hybrid   Choose best approach based on code complexity (default)
  cfg      Force CFG-based decompilation (better for control flow)
  linear   Force linear decompilation (simpler, faster)

Examples:
  %(prog)s file.pyc                    # Decompile to stdout
  %(prog)s file.pyc -o output.py       # Decompile to file
  %(prog)s directory/ -o output/       # Batch decompile
  %(prog)s file.pyc --cfg -v           # Force CFG with debug output
"""
    )
    parser.add_argument("input", help="Input .pyc file or directory")
    parser.add_argument("-o", "--output", help="Output file or directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--cfg", action="store_true", help="Force CFG mode")
    parser.add_argument("--linear", action="store_true", help="Force linear mode")
    parser.add_argument("--dump-cfg", action="store_true", help="Dump CFG without decompiling")
    parser.add_argument("--dump-dis", action="store_true", help="Dump disassembly")

    args = parser.parse_args()

    # Determine mode
    if args.cfg:
        mode = "cfg"
    elif args.linear:
        mode = "linear"
    else:
        mode = "hybrid"

    input_path = Path(args.input)

    if args.dump_dis:
        # Just dump disassembly
        code = load_pyc(input_path, args.verbose)
        dis.dis(code)
        return

    if args.dump_cfg:
        # Dump CFG structure
        try:
            from decompiler import CFGBuilder, dump_cfg
            code = load_pyc(input_path, args.verbose)
            builder = CFGBuilder()
            cfg = builder.build_cfg(code)
            print(dump_cfg(cfg, include_instructions=True))
        except ImportError as e:
            print(f"Error: CFG module not available: {e}")
            sys.exit(1)
        return

    if input_path.is_file():
        # Single file
        try:
            source = decompile_pyc(input_path, verbose=args.verbose, mode=mode)

            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    f.write(source)
                print(f"Decompiled to: {args.output}")
            else:
                print(source)

        except Exception as e:
            print(f"Error: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)

    elif input_path.is_dir():
        # Directory
        output_dir = Path(args.output) if args.output else input_path / "decompiled"

        stats = decompile_directory(input_path, output_dir,
                                    verbose=args.verbose, mode=mode)

        print(f"\nResults:")
        print(f"  Success: {stats['success']}")
        print(f"  Valid AST: {stats['valid_ast']}")
        print(f"  Failed: {stats['failed']}")

        if stats['errors'] and args.verbose:
            print(f"\nErrors:")
            for path, err in stats['errors'][:10]:
                print(f"  {path}: {err}")
            if len(stats['errors']) > 10:
                print(f"  ... and {len(stats['errors']) - 10} more")
    else:
        print(f"Error: {input_path} does not exist")
        sys.exit(1)


if __name__ == "__main__":
    main()
