"""
Python 3.12 Bytecode Decompiler Package

Provides control flow reconstruction and code generation for Python 3.12 .pyc files.

Modules:
    cfg         - Control Flow Graph construction
    structures  - Loop and conditional detection
    stack       - Stack simulation and expression trees
    codegen     - AST construction and code generation
"""

from .cfg import BasicBlock, CFG, CFGBuilder, dump_cfg
from .structures import Loop, Conditional, TryExcept, StructureDetector, dump_structures
from .stack import StackValue, StackSimulator, PhiNode
from .codegen import ASTCodeGenerator, decompile_code

__all__ = [
    'BasicBlock', 'CFG', 'CFGBuilder', 'dump_cfg',
    'Loop', 'Conditional', 'TryExcept', 'StructureDetector', 'dump_structures',
    'StackValue', 'StackSimulator', 'PhiNode',
    'ASTCodeGenerator', 'decompile_code',
]
