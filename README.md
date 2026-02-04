# py312-decompiler

Python 3.12 bytecode decompiler using control flow graph analysis.

**Target: Python 3.12 bytecode only (magic 3531)**

Does not support Python 3.11 or earlier. Does not support Python 3.13+.

## Features

- Python 3.12 bytecode support (magic 3531)
- CFG-based control flow reconstruction
- Stack simulation for expression tree building
- Structure detection (loops, conditionals, try/except)
- Recursive decompilation of nested code objects

## Requirements

- Python 3.12 (to run the decompiler)
- Input: .pyc files compiled with Python 3.12
- networkx (optional, for dominator analysis)

## Installation

```bash
git clone https://github.com/biefg/py312-decompiler.git
cd py312-decompiler
pip install networkx  # optional
```

## Usage

### Single file

```bash
python decompile.py file.pyc
python decompile.py file.pyc -o output.py
```

### Directory batch

```bash
python decompile.py input_dir/ -o output_dir/
```

### Options

```
-o, --output    Output file or directory
-v, --verbose   Print debug information
--cfg           Force CFG-based decompilation
--linear        Force linear decompilation (faster, less accurate)
--dump-cfg      Dump CFG structure without decompiling
--dump-dis      Dump bytecode disassembly
```

### As library

```python
from decompiler import decompile_code
import marshal

with open('file.pyc', 'rb') as f:
    f.read(16)  # Skip header
    code = marshal.load(f)

source = decompile_code(code)
print(source)
```

## Architecture

```
decompile.py        Entry point and CLI (660 lines)
decompiler/
  __init__.py       Package exports
  cfg.py            Control flow graph construction (486 lines)
  structures.py     Loop/conditional/try detection (547 lines)
  stack.py          Stack simulation and expression trees (1300 lines)
  codegen.py        Code generation from CFG (1676 lines)
```

Total: ~4,700 lines

### Pipeline

1. **CFG Construction** - Parse bytecode into basic blocks, build edges
2. **Structure Detection** - Identify loops (back edges), conditionals (2-successor blocks), try/except (exception table)
3. **Stack Simulation** - Execute bytecode symbolically to build expression trees
4. **Code Generation** - Emit Python source from detected structures

## Supported

- imports
- assignments, augmented assignments
- binary/unary ops, comparisons
- function calls, *args, **kwargs
- for, while, if/elif/else
- try/except/finally
- classes, functions (recursive)
- generators, lambdas
- comprehensions
- f-strings
- decorators
- context managers
- match statements (partial)

## Output Differences

Decompiled code may differ from original but produce same result:

- Ternary → if/else
- `and`/`or` chains → nested conditionals
- Comprehensions rebuilt from iteration bytecode

## License

MIT License - see LICENSE file
