"""A small, dependency-free OpenQASM 2 reader.

qregime only needs a flat list of gates, so it reads OpenQASM 2 itself
instead of depending on a quantum SDK. Any framework that exports
OpenQASM 2 (Qiskit, Cirq, PennyLane, Braket, tket, ...) can feed qregime.

What it reads:
  - ``qreg``/``creg`` declarations (several registers are flattened in
    declaration order, the convention used by most SDKs);
  - the standard library ``qelib1.inc`` (bundled), other ``include`` files
    relative to the circuit, and ``gate`` definitions;
  - gate calls with parameter expressions (``pi``, ``+ - * / ^``,
    ``sin cos tan exp ln sqrt asin acos atan``) and register broadcasting;
  - ``measure``, ``reset``, ``barrier`` and ``if`` statements, which are kept
    as non-unitary instructions so callers can decide what to do with them.

``Circuit.instructions`` keeps the gates as written (top level, not
expanded). ``Circuit.basis_ops()`` expands every gate into the primitive
``U(theta, phi, lambda)`` and ``CX`` gates, which is what the simulators use.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Optional

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NON_UNITARY = ("measure", "reset", "barrier", "if")
MAX_REGISTER_BITS = 10_000
MAX_INCLUDE_DEPTH = 32
MAX_INCLUDE_BYTES = 1_000_000
MAX_EXPANDED_GATE_OPS = 100_000
# Both keep parsing and evaluating an expression within Python's recursion limit.
MAX_EXPRESSION_DEPTH = 32
MAX_EXPRESSION_TOKENS = 500
_QELIB_PATH = os.path.realpath(os.path.join(_DATA, "qelib1.inc"))


class QASMError(ValueError):
    """The file is not valid OpenQASM 2, or uses something qregime cannot read."""


# --------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<ws>\s+|//[^\n]*)
  | (?P<string>"[^"]*")
  | (?P<real>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>->|==|[{}()\[\];,+\-*/^])
""", re.VERBOSE)


@dataclass
class _Tok:
    kind: str
    text: str
    start: int
    end: int


# A whole gate call with literal numbers on one or two indexed qubits, such as
# "rz(0.3) q[4];". Almost every line of a large file has this form, so the
# parser reads it in one match; anything else goes through the tokens.
_PLAIN_CALL = re.compile(
    r"\s*([a-z][A-Za-z0-9_]*)\s*(?:\(([\d.eE+\-,\s]*)\))?\s*"
    r"\b([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]\s*(?:,\s*([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]\s*)?;")
_PLAIN_NUMBER = re.compile(r"\s*(-?)((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*")
_KEYWORDS = frozenset({"include", "qreg", "creg", "gate", "opaque", "measure", "reset",
                       "barrier", "if"})


# --------------------------------------------------------------------------
# parameter expressions
# --------------------------------------------------------------------------

_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
          "ln": math.log, "sqrt": math.sqrt, "asin": math.asin, "acos": math.acos,
          "atan": math.atan}


def _evaluate(expr, env: dict) -> float:
    kind = expr[0]
    try:
        if kind == "num":
            value = expr[1]
        elif kind == "var":
            if expr[1] not in env:
                raise QASMError(f"unknown parameter {expr[1]!r}")
            value = env[expr[1]]
        elif kind == "neg":
            value = -_evaluate(expr[1], env)
        elif kind == "call":
            value = _FUNCS[expr[1]](_evaluate(expr[2], env))
        else:
            a, b = _evaluate(expr[1], env), _evaluate(expr[2], env)
            if kind == "+":
                value = a + b
            elif kind == "-":
                value = a - b
            elif kind == "*":
                value = a * b
            elif kind == "/":
                value = a / b
            else:
                value = a ** b  # "^"
    except QASMError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise QASMError(f"invalid parameter expression: {error}") from None
    if isinstance(value, complex) or not math.isfinite(value):
        raise QASMError("parameter expression must be a finite real number")
    return value


# --------------------------------------------------------------------------
# IR
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Instruction:
    """One top-level operation. ``qubits`` are flat indices."""
    name: str
    qubits: tuple
    params: tuple = ()
    statement: int = -1     # index into Circuit.statements (source span)
    clbits: tuple = ()      # measure: the classical bit written
    condition: tuple = ()   # if: (first classical bit, size, value)
    body: tuple = ()        # if: the instructions it controls


@dataclass
class _GateDef:
    params: list
    qargs: list
    body: list              # [(name, [param exprs], [qarg names])]
    opaque: bool = False


@dataclass
class Circuit:
    num_qubits: int
    instructions: list
    gate_defs: dict
    statements: list = field(default_factory=list)   # (start, end, kind) in source text
    text: str = ""
    name: str = ""
    num_clbits: int = 0

    def gates(self):
        """Top-level unitary gates (no measure/reset/barrier/if)."""
        return [i for i in self.instructions if i.name not in NON_UNITARY]

    def count_ops(self) -> dict:
        counts: dict = {}
        for inst in self.instructions:
            counts[inst.name] = counts.get(inst.name, 0) + 1
        return counts

    # -- expansion to U and CX ---------------------------------------------

    def expand(self, inst: Instruction, keep=frozenset()) -> list:
        """``inst`` as a list of ("U", (q,), (theta, phi, lam)) and ("CX", (c, t), ()).

        Standard-library gates named in ``keep`` are left whole, as
        (name, qubits, params). A gate the file redefines is always expanded.
        """
        out: list = []
        self._expand(inst.name, list(inst.params), list(inst.qubits), out, depth=0, gate_stack=(),
                     keep=keep)
        return out

    def _expand(self, name, params, qubits, out, depth, gate_stack, keep=frozenset()):
        if depth > 64:
            raise QASMError(f"gate {name!r}: definitions nest too deeply (recursive?)")
        if name in keep and self.gate_defs.get(name) is _qelib1_library().get(name, self):
            if len(out) >= MAX_EXPANDED_GATE_OPS:
                raise QASMError(f"gate expansion exceeds {MAX_EXPANDED_GATE_OPS} operations")
            out.append((name, tuple(qubits), tuple(params)))
            return
        if name == "U":
            if len(out) >= MAX_EXPANDED_GATE_OPS:
                raise QASMError(f"gate expansion exceeds {MAX_EXPANDED_GATE_OPS} operations")
            out.append(("U", (qubits[0],), tuple(params)))
            return
        if name == "CX":
            if len(out) >= MAX_EXPANDED_GATE_OPS:
                raise QASMError(f"gate expansion exceeds {MAX_EXPANDED_GATE_OPS} operations")
            out.append(("CX", (qubits[0], qubits[1]), ()))
            return
        if name in gate_stack:
            raise QASMError(f"recursive gate definition detected for {name!r}")
        gate = self.gate_defs.get(name)
        if gate is None:
            raise QASMError(f"gate {name!r} is not defined")
        if gate.opaque:
            raise QASMError(f"gate {name!r} is opaque: no definition to simulate")
        env = dict(zip(gate.params, params))
        env["pi"] = math.pi
        binding = dict(zip(gate.qargs, qubits))
        for sub_name, sub_params, sub_qargs in gate.body:
            if sub_name == "barrier":
                continue
            self._expand(sub_name, [_evaluate(p, env) for p in sub_params],
                         [binding[a] for a in sub_qargs], out, depth + 1, gate_stack + (name,),
                         keep)

    def basis_ops(self, gates_only: bool = True) -> list:
        """Every gate expanded into U/CX, in order, each tagged with the index
        of the top-level instruction it came from: (kind, qubits, params, index)."""
        ops = []
        # The limit stops a small file from expanding into a huge circuit. A
        # large file may expand in proportion to its own length.
        limit = max(MAX_EXPANDED_GATE_OPS, 4 * len(self.text))
        for k, inst in enumerate(self.instructions):
            if inst.name in NON_UNITARY:
                if gates_only:
                    continue
                ops.append((inst.name, inst.qubits, inst.params, k))
                continue
            for kind, qubits, params in self.expand(inst):
                if len(ops) >= limit:
                    raise QASMError(f"circuit expansion exceeds {limit} operations")
                ops.append((kind, qubits, params, k))
        return ops


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------

class _Parser:
    def __init__(self, text: str, source: str, base_dir: Optional[str],
                 include_root: Optional[str] = None, include_stack=()):
        self.text, self.source = text, source
        self.base_dir = os.path.realpath(base_dir) if base_dir else None
        self.include_root = os.path.realpath(include_root or base_dir) if (include_root or base_dir) else None
        self.include_stack = tuple(os.path.realpath(path) for path in include_stack)
        self.toks: list = []    # read on demand, up to position ``pos``
        self.pos = 0
        self.i = 0
        self.expr_depth = 0
        self.qregs: dict = {}
        self.cregs: dict = {}
        self.n_qubits = 0
        self.n_clbits = 0
        self.gate_defs: dict = {}
        self.instructions: list = []
        self.statements: list = []

    # token helpers
    def _peek(self, k=0):
        j = self.i + k
        while j >= len(self.toks) and self.pos < len(self.text):
            m = _TOKEN.match(self.text, self.pos)
            if m is None:
                line = self.text.count("\n", 0, self.pos) + 1
                raise QASMError(f"{self.source}:{line}: unexpected character {self.text[self.pos]!r}")
            if m.lastgroup != "ws":
                self.toks.append(_Tok(m.lastgroup, m.group(), m.start(), m.end()))
            self.pos = m.end()
        return self.toks[j] if j < len(self.toks) else None

    def _error(self, msg, tok=None):
        tok = tok or self._peek() or (self.toks[-1] if self.toks else None)
        line = self.text.count("\n", 0, tok.start) + 1 if tok else 1
        raise QASMError(f"{self.source}:{line}: {msg}")

    def _next(self):
        tok = self._peek()
        if tok is None:
            self._error("unexpected end of file")
        self.i += 1
        return tok

    def _expect(self, text):
        tok = self._next()
        if tok.text != text:
            self._error(f"expected {text!r}, found {tok.text!r}", tok)
        return tok

    def _accept(self, text):
        tok = self._peek()
        if tok is not None and tok.text == text:
            self.i += 1
            return True
        return False

    def _ident(self):
        tok = self._next()
        if tok.kind != "id":
            self._error(f"expected a name, found {tok.text!r}", tok)
        return tok.text

    def _int(self):
        tok = self._next()
        if tok.kind != "real" or not tok.text.isdigit():
            self._error(f"expected an integer, found {tok.text!r}", tok)
        return int(tok.text)

    # expressions: sum := term (('+'|'-') term)*, term := unary (('*'|'/') unary)*,
    # unary := '-' unary | power, power := atom ('^' unary)?
    def _expr(self):
        node = self._term()
        while self._peek() is not None and self._peek().text in ("+", "-"):
            op = self._next().text
            node = (op, node, self._term())
        return node

    def _term(self):
        node = self._unary()
        while self._peek() is not None and self._peek().text in ("*", "/"):
            op = self._next().text
            node = (op, node, self._unary())
        return node

    def _unary(self):
        if self.expr_depth >= MAX_EXPRESSION_DEPTH:
            self._error(f"parameter expression nests deeper than {MAX_EXPRESSION_DEPTH} levels")
        self.expr_depth += 1
        node = self._signed_power()
        self.expr_depth -= 1
        return node

    def _signed_power(self):
        if self._accept("-"):
            return ("neg", self._unary())
        if self._accept("+"):
            return self._unary()
        node = self._atom()
        if self._accept("^"):
            node = ("^", node, self._unary())
        return node

    def _atom(self):
        tok = self._next()
        if tok.kind == "real":
            return ("num", float(tok.text))
        if tok.text == "(":
            node = self._expr()
            self._expect(")")
            return node
        if tok.kind == "id":
            if tok.text == "pi":
                return ("num", math.pi)
            if tok.text in _FUNCS:
                self._expect("(")
                arg = self._expr()
                self._expect(")")
                return ("call", tok.text, arg)
            return ("var", tok.text)
        self._error(f"unexpected {tok.text!r} in expression", tok)

    def _expr_list(self, closing=")"):
        items = []
        if self._accept(closing):
            return items
        while True:
            start = self.i
            items.append(self._expr())
            if self.i - start > MAX_EXPRESSION_TOKENS:
                self._error(f"parameter expression is longer than {MAX_EXPRESSION_TOKENS} tokens")
            if self._accept(closing):
                return items
            self._expect(",")

    # registers and arguments
    def _arg(self, regs, kind):
        name = self._ident()
        if name not in regs:
            self._error(f"unknown {kind} register {name!r}")
        offset, size = regs[name]
        if self._accept("["):
            idx = self._int()
            self._expect("]")
            if idx >= size:
                self._error(f"index {idx} out of range for {name}[{size}]")
            return [offset + idx]
        return [offset + k for k in range(size)]

    def _broadcast(self, args):
        sizes = {len(a) for a in args if len(a) > 1}
        if len(sizes) > 1:
            self._error("registers of different sizes in one statement")
        n = sizes.pop() if sizes else 1
        return [tuple(a[k] if len(a) > 1 else a[0] for a in args) for k in range(n)]

    # statements
    def parse(self, top_level=True):
        if top_level:
            if self._peek() is None or self._peek().text != "OPENQASM":
                self._error("expected an OPENQASM 2.0 version declaration")
            self._next()
            version = self._next().text
            if version != "2.0":
                self._error(f"only OpenQASM 2.0 is supported, found version {version}")
            self._expect(";")
        while True:
            while self._plain_call():
                pass
            if self._peek() is None:
                break
            start = self._peek().start
            kind = self._statement()
            self.statements.append((start, self.toks[self.i - 1].end, kind))

    def _plain_call(self) -> bool:
        """Read one ``_PLAIN_CALL`` if it comes next and is valid. If not, read
        nothing: the general path then handles it or reports the error."""
        if self.i < len(self.toks):
            return False
        m = _PLAIN_CALL.match(self.text, self.pos)
        if m is None:
            return False
        name, numbers, reg_a, index_a, reg_b, index_b = m.groups()
        gate = self.gate_defs.get(name)
        if gate is None or name in _KEYWORDS:
            return False
        params = ()
        if numbers is not None:
            literals = [_PLAIN_NUMBER.fullmatch(x) for x in numbers.split(",")]
            if None in literals:
                return False
            params = tuple(-float(x[2]) if x[1] else float(x[2]) for x in literals)
            if not all(map(math.isfinite, params)):
                return False
        qubits = []
        for reg, index in ((reg_a, index_a), (reg_b, index_b)):
            if reg is not None:
                offset, size = self.qregs.get(reg, (0, 0))
                if len(index) > 9 or int(index) >= size:
                    return False
                qubits.append(offset + int(index))
        if (len(params), len(qubits)) != (len(gate.params), len(gate.qargs)) \
                or len(set(qubits)) != len(qubits):
            return False
        self.instructions.append(Instruction(name, tuple(qubits), params, len(self.statements)))
        self.statements.append((m.start(1), m.end(), "call"))
        self.pos = m.end()
        return True

    def _statement(self):
        tok = self._peek()
        word = tok.text
        if word == "include":
            self._next()
            fname = self._next().text.strip('"')
            self._expect(";")
            self._include(fname)
            return "include"
        if word in ("qreg", "creg"):
            self._next()
            name_tok = self._peek()
            name = self._ident()
            if name in self.qregs or name in self.cregs:
                self._error(f"register {name!r} is already declared", name_tok)
            self._expect("[")
            size_tok = self._peek()
            size = self._int()
            if size <= 0:
                self._error("register size must be a positive integer", size_tok)
            self._expect("]")
            self._expect(";")
            if word == "qreg":
                if size > MAX_REGISTER_BITS - self.n_qubits:
                    self._error(f"declared qubits exceed the supported limit of {MAX_REGISTER_BITS}", size_tok)
                self.qregs[name] = (self.n_qubits, size)
                self.n_qubits += size
            else:
                if size > MAX_REGISTER_BITS - self.n_clbits:
                    self._error(f"declared classical bits exceed the supported limit of {MAX_REGISTER_BITS}", size_tok)
                self.cregs[name] = (self.n_clbits, size)
                self.n_clbits += size
            return word
        if word in ("gate", "opaque"):
            self._gate_definition(opaque=word == "opaque")
            return word
        if word == "measure":
            self._next()
            q = self._arg(self.qregs, "quantum")
            self._expect("->")
            c = self._arg(self.cregs, "classical")
            self._expect(";")
            if len(q) != len(c):
                self._error("measure: quantum and classical registers differ in size")
            sid = len(self.statements)
            self.instructions += [Instruction("measure", (qa,), (), sid, clbits=(ca,))
                                  for qa, ca in zip(q, c)]
            return "measure"
        if word == "reset":
            self._next()
            q = self._arg(self.qregs, "quantum")
            self._expect(";")
            sid = len(self.statements)
            self.instructions += [Instruction("reset", (qa,), (), sid) for qa in q]
            return "reset"
        if word == "barrier":
            self._next()
            qubits = []
            while True:
                qubits += self._arg(self.qregs, "quantum")
                if self._accept(";"):
                    break
                self._expect(",")
            self.instructions.append(Instruction("barrier", tuple(qubits), (), len(self.statements)))
            return "barrier"
        if word == "if":
            self._next()
            self._expect("(")
            reg_tok = self._peek()
            reg = self._ident()
            if reg not in self.cregs:
                self._error(f"{reg!r} is not a classical register", reg_tok)
            self._expect("==")
            condition = self.cregs[reg] + (self._int(),)
            self._expect(")")
            first = len(self.instructions)
            if self._statement() not in ("call", "measure", "reset"):
                self._error("if can only control a gate, a measurement or a reset", tok)
            body = tuple(self.instructions[first:])
            controlled = range(condition[0], condition[0] + condition[1])
            if len(body) > 1 and any(c in controlled for inst in body for c in inst.clbits):
                self._error("if: measuring a register into the register it tests is not supported", tok)
            touched = sorted({q for inst in self.instructions[first:] for q in inst.qubits})
            del self.instructions[first:]
            self.instructions.append(Instruction("if", tuple(touched), (), len(self.statements),
                                                 condition=condition, body=body))
            return "if"
        self._gate_call()
        return "call"

    def _include(self, fname):
        if fname == "qelib1.inc":
            library = _qelib1_library()
        else:
            if self.include_root is None:
                self._error("custom include requires a source file directory")
            root = os.path.realpath(self.include_root)
            path = os.path.realpath(os.path.join(self.base_dir or root, fname))
            try:
                contained = os.path.commonpath((root, path)) == root
            except ValueError:
                contained = False
            if not contained:
                self._error(f"include file {fname!r} escapes the source directory")
            if not os.path.exists(path):
                self._error(f"include file {fname!r} not found")
            if path in self.include_stack:
                self._error(f"cyclic include detected for {fname!r}")
            if len(self.include_stack) >= MAX_INCLUDE_DEPTH:
                self._error(f"include nesting exceeds the supported limit of {MAX_INCLUDE_DEPTH}")
            library = _read_library(path, root, self.include_stack + (path,))
        for name, gate in library.items():
            self.gate_defs.setdefault(name, gate)

    def _gate_definition(self, opaque):
        self._next()
        name = self._ident()
        params = []
        if self._accept("("):
            if not self._accept(")"):
                while True:
                    params.append(self._ident())
                    if self._accept(")"):
                        break
                    self._expect(",")
        qargs = [self._ident()]
        while self._accept(","):
            qargs.append(self._ident())
        if opaque:
            self._expect(";")
            self.gate_defs[name] = _GateDef(params, qargs, [], opaque=True)
            return
        self._expect("{")
        body = []
        while not self._accept("}"):
            sub = self._ident()
            sub_params = self._expr_list() if self._accept("(") else []
            sub_qargs = [self._ident()]
            while self._accept(","):
                sub_qargs.append(self._ident())
            self._expect(";")
            for a in sub_qargs:
                if a not in qargs:
                    self._error(f"gate {name!r}: unknown qubit argument {a!r}")
            body.append((sub, sub_params, sub_qargs))
        self.gate_defs[name] = _GateDef(params, qargs, body)

    def _gate_call(self):
        tok = self._peek()
        name = self._ident()
        exprs = self._expr_list() if self._accept("(") else []
        args = [self._arg(self.qregs, "quantum")]
        while self._accept(","):
            args.append(self._arg(self.qregs, "quantum"))
        self._expect(";")
        if name not in ("U", "CX") and name not in self.gate_defs:
            self._error(f"gate {name!r} is not defined (missing include \"qelib1.inc\"?)", tok)
        expected = (3, 1) if name == "U" else (0, 2) if name == "CX" else (
            len(self.gate_defs[name].params), len(self.gate_defs[name].qargs))
        if (len(exprs), len(args)) != expected:
            self._error(f"gate {name!r} takes {expected[0]} parameters and {expected[1]} "
                        f"qubits, got {len(exprs)} and {len(args)}", tok)
        try:
            params = tuple(_evaluate(e, {"pi": math.pi}) for e in exprs)
        except QASMError as error:
            self._error(str(error), tok)
        sid = len(self.statements)
        for qubits in self._broadcast(args):
            if len(set(qubits)) != len(qubits):
                self._error(f"gate {name!r} applied to the same qubit twice", tok)
            # SDK convention: U and CX are written as u and cx
            self.instructions.append(Instruction({"U": "u", "CX": "cx"}.get(name, name),
                                                 qubits, params, sid))


def _not_utf8(path: str, error: UnicodeDecodeError) -> QASMError:
    return QASMError(f"{os.path.basename(path)} is not UTF-8 text "
                     f"(byte 0x{error.object[error.start]:02x}); save it as UTF-8")


def read_text(path: str) -> str:
    """The text of an OpenQASM file: UTF-8, with or without a byte order mark."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError as error:
        raise _not_utf8(path, error) from None


def _read_library(path: str, include_root: str, include_stack=()) -> dict:
    with open(path, "rb") as f:
        text = f.read(MAX_INCLUDE_BYTES + 1)
    if len(text) > MAX_INCLUDE_BYTES:
        raise QASMError(f"include file {os.path.basename(path)!r} exceeds {MAX_INCLUDE_BYTES} bytes")
    try:
        text = text.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise _not_utf8(path, error) from None
    p = _Parser(text, os.path.basename(path), os.path.dirname(path),
                include_root=include_root, include_stack=include_stack)
    p.parse(top_level=False)
    return p.gate_defs


@lru_cache(maxsize=1)
def _qelib1_library() -> dict:
    return _read_library(_QELIB_PATH, _DATA, (_QELIB_PATH,))


def parse(text: str, source: str = "<string>", base_dir: Optional[str] = None) -> Circuit:
    """Parse OpenQASM 2 source text.

    The standard-library gates are available even without ``include
    "qelib1.inc"`` (lenient, like Qiskit's legacy reader for its builtins);
    a definition in the file overrides them.
    """
    root = os.path.realpath(base_dir) if base_dir else None
    source_path = os.path.realpath(os.path.join(root, source)) if root and not source.startswith("<") else None
    include_stack = (source_path,) if source_path and os.path.isfile(source_path) else ()
    p = _Parser(text, source, root, include_root=root, include_stack=include_stack)
    p.gate_defs = dict(_qelib1_library())
    p.parse()
    return Circuit(num_qubits=p.n_qubits, instructions=p.instructions, gate_defs=p.gate_defs,
                   statements=p.statements, text=text, name=os.path.splitext(source)[0],
                   num_clbits=p.n_clbits)


def load(path: str) -> Circuit:
    """Parse an OpenQASM 2 file."""
    return parse(read_text(path), os.path.basename(path), os.path.dirname(os.path.abspath(path)))


def strip_final_measurements(circ: Circuit) -> Optional[str]:
    """OpenQASM text of ``circ`` without barriers, final measurements and
    classical registers (see :func:`to_qasm`), or None if there is nothing
    to strip.

    A measurement is final when no later operation touches its qubit.
    Mid-circuit measurements, resets and classically controlled gates
    change what the circuit computes, so they raise ``QASMError``.
    """
    if not any(inst.name in NON_UNITARY for inst in circ.instructions):
        return None
    later: set = set()
    blocking: set = set()
    for inst in reversed(circ.instructions):
        if inst.name == "barrier":
            continue
        if inst.name == "measure" and inst.qubits[0] not in later:
            continue    # final measurement
        if inst.name in ("measure", "reset", "if"):
            blocking.add(inst.name)
        later.update(inst.qubits)
    if blocking:
        raise QASMError(
            f"mid-circuit {'/'.join(sorted(blocking))} found: this is a dynamic circuit, "
            "not a list of gates")
    return to_qasm(circ, gates_only=True)


def _number(x: float) -> str:
    """Plain decimal preserving the round-trippable float value."""
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f"QASM gate parameters must be finite, got {x!r}")
    try:
        return format(Decimal(repr(value)), "f")
    except InvalidOperation:
        raise ValueError(f"invalid QASM gate parameter {x!r}") from None


def to_qasm(circ: Circuit, gates_only: bool = False) -> str:
    """OpenQASM 2 text for ``circ``: the file's own include and gate
    definitions verbatim, one flat register ``q``, and every gate call with
    its parameters evaluated to plain decimals. With ``gates_only``,
    measurements, barriers, resets and classical registers are left out."""
    lines = ["OPENQASM 2.0;"]
    for start, end, kind in circ.statements:
        if kind in ("include", "gate", "opaque"):
            lines.append(circ.text[start:end])
    lines.append(f"qreg q[{circ.num_qubits}];")
    if not gates_only and circ.num_clbits:
        lines.append(f"creg c[{circ.num_clbits}];")
    for inst in circ.instructions:
        if inst.name in NON_UNITARY:
            if gates_only:
                continue
            raise QASMError("to_qasm: only gates_only output is supported for non-unitary operations")
        params = f"({','.join(_number(x) for x in inst.params)})" if inst.params else ""
        lines.append(f"{inst.name}{params} {','.join(f'q[{q}]' for q in inst.qubits)};")
    return "\n".join(lines) + "\n"
