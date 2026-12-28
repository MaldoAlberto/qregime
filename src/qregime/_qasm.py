"""Fast OpenQASM loading for the analysis layers.

pyzx's QASM parser runs a full ``lark`` grammar on every gate parameter, twice
(once to split the parameter list, once per angle). On circuits with many
arbitrary rotations that is ~87% of ``qregime.profile``'s run time (see
research/comparison/PERF_STRESS.md). This module keeps pyzx's parser and its
exact semantics, and adds two shortcuts in front of it:

1. A parameter list with no nested parentheses is split on commas directly,
   instead of through the grammar.
2. Each angle string is converted once and cached. A plain decimal literal
   (``0.47``, ``-3``) is converted with the same two rounding steps pyzx
   applies, so the resulting ``Fraction`` is identical. Anything else
   (``pi/4``, ``2*pi/3``, expressions) goes through pyzx unchanged.

pyzx also rounds every angle to a multiple of pi/1048576 or a nearby fraction,
which turns a rotation below about 1.5e-6 rad into no gate at all. Such angles
keep their value here, so the rotation is still counted.

Everything the shortcuts do not cover (OpenQASM 3, gate bodies with bound
parameters, nested parentheses) falls back to pyzx's own code path.
"""
from __future__ import annotations

import math
import os
import re
from fractions import Fraction

import pyzx as zx
from pyzx.circuit.qasmparser import QASMParser
from pyzx.circuit.gates import qasm_gate_table
from pyzx.utils import settings

from . import circuit as _circuit

_PYZX_GATES = frozenset(qasm_gate_table) | {"id"}

# Smaller angles are rounding noise (cos(pi/2) = 6e-17), not rotations.
_MIN_ANGLE = 1e-12

_DECIMAL = re.compile(r"-?(?:\d+\.?\d*|\.\d+)")
_FLAT_CALL = re.compile(r"([^()\s]+)\(([^()]*)\)(.*)", re.S)


def _small_phase(val: str, bound: dict) -> Fraction:
    """The phase, in units of pi, of an angle that pyzx rounded to zero.
    ``bound`` maps gate-body parameters to their phases."""
    names = ",".join(bound)
    values = ",".join(_circuit._number(float(v) * math.pi) for v in bound.values())
    text = (f"OPENQASM 2.0;gate g({names}) a {{ U({val},0,0) a; }}"
            f"qreg q[1];g({values}) q[0];")
    try:
        circ = _circuit.parse(text)
        angle = circ.expand(circ.instructions[0])[0][2][0]
    except _circuit.QASMError:
        return Fraction(0)      # pyzx-only syntax: keep pyzx's answer
    # Above 1e-5 rad pyzx reached zero by removing full turns, not by rounding.
    if not _MIN_ANGLE < abs(angle) < 1e-5:
        return Fraction(0)
    return Fraction(angle / math.pi).limit_denominator(10 ** 15)


class _FastQASMParser(QASMParser):
    def __init__(self):
        super().__init__()
        self._phase_cache: dict[str, Fraction] = {}

    def extract_command_parts(self, c):
        if self.qasm_version != 2:
            return super().extract_command_parts(c)
        m = _FLAT_CALL.fullmatch(c)
        if m is None:
            return super().extract_command_parts(c)
        name, params, rest = m.groups()
        try:
            phases = [self.parse_phase_arg(v) for v in params.split(",") if v.strip()]
        except Exception:
            # Invalid parameters: let pyzx raise its own, usual error.
            return super().extract_command_parts(c)
        args = [s.strip() for s in rest.lstrip().split(",") if s.strip()]
        return name, phases, args

    def parse_phase_arg(self, val):
        if self._param_subst is not None:  # inside a parametrized gate body
            return super().parse_phase_arg(val) or _small_phase(val, self._param_subst)
        val = val.strip()
        cached = self._phase_cache.get(val)
        if cached is not None:
            return cached
        if _DECIMAL.fullmatch(val):
            # Same two steps as pyzx: its grammar first rounds the literal to
            # Fraction(float(x)).limit_denominator() (pyzx.symbolic, rule
            # `decimal`), then parse_phase_arg divides by pi and rounds again.
            const = Fraction(float(val)).limit_denominator()
            phase = Fraction(float(const) / math.pi).limit_denominator(
                settings.float_to_fraction_max_denominator)
        else:
            phase = super().parse_phase_arg(val)
        if phase == 0 and val not in ("0", "0.0"):
            phase = _small_phase(val, {})
        self._phase_cache[val] = phase
        return phase


def _pyzx_readable(qasm_path: str) -> str:
    """The circuit's gates as OpenQASM 2 that pyzx can read: parameters
    evaluated to plain decimals, and gates pyzx does not know expanded into
    ones it does. Raises ``QASMError`` if qregime cannot read the file either."""
    circ = _circuit.load(qasm_path)
    _circuit.strip_final_measurements(circ)     # raises on dynamic circuits
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circ.num_qubits}];"]
    for inst in circ.gates():
        for name, qubits, params in circ.expand(inst, keep=_PYZX_GATES):
            args = f"({','.join(map(_circuit._number, params))})" if params else ""
            lines.append(f"{name}{args} {','.join(f'q[{q}]' for q in qubits)};")
    return "\n".join(lines) + "\n"


def load_pyzx(qasm_path: str) -> zx.Circuit:
    """``zx.Circuit.from_qasm_file``, for every OpenQASM 2 circuit qregime reads.

    pyzx rejects some valid files: scientific notation and functions in
    angles, and the qelib1.inc gates c3x, c4x, c3sqrtx, rccx, rc3x and u0.
    Those are rewritten and read again. If qregime cannot read the file
    either, pyzx's own error is raised.
    """
    with open(qasm_path) as f:
        text = f.read()
    try:
        circuit = _FastQASMParser().parse(text)
    except Exception as error:
        try:
            readable = _pyzx_readable(qasm_path)
        except _circuit.QASMError:
            raise error from None
        circuit = _FastQASMParser().parse(readable)
    circuit.name = os.path.basename(qasm_path)
    return circuit
