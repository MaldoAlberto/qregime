"""
qasm_safe_export.py -- fixes a real bug found in the large-scale
generalization test: `qiskit.qasm2.dumps()` writes very small angles in
SCIENTIFIC NOTATION (e.g. "9.587379924269612e-05"), and pyzx's QASM parser (a
`lark` grammar, see `pyzx/symbolic.py:parse_phase_list`) does not recognize
that notation -- it fails with
`TypeError: Phase expression '...e-05' contains unbound variables`, as if the
number were an unbound symbolic variable. Checked directly: the SAME value
written in plain decimal notation ("0.00009587379924269612") parses without
problems. This broke 3 of 21 circuits (QFT n=16,20,24) in this project's
large-scale test.

This module does not touch pyzx -- it reformats the QASM TEXT that Qiskit
produces, replacing every literal in scientific notation with its equivalent
decimal expansion before that text reaches pyzx.
"""
import re

_SCI_NOTATION = re.compile(r"(?<![\w.])(\d+\.?\d*)[eE]([+-]?\d+)")


def to_plain_decimal_qasm(qasm_str: str) -> str:
    """Replace each numeric literal in scientific notation in the QASM text
    with its equivalent in plain decimal notation, leaving the rest of the
    text untouched (gate names, registers, etc. do not match the
    pattern)."""

    def _replace(m):
        value = float(m.group(0))
        # 20 decimals are more than enough for the precision of a real
        # float64 (a double has ~15-17 significant digits); trailing zeros
        # are trimmed to keep the file clean.
        s = f"{value:.20f}".rstrip("0")
        if s.endswith("."):
            s += "0"
        return s

    return _SCI_NOTATION.sub(_replace, qasm_str)


def safe_qasm2_dumps(qc) -> str:
    """Same as `qiskit.qasm2.dumps(qc)`, but guarantees that the resulting
    text can be parsed by pyzx (no scientific notation)."""
    from qiskit import qasm2
    return to_plain_decimal_qasm(qasm2.dumps(qc))
