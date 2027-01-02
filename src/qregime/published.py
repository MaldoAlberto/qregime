"""Surface-code memories measured on real processors, with their sources.

They can replace the fitted noise model: ``decide_regime(...,
measured_memory="google_willow")``. The experiments reach distance 7 at most,
so larger codes are extrapolated. How well the two-qubit error predicts these
values: research/case_studies/PUBLISHED_LAMBDA.md.
"""
import json
import os

from .resources import _DATA_DIR, MeasuredMemory

with open(os.path.join(_DATA_DIR, "published_memories.json"), encoding="utf-8") as _f:
    #: name -> the measurement, its decoder, source and caveats
    PUBLISHED_MEMORIES = json.load(_f)


def published_memory(name: str) -> MeasuredMemory:
    """The :class:`MeasuredMemory` published for a processor."""
    if not isinstance(name, str) or name not in PUBLISHED_MEMORIES:
        raise ValueError(f"unknown measured memory {name!r}; options: {sorted(PUBLISHED_MEMORIES)}")
    m = PUBLISHED_MEMORIES[name]
    return MeasuredMemory(m["suppression"], m["logical_error_per_round"], m["distance"],
                          tuple(m["suppression_interval"]))
