"""DSP helpers from the SciTeX umbrella, distributed under AGPL-3.0-only.

Source: https://github.com/scitex-ai/scitex-python
"""

from ._differential_bandpass_filters import (
    build_bandpass_filters,
    init_bandpass_filters,
)
from ._ensure_3d import ensure_3d
from ._ensure_even_len import ensure_even_len
from ._zero_pad import zero_pad
from .filter import design_filter

__all__ = [
    "build_bandpass_filters",
    "design_filter",
    "ensure_3d",
    "ensure_even_len",
    "init_bandpass_filters",
    "zero_pad",
]
