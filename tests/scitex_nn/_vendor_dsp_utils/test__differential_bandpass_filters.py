"""Tests for vendored differentiable bandpass filters."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch
import torch.nn as nn

from scitex_nn._vendor_dsp_utils._differential_bandpass_filters import (
    build_bandpass_filters,
)


class TestBuildBandpassFilters:
    """Tests for the build_bandpass_filters function."""

    def test_build_bandpass_filters_returns_tensor(self):
        """build_bandpass_filters returns a torch Tensor."""
        # Arrange
        sig_len, fs = 512, 1024
        pha_mids = nn.Parameter(torch.linspace(4, 12, 5))
        amp_mids = nn.Parameter(torch.linspace(60, 120, 3))
        # Act
        filters = build_bandpass_filters(sig_len, fs, pha_mids, amp_mids, cycle=3)
        # Assert
        assert isinstance(filters, torch.Tensor)

    def test_build_bandpass_filters_expected_number_of_filters(self):
        """build_bandpass_filters returns pha_n_bands + amp_n_bands filters."""
        # Arrange
        sig_len, fs = 512, 1024
        pha_n, amp_n = 5, 3
        pha_mids = nn.Parameter(torch.linspace(4, 12, pha_n))
        amp_mids = nn.Parameter(torch.linspace(60, 120, amp_n))
        # Act
        filters = build_bandpass_filters(sig_len, fs, pha_mids, amp_mids, cycle=3)
        # Assert
        assert filters.shape[0] == pha_n + amp_n

    def test_build_bandpass_filters_supports_backward(self):
        """build_bandpass_filters output supports gradient computation."""
        # Arrange
        sig_len, fs = 512, 1024
        pha_mids = nn.Parameter(torch.linspace(4, 12, 5))
        amp_mids = nn.Parameter(torch.linspace(60, 120, 3))
        # Act
        filters = build_bandpass_filters(sig_len, fs, pha_mids, amp_mids, cycle=3)
        loss = filters.sum()
        loss.backward()
        # Assert
        assert pha_mids.grad is not None


def _filter_sine(freq_hz, mid_hz):
    """Pass a unit sine through the learnable filter centred at ``mid_hz``."""
    fs, sig_len = 500, 2000
    filters = build_bandpass_filters(
        sig_len,
        fs,
        torch.tensor([5.0, mid_hz]),
        torch.tensor([100.0]),
        cycle=3,
    )
    sine = torch.sin(2 * torch.pi * freq_hz * torch.arange(sig_len) / fs)
    kernel = filters[1].to(sine.dtype)
    passed = torch.nn.functional.conv1d(
        sine[None, None], kernel[None, None], padding=kernel.shape[-1] // 2
    )[0, 0]
    return sine[500:-500], passed[500:-500]


class TestBandPosition:
    """The learnable band sits at the frequency it states."""

    @pytest.mark.parametrize("mid_hz", [10.0, 20.0, 40.0])
    def test_sine_at_the_stated_centre_passes_unchanged(self, mid_hz):
        # Arrange
        freq_hz = mid_hz
        # Act
        sine, passed = _filter_sine(freq_hz, mid_hz)
        # Assert
        assert torch.allclose(passed, sine, atol=0.1)

    @pytest.mark.parametrize("mid_hz", [10.0, 20.0, 40.0])
    def test_sine_at_twice_the_stated_centre_is_removed(self, mid_hz):
        # Arrange
        freq_hz = 2 * mid_hz
        # Act
        _, passed = _filter_sine(freq_hz, mid_hz)
        # Assert
        assert passed.abs().max() < 0.1
