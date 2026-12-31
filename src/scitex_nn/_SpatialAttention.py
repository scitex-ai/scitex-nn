#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary

import scitex_nn


class SpatialAttention(nn.Module):
    def __init__(self, n_chs_in):
        super().__init__()
        self.aap = nn.AdaptiveAvgPool1d(1)
        self.conv11 = nn.Conv1d(in_channels=n_chs_in, out_channels=1, kernel_size=1)

    def forward(self, x):
        """x: [batch_size, n_chs, seq_len]"""
        x_orig = x
        x = self.aap(x)
        x = self.conv11(x)

        return x * x_orig
