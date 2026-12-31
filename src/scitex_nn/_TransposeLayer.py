#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.nn as nn


class TransposeLayer(nn.Module):
    def __init__(
        self,
        axis1,
        axis2,
    ):
        super().__init__()
        self.axis1 = axis1
        self.axis2 = axis2

    def forward(self, x):
        return x.transpose(self.axis1, self.axis2)
