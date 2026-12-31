#!./env/bin/python3
# -*- coding: utf-8 -*-


def ensure_even_len(x):
    if x.shape[-1] % 2 == 0:
        return x
    else:
        return x[..., :-1]
