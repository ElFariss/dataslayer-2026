"""Minimal stand-in for apex.normalization (SeedVR2 imports FusedLayerNorm / FusedRMSNorm); same parameter names."""
import torch.nn as nn


def FusedLayerNorm(normalized_shape, elementwise_affine=True, eps=1e-5):
    return nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)


def FusedRMSNorm(normalized_shape, elementwise_affine=True, eps=1e-5):
    return nn.RMSNorm(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)
