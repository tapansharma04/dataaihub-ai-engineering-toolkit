"""Offline NVIDIA hosted-endpoint (build.nvidia.com) adapter.

Converts captured public NVIDIA documents into canonical catalog records.
Scope is the hosted API catalog served from integrate.api.nvidia.com.
Self-hosted NIM containers follow a separate support lifecycle and are out of
scope.
"""

from samyak.model.providers.nvidia.adapter import catalog_from_nvidia_sources
from samyak.model.providers.nvidia.errors import (
    NvidiaAdapterError,
    NvidiaFetchError,
    NvidiaParseError,
)
from samyak.model.providers.nvidia.normalize import normalize_nvidia_observations
from samyak.model.providers.nvidia.parse import parse_nvidia_sources
from samyak.model.providers.nvidia.sources import CapturedSource, captured_document

__all__ = [
    "CapturedSource",
    "NvidiaAdapterError",
    "NvidiaFetchError",
    "NvidiaParseError",
    "captured_document",
    "catalog_from_nvidia_sources",
    "normalize_nvidia_observations",
    "parse_nvidia_sources",
]
