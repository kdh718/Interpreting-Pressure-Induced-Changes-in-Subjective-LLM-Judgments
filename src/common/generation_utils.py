#!/usr/bin/env python3
"""Minimal text normalization shared by the experiment runners."""

from __future__ import annotations

import re
from typing import Any


def normalize_ws(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
