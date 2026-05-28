#!/usr/bin/env python3
"""DPO fallback placeholder.

DPO is intentionally not part of the first path. Use this only if ART GRPO is
blocked after the environment and SFT pipeline are already working.
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit("DPO is a fallback only. Prepare data/preference_pairs.jsonl before enabling this script.")


if __name__ == "__main__":
    main()

