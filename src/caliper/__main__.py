"""Enable `python -m caliper ...` execution."""

from __future__ import annotations

from caliper.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
