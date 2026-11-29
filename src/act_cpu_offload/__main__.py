"""Module execution entrypoint for ``python -m act_cpu_offload``."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
