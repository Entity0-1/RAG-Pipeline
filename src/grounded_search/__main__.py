"""Allow the package to run as ``python -m grounded_search``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
