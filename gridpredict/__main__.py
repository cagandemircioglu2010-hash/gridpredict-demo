"""Command line: python -m gridpredict {download,run,figures,verify,slides,package,all}."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    if sys.version_info < (3, 11):  # noqa: UP036 - friendly message on the macOS system Python
        print("GridPredict Python 3.11+ gerektirir; bu komut Python "
              f"{sys.version.split()[0]} ile çalıştı ({sys.executable}).\n"
              "Sanal ortamın Python'unu doğrudan kullanın:  .venv/bin/python -m gridpredict <komut>\n"
              "(Bazı Mac'lerde `python` komutu sistemdeki eski Python'a takma addır.)", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(prog="python -m gridpredict", description=__doc__)
    parser.add_argument("command", choices=["download", "run", "figures", "verify", "slides", "package", "all"])
    args = parser.parse_args(argv)

    if args.command in ("download",):
        from .data import download_dataset
        print(json.dumps(download_dataset(), indent=2))
    if args.command in ("run", "all"):
        from .pipeline import run
        run()
    if args.command in ("figures", "run", "slides", "all"):
        from .tariff import build as build_tariff
        build_tariff()
    if args.command in ("figures", "run", "all"):
        from .plots import make_all_figures
        make_all_figures()
    if args.command in ("verify", "all"):
        from .verify import run_checks
        if not run_checks():
            return 1
    if args.command in ("slides", "all"):
        from .slides import build_deck
        build_deck()
    if args.command in ("package", "all"):
        from .package import build_zip
        build_zip()
    return 0


if __name__ == "__main__":
    sys.exit(main())
