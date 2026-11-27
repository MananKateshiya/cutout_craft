import sys
from pathlib import Path


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from cutout_craft.batch_cutout_craft import main as package_main

    return package_main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user (SIGINT). Exiting cleanly.", file=sys.stderr)
        sys.exit(130)
