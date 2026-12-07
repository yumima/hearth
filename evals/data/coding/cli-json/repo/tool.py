
import argparse
import sys

ITEMS = [("alpha", 3), ("beta", 12), ("gamma", 7)]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for name, size in ITEMS:
            print(f"{name:10s} {size}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
