
import argparse
import json
import sys

ITEMS = [("alpha", 3), ("beta", 12), ("gamma", 7)]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        if a.json:
            print(json.dumps([{"name": n, "size": s} for n, s in ITEMS]))
        else:
            for name, size in ITEMS:
                print(f"{name:10s} {size}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
