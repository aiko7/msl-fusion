import argparse
import ast
import math
import struct
from collections import Counter
from functools import lru_cache
from pathlib import Path

PARTS = ("pose", "face", "left", "right")
BLOCKS = ((0, 132), (132, 1536), (1536, 1599), (1599, 1662))
EXPECTED = {f"{i}.npy" for i in range(30)}


@lru_cache(maxsize=32)
def decoder(header):
    info = ast.literal_eval(header.decode("ascii").strip())
    if info["shape"] != (1662,) or info["descr"] not in ("<f8", ">f8"):
        raise ValueError("expected 1662 float64 values")
    return struct.Struct(info["descr"][0] + "1662d")


def read_frame(path):
    data = path.read_bytes()
    if data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("expected NumPy v1 frame")
    end = 10 + int.from_bytes(data[8:10], "little")
    values = decoder(data[10:end]).unpack(data[end:])
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite coordinates")
    return [any(values[start:end]) for start, end in BLOCKS]


def inspect_sequence(folder):
    counts = Counter(sequences=1)
    names = {p.name for p in folder.glob("*.npy")}
    missing = EXPECTED - names
    extra = names - EXPECTED
    if missing or extra:
        print(f"{folder}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    counts["missing"] = len(missing)
    counts["extra"] = len(extra)
    for name in sorted(EXPECTED & names):
        try:
            flags = read_frame(folder / name)
        except (OSError, ValueError, SyntaxError, KeyError, TypeError, struct.error) as exc:
            print(f"{folder / name}: {exc}")
            counts["invalid"] += 1
            continue
        counts["valid"] += 1
        counts.update(part for part, present in zip(PARTS, flags) if present)
        counts["together"] += all(flags)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Count frames with nonzero landmark blocks.")
    parser.add_argument("dataset", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "MSL_Data")
    parser.add_argument("--sequences", action="store_true", help="also print each sequence")
    args = parser.parse_args()
    if not args.dataset.is_dir():
        parser.error(f"dataset directory missing: {args.dataset}")
    columns = ("sequences", "valid", "missing", "extra", "invalid", *PARTS, "together")
    print("group", *columns, sep="\t")
    total = Counter()
    for label in sorted(p for p in args.dataset.iterdir() if p.is_dir()):
        subtotal = Counter()
        for folder in sorted(p for p in label.iterdir() if p.is_dir()):
            counts = inspect_sequence(folder)
            subtotal.update(counts)
            if args.sequences:
                print(f"{label.name}/{folder.name}", *(counts[k] for k in columns), sep="\t")
        print(label.name, *(subtotal[k] for k in columns), sep="\t", flush=True)
        total.update(subtotal)
    print("TOTAL", *(total[k] for k in columns), sep="\t")


if __name__ == "__main__":
    main()
