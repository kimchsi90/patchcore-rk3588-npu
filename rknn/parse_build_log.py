"""Summarize the post-fusion layer table printed in an RKNN verbose build log.

Usage: python parse_build_log.py <build_verbose.log>
"""
import collections
import re
import sys

LOG = sys.argv[1]
PAT = re.compile(r"RKNN: \[[\d:.]+\] (\d+)\s+(\w+)\s+(\w+)\s+(NPU|CPU)\s+(\S+)\s+(\([\d,]+\))\s+(\d+)/(\d+)/(\d+)\s+(\d+)")


def main() -> int:
    rows = []
    with open(LOG, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                rows.append(dict(id=int(m[1]), op=m[2], tgt=m[4], out=m[6],
                                 ddr=int(m[7]), npu=int(m[8]), tot=int(m[9])))
    if not rows:
        print(f"no layer table found in {LOG}")
        return 1
    total = sum(r["tot"] for r in rows)
    print(f"layers after RKNN fusion: {len(rows)}  total cycles: {total}")
    print("op/target counts:", dict(collections.Counter((r["op"], r["tgt"]) for r in rows)))
    agg = collections.defaultdict(int)
    for r in rows:
        agg[r["op"]] += r["tot"]
    print("cycles by op:")
    for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
        print(f"  {k:14s}{v:12d} {100 * v / total:5.1f}%")
    print("top 8 layers by total cycles:")
    for r in sorted(rows, key=lambda r: -r["tot"])[:8]:
        print(f"  id={r['id']:3d} {r['op']:12s} {r['tgt']} out={r['out']:18s} cycles={r['tot']} ddr={r['ddr']} npu={r['npu']}")
    print("CPU layers:", [(r["id"], r["op"]) for r in rows if r["tgt"] == "CPU"])
    mem = sum(1 for r in rows if r["ddr"] > r["npu"])
    print(f"memory-bound layers (ddr cycles > npu cycles): {mem} of {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
