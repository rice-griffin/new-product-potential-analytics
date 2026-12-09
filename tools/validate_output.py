#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""输出文件校验：列名 / 覆盖 / 唯一 / 值域 / 编码。

用法:
    python3 tools/validate_output.py --pred predictions.csv --items test.csv
"""
import argparse
import csv
import math
import sys


def read_rows(path):
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            cols = [(c or "").strip().lower() for c in (rd.fieldnames or [])]
            rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items()} for r in rd]
        return cols, rows
    except UnicodeDecodeError:
        sys.exit("[FAIL] %s 不是 UTF-8（Excel 另存的 GBK 会被拒收）" % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--items", required=True, help="测试集特征文件，用于核对 item_id 覆盖")
    a = ap.parse_args()

    cols, rows = read_rows(a.pred)
    _, items = read_rows(a.items)
    items_ids = {r["item_id"] for r in items}

    errs = []
    for c in ("item_id", "score", "decision"):
        if c not in cols:
            errs.append("缺少列 %s（实际表头 %s）" % (c, ",".join(cols)))

    seen, dup = set(), set()
    for n, r in enumerate(rows, 1):
        i = r.get("item_id", "")
        if not i:
            errs.append("第 %d 行 item_id 为空" % n)
            continue
        if i in seen:
            dup.add(i)
        seen.add(i)
        if i not in items_ids:
            errs.append("%s 不在测试集中" % i)
        try:
            v = float(r.get("score", ""))
            if not math.isfinite(v):
                errs.append("%s score 非有限数" % i)
            elif not 0.0 <= v <= 1.0:
                errs.append("%s score 越界 %s" % (i, v))
        except (TypeError, ValueError):
            errs.append("%s score 不可解析 %r" % (i, r.get("score")))
        if r.get("decision") not in ("放行", "驳回"):
            errs.append("%s decision 非法 %r" % (i, r.get("decision")))

    if dup:
        errs.append("item_id 重复：%s" % ", ".join(sorted(dup)[:5]))
    missing = items_ids - seen
    if missing:
        errs.append("缺少 %d 行（示例 %s）" % (len(missing), ", ".join(sorted(missing)[:5])))
    if len(rows) != len(items_ids):
        errs.append("行数 %d ≠ 测试集 %d" % (len(rows), len(items_ids)))

    if errs:
        print("校验失败（%d 项）：" % len(errs))
        for e in errs[:30]:
            print("  [FAIL]", e)
        sys.exit(1)
    allow = sum(1 for r in rows if r["decision"] == "放行")
    print("校验通过：%d 行，覆盖 %d 个 item_id，放行 %d / 驳回 %d，score∈[%.4f, %.4f]"
          % (len(rows), len(items_ids), allow, len(rows) - allow,
             min(float(r["score"]) for r in rows), max(float(r["score"]) for r in rows)))


if __name__ == "__main__":
    main()
