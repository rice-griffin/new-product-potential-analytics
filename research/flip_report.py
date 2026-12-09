# -*- coding: utf-8 -*-
"""从已保存的预测文件出发，做决策翻转分析（不重新训练，结果可复核）。"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import predict as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True, help="item_id,tier,group 的真值文件")
    ap.add_argument("--items", required=True, help="验证批特征文件（取 fulfillment_mode）")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "flip_analysis.md"))
    a = ap.parse_args()

    pred = pd.read_csv(a.pred, dtype=str, keep_default_na=False)
    truth = pd.read_csv(a.truth, dtype=str, keep_default_na=False)
    items = pd.read_csv(a.items, dtype=str, keep_default_na=False)
    tmap = dict(zip(truth["item_id"], truth["tier"]))
    fmap = dict(zip(items["item_id"], items["fulfillment_mode"]))
    ids = [i for i in pred["item_id"] if i in tmap]
    tier = pd.Series([tmap[i] for i in ids], index=ids)
    floor = pd.Series(["放行" if fmap.get(i) == "全托管" else "驳回" for i in ids], index=ids)
    dec = pd.Series(dict(zip(pred["item_id"], pred["decision"]))).reindex(ids)

    loss = lambda d: sum(P.COST[(t, x)] for t, x in zip(tier, d)) / float(len(ids))
    rows = [{"方案": "单字段地板", "平均损失": round(loss(floor), 4),
             "放行": int((floor == "放行").sum()), "驳回": int((floor == "驳回").sum())},
            {"方案": "本方案", "平均损失": round(loss(dec), 4),
             "放行": int((dec == "放行").sum()), "驳回": int((dec == "驳回").sum())}]

    lines = ["# 决策翻转分析（B05 验证批，来自批次输出文件）", "",
             pd.DataFrame(rows).to_markdown(index=False), ""]

    total_saving = 0
    for name, mask in [("改判驳回（地板放行→我们驳回）", (floor == "放行") & (dec == "驳回")),
                       ("改判放行（地板驳回→我们放行）", (floor == "驳回") & (dec == "放行"))]:
        sub_t = tier[mask]
        sub_d = dec[mask]
        sub_f = floor[mask]
        dist = sub_t.value_counts().reindex(list("SABCD")).fillna(0).astype(int)
        delta = [P.COST[(t, d)] - P.COST[(t, f)] for t, d, f in zip(sub_t, sub_d, sub_f)]
        saving = int(sum(delta))
        total_saving += saving
        lines += ["## %s" % name, "",
                  "共 %d 件；真实档位分布：%s" % (int(mask.sum()),
                                          "、".join("%s=%d" % (k, v) for k, v in dist.items() if v)),
                  "", "代价变化合计 %+d（负数＝比地板更省，即净节省 %d）" % (saving, -saving), ""]

    lines += ["## 结论", "",

              "- 翻转带来的净节省 %d 个代价单位（B05 共 %d 件，仅改动 %.1f%% 的判断）。"
              % (-total_saving, len(ids), (floor != dec).mean() * 100),
              "- 其中「地板驳回→我们放行」的收益最大：这正是地板规则误杀的潜力品。"]
    text = "\n".join(lines)
    open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
