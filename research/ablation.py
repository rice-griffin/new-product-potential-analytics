# -*- coding: utf-8 -*-
"""消融实验：在 B05 验证批上逐块去掉特征，看每块信号的真实贡献。"""
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "data", "raw"))
import predict as P  # noqa: E402
import evaluate as ev  # noqa: E402

DATA = os.path.join(ROOT, "..", "data", "raw")
DROPS = {
    "全量（102 特征）": [],
    "去掉字符 n-gram SVD": ["svd"],
    "去掉属性词目标编码": ["tok_te", "tok_hit"],
    "去掉店铺/供应商 ID 与目标编码": ["shop_id", "supplier_id", "te_shop_id", "te_supplier_id",
                                     "cnt_shop_id", "cnt_supplier_id"],
    "去掉类目趋势": ["demand", "supply", "ds_ratio", "demand_z", "demand_rank",
                 "supply_rank", "demand_delta", "demand_ratio", "demand_prev",
                 "demand_prev2", "demand_mean3", "cate_hist_n"],
    "去掉店铺历史快照": ["cum_sku", "cum_sku_log", "hist_missing", "hit_rate", "gmv_band"],
}


def run():
    rd = lambda n: P.read_csv(os.path.join(DATA, n))
    train, shop = rd("train.csv"), rd("shop.csv")
    hist, trend = rd("shop_hist_monthly.csv"), rd("category_trend.csv")
    tr = train[train["listing_batch"] < "B05"]
    va = train[train["listing_batch"] == "B05"].drop(columns=["tier"])
    Ftr, Fte, y, te = P.build_features(tr, va, shop, hist, trend)
    tm = dict(zip(train["item_id"], train["tier"]))
    truth = {i: tm[i] for i in te["item_id"]}
    group = {i: (g or "ALL") for i, g in zip(te["item_id"], te["shop_main_cate"])}
    shop_of = dict(zip(te["item_id"], te["shop_id"]))
    warm = set(tr["shop_id"].astype(str))
    is_cold = {i: shop_of[i] not in warm for i in truth}
    floor = np.array(["放行" if m == "全托管" else "驳回"
                      for m in te["fulfillment_mode"].astype(str)])
    floor_dec = ev.floor_decisions(te.to_dict("records"))

    rows = []
    for name, pre in DROPS.items():
        cols = [c for c in Ftr.columns
                if not any(c == p or c.startswith(p) for p in pre)]
        prob = None
        for sd in P.SEEDS:
            p = dict(P.PARAMS); p["seed"] = sd
            clf = lgb.LGBMClassifier(n_estimators=P.N_EST, **p)
            clf.fit(Ftr[cols], y, categorical_feature=[c for c in P.CAT_COLS if c in cols])
            pr = clf.predict_proba(Fte[cols])
            prob = pr if prob is None else prob + pr
        prob = prob / float(len(P.SEEDS))
        gain = prob @ np.array([15, 7, 3, 1, 0], float)
        score = {i: float(s) for i, s in zip(te["item_id"], np.clip(gain / 15, 0, 1))}
        dec = dict(zip(te["item_id"], P.decide(prob, floor)))
        macro, _, _, _ = ev.eval_stratified(truth, score, group)
        cold = ev.eval_cold(truth, score, is_cold)
        ndcg_part = 0.8 * macro + 0.2 * cold[3]
        _, dec_score, *_ = ev.eval_decision(truth, dec, score, floor_dec)
        rows.append({"variant": name, "n_feat": len(cols), "ndcg_part": ndcg_part,
                     "cold": cold[3], "decision": dec_score,
                     "total": 0.6 * ndcg_part + 0.4 * dec_score})
        print("%-34s feat=%-4d ndcg=%.4f cold=%.4f dec=%.4f total=%.4f"
              % (name, len(cols), ndcg_part, cold[3], dec_score, rows[-1]["total"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "ablation_results.csv"), index=False)
    print("\n" + df.to_markdown(index=False, floatfmt=".4f"))


if __name__ == "__main__":
    run()
