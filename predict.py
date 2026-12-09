#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新品冷启动动销潜力预测 —— 批跑程序。

用法:
    python3 predict.py --data-dir <只读数据目录> --out predictions.csv

工程约束:
    * 无网络、只读 --data-dir、只用 pandas/numpy/scipy/sklearn/lightgbm；
    * 仅 CPU、单次 <10 分钟、内存 <8GB；
    * 确定性：固定随机种子与线程数，关闭非确定性优化，同输入同输出；
    * 不读取 --data-dir 与自身目录之外的任何路径。

模型:
    LightGBM 五分类（S/A/B/C/D）。特征 = 结构化画像 + 店铺历史快照
    + 类目需求/供给趋势 + attr_vals 文本（字符 n-gram SVD、属性词目标编码）。
    score    = E[gain] / 15（单调变换，用于组内排序）
    decision = 期望代价最小化；相对「单字段地板」仅在边际足够大时翻转

时间口径（防穿越）:
    历史特征只 join listing_batch 相同的快照行（即"进入本批次之前"的状态）；
    店铺/类目/供应商/属性词的目标编码全部用扩张窗口，只用早于当前批次的标签。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

TIERS = ["S", "A", "B", "C", "D"]
GAIN = {"S": 15, "A": 7, "B": 3, "C": 1, "D": 0}
COST = {("S", "驳回"): 12, ("A", "驳回"): 8, ("B", "驳回"): 2,
        ("B", "放行"): 2, ("C", "放行"): 3, ("D", "放行"): 4,
        ("S", "放行"): 0, ("A", "放行"): 0, ("C", "驳回"): 0, ("D", "驳回"): 0}

PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03,
              num_leaves=31, min_data_in_leaf=60, feature_fraction=0.6,
              bagging_fraction=0.85, bagging_freq=1, lambda_l2=2.0,
              verbose=-1, num_threads=2, deterministic=True,
              force_row_wise=True)
N_EST = 900
SEEDS = (42, 123)
MARGIN = 1.2          # 相对地板的翻转边际（B02–B05 时间外 OOF 平均最优）
N_SVD = 48
N_RAW_TOK = 400
CAT_COLS = ["cate_group", "shop_main_cate", "supplier_region",
            "fulfillment_mode", "supplier_layer", "shop_level",
            "cate_code", "shop_id", "supplier_id"]


def log(msg):
    sys.stderr.write("[predict] %s\n" % msg)


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def band_num(v):
    """把 band 字段转成数值：4.5-5.0→4.75, b09→9, miss/空→NaN。"""
    if not isinstance(v, str) or v in ("", "miss"):
        return np.nan
    if v.startswith("b") and v[1:].isdigit():
        return float(int(v[1:]))
    if "-" in v and v[0].isdigit():
        a, b = v.split("-")[:2]
        try:
            return (float(a) + float(b)) / 2.0
        except ValueError:
            return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def base_feats(df):
    f = pd.DataFrame(index=df.index)
    price = pd.to_numeric(df["price"].replace("", np.nan), errors="coerce")
    f["price_log"] = np.log1p(price)
    f["price_missing"] = (df["price"] == "").astype(int)
    nar = pd.to_numeric(df["n_attr_rows"], errors="coerce")
    f["n_attr_rows"] = nar.where(nar >= 0)
    f["attr_missing"] = (df["n_attr_rows"] == "-1").astype(int)
    f["n_attr_types"] = pd.to_numeric(df["n_attr_types"], errors="coerce").where(nar >= 0)
    f["is_complete"] = (df["is_complete"] == "1").astype(int)
    f["has_price_ref"] = pd.to_numeric(df["has_price_ref"], errors="coerce")
    av = df["attr_vals"].fillna("")
    f["text_len"] = av.str.len()
    f["n_tokens"] = av.apply(lambda s: 0 if not s else len(s.split("；")))
    f["tok_len_mean"] = f["text_len"] / f["n_tokens"].replace(0, np.nan)
    for c in ["is_old_shop", "is_fashion_shop", "is_quality_shop",
              "is_potential_shop", "is_mid_price_shop", "is_kol_shop"]:
        f[c] = pd.to_numeric(df[c], errors="coerce")
    f["score_band"] = df["score_band"].map(band_num)
    f["onsale_band"] = df["onsale_band"].map(band_num)
    f["follow_band"] = df["follow_band"].map(band_num)
    return f


def add_hist(df, hist):
    h = hist[["shop_id", "batch", "cum_sku", "hit_rate_band", "gmv_band"]].copy()
    h["cum_sku"] = pd.to_numeric(h["cum_sku"], errors="coerce")
    h["hit_rate"] = h["hit_rate_band"].map(band_num)
    h["gmv_band"] = pd.to_numeric(h["gmv_band"], errors="coerce")
    h["gmv_band"] = h["gmv_band"].where(h["gmv_band"] > 0)
    h = h.drop(columns=["hit_rate_band"]).rename(columns={"batch": "listing_batch"})
    d = df.merge(h, on=["shop_id", "listing_batch"], how="left")
    d["cum_sku_log"] = np.log1p(d["cum_sku"])
    d["hist_missing"] = d["cum_sku"].isna().astype(int)
    return d


def add_trend(df, trend):
    t = trend.copy()
    t["demand"] = pd.to_numeric(t["demand_index"].replace("", np.nan), errors="coerce")
    t["supply"] = pd.to_numeric(t["supply_count"].replace("", np.nan), errors="coerce")
    t = t.sort_values(["cate_code", "batch"])
    g = t.groupby("cate_code")["demand"]
    t["demand_prev"] = g.shift(1)
    t["demand_prev2"] = g.shift(2)
    t["demand_mean3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    t["demand_delta"] = t["demand"] - t["demand_prev"]
    t["demand_ratio"] = t["demand"] / t["demand_mean3"]
    t["supply_log"] = np.log1p(t["supply"])
    t["supply_rank"] = t.groupby("batch")["supply_log"].rank(pct=True)
    t["demand_rank"] = t.groupby("batch")["demand"].rank(pct=True)
    t["demand_z"] = t.groupby("batch")["demand"].transform(
        lambda s: (s - s.mean()) / (s.std() + 1e-9))
    t["ds_ratio"] = t["demand"] / (1.0 + t["supply_log"])
    t["cate_hist_n"] = t.groupby("cate_code").cumcount()
    keep = ["cate_code", "batch", "demand", "demand_prev", "demand_prev2",
            "demand_mean3", "demand_delta", "demand_ratio", "supply_log",
            "supply_rank", "demand_rank", "demand_z", "ds_ratio", "cate_hist_n"]
    return df.merge(t[keep].rename(columns={"batch": "listing_batch"}),
                    on=["cate_code", "listing_batch"], how="left")


def expanding_te(train, test, key, smooth=20.0):
    """扩张窗口目标编码：预测批次 b 时只用 batch < b 的标签。"""
    y = train["_gain"].values.astype(float)
    gm_all = float(y.mean())
    out_tr = np.full(len(train), np.nan)
    for b in sorted(train["listing_batch"].unique()):
        m = (train["listing_batch"] == b).values
        prior = train.loc[~m & (train["listing_batch"] < b)]
        gm = prior["_gain"].mean() if len(prior) else gm_all
        st = prior.groupby(key)["_gain"].agg(["sum", "count"])
        enc = (st["sum"] + gm * smooth) / (st["count"] + smooth)
        out_tr[m] = train.loc[m, key].map(enc).fillna(gm).values
    st = train.groupby(key)["_gain"].agg(["sum", "count"])
    enc = (st["sum"] + gm_all * smooth) / (st["count"] + smooth)
    return out_tr, test[key].map(enc).fillna(gm_all).values


def token_matrix(tr_txt, te_txt, min_cnt=50, max_tok=N_RAW_TOK):
    from collections import Counter
    c = Counter()
    for s in pd.concat([tr_txt, te_txt]).fillna(""):
        for t in str(s).split("；"):
            t = t.strip()
            if t:
                c[t] += 1
    toks = [t for t, n in c.most_common(max_tok) if n >= min_cnt]
    idx = {t: i for i, t in enumerate(toks)}

    def mat(sr):
        M = np.zeros((len(sr), len(toks)), dtype=np.float32)
        for i, s in enumerate(sr.fillna("").astype(str)):
            for t in s.split("；"):
                j = idx.get(t.strip())
                if j is not None:
                    M[i, j] = 1.0
        return M
    return mat(tr_txt), mat(te_txt)


def token_te(Xtr, Xte, y, batches, smooth=50.0):
    gm = float(np.mean(y))
    out = np.full(Xtr.shape[0], np.nan, dtype=np.float32)
    bs = np.asarray(batches)
    for b in sorted(set(bs)):
        m = bs == b
        prior = bs < b
        if prior.sum() == 0:
            out[m] = gm
            continue
        s = Xtr[prior].T @ y[prior]
        n = Xtr[prior].sum(axis=0)
        enc = ((s + gm * smooth) / (n + smooth)).astype(np.float32)
        out[m] = Xtr[m] @ enc
    s = Xtr.T @ y
    n = Xtr.sum(axis=0)
    enc = ((s + gm * smooth) / (n + smooth)).astype(np.float32)
    return out, (Xte @ enc).astype(np.float32)


def build_features(train, test, shop, hist, trend):
    train = train.copy()
    train["_gain"] = train["tier"].map(GAIN)
    shop_cols = ["shop_id", "main_category"]
    tr = add_hist(train.merge(shop[shop_cols], on="shop_id", how="left"), hist)
    te = add_hist(test.merge(shop[shop_cols], on="shop_id", how="left"), hist)
    tr = add_trend(tr, trend)
    te = add_trend(te, trend)

    Ftr, Fte = base_feats(tr), base_feats(te)
    num_extra = ["cum_sku_log", "hist_missing", "hit_rate", "gmv_band",
                 "demand", "demand_prev", "demand_prev2", "demand_mean3",
                 "demand_delta", "demand_ratio", "supply_log", "supply_rank",
                 "demand_rank", "demand_z", "ds_ratio", "cate_hist_n"]
    for c in num_extra:
        Ftr[c] = pd.to_numeric(tr[c], errors="coerce")
        Fte[c] = pd.to_numeric(te[c], errors="coerce")

    for key in ["shop_id", "cate_code", "supplier_id"]:
        a, b = expanding_te(tr, te, key, smooth=20.0)
        Ftr["te_" + key] = a
        Fte["te_" + key] = b
        Ftr["cnt_" + key] = tr.groupby(key)[key].transform("count").values
        Fte["cnt_" + key] = te[key].map(tr.groupby(key).size()).fillna(0).values

    for c in CAT_COLS:
        cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
        mp = {v: i for i, v in enumerate(cats)}
        Ftr[c] = tr[c].astype(str).map(mp).astype(int)
        Fte[c] = te[c].astype(str).map(mp).astype(int)

    # 文本 1：字符 n-gram → SVD（拟合只用特征，不用标签，允许）
    allt = pd.concat([tr["attr_vals"], te["attr_vals"]], ignore_index=True).fillna("").astype(str)
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5,
                         max_features=60000, sublinear_tf=True)
    X = tf.fit_transform(allt.values)
    Z = TruncatedSVD(n_components=N_SVD, random_state=0).fit_transform(X)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    svd_tr = pd.DataFrame(Z[:len(tr)], columns=["svd%02d" % i for i in range(Z.shape[1])],
                          index=Ftr.index)
    svd_te = pd.DataFrame(Z[len(tr):], columns=svd_tr.columns, index=Fte.index)

    # 文本 2：属性词目标编码（逐词扩张窗口；二元指示经两批交叉验证为噪声，已弃用）
    Xtr, Xte = token_matrix(tr["attr_vals"], te["attr_vals"])
    a, b = token_te(Xtr, Xte, tr["_gain"].values.astype(float), tr["listing_batch"].values)

    # 价格相对类目/主营类目的位置
    prel = {}
    for key in ["cate_code", "shop_main_cate"]:
        allp = pd.concat([
            pd.DataFrame({key: tr[key].values, "p": Ftr["price_log"].values}),
            pd.DataFrame({key: te[key].values, "p": Fte["price_log"].values}),
        ], ignore_index=True)
        med = allp.groupby(key)["p"].median()
        prel["tr_" + key] = Ftr["price_log"].values - tr[key].map(med).values
        prel["te_" + key] = Fte["price_log"].values - te[key].map(med).values

    Ftr = pd.concat([Ftr, svd_tr], axis=1)
    Fte = pd.concat([Fte, svd_te], axis=1)
    Ftr["tok_te"], Fte["tok_te"] = a, b
    Ftr["tok_hit"], Fte["tok_hit"] = Xtr.sum(axis=1), Xte.sum(axis=1)
    for key in ["cate_code", "shop_main_cate"]:
        Ftr["prel_" + key] = prel["tr_" + key]
        Fte["prel_" + key] = prel["te_" + key]

    y = tr["tier"].map({t: i for i, t in enumerate(TIERS)}).values.astype(int)
    return Ftr, Fte, y, te


def decide(prob, floor_dec, margin=MARGIN):
    """期望代价决策：只在相对地板边际 > margin 时翻转。"""
    p = np.asarray(prob, dtype=float)
    reject = 12 * p[:, 0] + 8 * p[:, 1] + 2 * p[:, 2]
    allow = 2 * p[:, 2] + 3 * p[:, 3] + 4 * p[:, 4]
    delta = allow - reject                    # <0 表示放行更省
    out = np.where(delta < 0, "放行", "驳回")
    if margin > 0:
        out = np.where(np.abs(delta) < margin, floor_dec, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--n-est", type=int, default=N_EST)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    a = ap.parse_args()

    dd = os.path.abspath(a.data_dir)
    log("data-dir = %s" % dd)
    train = read_csv(os.path.join(dd, "train.csv"))
    test = read_csv(os.path.join(dd, "test.csv"))
    shop = read_csv(os.path.join(dd, "shop.csv"))
    hist = read_csv(os.path.join(dd, "shop_hist_monthly.csv"))
    trend = read_csv(os.path.join(dd, "category_trend.csv"))
    log("train %d 行 / test %d 行" % (len(train), len(test)))

    Ftr, Fte, y, te = build_features(train, test, shop, hist, trend)
    log("特征 %d 列" % Ftr.shape[1])

    prob = None
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    for sd in seeds:
        p = dict(PARAMS)
        p["seed"] = sd
        clf = lgb.LGBMClassifier(n_estimators=a.n_est, **p)
        clf.fit(Ftr, y, categorical_feature=CAT_COLS)
        pr = clf.predict_proba(Fte)
        prob = pr if prob is None else prob + pr
        log("seed %d 完成" % sd)
    prob = prob / float(len(seeds))

    gain = prob @ np.array([15.0, 7.0, 3.0, 1.0, 0.0])
    score = np.clip(gain / 15.0, 0.0, 1.0)
    floor = np.array(["放行" if m == "全托管" else "驳回"
                      for m in te["fulfillment_mode"].astype(str)])
    decision = decide(prob, floor)

    out = pd.DataFrame({"item_id": te["item_id"].values,
                        "score": np.round(score, 6),
                        "decision": decision})
    out.to_csv(a.out, index=False, encoding="utf-8")
    log("已写出 %s（%d 行）放行 %d / 驳回 %d"
        % (a.out, len(out), int((out.decision == "放行").sum()),
           int((out.decision == "驳回").sum())))


if __name__ == "__main__":
    main()
