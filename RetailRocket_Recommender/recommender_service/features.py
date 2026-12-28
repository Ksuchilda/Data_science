import pandas as pd
import numpy as np

def get_popular_items(item_features, n=50):
    eligible_items = item_features[item_features["available"] != 0]

    return eligible_items.sort_values(
        ["item_purchases_30d", "item_events_30d", "item_purchases", "itemid"],
        ascending=[False, False, False, True]
    ).head(n)


def get_category_candidates(user_categories, eligible_items, n_categories=3, n_items=20):
    preferences = user_categories.sort_values(
        ["category_share", "category_recency_days"], ascending=[False, True]
    ).groupby("visitorid").head(n_categories)

    top_items = eligible_items[eligible_items["categoryid"] != -1].sort_values(
        ["item_purchases_30d", "item_events_30d"], ascending=False
    ).groupby("categoryid").head(n_items)

    return preferences[["visitorid", "categoryid"]].merge(
        top_items[["categoryid", "itemid"]], on="categoryid"
    )[["visitorid", "itemid"]]


def get_co_purchase_candidates(recent_pairs, co_purchase_features, eligible_items, n_seeds=5, n_items=10):
    seeds = recent_pairs.groupby("visitorid").head(n_seeds)
    seeds = seeds[["visitorid", "itemid"]].rename(columns={"itemid": "source_itemid"})

    links = co_purchase_features[
        co_purchase_features["itemid"].isin(eligible_items["itemid"])
    ].sort_values(
        ["co_purchase_count", "co_purchase_rate"], ascending=False
    ).groupby("source_itemid").head(n_items)

    return seeds.merge(links, on="source_itemid").groupby(
        ["visitorid", "itemid"], as_index=False
    )[["co_purchase_count", "co_purchase_rate"]].max()


def build_candidates(visitor_ids, item_features, user_item_features,
                     user_category_features, co_purchase_features):

    users = pd.Series(visitor_ids, name="visitorid").drop_duplicates()
    eligible_items = item_features[item_features["available"] != 0]
    keys = ["visitorid", "itemid"]

    # История взаимодействий
    recent_pairs = user_item_features[
        user_item_features["visitorid"].isin(users)
    ].sort_values("pair_recency_days")

    history_candidates = recent_pairs[
        recent_pairs["itemid"].isin(eligible_items["itemid"])
    ].groupby("visitorid").head(20)[keys]

    # Категориальные предпочтения
    preferences = user_category_features[user_category_features["visitorid"].isin(users)]
    category_candidates = get_category_candidates(preferences, eligible_items)

    # Совместные покупки
    co_candidates = get_co_purchase_candidates(
        recent_pairs, co_purchase_features, eligible_items
    )

    # Популярные товары
    popular_candidates = users.to_frame().merge(
        get_popular_items(item_features)[["itemid"]], how="cross"
    )

    # Объединение кандидатов
    candidates = pd.concat([
        history_candidates,
        category_candidates,
        co_candidates[keys],
        popular_candidates
    ], ignore_index=True).drop_duplicates()

    return candidates.merge(co_candidates, on=keys, how="left").fillna({
        "co_purchase_count": 0,
        "co_purchase_rate": 0
    })


def score_item_cf(visitor_ids, pairs, neighbors):
    seeds = pairs[pairs["visitorid"].isin(visitor_ids)]
    seeds = seeds.sort_values("pair_recency_days").groupby("visitorid").head(5).copy()

    seeds["weight"] = np.select(
        [seeds["pair_purchases"] > 0, seeds["pair_carts"] > 0],
        [5, 3], default=1
    )

    seeds = seeds.rename(columns={"itemid": "source_itemid"})

    scores = seeds.merge(neighbors, on="source_itemid")
    scores["cf_score"] = scores["similarity"] * scores["weight"]

    return scores.groupby(["visitorid", "itemid"], as_index=False)["cf_score"].sum()


def extend_cf_candidates(candidates, pairs, neighbors, n=50):
    keys = ["visitorid", "itemid"]

    scores = score_item_cf(candidates["visitorid"].unique(), pairs, neighbors)
    additional = scores.sort_values("cf_score", ascending=False).groupby("visitorid").head(n)

    expanded = pd.concat([candidates, additional[keys]], ignore_index=True)
    expanded = expanded.drop_duplicates(keys)

    return expanded.merge(scores, on=keys, how="left").fillna({
        "co_purchase_count": 0,
        "co_purchase_rate": 0,
        "cf_score": 0
    })


def merge_features(candidates, user_features, item_features,
                   user_item_features, user_category_features):

    data = (
        candidates
        .merge(user_features, on="visitorid", how="left", validate="many_to_one")
        .merge(item_features, on="itemid", how="left", validate="many_to_one")
        .merge(user_item_features, on=["visitorid", "itemid"], how="left", validate="many_to_one")
        .merge(user_category_features, on=["visitorid", "categoryid"], how="left", validate="many_to_one")
    )

    # Заполняем пропуски в признаках взаимодействий
    zero_cols = [
        col for col in data.columns
        if col.startswith(("pair_", "category_")) and not col.endswith("_recency_days")
    ]

    data[zero_cols] = data[zero_cols].fillna(0)

    float_cols = data.select_dtypes("float64").columns
    int_cols = data.select_dtypes("int64").columns

    data[float_cols] = data[float_cols].astype("float32")
    data[int_cols] = data[int_cols].astype("int32")

    return data
