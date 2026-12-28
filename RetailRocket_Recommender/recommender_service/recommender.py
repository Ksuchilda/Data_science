
from pathlib import Path
import joblib
from xgboost import XGBClassifier

from features import build_candidates, extend_cf_candidates, merge_features


class Recommender:
    def __init__(self):
        # Загружаем модель и данные
        path = Path(__file__).parent / "artifacts"
        data = joblib.load(path / "features.joblib")

        self.model = XGBClassifier()
        self.model.load_model(str(path / "model.json"))

        self.users = data["users"].set_index("visitorid", drop=False).sort_index()
        self.pairs = data["pairs"].set_index("visitorid", drop=False).sort_index()
        self.categories = data["categories"].set_index("visitorid", drop=False).sort_index()

        self.items = data["items"]
        self.co_purchases = data["co_purchases"]
        self.neighbors = data["neighbors"]

        self.popular = data["popular"]
        self.xgb_cols = data["xgb_cols"]
        self.xgb_categories = data["xgb_categories"]

    def recommend(self, visitorid):
        # Холодный старт
        if visitorid not in self.users.index:
            return [int(item) for item in self.popular]

        # Получаем признаки пользователя
        user = self.users.loc[[visitorid]].reset_index(drop=True)
        pairs = self.pairs.loc[[visitorid]].reset_index(drop=True)

        categories = self.categories.loc[
            self.categories.index == visitorid
        ].reset_index(drop=True)

        # Формируем кандидатов
        candidates = build_candidates(
            [visitorid], self.items, pairs, categories, self.co_purchases
        )

        candidates = extend_cf_candidates(candidates, pairs, self.neighbors)

        # Объединяем признаки
        features = merge_features(
            candidates, user, self.items, pairs, categories
        )

        # Получаем оценки модели
        x = features[self.xgb_cols].astype(self.xgb_categories)
        scores = self.model.predict_proba(x)[:, 1]

        # Отбираем три товара
        top = features.assign(score=scores).sort_values(
            ["score", "itemid"], ascending=[False, True]
        ).head(3)["itemid"].tolist()

        return [int(item) for item in top]
