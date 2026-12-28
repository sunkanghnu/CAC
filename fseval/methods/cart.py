"""CART tree-impurity importance (Breiman 1984), shallow-tree based."""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .base import RankingScoreSumSelector

# Shallow-tree depth (overridable via methods.yaml params)
_DEFAULT_DEPTH = 5
_DEFAULT_MSL = 5    # min_samples_leaf: regularize small samples to curb overfitting


class CartSelector(RankingScoreSumSelector):
    name = "cart"
    display_name = "CART Impurity"
    descending = True          # larger impurity reduction is better (d_f = +1)
    requires_y = True          # supervised (labels needed for classification and regression)
    task_types = {"classification", "regression"}

    def _depth(self) -> int:
        return int(self.params.get("max_depth", _DEFAULT_DEPTH))

    def _msl(self) -> int:
        """min_samples_leaf: regularize classification; minimal leaves for regression."""
        if self._task == "regression":
            return int(self.params.get("min_samples_leaf_regression", 1))
        return int(self.params.get("min_samples_leaf", _DEFAULT_MSL))

    def _build_tree(self, depth):
        seed = int(self._highdim.get("sample_seed", 42))
        if self._task == "regression":
            return DecisionTreeRegressor(max_depth=depth,
                                         min_samples_leaf=self._msl(),
                                         random_state=seed)
        return DecisionTreeClassifier(max_depth=depth,
                                      min_samples_leaf=self._msl(),
                                      random_state=seed)

    def _compute_scores(self) -> np.ndarray:
        """Selection side: per-feature impurity reduction from a shallow tree."""
        tree = self._build_tree(self._depth())
        tree.fit(self._X, self._y)
        return np.asarray(tree.feature_importances_, dtype=float)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Criterion side: retrain a shallow tree on the subset; return normalized impurity reduction (0~1)."""
        from .. import highdim
        sel = np.asarray(selected)
        X_sub = highdim.dense_cols(X_metric, sel)
        tree = self._build_tree(self._depth())
        tree.fit(X_sub, y_metric)
        imp = np.asarray(tree.tree_.impurity, dtype=float)
        w = np.asarray(tree.tree_.weighted_n_node_samples, dtype=float)
        is_leaf = tree.tree_.children_left == -1
        root_imp = imp[0]
        if root_imp <= 0:
            return 0.0
        leaf_imp = float(np.sum(w[is_leaf] * imp[is_leaf]) / w[0])
        return float(1.0 - leaf_imp / root_imp)
