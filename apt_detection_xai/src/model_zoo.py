"""Unified 24-model Machine Learning & Deep Learning registry for XAI-IDS benchmarking.

Includes:
- 16 ML classifiers: XGBoost, Random Forest, LightGBM, CatBoost, Extra Trees,
  Gradient Boosting, HistGradientBoosting, Decision Tree, AdaBoost, Bagging,
  Linear SVM, RBF SVM, Logistic Regression, KNN, Gaussian NB, QDA.
- 8 DL / Neural classifiers: MLP Neural Network, Deep Neural Network (DNN),
  1D-CNN, LSTM, GRU, BiLSTM, CNN-LSTM Hybrid, TabNet-Style Attention Network.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

# Optional gradient boosting & PyTorch imports (graceful fallback if unavailable/blocked)
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str  # "ML" or "DL"
    category: str
    supports_treeshap: bool
    description: str


MODEL_SPECS: List[ModelSpec] = [
    # 16 Classical & Ensemble ML Models
    ModelSpec("xgboost", "XGBoost", "ML", "Gradient Boosting", True, "Regularized gradient boosted trees (paper primary detector)."),
    ModelSpec("random_forest", "Random Forest", "ML", "Bagged Trees", True, "Bootstrap-aggregated ensemble of decision trees."),
    ModelSpec("lightgbm", "LightGBM", "ML", "Gradient Boosting", True, "Leaf-wise histogram gradient boosted trees."),
    ModelSpec("catboost", "CatBoost", "ML", "Gradient Boosting", True, "Oblivious-tree gradient boosting."),
    ModelSpec("extra_trees", "Extra Trees", "ML", "Bagged Trees", True, "Extremely randomized decision tree ensemble."),
    ModelSpec("gradient_boosting", "Gradient Boosting", "ML", "Gradient Boosting", True, "Scikit-learn stage-wise gradient boosting."),
    ModelSpec("hist_gb", "HistGradientBoosting", "ML", "Gradient Boosting", True, "Histogram-based gradient boosted trees."),
    ModelSpec("decision_tree", "Decision Tree", "ML", "Single Tree", True, "Interpretable CART decision tree."),
    ModelSpec("adaboost", "AdaBoost", "ML", "Boosting", False, "Adaptive boosting over decision stumps."),
    ModelSpec("bagging", "Bagging Classifier", "ML", "Bagging", False, "Bootstrap bagging ensemble."),
    ModelSpec("linear_svm", "Linear SVM", "ML", "Margin-Based", False, "Linear Support Vector Machine with calibrated probabilities."),
    ModelSpec("rbf_svm", "RBF SVM", "ML", "Kernel Margin", False, "Radial Basis Function kernel Support Vector Machine."),
    ModelSpec("logistic_regression", "Logistic Regression", "ML", "Linear", False, "L2-regularized linear logistic classifier."),
    ModelSpec("knn", "K-Nearest Neighbors", "ML", "Instance-Based", False, "Distance-weighted nearest-neighbor classifier."),
    ModelSpec("gaussian_nb", "Gaussian Naive Bayes", "ML", "Probabilistic", False, "Probabilistic Gaussian generative classifier."),
    ModelSpec("lda", "Linear Discriminant (LDA)", "ML", "Discriminant", False, "Linear Discriminant Analysis classifier."),
    ModelSpec("qda", "QDA", "ML", "Discriminant", False, "Regularized Quadratic Discriminant Analysis."),
    # 8 Deep Learning / Neural Architectures
    ModelSpec("mlp", "MLP Neural Network", "DL", "Feedforward NN", False, "Multi-layer perceptron with ReLU and early stopping."),
    ModelSpec("dnn", "Deep Neural Network (DNN)", "DL", "Deep Feedforward", False, "4-layer PyTorch DNN with BatchNorm, SiLU, and Dropout."),
    ModelSpec("resnet_tab", "ResNet-Tabular", "DL", "Residual DL", False, "PyTorch residual skip-connection tabular network."),
    ModelSpec("cnn_1d", "1D-CNN", "DL", "Convolutional DL", False, "1D Convolutional network capturing local feature patterns."),
    ModelSpec("lstm", "LSTM", "DL", "Recurrent DL", False, "Long Short-Term Memory sequential feature classifier."),
    ModelSpec("gru", "GRU", "DL", "Recurrent DL", False, "Gated Recurrent Unit network over feature sequence."),
    ModelSpec("bilstm", "BiLSTM", "DL", "Recurrent DL", False, "Bidirectional LSTM network."),
    ModelSpec("cnn_lstm", "CNN-LSTM Hybrid", "DL", "Hybrid DL", False, "1D-CNN feature extractor coupled with LSTM sequence layer."),
    ModelSpec("tabnet_attn", "TabNet-Attention", "DL", "Attention Tabular DL", False, "Sparse feature-attention neural architecture inspired by TabNet."),
]

MODEL_SPEC_MAP: Dict[str, ModelSpec] = {m.key: m for m in MODEL_SPECS}


if HAS_TORCH:
    class _TorchDNNNet(nn.Module):
        def __init__(self, in_dim: int, n_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class _TorchResNetTabular(nn.Module):
        def __init__(self, in_dim: int, n_classes: int) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, 64), nn.BatchNorm1d(64), nn.SiLU())
            self.block1 = nn.Sequential(
                nn.Linear(64, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(64, 64),
                nn.BatchNorm1d(64),
            )
            self.head = nn.Sequential(nn.SiLU(), nn.Linear(64, n_classes))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = h + self.block1(h)
            return self.head(h)


    class _TorchCNN1DNet(nn.Module):
        def __init__(self, in_dim: int, n_classes: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.conv(x.unsqueeze(1)))


    class _TorchRNNNet(nn.Module):
        def __init__(self, in_dim: int, n_classes: int, rnn_type: str = "lstm", bidirectional: bool = False) -> None:
            super().__init__()
            hidden = 32
            cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
            self.feat_embed = nn.Sequential(nn.Linear(1, 16), nn.SiLU())
            self.rnn = cls(
                input_size=16,
                hidden_size=hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=bidirectional,
            )
            out_dim = hidden * (2 if bidirectional else 1)
            self.norm = nn.LayerNorm(out_dim)
            self.head = nn.Sequential(
                nn.Linear(out_dim, 32),
                nn.SiLU(),
                nn.Linear(32, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seq = self.feat_embed(x.unsqueeze(-1))  # (B, F, 16)
            out, _ = self.rnn(seq)
            # Combine mean and max pooling so strong localized features drive gradients
            pooled = self.norm(0.5 * out.mean(dim=1) + 0.5 * out.max(dim=1).values)
            return self.head(pooled)


    class _TorchCNNLSTMNet(nn.Module):
        def __init__(self, in_dim: int, n_classes: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 24, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.lstm = nn.LSTM(input_size=24, hidden_size=32, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(32, 24),
                nn.ReLU(),
                nn.Linear(24, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            c = self.conv(x.unsqueeze(1)).transpose(1, 2)  # (B, F, 24)
            out, _ = self.lstm(c)
            return self.head(out.mean(dim=1))


    class _TorchTabNetAttn(nn.Module):
        """Lightweight sparse-attention tabular network with iterative feature masking."""

        def __init__(self, in_dim: int, n_classes: int, n_steps: int = 3) -> None:
            super().__init__()
            self.n_steps = n_steps
            self.input_norm = nn.BatchNorm1d(in_dim)
            self.embed = nn.Linear(in_dim, 48)
            self.attn_layers = nn.ModuleList([nn.Linear(48, in_dim) for _ in range(n_steps)])
            self.step_transforms = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(in_dim, 48),
                        nn.BatchNorm1d(48),
                        nn.SiLU(),
                    )
                    for _ in range(n_steps)
                ]
            )
            self.head = nn.Linear(48, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_norm = self.input_norm(x)
            h = torch.relu(self.embed(x_norm))
            agg = torch.zeros_like(h)
            prior = torch.ones_like(x_norm)
            for step in range(self.n_steps):
                mask = torch.softmax(self.attn_layers[step](h) * prior, dim=-1)
                prior = prior * (1.0 - 0.5 * mask)
                masked_x = x_norm * mask
                h = self.step_transforms[step](masked_x)
                agg = agg + torch.relu(h)
            return self.head(agg)


class TorchTabularClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible wrapper around PyTorch tabular DL models."""

    def __init__(
        self,
        arch: str = "dnn",
        epochs: int = 24,
        batch_size: int = 128,
        lr: float = 3.5e-3,
        random_state: int = 42,
    ) -> None:
        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

    def _build_net(self, in_dim: int, n_classes: int) -> Any:
        if self.arch == "dnn":
            return _TorchDNNNet(in_dim, n_classes)
        if self.arch == "resnet_tab":
            return _TorchResNetTabular(in_dim, n_classes)
        if self.arch == "cnn_1d":
            return _TorchCNN1DNet(in_dim, n_classes)
        if self.arch == "lstm":
            return _TorchRNNNet(in_dim, n_classes, rnn_type="lstm", bidirectional=False)
        if self.arch == "gru":
            return _TorchRNNNet(in_dim, n_classes, rnn_type="gru", bidirectional=False)
        if self.arch == "bilstm":
            return _TorchRNNNet(in_dim, n_classes, rnn_type="lstm", bidirectional=True)
        if self.arch == "cnn_lstm":
            return _TorchCNNLSTMNet(in_dim, n_classes)
        if self.arch == "tabnet_attn":
            return _TorchTabNetAttn(in_dim, n_classes)
        return _TorchDNNNet(in_dim, n_classes)

    def fit(self, X: Any, y: Any) -> "TorchTabularClassifier":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)

        if not HAS_TORCH:
            fallback = MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=150, random_state=self.random_state)
            fallback.fit(X_arr, y_arr)
            self._fallback = fallback
            return self

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self._fallback = None
        self.device_ = torch.device("cpu")
        self.model_ = self._build_net(X_arr.shape[1], n_classes).to(self.device_)

        ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(ds, batch_size=min(self.batch_size, max(16, len(X_arr))), shuffle=True, drop_last=False)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        self.model_.train()
        n_epochs = max(20, self.epochs)
        for _ in range(n_epochs):
            for bx, by in loader:
                if len(bx) < 2:
                    continue
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                logits = self.model_(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if getattr(self, "_fallback", None) is not None:
            return self._fallback.predict_proba(X_arr)
        self.model_.eval()
        with torch.no_grad():
            t = torch.from_numpy(X_arr).to(self.device_)
            logits = self.model_(t)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def build_model(model_key: str, random_state: int = 42, fast_dl_epochs: int = 18) -> Tuple[Any, Dict[str, Any]]:
    """Instantiate one of the 24 ML/DL models by key."""
    if model_key not in MODEL_SPEC_MAP:
        raise ValueError(f"Unknown model key '{model_key}'.")

    spec = MODEL_SPEC_MAP[model_key]
    backend_note = "native"

    if model_key == "xgboost":
        if HAS_XGB:
            model = xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.10,
                max_depth=4,
                gamma=0.5,
                reg_lambda=1.0,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            model = HistGradientBoostingClassifier(max_iter=150, random_state=random_state)
            backend_note = "HistGradientBoosting fallback"
    elif model_key == "random_forest":
        model = RandomForestClassifier(n_estimators=150, max_depth=16, random_state=random_state, n_jobs=-1)
    elif model_key == "lightgbm":
        if HAS_LGBM:
            model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.10, random_state=random_state, verbose=-1, n_jobs=-1)
        else:
            model = HistGradientBoostingClassifier(max_iter=150, random_state=random_state)
            backend_note = "HistGradientBoosting fallback"
    elif model_key == "catboost":
        if HAS_CATBOOST:
            model = CatBoostClassifier(iterations=150, learning_rate=0.10, depth=6, verbose=0, random_seed=random_state)
        else:
            model = CalibratedClassifierCV(RidgeClassifier(random_state=random_state), cv=3)
            backend_note = "Calibrated Ridge fallback (CatBoost DLL blocked)"
    elif model_key == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=150, max_depth=16, random_state=random_state, n_jobs=-1)
    elif model_key == "gradient_boosting":
        model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.10, max_depth=4, random_state=random_state)
    elif model_key == "hist_gb":
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.10, random_state=random_state)
    elif model_key == "decision_tree":
        model = DecisionTreeClassifier(max_depth=14, random_state=random_state)
    elif model_key == "adaboost":
        model = AdaBoostClassifier(n_estimators=80, random_state=random_state)
    elif model_key == "bagging":
        model = BaggingClassifier(n_estimators=40, random_state=random_state, n_jobs=-1)
    elif model_key == "linear_svm":
        model = CalibratedClassifierCV(LinearSVC(random_state=random_state, max_iter=3000), cv=3)
    elif model_key == "rbf_svm":
        model = SVC(kernel="rbf", probability=True, random_state=random_state)
    elif model_key == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_key == "knn":
        model = KNeighborsClassifier(n_neighbors=7, n_jobs=-1)
    elif model_key == "gaussian_nb":
        model = GaussianNB()
    elif model_key == "lda":
        model = LinearDiscriminantAnalysis()
    elif model_key == "qda":
        model = QuadraticDiscriminantAnalysis(reg_param=0.05)
    elif model_key == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=180, early_stopping=True, random_state=random_state)
    elif model_key in {"dnn", "resnet_tab", "cnn_1d", "lstm", "gru", "bilstm", "cnn_lstm", "tabnet_attn"}:
        model = TorchTabularClassifier(arch=model_key, epochs=fast_dl_epochs, random_state=random_state)
        if not HAS_TORCH:
            backend_note = "Sklearn MLP fallback"
    else:
        raise ValueError(f"Unhandled model key: {model_key}")

    return model, {
        "key": spec.key,
        "display_name": spec.display_name,
        "family": spec.family,
        "category": spec.category,
        "supports_treeshap": spec.supports_treeshap and (backend_note == "native"),
        "backend": backend_note,
    }
