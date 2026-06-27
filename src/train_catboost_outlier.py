from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from catboost import CatBoostRegressor

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))
from outlier_strategy import make_outlier_weight


def find_project_root() -> Path:
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if (p / "data" / "raw" / "train.csv").exists():
            return p
    script_root = Path(__file__).resolve().parents[1]
    if (script_root / "data" / "raw" / "train.csv").exists():
        return script_root
    raise FileNotFoundError("data/raw/train.csv를 찾을 수 없습니다.")


def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train.csv", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", low_memory=False)
    submission = pd.read_csv(data_dir / "sample_submission.csv", low_memory=False)

    bus_path = data_dir / "bus_feature.csv"
    subway_path = data_dir / "subway_feature.csv"

    bus = pd.read_csv(bus_path, low_memory=False) if bus_path.exists() else None
    subway = pd.read_csv(subway_path, low_memory=False) if subway_path.exists() else None
    return train, test, submission, bus, subway


def simple_merge(train, test, bus=None, subway=None):
    train_m = train.copy()
    test_m = test.copy()

    if bus is not None:
        common_bus = sorted(set(train_m.columns) & set(bus.columns))
        if len(common_bus) > 0:
            key = common_bus[0]
            train_m = train_m.merge(bus, on=key, how="left")
            test_m = test_m.merge(bus, on=key, how="left")

    if subway is not None:
        common_sub = sorted(set(train_m.columns) & set(subway.columns))
        if len(common_sub) > 0:
            key = common_sub[0]
            train_m = train_m.merge(subway, on=key, how="left")
            test_m = test_m.merge(subway, on=key, how="left")

    return train_m, test_m


def preprocess(X: pd.DataFrame, test_X: pd.DataFrame):
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        test_X[c] = pd.to_numeric(test_X[c], errors="coerce")
        med = X[c].median()
        X[c] = X[c].fillna(med)
        test_X[c] = test_X[c].fillna(med)

    for c in cat_cols:
        X[c] = X[c].fillna("missing").astype("category")
        test_X[c] = test_X[c].fillna("missing").astype("category")

    cat_idx = [X.columns.get_loc(c) for c in cat_cols]
    return X, test_X, cat_cols, cat_idx


def main():
    root = find_project_root()
    data_dir = root / "data" / "raw"
    output_dir = root / "outputs"
    model_dir = root / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    train, test, submission, bus, subway = load_data(data_dir)

    target_candidates = [c for c in train.columns if c not in test.columns]
    if len(target_candidates) == 0:
        raise ValueError("train에만 존재하는 target 컬럼을 찾지 못했습니다.")
    target = target_candidates[0]

    train_m, test_m = simple_merge(train, test, bus, subway)

    X = train_m.drop(columns=[target]).copy()
    y_raw = train_m[target].copy()
    test_X = test_m[X.columns].copy()

    sample_weight, is_outlier, group_cols = make_outlier_weight(
        df=train_m,
        target_col=target,
        group_cols=None,
        ratio_thresh=0.30,
        outlier_weight=0.30,
    )

    y = np.log1p(y_raw)
    X, test_X, cat_cols, cat_idx = preprocess(X, test_X)

    X_train, X_val, y_train, y_val, w_train, w_val = train_test_split(
        X, y, sample_weight, test_size=0.2, random_state=42
    )

    model = CatBoostRegressor(
        iterations=3000,
        learning_rate=0.05,
        depth=8,
        loss_function="RMSE",
        random_seed=42,
        early_stopping_rounds=200,
        verbose=200,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=w_train,
        eval_set=(X_val, y_val),
        cat_features=cat_idx,
        use_best_model=True,
    )

    pred_val_log = model.predict(X_val)
    val_rmse = mean_squared_error(np.expm1(y_val), np.expm1(pred_val_log), squared=False)

    pred_test = np.expm1(model.predict(test_X))
    submission[submission.columns[-1]] = pred_test

    submission_path = output_dir / "submission.csv"
    model_path = model_dir / "catboost_outlier_weight.cbm"
    submission.to_csv(submission_path, index=False)
    model.save_model(model_path)

    print("TARGET:", target)
    print("GROUP_COLS:", group_cols)
    print("OUTLIERS:", int(is_outlier.sum()), "/", len(is_outlier), f"({is_outlier.mean():.4f})")
    print("VALID_RMSE_ORIGINAL_SCALE:", val_rmse)
    print("SUBMISSION:", submission_path)
    print("MODEL:", model_path)


if __name__ == "__main__":
    main()
