import numpy as np
import pandas as pd


def choose_group_cols(df: pd.DataFrame):
    candidates = [
        ["시군구", "아파트명", "전용면적"],
        ["시군구", "단지명", "전용면적"],
        ["시군구", "아파트명", "전용면적(㎡)"],
        ["법정동", "아파트명", "전용면적"],
        ["시군구", "전용면적"],
    ]
    for cols in candidates:
        if all(c in df.columns for c in cols):
            return cols
    raise ValueError("이상치 판단에 사용할 그룹 컬럼을 찾지 못했습니다.")


def make_outlier_weight(
    df: pd.DataFrame,
    target_col: str,
    group_cols: list | None = None,
    ratio_thresh: float = 0.30,
    outlier_weight: float = 0.30,
):
    """
    같은 조건의 중앙가격 대비 ±ratio_thresh 이상 벗어나면 이상치 후보로 보고,
    해당 샘플의 학습 가중치를 낮춥니다.

    ratio_thresh=0.30 -> 기준가격 대비 70% 이하 또는 130% 이상이면 이상치 후보
    outlier_weight=0.30 -> 이상치 후보는 일반 거래의 30% 중요도로 학습
    """
    if group_cols is None:
        group_cols = choose_group_cols(df)

    global_median = df[target_col].median()

    group_median = (
        df.groupby(group_cols)[target_col]
        .median()
        .rename("base_price")
    )

    tmp = df.join(group_median, on=group_cols)
    tmp["base_price"] = tmp["base_price"].fillna(global_median)

    ratio = tmp[target_col] / (tmp["base_price"] + 1e-9)

    is_outlier = (ratio <= (1 - ratio_thresh)) | (ratio >= (1 + ratio_thresh))
    sample_weight = np.where(is_outlier, outlier_weight, 1.0)

    return sample_weight, is_outlier.astype(int), group_cols
