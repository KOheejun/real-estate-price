# 실험 로그 템플릿

| 실험명 | 변경 내용 | Validation RMSE | 관찰 | 다음 액션 |
|---|---|---:|---|---|
| baseline_catboost | CatBoostRegressor, 원본 target | 7060.27 | 정상 학습, bestIteration=2999 | 데이터 가설 추가 |
| log_target | target log1p 변환 | 기록 필요 | 고가 거래 영향 완화 | 원래 스케일 RMSE 비교 |
| outlier_weight_30p | 기준가격 대비 ±30% 이상 거래 weight=0.3 | 기록 필요 | 특수 거래 영향 완화 | 20%, 40% 기준 비교 |
| outlier_weight_20p | 기준가격 대비 ±20% 이상 거래 weight=0.3 | 기록 필요 | 더 많은 샘플이 이상치 처리됨 | 과소학습 여부 확인 |
| outlier_weight_30p_w05 | ±30%, weight=0.5 | 기록 필요 | 이상치 영향 완화 정도 조절 | 0.3과 비교 |

## 기록 원칙
- validation 방식이 같을 때만 RMSE를 비교한다.
- log target을 쓴 경우에도 RMSE는 원래 가격 단위로 복원해서 비교한다.
- 이상치 기준을 바꿀 때는 이상치 비율도 같이 기록한다.
