# =============================================================================
# Отклик на кредитный оффер — Альфа-Банк х МФТИ
# Задача: бинарная классификация, предсказываем P(target=1)
# Метрика: ROC-AUC
# =============================================================================
# Установка зависимостей (Python 3.10–3.12):
#   pip install pandas numpy scikit-learn lightgbm xgboost catboost
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import roc_auc_score

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Конфигурация
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path(r"C:\Users\bruh\Desktop\ML")
TRAIN_PATH = DATA_DIR / "train_apps.csv"
TEST_PATH  = DATA_DIR / "test_apps.csv"
SUB_PATH   = DATA_DIR / "submission.csv"

SEED    = 42
N_FOLDS = 5
TARGET  = "target_value"
ID_COL  = "front_id"

# Категориальные признаки
CAT_COLS = ["corp_credit_products", "corp_list", "db_group_last", "fl_adminarea"]

# ─────────────────────────────────────────────────────────────────────────────
# 1. Загрузка данных
# ─────────────────────────────────────────────────────────────────────────────
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)

print(f"Train: {train.shape}  |  Test: {test.shape}")
print(f"\nTarget distribution:\n{train[TARGET].value_counts()}")
print(f"Positive rate: {train[TARGET].mean():.4f}")

y      = train[TARGET].astype(int).reset_index(drop=True)
ids    = test[ID_COL].reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Дата → числовые признаки
    df["decision_day"]      = pd.to_datetime(df["decision_day"])
    df["decision_month"]    = df["decision_day"].dt.month
    df["decision_dow"]      = df["decision_day"].dt.dayofweek
    df["decision_quarter"]  = df["decision_day"].dt.quarter
    df["decision_dayofyear"]= df["decision_day"].dt.dayofyear
    df.drop(columns=["decision_day"], inplace=True)

    # Ширина и центр диапазона лимита овердрафта
    df["overdraft_range"] = df["overdraft_limit_max"] - df["overdraft_limit_min"]
    df["overdraft_mid"]   = (df["overdraft_limit_max"] + df["overdraft_limit_min"]) / 2.0

    # Спред ставки к ключевой
    df["rate_spread"] = df["offered_rate"] - df["cb_rate"]

    # Разница дебетовых оборотов 30 vs 90 дней
    df["deb_ul_diff_30_90"] = (
        df["sum_deb_ul_30"].fillna(0) - df["sum_deb_ul_90"].fillna(0)
    )

    # Количество пропусков как признак активности
    activity_cols = [
        "sum_deb_ul_90", "sum_deb_ul_30", "cnt_deb_loan_90",
        "cnt_deb_ul_ip_90", "cnt_deb_ul_ip_30", "cnt_cred_loan_90",
        "loan_rev_max_start_non_fin", "loan_rev_min_start_fin",
        "sum_deb_investment_90",
    ]
    df["n_missing_activity"] = df[activity_cols].isnull().sum(axis=1)
    df["n_missing_total"]    = df.isnull().sum(axis=1)

    # Бинарные флаги присутствия данных
    df["has_corp_credit"]  = df["corp_credit_products"].notna().astype(int)
    df["has_investment"]   = df["sum_deb_investment_90"].notna().astype(int)
    df["has_corp_list"]    = df["corp_list"].notna().astype(int)
    df["has_db_group"]     = df["db_group_last"].notna().astype(int)
    df["has_adminarea"]    = df["fl_adminarea"].notna().astype(int)

    return df


train = feature_engineering(train)
test  = feature_engineering(test)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Признаки для обучения
# ─────────────────────────────────────────────────────────────────────────────
DROP_COLS = [ID_COL, TARGET]
FEAT_COLS = [c for c in train.columns if c not in DROP_COLS]
# Убедимся что test содержит те же признаки
FEAT_COLS = [c for c in FEAT_COLS if c in test.columns]

print(f"\nTotal features: {len(FEAT_COLS)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Подготовка данных для LightGBM / XGBoost (категории → числа)
# ─────────────────────────────────────────────────────────────────────────────
for col in CAT_COLS:
    train[col] = train[col].fillna("__missing__")
    test[col]  = test[col].fillna("__missing__")

enc = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
    encoded_missing_value=-1,
)
train_enc = train.copy()
test_enc  = test.copy()
train[CAT_COLS] = train[CAT_COLS].fillna('Unknown').astype(str)
train_enc[CAT_COLS] = enc.fit_transform(train[CAT_COLS])
if 'test' in locals(): # Если у вас есть переменная test
    test[CAT_COLS] = test[CAT_COLS].fillna('Unknown').astype(str)
test_enc[CAT_COLS]  = enc.transform(test[CAT_COLS])

X       = train_enc[FEAT_COLS].reset_index(drop=True)
X_test  = test_enc[FEAT_COLS].reset_index(drop=True)

# Данные для CatBoost (строковые категории)
X_cat       = train[FEAT_COLS].copy().reset_index(drop=True)
X_test_cat  = test[FEAT_COLS].copy().reset_index(drop=True)
for col in CAT_COLS:
    X_cat[col]      = X_cat[col].astype(str)
    X_test_cat[col] = X_test_cat[col].astype(str)

cat_feature_indices = [FEAT_COLS.index(c) for c in CAT_COLS if c in FEAT_COLS]

# ─────────────────────────────────────────────────────────────────────────────
# 5. Параметры моделей
# ─────────────────────────────────────────────────────────────────────────────
lgb_params = dict(
    objective        = "binary",
    metric           = "auc",
    boosting_type    = "gbdt",
    num_leaves       = 63,
    learning_rate    = 0.05,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq     = 5,
    min_child_samples= 20,
    lambda_l1        = 0.1,
    lambda_l2        = 0.1,
    n_estimators     = 3000,
    seed             = SEED,
    verbose          = -1,
    n_jobs           = -1,
)

xgb_params = dict(
    objective         = "binary:logistic",
    eval_metric       = "auc",
    max_depth         = 6,
    learning_rate     = 0.05,
    n_estimators      = 3000,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_weight  = 10,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    seed              = SEED,
    verbosity         = 0,
    n_jobs            = -1,
    early_stopping_rounds = 100,
)

cat_params = dict(
    iterations          = 3000,
    learning_rate       = 0.05,
    depth               = 6,
    loss_function       = "Logloss",
    eval_metric         = "AUC",
    random_seed         = SEED,
    verbose             = False,
    cat_features        = cat_feature_indices,
    early_stopping_rounds = 100,
    thread_count        = -1,
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Кросс-валидация
# ─────────────────────────────────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

oof_lgb  = np.zeros(len(X))
oof_xgb  = np.zeros(len(X))
oof_cat  = np.zeros(len(X))
pred_lgb = np.zeros(len(X_test))
pred_xgb = np.zeros(len(X_test))
pred_cat = np.zeros(len(X_test))

# ── LightGBM ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("LightGBM")
print("="*60)

lgb_fi = np.zeros(len(FEAT_COLS))

for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr,  X_val  = X.iloc[trn_idx],       X.iloc[val_idx]
    y_tr,  y_val  = y.iloc[trn_idx],       y.iloc[val_idx]

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(100, verbose=False),
            lgb.log_evaluation(500),
        ],
    )

    oof_lgb[val_idx]  = model.predict_proba(X_val)[:, 1]
    pred_lgb         += model.predict_proba(X_test)[:, 1] / N_FOLDS
    lgb_fi           += model.feature_importances_ / N_FOLDS

    fold_auc = roc_auc_score(y_val, oof_lgb[val_idx])
    print(f"  Fold {fold+1}: AUC = {fold_auc:.5f}  |  best iter = {model.best_iteration_}")

lgb_oof_auc = roc_auc_score(y, oof_lgb)
print(f"LightGBM OOF AUC: {lgb_oof_auc:.5f}")

# ── XGBoost ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("XGBoost")
print("="*60)

for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr,  X_val  = X.iloc[trn_idx],   X.iloc[val_idx]
    y_tr,  y_val  = y.iloc[trn_idx],   y.iloc[val_idx]

    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    oof_xgb[val_idx]  = model_xgb.predict_proba(X_val)[:, 1]
    pred_xgb         += model_xgb.predict_proba(X_test)[:, 1] / N_FOLDS

    fold_auc = roc_auc_score(y_val, oof_xgb[val_idx])
    print(f"  Fold {fold+1}: AUC = {fold_auc:.5f}  |  best iter = {model_xgb.best_iteration}")

xgb_oof_auc = roc_auc_score(y, oof_xgb)
print(f"XGBoost OOF AUC: {xgb_oof_auc:.5f}")

# ── CatBoost ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("CatBoost")
print("="*60)

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cat, y)):
    X_tr,  X_val  = X_cat.iloc[trn_idx],   X_cat.iloc[val_idx]
    y_tr,  y_val  = y.iloc[trn_idx],       y.iloc[val_idx]

    model_cat = CatBoostClassifier(**cat_params)
    model_cat.fit(
        X_tr, y_tr,
        eval_set=(X_val, y_val),
    )

    oof_cat[val_idx]  = model_cat.predict_proba(X_val)[:, 1]
    pred_cat         += model_cat.predict_proba(X_test_cat)[:, 1] / N_FOLDS

    fold_auc = roc_auc_score(y_val, oof_cat[val_idx])
    print(f"  Fold {fold+1}: AUC = {fold_auc:.5f}  |  best iter = {model_cat.best_iteration_}")

cat_oof_auc = roc_auc_score(y, oof_cat)
print(f"CatBoost OOF AUC: {cat_oof_auc:.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Блендинг — перебор весов по OOF
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Blending")
print("="*60)

best_auc = 0.0
best_w   = (1/3, 1/3, 1/3)

for w1 in np.arange(0.0, 1.01, 0.05):
    for w2 in np.arange(0.0, 1.01 - w1, 0.05):
        w3   = round(1.0 - w1 - w2, 10)
        if w3 < -1e-9:
            continue
        blend = w1 * oof_lgb + w2 * oof_xgb + w3 * oof_cat
        auc   = roc_auc_score(y, blend)
        if auc > best_auc:
            best_auc = auc
            best_w   = (w1, w2, w3)

w1, w2, w3 = best_w
print(f"Optimal weights — LGB: {w1:.2f}  XGB: {w2:.2f}  CAT: {w3:.2f}")
print(f"Blend OOF AUC: {best_auc:.5f}")
print(f"\nComparison:")
print(f"  LightGBM:  {lgb_oof_auc:.5f}")
print(f"  XGBoost:   {xgb_oof_auc:.5f}")
print(f"  CatBoost:  {cat_oof_auc:.5f}")
print(f"  Blend:     {best_auc:.5f}")

final_preds = w1 * pred_lgb + w2 * pred_xgb + w3 * pred_cat

# ─────────────────────────────────────────────────────────────────────────────
# 8. Сохранение результата
# ─────────────────────────────────────────────────────────────────────────────
submission = pd.DataFrame({ID_COL: ids, TARGET: final_preds})
submission.to_csv(SUB_PATH, index=False)

print(f"\nSubmission saved → {SUB_PATH}")
print(submission.describe())
print(submission.head(10))

# ─────────────────────────────────────────────────────────────────────────────
# 9. Важность признаков (LightGBM)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Feature Importance — LightGBM (mean over folds)")
print("="*60)

fi_df = (
    pd.DataFrame({"feature": FEAT_COLS, "importance": lgb_fi})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
print(fi_df.head(25).to_string(index=False))

print("\nDone!")
