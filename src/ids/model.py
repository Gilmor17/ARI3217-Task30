import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LGB_PARAMS = dict(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=50, reg_lambda=5.0,
                  subsample=0.5, subsample_freq=1, colsample_bytree=0.5, max_bin=63, verbose=-1, n_jobs=1)


def fit_lgb(X, y, mask, cols, seed):
    return lgb.LGBMClassifier(**{**LGB_PARAMS, "random_state": seed}).fit(X.loc[mask, cols], y[mask])


def at_budget(score, calib_mask, eval_mask, y, label, fpr):
    """Threshold from the calibration benign flows; alerts, realised FPR and per-label recall on eval_mask."""
    thr = np.quantile(score[calib_mask], 1 - fpr)
    alert = score >= thr
    yy, ll = y[eval_mask], label[eval_mask]
    recall = pd.Series(alert[eval_mask][yy == 1]).groupby(ll[yy == 1]).mean()
    return thr, alert, alert[eval_mask][yy == 0].mean(), recall


def auroc_by_label(score, eval_mask, y, label, unseen):
    ben_ = score[eval_mask & (y == 0)]
    return pd.Series({lab: roc_auc_score(np.r_[np.zeros(len(ben_)), np.ones((eval_mask & (label == lab)).sum())],
                                       np.r_[ben_, score[eval_mask & (label == lab)]]) for lab in unseen})
