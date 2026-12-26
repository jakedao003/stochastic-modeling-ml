"""Expanding-window logistic calibration with prequential penalty selection."""
import numpy as np
from metrics import score

PENALTIES = (2., 10., 50.)
WARMUP = 30


def logit(p):
    p = np.clip(p, .001, .999)
    return np.log(p / (1 - p))


def features(record, returns):
    """Only use returns in the 30 minutes ending at the forecast."""
    t = record["window"]["cutoff_ts"]
    r = np.array([returns[t - i*60] for i in range(30)])
    sigma = record["sigma_hourly"] / np.sqrt(60)
    return [logit(record["p_up"]["EWMA GBM"]), r[:5].sum() / (sigma*np.sqrt(5)),
            r[5:15].sum() / (sigma*np.sqrt(10)), np.std(r) / sigma]


def fit_predict(train, target, penalty):
    """Regularize corrections around the GBM log odds. Standardize on training only."""
    a = np.asarray(train)
    x, y = a[:, :-1], a[:, -1]
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1
    design = np.column_stack((np.ones(len(a)), (x-center)/scale))
    weights = np.zeros(design.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(x[:, 0] + design @ weights, -30, 30)))
        grad = design.T @ (p-y) + penalty * weights
        hess = design.T @ ((p*(1-p))[:, None]*design) + penalty*np.eye(len(weights))
        step = np.linalg.solve(hess, grad)
        weights -= step
        if np.linalg.norm(step) < 1e-9:
            break
    z = target[0] + np.r_[1, (np.array(target)-center)/scale] @ weights
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))


def experiment(records, rows):
    returns = {r["end_ts"]: r["log_return_1m"] for r in rows if r["log_return_1m"] is not None}
    train, tests, losses = [], [], {k: 0. for k in PENALTIES}
    last_end = 0
    for rec in sorted(records, key=lambda r: r["window"]["cutoff_ts"]):
        if "EWMA GBM" not in rec["p_up"] or rec["label"] is None:
            continue
        if last_end > rec["window"]["cutoff_ts"]:
            raise ValueError("Overlapping training outcome and test period")
        x = features(rec, returns)
        if len(train) >= WARMUP:
            penalty = min(PENALTIES, key=lambda k: (losses[k], -k))
            forecasts = {k: fit_predict(train, x, k) for k in PENALTIES}
            tests.append(dict(id=rec["window"]["id"], training=len(train), penalty=penalty,
                              ml=forecasts[penalty], gbm=rec["p_up"]["EWMA GBM"]))
        y = rec["label"]["outcome_up"]
        if len(train) >= WARMUP:
            tests[-1]["outcome"] = y
            for k in PENALTIES:
                losses[k] += (forecasts[k] - y)**2
        train.append(x + [y])
        last_end = rec["window"]["end_ts"]
    results = {m: score([(r[m],r["outcome"]) for r in tests]) for m in ("ml","gbm")}
    return dict(warmup=WARMUP, penalties=PENALTIES, scores=results, forecasts=tests)
