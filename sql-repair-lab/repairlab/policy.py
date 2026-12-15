"""Offline stopping and selection on frozen SQL candidate sequences (Python 3.10+).

The only bridge between the offline grader and a decision rule is a learned
model fitted on disjoint train databases. Scores and fingerprints are supplied
by the online collector. No generator or SQL engine is invoked here.
"""
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_VERSION = 1
_SUCCESS = {"empty", "nonempty"}
_VISIBLE = ("t", "status", "score", "fingerprint", "nrows", "ncols", "sql")
_METRICS = ("ex", "never", "missed", "lost", "calls", "tokens", "latency_s", "utility")


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _check(traces, training):
    """A single common denominator for all policies; never drop just one step."""
    rows = list(traces)
    if not rows:
        raise ValueError("No traces to fit/evaluate")
    split = rows[0]["qid"].split(":")[0]
    arm = rows[0]["arm"]
    length = len(rows[0]["steps"])
    if length < 1 or arm not in ("repair", "resample"):
        raise ValueError("Require a nonempty repair or resample trace")
    if split not in (("train",) if training else ("dev", "spider")):
        raise ValueError("Fit only on train:*, evaluate only on dev:* or spider:*")
    ids, qdb, kept = set(), {}, []
    for r in rows:
        q, db = r["qid"], r["db_id"]
        if (not q.startswith(split + ":") or r["arm"] != arm or
                len(r["steps"]) != length):
            raise ValueError("Require one split, one generator arm and a fixed horizon")
        if not db or qdb.setdefault(q, db) != db:
            raise ValueError("Question id must map to exactly one database")
        key = q, r["seed"]
        if key in ids:
            raise ValueError(f"Duplicate question and seed: {key}")
        ids.add(key)
        for i, s in enumerate(r["steps"]):
            if s["t"] != i or s["ok"] not in (None, 0, 1):
                raise ValueError("Invalid step number or grade")
            if s["ok"] == 1 and s["status"] not in _SUCCESS:
                raise ValueError("Non-executable candidate cannot pass")
            if not 0 <= s["score"] <= 1:
                raise ValueError("Invalid online score")
            for field in ("input_tokens", "output_tokens", "latency_s"):
                if not math.isfinite(s[field]) or s[field] < 0:
                    raise ValueError(f"Invalid {field}")
        if all(s["ok"] is not None for s in r["steps"]):
            kept.append(r)
    if not kept:
        raise ValueError("No fully graded trajectory available")
    valid_counts = Counter(r["qid"] for r in kept)
    total_counts = Counter(r["qid"] for r in rows)
    return kept, dict(split=split, arm=arm, horizon=length-1,
                      total_questions=len(qdb), total_traces=len(rows),
                      questions=len(valid_counts), traces=len(kept),
                      partial_questions=sum(n < total_counts[q] for q, n in valid_counts.items()),
                      dropped_traces=len(rows)-len(kept), all_databases=sorted(set(qdb.values())))


def _visible(step):
    return {k: step[k] for k in _VISIBLE}


def _tokens(step):
    return step["input_tokens"] + step["output_tokens"]


def _result(s):
    """An unexecuted pair, including two errors, is not evidence of consensus."""
    return s["fingerprint"] if s["status"] in _SUCCESS and s["fingerprint"] else None


def _current(s):
    sql = s["sql"] or ""
    return [1., float(s["score"]), float(s["status"] in _SUCCESS),
            float(s["status"] == "empty"), float(s["status"] in ("schema", "syntax")),
            min(1., s["t"] / 5), min(1., math.log1p(max(0, s["nrows"] or 0)) / 10),
            min(1., (s["ncols"] or 0) / 10), min(1., len(sql) / 800),
            min(1., len(re.findall(r"\bJOIN\b", sql, re.I)) / 4),
            float(bool(re.search(r"\b(GROUP\s+BY|AVG|COUNT|SUM|MIN|MAX)\b", sql, re.I)))]


def _history(prefix):
    now, past = prefix[-1], prefix[:-1]
    if not past:
        return [0.] * 7
    last, key = past[-1], _result(now)
    return [now["score"] - last["score"], max(s["score"] for s in past),
            sum(s["status"] in _SUCCESS for s in past) / len(past),
            float(bool(key) and key == _result(last)),
            float(bool(key) and key in {_result(s) for s in past[:-1]}),
            float(now["status"] == last["status"]),
            float(bool(now["sql"]) and now["sql"] == last["sql"])]


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def _regress(samples, logistic=False):
    """Ridge or L2-regularized logistic IRLS. Small, bounded design; no pip."""
    n = len(samples[0][0])
    beta = [0.] * n
    for _ in range(10 if logistic else 1):
        # Positive diagonal regularization including weak intercept protection
        # keeps the system SPD even for one-class or one-question train sets.
        a = [[0.] * (n + 1) for _ in range(n)]
        for i in range(n):
            a[i][i] = 0.1 if i == 0 else 2.
        for x, y, weight in samples:
            if logistic:
                eta = _dot(beta, x)
                p = _sigmoid(eta)
                w = p * (1 - p)
                target = w * eta + y - p
            else:
                w, target = 1., y
            for i, xi in enumerate(x):
                if not xi:
                    continue
                a[i][n] += xi * weight * target
                coef = weight * w * xi
                for j in range(n):
                    a[i][j] += coef * x[j]
        for col in range(n):
            pivot = a[col][col]
            for k in range(col, n + 1):
                a[col][k] /= pivot
            for i in range(n):
                if i != col:
                    factor = a[i][col]
                    for k in range(col, n + 1):
                        a[i][k] -= factor * a[col][k]
        new = [row[-1] for row in a]
        if max(abs(b-v) for b, v in zip(beta, new)) < 1e-7:
            return new
        beta = new
    return beta


def _prob(s, model):
    if s["status"] not in _SUCCESS:
        return 0.
    if model is None:
        return s["score"]
    return _sigmoid(_dot(_current(s), model["rank"]) + model["offset"])


def fit(traces, out_dir: Path, *, cost_per_1k=0.001):
    """Fit a current-only correctness model, two net-gain regressions and a chain.

    cost_per_1k is measured in unit rewards (one correct submission = 1).
    """
    if not math.isfinite(cost_per_1k) or cost_per_1k < 0:
        raise ValueError("cost_per_1k should be finite and nonnegative")
    rows, coverage = _check(traces, training=True)
    dbs = sorted({r["db_id"] for r in rows},
                 key=lambda s: hashlib.sha256(s.encode()).digest())
    n_cal = max(1, len(dbs) // 5) if len(dbs) > 1 else 0
    cal_dbs = set(dbs[:n_cal])
    freq = Counter(r["qid"] for r in rows)
    rank, current, history, calibration = [], [], [], []
    trans = [[1., 1.], [1., 1.]]  # Laplace prior
    token_sum = transition_count = 0.
    for r in rows:
        weight = 1. / freq[r["qid"]]
        prefix, steps = [], r["steps"]
        for i, step in enumerate(steps):
            prefix.append(_visible(step))
            x = _current(prefix[-1])
            y = int(step["ok"])
            if r["db_id"] in cal_dbs:
                if step["status"] in _SUCCESS:
                    calibration.append((x, y, weight))
                continue
            if step["status"] in _SUCCESS:
                rank.append((x, y, weight))
            if i + 1 == len(steps):
                continue
            nxt = steps[i + 1]
            z = int(nxt["ok"])
            cost = _tokens(nxt)
            trans[y][z] += weight
            token_sum += weight * cost
            transition_count += weight
            # The next grade and actual cost are supervised targets only.
            gain = z - y - cost_per_1k * cost / 1000
            current.append((x, gain, weight))
            history.append((x + _history(prefix), gain, weight))

    # No executable training drafts => neutral log odds, never trained on holdout.
    rank_beta = _regress(rank, logistic=True) if rank else [0.] * 11
    offset = 0.
    if calibration and rank:
        # Calibrate only the base rate, keeping ranking fixed.
        cal = [(_dot(rank_beta, x), y, w) for x, y, w in calibration]
        for _ in range(15):
            residual, information = -offset, 1.
            for logit, y, weight in cal:
                p = _sigmoid(logit + offset)
                residual += (y - p) * weight
                information += p * (1 - p) * weight
            offset += max(-1., min(1., residual / information))
            if abs(residual) < 1e-8:
                break
    model = dict(version=_VERSION, coverage=coverage, arm=coverage["arm"],
                 horizon=coverage["horizon"], cost_per_1k=cost_per_1k,
                 train_dbs=sorted(set(dbs)-cal_dbs), calibration_dbs=sorted(cal_dbs),
                 n_rank=len(rank), n_calibration=len(calibration), n_pairs=len(current),
                 calibration_applied=bool(calibration and rank),
                 rank=rank_beta, offset=offset, threshold=0.8,
                 current=_regress(current) if current else [],
                 history=_regress(history) if history else [],
                 p01=trans[0][1]/sum(trans[0]), p10=trans[1][0]/sum(trans[1]),
                 mean_next_tokens=token_sum/transition_count if transition_count else 0.)
    _dump(Path(out_dir) / "policy_model.json", model)
    return model


def _select(prefix, selector, model):
    valid = [i for i, s in enumerate(prefix) if s["status"] in _SUCCESS]
    if not valid or selector == "latest":
        return len(prefix)-1
    if selector == "score":
        return max(valid, key=lambda i: prefix[i]["score"])
    if selector == "ranked":
        return max(valid, key=lambda i: _prob(prefix[i], model))
    if selector == "vote":
        keyed = [i for i in valid if _result(prefix[i])]
        votes = Counter(_result(prefix[i]) for i in keyed)
        # Relative frequency over different drafts; deterministic earliest tie.
        return max(keyed, key=lambda i: votes[_result(prefix[i])]) if keyed else valid[0]
    raise ValueError(f"Unknown selector {selector}")


def _stop(prefix, rule, model):
    s = prefix[-1]
    if rule.startswith("fixed_"):
        return s["t"] >= int(rule[6:])
    if rule == "first_exec":
        return s["status"] in _SUCCESS
    if rule == "repeat":
        return len(prefix) > 1 and bool(_result(s)) and _result(s) == _result(prefix[-2])
    if rule == "heuristic_confidence":
        return _prob(s, None) >= 0.8
    if rule == "calibrated_confidence":
        if model is None:
            raise ValueError("calibrated_confidence requires a fitted model")
        return _prob(s, model) >= model["threshold"]
    if rule == "markov":
        p = _prob(s, model)
        cost = model["mean_next_tokens"] * model["cost_per_1k"] / 1000
        return (1-p)*model["p01"] - p*model["p10"] <= cost
    if rule in ("gain_current", "gain_history"):
        x = _current(s)
        if rule == "gain_history":
            x += _history(prefix)
        return _dot(x, model[rule[5:]]) <= 0.
    raise ValueError(f"Unknown stop rule {rule}")


def decide(steps, rule, selector, model=None):
    """Consume an iterator only until stopping; no grades or future values."""
    prefix = []
    for step in steps:
        prefix.append(_visible(step))
        if _stop(prefix, rule, model):
            break
    if not prefix:
        raise ValueError("Cannot decide on an empty prefix")
    return len(prefix)-1, _select(prefix, selector, model)


def _policies(horizon, fitted):
    for t in range(horizon + 1):
        yield f"fixed_{t}", "latest"
        if t:
            yield f"fixed_{t}", "score"
            yield f"fixed_{t}", "vote"
            if fitted:
                yield f"fixed_{t}", "ranked"
    rules = ["first_exec", "repeat", "heuristic_confidence"]
    if fitted:
        rules.append("calibrated_confidence")
        if horizon > 0:
            rules.extend(["markov", "gain_current", "gain_history"])
    for rule in rules:
        yield rule, "latest"
        if rule in ("first_exec", "repeat", "heuristic_confidence"):
            yield rule, "score"
        if fitted:
            yield rule, "ranked"


def _measure(steps, stop, chosen, price):
    y = [int(s["ok"]) for s in steps]
    full, seen, submitted = max(y), max(y[:stop+1]), y[chosen]
    tokens = sum(_tokens(s) for s in steps[:stop+1])
    return dict(ex=submitted, never=1-full, missed=full-seen, lost=seen-submitted,
                calls=stop+1, tokens=tokens,
                latency_s=sum(s["latency_s"] for s in steps[:stop+1]),
                utility=submitted-price*tokens/1000)


def _paired(by_db, reference, metric):
    """Resample whole databases with replacement, retaining within-DB pairs."""
    diffs = [(by_db[k]["questions"], by_db[k][metric]-reference[k][metric])
             for k in sorted(by_db)]
    n = len(diffs)
    if n < 2:
        return [None, None]
    rng = random.Random(713)
    boot = []
    for _ in range(1000):
        sample = rng.choices(diffs, k=n)
        boot.append(sum(num*d for num, d in sample) / sum(num for num, _ in sample))
    boot.sort()
    return [boot[24], boot[974]]


def _contrast(totals, treatment, control):
    """Paired, question-weighted deltas. EX and utility are fractions."""
    by_db, reference = totals[treatment], totals[control]
    n = sum(d["questions"] for d in by_db.values())
    m = {}
    for k in ("ex", "tokens", "utility"):
        m[f"delta_{k}"] = sum(d["questions"] * (d[k] - reference[db][k])
                              for db, d in by_db.items()) / n
        m[f"delta_{k}_lo"], m[f"delta_{k}_hi"] = _paired(by_db, reference, k)
    return m


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _report(summary):
    c = summary["coverage"]
    lines = ["# 停机与选稿的离线回放", "",
             f'{c["split"]} · {c["arm"]} · 最多修订 {c["horizon"]} 次。'
             f'纳入 {c["questions"]}/{c["total_questions"]} 题，'
             f'{c["traces"]}/{c["total_traces"]} 条完整轨迹。'
             '任一步无有效标签就排除该轨迹，保留所有评分为零的轨迹。', "",
             "| 停机/选稿 | EX | 未命中 | 早停错失 | 选错 | 平均调用 | 平均 token | 平均秒 | P95 秒 | 净效用 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in summary["metrics"]:
        lines.append("| {policy} | {ex:.2%} | {never:.2%} | {missed:.2%} | {lost:.2%} | "
                     "{calls:.2f} | {tokens:.1f} | {latency_s:.2f} | {p95_latency_s:.2f} | "
                     "{utility:.5f} |".format(**m))
    lines += ["", "## 统计范围", "",
              "先平均每题的随机种子，再对题目等权平均。EX 加三类失败率等于 100%。"
              "时间取前缀各步记录的 latency_s 之和，调用次数按生成稿数计算。"
              "P95 对全部有效轨迹耗时直接排序，取向上取整的第 95 百分位，不先平均种子。"
              "时间包括请求重试等待。调用与 token 按成功返回的稿件计，不含失败请求消耗或额外决策开销。"
              f'净效用为 EX 减去每千输入及输出 token 合计 {summary["cost_per_1k"]} 的成本。',
              "",
              f'policy_metrics.csv 的配对差值以 {summary["reference"]} 为参照。'
              "对完整数据库进行 1,000 次配对有放回抽样，按抽中题数加权计算 95% 百分位区间。"
              "只有一个库时不估区间，库数较少时请同时检查 policy_by_db.csv。", "",
              "fixed_0 为直交初稿，first_exec 在首次成功执行时停止，repeat 在连续两稿执行指纹相同时停止。"
              "latest 交末稿，score 选规则分最高稿，vote 按成功执行指纹投票。"
              "平局选最早的稿件，全无法执行则提交末稿。"
              "heuristic_confidence 始终按在线规则分判断，阈值为 0.8。"]
    if summary["fitted"]:
        lines += ["", "## 直接配对比较", "",
                  "下表均为左侧策略减去右侧策略。完整区间见 policy_contrasts.csv。", "",
                  "| 左侧策略 | 右侧策略 | EX 差（百分点） | 平均 token 差 | 净效用差 |",
                  "|---|---|---:|---:|---:|"]
        for d in summary["contrasts"]:
            lines.append(f'| {d["treatment"]} | {d["control"]} | {100*d["delta_ex"]:+.2f} | '
                         f'{d["delta_tokens"]:+.1f} | {d["delta_utility"]:+.5f} |')
        lines += ["", "## 学习策略的边界", "",
                  "ranked 用可执行稿的逻辑回归正确率选稿。calibrated_confidence 按该模型的预测概率停止，阈值为 0.8。"
                  "markov 使用训练集双状态转移率、估计的当前正确率和平均下一步成本。"
                  "gain_current 与 gain_history 分别使用当前特征和额外的前缀特征，"
                  "通过岭回归预测再修一稿并直接提交的净收益，预测值非正时停止。"
                  "与 ranked 配对仅替换提交稿，用于区分停止和选稿的作用。"
                  "这些单步规则不保证多轮全局最优，也不改变后续生成动作。",
                  "",
                  f'训练库 {len(summary["train_dbs"])} 个，'
                  f'留出校准库 {len(summary["calibration_dbs"])} 个。' +
                  ("用留出库单独校准正确率截距。" if summary["calibration_applied"]
                   else "未校准截距，训练或校准样本不足。")]
        if not summary["n_rank"]:
            lines += ["", "训练集没有可执行稿，ranked 退化为固定 0.5 分，勿作为有效学习结果。"]
    else:
        lines += ["", "未使用训练模型。"]
    return "\n".join(lines)+"\n"


def evaluate(traces, model, out_dir: Path, *, cost_per_1k=0.001):
    """Replay one arm. Set model=None for fixed and rule baselines only."""
    rows, c = _check(traces, training=False)
    if model is not None:
        if model["version"] != _VERSION or model["coverage"]["split"] != "train":
            raise ValueError("Incompatible model or missing train provenance")
        if model["arm"] != c["arm"] or model["horizon"] != c["horizon"]:
            raise ValueError("Fit and evaluation arm/horizon must match")
        overlap = set(model["coverage"]["all_databases"]) & set(c["all_databases"])
        if overlap:
            raise ValueError(f"Train/evaluation database overlap: {sorted(overlap)}")
        cost_per_1k = model["cost_per_1k"]
    if not math.isfinite(cost_per_1k) or cost_per_1k < 0:
        raise ValueError("Invalid cost_per_1k")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    freq = Counter(r["qid"] for r in rows)
    counts = Counter({r["qid"]: r["db_id"] for r in rows}.values())
    totals, p95 = {}, {}
    db_rows = []
    with (out / "policy_decisions.csv").open("w", encoding="utf-8", newline="") as output:
        fields = ["policy", "arm", "db_id", "qid", "seed", "stop", "chosen", *_METRICS]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for rule, selector in _policies(c["horizon"], model is not None):
            name = f"{rule}/{selector}"
            by_db = defaultdict(Counter)
            durations = []
            for r in rows:
                stop, chosen = decide(r["steps"], rule, selector, model)
                vals = _measure(r["steps"], stop, chosen, cost_per_1k)
                durations.append(vals["latency_s"])
                writer.writerow(dict(policy=name, arm=c["arm"], db_id=r["db_id"],
                                     qid=r["qid"], seed=r["seed"], stop=stop, chosen=chosen, **vals))
                for k, v in vals.items():
                    by_db[r["db_id"]][k] += v/freq[r["qid"]]
            p95[name] = sorted(durations)[math.ceil(0.95 * len(durations)) - 1]
            totals[name] = {}
            for db, sums in sorted(by_db.items()):
                m = {k: sums[k] / counts[db] for k in _METRICS}
                totals[name][db] = dict(policy=name, db_id=db, questions=counts[db], **m)
                db_rows.append(totals[name][db])
    ref = f'fixed_{c["horizon"]}/latest'
    metrics = []
    for name, by_db in totals.items():
        m = {k: sum(d[k]*d["questions"] for d in by_db.values())/len(freq) for k in _METRICS}
        m["p95_latency_s"] = p95[name]
        m.update(_contrast(totals, name, ref))
        metrics.append(dict(policy=name, **m))
    summary = dict(coverage=c, cost_per_1k=cost_per_1k, reference=ref,
                   fitted=model is not None, metrics=metrics)
    pairs = [(ref, "fixed_0/latest")]
    if model is not None:
        for key in ("train_dbs", "calibration_dbs", "calibration_applied", "n_rank"):
            summary[key] = model[key]
        if c["horizon"]:
            pairs.extend([("gain_history/latest", "gain_current/latest"),
                          ("gain_history/ranked", "gain_current/ranked"),
                          ("gain_history/ranked", "gain_history/latest"),
                          ("gain_history/ranked", f'fixed_{c["horizon"]}/ranked'),
                          ("gain_history/ranked", "markov/ranked")])
    summary["contrasts"] = [dict(treatment=a, control=b, **_contrast(totals, a, b))
                            for a, b in pairs]
    _csv(out / "policy_contrasts.csv", summary["contrasts"])
    _csv(out / "policy_by_db.csv", db_rows)
    _csv(out / "policy_metrics.csv", metrics)
    _dump(out / "policy_summary.json", summary)
    (out / "policy_report.md").write_text(_report(summary), encoding="utf-8")
    return summary


def compare_fixed(summaries, out_dir):
    """Pair identical fixed-depth selectors by database, repair minus resample."""
    by_policy = defaultdict(lambda: defaultdict(dict))
    for arm in ("repair", "resample"):
        with (out_dir / arm / "policy_by_db.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["policy"].startswith("fixed_"):
                    vals = {key: float(row[key]) for key in ("ex", "utility", "tokens")}
                    by_policy[row["policy"]][arm][row["db_id"]] = dict(
                        questions=int(row["questions"]), **vals)
    shared = set.intersection(*({m["policy"] for m in s["metrics"]} for s in summaries.values()))
    output = []
    for name in sorted(shared & set(by_policy)):
        pair = by_policy[name]
        counts = [{db: d["questions"] for db, d in pair[a].items()}
                  for a in ("repair", "resample")]
        if not counts[0] or counts[0] != counts[1]:
            raise ValueError("Different database samples across arms.")
        output.append(dict(policy=name, questions=sum(counts[0].values()), databases=len(counts[0]),
                           **_contrast(pair, "repair", "resample")))
    if not output:
        raise ValueError("No shared fixed-depth policies.")
    _csv(out_dir / "paired_arms.csv", output)
    return output
