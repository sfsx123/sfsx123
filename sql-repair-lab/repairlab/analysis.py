"""阶段二。只读已评分的固定长度轨迹，不加载模型、数据库或外部绘图库。"""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


_EXECUTED = {"empty", "nonempty"}
_COSTS = ("input_tokens", "output_tokens", "latency_s")
_ROUND_FIELDS = (
    "t", "ever", "current", "selected", "first_hit", "first_hit_n", "at_risk_n",
    "first_hit_given_at_risk", "fixed_n", "prev_wrong_n", "fixed_rate",
    "broken_n", "prev_right_n", "broken_rate", "mean_input_tokens",
    "mean_output_tokens", "mean_tokens", "mean_latency_s",
)
_TRANSITION_FIELDS = (
    "state", "to_t", "source", "target", "count", "source_count",
    "weight", "source_weight", "probability",
)
_CV_FIELDS = ("scope", "db_id", "feature", "model", "n", "weight", "log_loss", "brier")


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _prepare(traces):
    """只保留全程可评估的轨迹。不能把缺标签的后缀拼接到另一条轨迹。"""
    valid, seen, total, usable = [], set(), Counter(), Counter()
    arms, lengths, splits, qdb = set(), set(), set(), {}
    for trace in traces:
        arms.add(trace["arm"])
        key = (trace["db_id"], trace["qid"])
        db, qid = key
        if qdb.setdefault(qid, db) != db:
            raise ValueError(f"{qid} 关联了不止一个数据库")
        splits.add(qid.split(":", 1)[0] if ":" in qid else "")
        ident = (*key, trace["seed"])
        if ident in seen:
            raise ValueError(f"重复轨迹 {ident}")
        seen.add(ident)
        total[key] += 1
        steps = trace["steps"]
        if not steps or any(s.get("ok") is None for s in steps):
            continue
        lengths.add(len(steps))
        for t, step in enumerate(steps):
            if step["t"] != t or step["ok"] not in (0, 1):
                raise ValueError(f"{ident} 的轮次或标签不合法，t={t}")
            if step["status"] in _EXECUTED:
                if not 0 <= step["score"] <= 1:
                    raise ValueError(f"{ident} 在线分数超出 [0,1]，t={t}")
            elif step["ok"]:
                raise ValueError(f"{ident} 未成功执行却标记为正确，t={t}")
            for field in _COSTS:
                v = step.get(field)
                if v is not None and (not math.isfinite(v) or v < 0):
                    raise ValueError(f"{ident} 成本不合法，{field}，t={t}")
        usable[key] += 1
        valid.append(trace)
    if len(arms) > 1 or len(lengths) > 1 or len(splits) > 1:
        raise ValueError("阶段二每次只分析同一数据划分、同一生成策略、同一轮数的完整轨迹")
    info = {
        "arm": next(iter(arms), ""), "split": next(iter(splits), ""),
        "n_traces": len(seen), "n_valid": len(valid),
        "n_questions": len(total), "n_valid_questions": len(usable),
        "n_partial_questions": sum(usable[q] < total[q] for q in usable),
        "n_databases": len({db for db, _ in usable}),
    }
    weighted = [(r, 1.0 / usable[r["db_id"], r["qid"]]) for r in valid]
    return info, weighted


def _rounds(weighted, n_questions):
    """先对同题有效种子平均，再按题等权。条件概率保留加权条件分母。"""
    if not weighted:
        return []
    raw = [Counter() for _ in weighted[0][0]["steps"]]
    wsum = [Counter() for _ in raw]
    missing = [set() for _ in raw]
    for trace, weight in weighted:
        best, best_score, seen, prev = 0, -1, False, None
        costs, unavailable = Counter(), set()
        for t, step in enumerate(trace["steps"]):
            y = int(step["ok"])
            if step["status"] in _EXECUTED and step["score"] > best_score:
                # 选稿只读取到 t 为止的执行状态与在线分数。标签仅在选完后查阅。
                best, best_score = t, step["score"]
            j = best if best_score >= 0 else t
            values = {
                "current": y, "ever": seen or y, "selected": trace["steps"][j]["ok"],
                "first_hit": not seen and y, "at_risk": not seen,
                "fixed": prev == 0 and y == 1, "prev_wrong": prev == 0,
                "broken": prev == 1 and y == 0, "prev_right": prev == 1,
            }
            raw[t].update(values)
            for key, value in values.items():
                wsum[t][key] += weight * value
            for field in _COSTS:
                if step.get(field) is None:
                    unavailable.add(field)
                else:
                    costs[field] += step[field]
                wsum[t][field] += weight * costs[field]
            missing[t].update(unavailable)
            seen, prev = seen or bool(y), y
    rows = []
    for t, (r, w) in enumerate(zip(raw, wsum)):
        row = {"t": t}
        for k in ("ever", "current", "selected", "first_hit"):
            row[k] = w[k] / n_questions
        for k, d, out in (("first_hit", "at_risk", "first_hit_given_at_risk"),
                          ("fixed", "prev_wrong", "fixed_rate"),
                          ("broken", "prev_right", "broken_rate")):
            row[k + "_n"], row[d + "_n"] = r[k], r[d]
            row[out] = w[k] / w[d] if w[d] else None
        for field in _COSTS:
            row["mean_" + field] = None if field in missing[t] else w[field] / n_questions
        row["mean_tokens"] = (None if missing[t].intersection(_COSTS[:2]) else
                              (w["input_tokens"] + w["output_tokens"]) / n_questions)
        rows.append(row)
    return rows


def _states(step):
    label = "right" if step["ok"] else "wrong"
    return {"status": step["status"], "ok": label, "joint": step["status"] + "/" + label}


def _transitions(weighted):
    """长表。每个有进入下一轮记录的源状态都列出该状态空间中未命中的去向。"""
    counts, masses, targets = defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    targets["ok"].update(("wrong", "right"))
    for trace, weight in weighted:
        prev = None
        for t, step in enumerate(trace["steps"]):
            now = _states(step)
            for kind, dst in now.items():
                targets[kind].add(dst)
                if prev:
                    for phase in ("all", str(t)):
                        key = (kind, phase, prev[kind])
                        counts[key][dst] += 1
                        masses[key][dst] += weight
            prev = now
    for key in sorted(counts):
        kind, phase, src = key
        n, mass = sum(counts[key].values()), sum(masses[key].values())
        for dst in sorted(targets[kind]):
            yield dict(state=kind, to_t=phase, source=src, target=dst, count=counts[key][dst],
                       source_count=n, weight=masses[key][dst], source_weight=mass,
                       probability=masses[key][dst] / mass)


def _contexts(steps, t):
    """预测标签为第 t 稿，所有特征只取自此前。ok 组仅作离线诊断。"""
    for feature in ("status", "ok"):
        last = steps[t - 1][feature]
        older = steps[t - 2][feature] if t >= 2 else "<start>"
        yield feature, "first", (last,)
        yield feature, "by_round", (t, last)
        yield feature, "second", (older, last)
        yield feature, "second_by_round", (t, older, last)


def _cv(weighted, n_databases):
    """留一库交叉预测下一稿是否判对，Beta(1/2,1/2) 平滑，各库单独累积。"""
    if n_databases < 2:
        return []
    overall, db_counts = Counter(), defaultdict(Counter)
    for trace, weight in weighted:
        local = db_counts[trace["db_id"]]
        for t, step in enumerate(trace["steps"][1:], 1):
            for context in _contexts(trace["steps"], t):
                key = context, step["ok"]
                overall[key] += weight
                local[key] += weight
    metrics = defaultdict(Counter)
    for trace, weight in weighted:
        db = trace["db_id"]
        for t, step in enumerate(trace["steps"][1:], 1):
            y = int(step["ok"])
            for context in _contexts(trace["steps"], t):
                feature, model, _ = context
                # 排除测试库所有问题、轮次、种子。未见上下文的预测概率为 0.5。
                a = overall[context, 1] - db_counts[db][context, 1] + 0.5
                b = overall[context, 0] - db_counts[db][context, 0] + 0.5
                p = a / (a + b)
                loss = -math.log(p if y else 1 - p)
                for scope, fold in (("overall", ""), ("database", db)):
                    sums = metrics[scope, fold, feature, model]
                    sums["n"] += 1
                    sums["weight"] += weight
                    sums["log_loss"] += weight * loss
                    sums["brier"] += weight * (p - y) ** 2
    return [dict(scope=scope, db_id=db, feature=feature, model=model, n=m["n"],
                 weight=m["weight"], log_loss=m["log_loss"] / m["weight"],
                 brier=m["brier"] / m["weight"])
            for (scope, db, feature, model), m in sorted(metrics.items())]


def _svg(rows):
    """生成可在内网离线查看的纯矢量图，不依赖系统中文字体。"""
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="445" '
        'viewBox="0 0 800 445" font-family="Arial, sans-serif" font-size="14" fill="#243746">',
        '<title>Execution accuracy by revision</title>',
        '<rect width="800" height="445" fill="white"/>',
    ]
    if not rows:
        return "".join(items + ['<text x="55" y="80">No fully labelled traces.</text></svg>'])
    last = len(rows) - 1

    def x(t):
        return 90 + 660 * t / last if last else 420

    for pct in range(0, 101, 20):
        y = 372 - 3 * pct
        items += [f'<path d="M78 {y}H766" stroke="#d4dee4"/>',
                  f'<text x="67" y="{y+5}" text-anchor="end">{pct}</text>']
    for t in sorted({round(last * i / 10) for i in range(11)}):
        items.append(f'<text x="{x(t)}" y="401" text-anchor="middle">{t}</text>')
    items += ['<text transform="translate(25,222) rotate(-90)" text-anchor="middle">Accuracy (%)</text>',
              '<text x="422" y="431" text-anchor="middle">Revision (0 = initial draft)</text>']
    series = (("ever", "Ever correct (oracle)", "#153651", "none", 8, 82),
              ("current", "Current draft", "#ae541f", "10 5", 5, 344),
              ("selected", "Prefix selection", "#007362", "2 4", 2, 565))
    for key, label, color, dash, radius, lx in series:
        points = [(x(r["t"]), 372 - 300 * r[key]) for r in rows]
        coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        style = f'stroke="{color}" stroke-width="2.5" fill="none" stroke-dasharray="{dash}"'
        items += [f'<path d="M{lx} 29h40" {style}/>',
                  f'<text x="{lx+51}" y="34">{label}</text>',
                  f'<polyline points="{coords}" {style}/>']
        for t, (a, b) in enumerate(points):
            items.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{radius}" stroke="{color}" '
                         f'stroke-width="2" fill="white"><title>{label}, t={t}: '
                         f'{rows[t][key]:.2%}</title></circle>')
    return "\n".join(items + ["</svg>"])


def _report(info):
    lines = [
        "# 阶段二　纠错轨迹诊断", "",
        f"完整可评估轨迹 {info['n_valid']}/{info['n_traces']}，"
        f"问题 {info['n_valid_questions']}/{info['n_questions']}，"
        f"其中 {info['n_partial_questions']} 题只保留了部分种子。"
        "分母为传入的轨迹和问题数。空轨迹或任一稿标签缺失，整条轨迹排除。",
        "",
    ]
    if not info["rounds"]:
        return "\n".join(lines + ["没有完整标签，无法计算各项指标。", ""])
    lines += [
        "![三种正确率随修订轮次的变化](curves.svg)", "",
        "| 修订轮次 | 曾命中 | 当前稿 | 前缀选稿 | 本轮首次命中 | 修对数/原错数 | 改坏数/原对数 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in info["rounds"]:
        fixed = f"{r['fixed_n']}/{r['prev_wrong_n']}" if r["prev_wrong_n"] else "—"
        broken = f"{r['broken_n']}/{r['prev_right_n']}" if r["prev_right_n"] else "—"
        lines.append(f"| {r['t']} | {r['ever']:.2%} | {r['current']:.2%} | "
                     f"{r['selected']:.2%} | {r['first_hit']:.2%} | {fixed} | {broken} |")
    lines += [
        "",
        "第 0 轮是初稿。曾命中率只能离线计算。前缀选稿从执行成功的稿件中选在线分数最高者，"
        "同分选最早一稿，无可执行稿时选当前稿。空结果视为执行成功。",
        "",
        "每题有效轨迹的总权重为 1。表中修对和改坏列及 CSV 的 `_n` 列为原始轨迹计数。"
        "条件率等于对应事件的权重和除以条件分母的权重和，分母为零时留空。",
        "",
        "`rounds.csv` 记录各轮统计，first_hit 以全体有效问题为分母，"
        "first_hit_given_at_risk 只在此前未命中者中计算。成本为截至该轮的平均累计值，"
        "任何一条有效轨迹缺少相应计量时，该项均值留空。",
        "",
        "`transitions.csv` 分别统计执行状态、离线对错和二者联合状态。"
        "to_t 是目标轮次，all 汇总所有轮次，未观测到的源状态无行。"
        "count 为原始次数，probability 按权重计算。对错状态允许反复变化。",
        "",
        "## 跨库预测下一稿是否正确", "",
    ]
    if info["cv"]:
        lines += [
            "逐库留出全部问题和种子，其他库按题加权估计条件概率，使用 Beta(0.5, 0.5) 平滑。"
            "first 只用上一稿，by_round 加入目标轮次。second 只用上两稿（首轮用起始标记），"
            "second_by_round 同时使用目标轮次和上两稿。比较 second_by_round 与 by_round "
            "可在同样已知轮次时检验更早一稿的信息是否有额外预测价值。"
            "status 使用执行状态，ok 使用不可在线获得的真实标签，只做诊断。"
            "两项损失越小越好。该检验只比较预测效果，不能证明马尔科夫性。"
            "这里的留库估计只用于诊断，不作为提交策略训练结果或独立测试成绩。"
            "每库明细见 `markov_cv.csv`。", "",
            "| 特征 | 模型 | 对数损失 | Brier 分数 |",
            "|---|---|---:|---:|",
        ]
        for r in info["cv"]:
            lines.append(f"| {r['feature']} | {r['model']} | {r['log_loss']:.5f} | {r['brier']:.5f} |")
    else:
        lines.append("至少需要两个可评估的数据库和一次修订。")
    return "\n".join(lines) + "\n"


def analyze(traces, out_dir: Path) -> dict:
    """分析一个固定策略的等长轨迹，覆盖指定目录内的五个同名报告文件。"""
    info, weighted = _prepare(traces)
    info["rounds"] = _rounds(weighted, info["n_valid_questions"])
    cv = _cv(weighted, info["n_databases"])
    info["cv"] = [r for r in cv if r["scope"] == "overall"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "rounds.csv", _ROUND_FIELDS, info["rounds"])
    _write_csv(out_dir / "transitions.csv", _TRANSITION_FIELDS, _transitions(weighted))
    _write_csv(out_dir / "markov_cv.csv", _CV_FIELDS, cv)
    (out_dir / "curves.svg").write_text(_svg(info["rounds"]), encoding="utf-8")
    (out_dir / "report.md").write_text(_report(info), encoding="utf-8")
    return info
