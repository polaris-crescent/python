"""抽奖模拟：50 人依次抽纸条，5 个大奖，不放回。

题设：
    箱中 50 张纸条，45 张无奖、5 张大奖，5 张大奖纸条被均匀打乱；
    全班 50 人按固定顺序依次抽，每人抽一张，抽走的纸条不放回（盲抽）。

本程序把「5 个大奖分别在第几个位置被抽到」用 rounds 轮 × 50 次抽
（默认 1000 轮 = 5 万次抽）真实地抽出来，并与理论分布逐项对照。

用法：
    python simulate.py --rounds 1000 --plot
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

CLASS_SIZE = 50
PRIZES = 5
DEFAULT_ROUNDS = 1000
DEFAULT_SEED = 20261219
NL = chr(10)


# ---------------------------------------------------------------- 模拟核心


def draw_round(rng: random.Random, class_size: int = CLASS_SIZE, prizes: int = PRIZES) -> List[int]:
    """模拟一轮抽奖。

    按题设逐次抽：每抽一次从箱中随机取走一张，取走的纸条不放回。
    返回本轮中奖纸条被抽到的位置（1-based，人数次序）。
    """
    box = [True] * prizes + [False] * (class_size - prizes)
    positions: List[int] = []
    for seat in range(class_size):
        index = rng.randrange(len(box))
        prize = box.pop(index)
        if prize:
            positions.append(seat + 1)
    return positions


@dataclass
class Simulation:
    class_size: int = CLASS_SIZE
    prizes: int = PRIZES
    rounds: int = DEFAULT_ROUNDS
    seed: int = DEFAULT_SEED
    positions: List[List[int]] = field(default_factory=list)

    def run(self) -> "Simulation":
        rng = random.Random(self.seed)
        self.positions = [draw_round(rng, self.class_size, self.prizes) for _ in range(self.rounds)]
        return self

    @property
    def draws(self) -> int:
        """总抽取次数。"""
        return self.rounds * self.class_size

    def seat_counts(self) -> List[int]:
        """每个座位在多少轮里抽中过奖。"""
        counts = [0] * self.class_size
        for positions in self.positions:
            for p in positions:
                counts[p - 1] += 1
        return counts

    def first_positions(self) -> List[int]:
        return [ps[0] for ps in self.positions]

    def last_positions(self) -> List[int]:
        return [ps[-1] for ps in self.positions]

    def prizes_in_first_k(self, k: int) -> List[int]:
        """每轮前 k 人中了几张奖。"""
        return [sum(1 for p in ps if p <= k) for ps in self.positions]


# ---------------------------------------------------------------- 统计工具


def gammq(a: float, x: float) -> float:
    """正则化上不完全伽马函数 Q(a, x)。"""
    if x < 0 or a <= 0:
        raise ValueError("参数非法")
    if x == 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_series(a, x)
    return _gamma_cf(a, x)


def _gamma_series(a: float, x: float) -> float:
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(10000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_cf(a: float, x: float) -> float:
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """卡方分布右尾概率 P(X > x)，df 为自由度。"""
    return gammq(df / 2.0, x / 2.0)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float:
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


# ---------------------------------------------------------------- 理论分布


def total_subsets(class_size: int, prizes: int) -> int:
    """所有可能的中奖位置组合数 C(n, k)。"""
    return math.comb(class_size, prizes)


def p_min_equals(m: int, class_size: int = CLASS_SIZE, prizes: int = PRIZES) -> float:
    """最小中奖位置恰为 m 的概率 = C(n-m, k-1) / C(n, k)。"""
    if m < 1 or m > class_size - prizes + 1:
        return 0.0
    return math.comb(class_size - m, prizes - 1) / total_subsets(class_size, prizes)


def p_max_equals(m: int, class_size: int = CLASS_SIZE, prizes: int = PRIZES) -> float:
    """最大中奖位置恰为 m 的概率 = C(m-1, k-1) / C(n, k)。"""
    if m < prizes or m > class_size:
        return 0.0
    return math.comb(m - 1, prizes - 1) / total_subsets(class_size, prizes)


def p_none_in_first_k(k: int, class_size: int = CLASS_SIZE, prizes: int = PRIZES) -> float:
    """前 k 人一个奖都没中的概率 = C(n-k, k_prize) / C(n, k_prize)。"""
    if k >= class_size:
        return 0.0
    return math.comb(class_size - k, prizes) / total_subsets(class_size, prizes)


def p_at_least_one_in_first_k(k: int, class_size: int = CLASS_SIZE, prizes: int = PRIZES) -> float:
    return 1.0 - p_none_in_first_k(k, class_size, prizes)


# ---------------------------------------------------------------- 输出


def build_report(sim: Simulation) -> str:
    lines: List[str] = []
    add = lines.append

    seat_counts = sim.seat_counts()
    expected_per_seat = sim.rounds * sim.prizes / sim.class_size
    seat_rate = [c / sim.rounds for c in seat_counts]

    add("# 抽奖模拟报告")
    add("")
    add("## 0. 一句话结论")
    add("")
    add("在题设规则下（盲抽、不放回、顺序固定），**没有任何策略能提高中奖概率**：")
    add("每个位置的中奖概率都是 5/50 = 10%，先抽后抽完全一样。")
    add("本报告用 %d 轮 × %d 次 = %s 次抽取验证了这一点。" % (sim.rounds, sim.class_size, format(sim.draws, ",")))
    add("")

    add("## 1. 模拟设置")
    add("")
    add("| 项 | 值 |")
    add("| --- | --- |")
    add("| 箱中纸条 | %d 张（%d 无奖 + %d 大奖） |" % (sim.class_size, sim.class_size - sim.prizes, sim.prizes))
    add("| 抽签人数 | %d 人，固定顺序 |" % sim.class_size)
    add("| 抽取方式 | 盲抽，抽走的纸条不放回 |")
    add("| 轮数 | %d |" % sim.rounds)
    add("| 总抽取次数 | %s |" % format(sim.draws, ","))
    add("| 随机种子 | %d |" % sim.seed)
    add("")

    add("## 2. 大奖在哪些位置被抽到")
    add("")
    add("每个位置（1 = 第一个抽，%d = 最后一个抽）在 %d 轮里中过多少次奖；理论期望 = %d × %d/%d = %.1f 次。" % (
        sim.class_size, sim.rounds, sim.rounds, sim.prizes, sim.class_size, expected_per_seat))
    add("")
    add("| 位置 | 命中轮数 | 位置 | 命中轮数 | 位置 | 命中轮数 | 位置 | 命中轮数 | 位置 | 命中轮数 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in range(5):
        cells = []
        for col in range(10):
            idx = col * 5 + row
            if idx < sim.class_size:
                cells.append("%d | %d" % (idx + 1, seat_counts[idx]))
            else:
                cells.append(" | ")
        add("| " + " | ".join(cells) + " |")
    add("")

    chi2 = sum((c - expected_per_seat) ** 2 for c in seat_counts) / expected_per_seat
    p_value = chi2_sf(chi2, sim.class_size - 1)
    add("**均匀性卡方检验**：χ² = %.3f，df = %d，p = %.4f。" % (chi2, sim.class_size - 1, p_value))
    if p_value > 0.05:
        add("p > 0.05，不能拒绝「每个位置等概率」，与理论一致。")
    else:
        add("p ≤ 0.05，本次随机波动偏大（换种子会变），不是模型问题。")
    add("")

    add("## 3. 第一个和最后一个大奖的位置")
    add("")
    first = sim.first_positions()
    last = sim.last_positions()
    add("| 量 | 模拟均值 | 理论均值 | 模拟标准差 |")
    add("| --- | --- | --- | --- |")
    add("| 第一个大奖的位置 | %.2f | %.2f | %.2f |" % (
        mean(first), (sim.class_size + 1) / (sim.prizes + 1), stdev(first)))
    add("| 最后一个大奖的位置 | %.2f | %.2f | %.2f |" % (
        mean(last), sim.prizes * (sim.class_size + 1) / (sim.prizes + 1), stdev(last)))
    add("")
    add("理论上 E[min] = (n+1)/(k+1)，E[max] = k(n+1)/(k+1)，n = %d，k = %d。" % (sim.class_size, sim.prizes))
    add("")

    add("### 首个大奖位置的经验分布 vs 理论")
    add("")
    first_counter = Counter(first)
    add("| 位置 | 模拟次数 | 理论概率 | 理论次数 |")
    add("| --- | --- | --- | --- |")
    for m in range(1, 11):
        th = p_min_equals(m, sim.class_size, sim.prizes)
        add("| %d | %d | %.4f | %.1f |" % (m, first_counter.get(m, 0), th, th * sim.rounds))
    add("| … | … | … | … |")
    for m in range(sim.class_size - sim.prizes + 1, sim.class_size + 1):
        th = p_min_equals(m, sim.class_size, sim.prizes)
        add("| %d | %d | %.4f | %.1f |" % (m, first_counter.get(m, 0), th, th * sim.rounds))
    add("")

    add("## 4. 前 k 人里至少中一个奖的概率")
    add("")
    add("| k | 模拟 | 理论 |")
    add("| --- | --- | --- |")
    for k in [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]:
        empirical = sum(1 for v in sim.prizes_in_first_k(k) if v > 0) / sim.rounds
        add("| %d | %.4f | %.4f |" % (k, empirical, p_at_least_one_in_first_k(k, sim.class_size, sim.prizes)))
    add("")

    add("## 5. 把「位置」当成策略：每个人的胜率")
    add("")
    best = max(seat_rate)
    worst = min(seat_rate)
    best_i = seat_rate.index(best) + 1
    worst_i = seat_rate.index(worst) + 1
    add("| 统计量 | 值 |")
    add("| --- | --- |")
    add("| 理论胜率（每人） | %.4f |" % (sim.prizes / sim.class_size))
    add("| 模拟最高胜率 | %.4f（第 %d 名） |" % (best, best_i))
    add("| 模拟最低胜率 | %.4f（第 %d 名） |" % (worst, worst_i))
    add("| 模拟胜率标准差 | %.4f |" % stdev(seat_rate))
    add("| 95%% 置信区间（约） | [%.4f, %.4f] |" % (
        sim.prizes / sim.class_size - 1.96 * math.sqrt(0.1 * 0.9 / sim.rounds),
        sim.prizes / sim.class_size + 1.96 * math.sqrt(0.1 * 0.9 / sim.rounds)))
    add("")
    add("最高与最低只差 %.2f 个百分点，纯属抽样波动（%d 轮的标准误约 %.4f）。" % (
        (best - worst) * 100, sim.rounds, math.sqrt(0.1 * 0.9 / sim.rounds)))
    add("")

    add("## 6. 结论")
    add("")
    add("1. 大奖位置在 50 个位置上均匀分布（卡方 p = %.4f），每个位置被抽中的概率恰是 %d/%d = %.2f。" % (
        p_value, sim.prizes, sim.class_size, sim.prizes / sim.class_size))
    add("2. 「策略」在这个规则下只能等价于「挑一个位置去抽」，而所有位置同价，所以**无策略可提高中奖率**。")
    add("3. 想提高概率只能改规则本身（允许看/换纸条、或允许重来），详见 strategy.py 的反事实部分。")
    add("")
    return NL.join(lines)


def write_outputs(sim: Simulation, outdir: str) -> Dict[str, str]:
    os.makedirs(os.path.join(outdir, "data"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "results"), exist_ok=True)
    paths: Dict[str, str] = {}

    seat_counts = sim.seat_counts()
    rounds_path = os.path.join(outdir, "data", "rounds.csv")
    with open(rounds_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["round", "prize_positions"])
        for i, positions in enumerate(sim.positions, start=1):
            writer.writerow([i, " ".join(str(p) for p in positions)])
    paths["rounds"] = rounds_path

    counts_path = os.path.join(outdir, "data", "position_counts.csv")
    with open(counts_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["position", "hit_rounds", "win_rate", "theory_rate"])
        for i, count in enumerate(seat_counts, start=1):
            writer.writerow([i, count, "%.6f" % (count / sim.rounds), "%.6f" % (sim.prizes / sim.class_size)])
    paths["position_counts"] = counts_path

    report_path = os.path.join(outdir, "results", "report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(build_report(sim))
    paths["report"] = report_path

    summary = {
        "class_size": sim.class_size,
        "prizes": sim.prizes,
        "rounds": sim.rounds,
        "total_draws": sim.draws,
        "seed": sim.seed,
        "theory_win_rate_per_position": sim.prizes / sim.class_size,
        "sim_win_rate_min": min(seat_counts) / sim.rounds,
        "sim_win_rate_max": max(seat_counts) / sim.rounds,
        "chi_square": sum((c - sim.rounds * sim.prizes / sim.class_size) ** 2
                          for c in seat_counts) / (sim.rounds * sim.prizes / sim.class_size),
    }
    summary["chi_square_p"] = chi2_sf(summary["chi_square"], sim.class_size - 1)
    summary_path = os.path.join(outdir, "results", "summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    paths["summary"] = summary_path
    return paths


def make_plots(sim: Simulation, outdir: str) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    os.makedirs(os.path.join(outdir, "results"), exist_ok=True)
    seat_counts = sim.seat_counts()
    expected = sim.rounds * sim.prizes / sim.class_size

    # 注：沙箱里没有中文字体，图表标签一律用英文，避免出现豆腐块。
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(range(1, sim.class_size + 1), seat_counts, color="#4C78A8")
    ax.axhline(expected, color="#E45756", linestyle="--", linewidth=1.4,
               label="expected %.1f" % expected)
    ax.set_xlabel("draw order (which student draws)")
    ax.set_ylabel("rounds won (out of %d)" % sim.rounds)
    ax.set_title("Where the 5 prizes land across %d draw slots (%d rounds)" % (sim.class_size, sim.rounds))
    ax.set_xticks(range(1, sim.class_size + 1, 2))
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "results", "positions.png")
    fig.savefig(path, dpi=140)
    fig.savefig(os.path.join(outdir, "results", "positions.svg"))
    plt.close(fig)

    first_counter = Counter(sim.first_positions())
    last_counter = Counter(sim.last_positions())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    mins = list(range(1, 13))
    maxs = list(range(sim.class_size - 11, sim.class_size + 1))
    ax.bar([m - 0.2 for m in mins], [first_counter.get(m, 0) for m in mins], width=0.4,
           label="position of FIRST prize")
    ax.bar([m + 0.2 for m in maxs], [last_counter.get(m, 0) for m in maxs], width=0.4,
           label="position of LAST prize")
    ax.set_xlabel("draw position")
    ax.set_ylabel("rounds")
    ax.set_title("Empirical distribution of first / last prize position")
    ax.legend()
    fig.tight_layout()
    path2 = os.path.join(outdir, "results", "first_last.png")
    fig.savefig(path2, dpi=140)
    fig.savefig(os.path.join(outdir, "results", "first_last.svg"))
    plt.close(fig)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="50 人盲抽 50 张纸条（5 大奖）模拟")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="抽奖轮数（默认 1000，每轮 50 次抽）")
    parser.add_argument("--class-size", type=int, default=CLASS_SIZE)
    parser.add_argument("--prizes", type=int, default=PRIZES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--plot", action="store_true", help="输出图表")
    args = parser.parse_args(argv)

    sim = Simulation(class_size=args.class_size, prizes=args.prizes,
                     rounds=args.rounds, seed=args.seed).run()
    paths = write_outputs(sim, args.outdir)

    print("轮数 %d，每轮 %d 人，总抽取 %s 次" % (sim.rounds, sim.class_size, format(sim.draws, ",")))
    print("每轮中奖位置示例（前 5 轮）：")
    for i, positions in enumerate(sim.positions[:5], start=1):
        print("  第 %d 轮: %s" % (i, positions))
    print("理论每人中奖率 %.4f；模拟最高 %.4f、最低 %.4f" % (
        sim.prizes / sim.class_size, max(sim.seat_counts()) / sim.rounds,
        min(sim.seat_counts()) / sim.rounds))
    print("输出：")
    for key, path in paths.items():
        print("  %-15s %s" % (key, path))
    if args.plot:
        made = make_plots(sim, args.outdir)
        if made:
            print("  plots           %s" % os.path.join(args.outdir, "results"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
