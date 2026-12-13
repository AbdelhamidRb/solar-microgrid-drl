"""Plot policy performance and report action frequencies."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

POLICY_COLORS = {
    "DQN": "#00766c",
    "Rule-based": "#a65319",
    "Idle": "#63768a",
    "Random": "#795d86",
}
FIGURE_NAMES = ("policy_comparison.png", "typical_day.png", "chained_comparison.png")


def plot_comparison(csv_path, output, title):
    import matplotlib.pyplot as plt

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = {row["policy"]: row for row in csv.DictReader(file)}

    policies = list(POLICY_COLORS)
    colors = [POLICY_COLORS[name] for name in policies]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    figure.suptitle(title)
    panels = (("reward_mean", "Mean daily reward"), ("grid_cost_dh", "Mean daily grid cost (DH)"))
    for axis, (key, label) in zip(axes, panels):
        values = [float(rows[name][key]) for name in policies]
        bars = axis.bar(policies, values, color=colors, width=0.65)
        axis.bar_label(bars, fmt="%.2f", padding=4)
        axis.set_ylabel(label)
        axis.axhline(0, color="#aab2b9", linewidth=0.8)
        axis.margins(y=0.16)

    figure.savefig(output, dpi=220)
    plt.close(figure)


def plot_typical_day(traces, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    day = traces["DQN"]
    hours = day["hour"]
    figure, (power, price, battery) = plt.subplots(
        3, 1, sharex=True, figsize=(8.5, 7), layout="constrained"
    )
    figure.suptitle("Typical microgrid day (seed 0)")

    power.plot(hours, day["solar_kw"], label="Solar generation", color="#b76c00")
    power.plot(hours, day["demand_kw"], label="Electricity demand", color="#36577e")
    power.set_ylabel("Power (kW)")
    power.legend(loc="upper left")

    price.stairs(day["price"], [*hours, hours[-1] + 1], baseline=None, color="#795d86")
    price.set_ylabel("Price (DH/kWh)")

    action_markers = {1: "^", 2: "v"}
    policy_lines = []
    for (name, trace), linestyle in zip(traces.items(), ("-", "--")):
        color = POLICY_COLORS[name]
        # An outline stays visible when both policies share the same point.
        outlined = name == "DQN"
        soc = [100 * value for value in trace["soc"]]
        line, = battery.plot(hours, soc, label=name, color=color, linestyle=linestyle)
        policy_lines.append(line)
        for action, marker in action_markers.items():
            indices = [index for index, value in enumerate(trace["action"]) if value == action]
            battery.scatter(
                [hours[index] for index in indices],
                [soc[index] for index in indices],
                marker=marker,
                s=78 if outlined else 32,
                facecolors="none" if outlined else color,
                edgecolors=color,
                linewidths=1.3 if outlined else 0.6,
                zorder=3,
            )

    action_handles = [
        Line2D([], [], linestyle="none", marker=marker, color="#38444d", label=label)
        for marker, label in zip(action_markers.values(), ("Charge", "Discharge"))
    ]
    battery.legend(
        handles=[*policy_lines, *action_handles], ncols=4, loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    battery.set(xlabel="Hour of day", ylabel="End-of-hour SoC (%)")
    battery.set_xticks(range(0, 24, 2))
    battery.set_xlim(-0.2, 24)
    battery.set_ylim(-5, 105)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def save_figures(results, traces):
    import matplotlib

    matplotlib.use("Agg")
    style = {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e8ec",
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    }
    with matplotlib.rc_context(style):
        plot_comparison(
            results / "evaluation.csv", results / FIGURE_NAMES[0],
            "Policy performance on independent days",
        )
        plot_typical_day(traces, results / FIGURE_NAMES[1])
        plot_comparison(
            results / "evaluation_chained.csv", results / FIGURE_NAMES[2],
            "Policy performance on chained days",
        )


def main():
    from src.analyze import action_distribution, collect_trace
    from src.baseline import rule_based_action
    from src.dqn import DQNAgent

    results = PROJECT_ROOT / "results"
    agent = DQNAgent()
    agent.load(results / "dqn_model.pt")

    def greedy_policy(observation):
        return agent.act(observation, epsilon=0.0)

    policies = {"DQN": greedy_policy, "Rule-based": rule_based_action}
    traces = {name: collect_trace(policy, seed=0) for name, policy in policies.items()}

    # Isolate Matplotlib from PyTorch to avoid conflicting OpenMP runtimes on Windows.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
        executor.submit(save_figures, results, traces).result()

    print("Action distribution over 30 days (seeds 0-29)")
    print(f"{'Policy':<12} {'Idle':>8} {'Charge':>8} {'Discharge':>10}")
    for name, policy in policies.items():
        share = action_distribution(policy, range(30))
        print(f"{name:<12} {share['idle']:7.2f}% {share['charge']:7.2f}% {share['discharge']:9.2f}%")

    for filename in FIGURE_NAMES:
        print(f"Saved results/{filename}")


if __name__ == "__main__":
    main()
