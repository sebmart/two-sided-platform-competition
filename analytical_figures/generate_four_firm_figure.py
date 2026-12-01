#!/usr/bin/env python3
"""Reproduce Figure 6 of Labor Cost Free-Riding in the Gig Economy.

Calculate the four-firm equilibrium from the paper's analytical equations.
The accepted PDF vertices are used only for validation, never as curve inputs.
See README.md for equations, units, parameters, and reconstruction provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = [(0.0, 0.6056031612, 0.9786801176),
          (0.8888735003, 0.4356491903, 0.2781229361),
          (0.2422242979, 0.6432750932, 0.3044486515),
          (0.7644401755, 0.4441117795, 0.8242975359)]


def equilibrium(arrivals, revenue=30.0, outside_wage=20.0):
    """Return the positive-worker-pool equilibrium for unit-duration jobs.

    s_i = (v - w0) mu_i; g(rho) = w0 rho / (1-rho)^2;
    (1-rho) sum_i max(s_i-g(rho), 0) = w0;
    r_i = min(s_i, g(rho)); p_i = v-r_i/mu_i; profit_i = rho r_i.

    The scalar residual decreases on [0,1). Bisection avoids evaluating the
    singularity at rho=1. A zero-demand firm is assigned the plotting convention
    p_i=w0 and profit_i=0; its wage is otherwise economically irrelevant.
    """
    if outside_wage <= 0 or revenue <= outside_wage:
        raise ValueError("Require revenue > outside_wage > 0.")
    if not arrivals or any(not math.isfinite(m) or m < 0 for m in arrivals):
        raise ValueError("Arrival rates must be finite and nonnegative.")
    sizes = [(revenue - outside_wage) * mu for mu in arrivals]
    if sum(sizes) <= outside_wage:
        raise ValueError("No positive-worker-pool equilibrium for these inputs.")
    lower, upper = 0.0, 1.0
    for _ in range(80):
        rho = (lower + upper) / 2
        threshold = outside_wage * rho / (1 - rho) ** 2
        residual = (1 - rho) * sum(max(s - threshold, 0.0) for s in sizes) - outside_wage
        if residual > 0:
            lower = rho
        else:
            upper = rho
    rho = (lower + upper) / 2
    threshold = outside_wage * rho / (1 - rho) ** 2
    margins = [min(s, threshold) for s in sizes]
    pay = [revenue - r / mu if mu else outside_wage for r, mu in zip(margins, arrivals)]
    profit = [rho * r for r in margins]
    return dict(rho=rho, threshold=threshold, sizes=sizes, margins=margins,
                pay=pay, profit=profit)


def linspace(start, end, count):
    return [start + (end - start) * i / (count - 1) for i in range(count)]


def check_equilibrium(arrivals):
    """Check each firm's closed-form best response, independently of bisection."""
    result = equilibrium(arrivals)
    s, r = result["sizes"], result["margins"]
    for i in range(len(s)):
        k = s[i] + sum(s[j] - r[j] for j in range(len(s)) if j != i)
        best_r = min(s[i], max(0.0, k - math.sqrt(20.0 * k)))
        if abs(best_r - r[i]) > 1e-9:
            raise AssertionError(f"Best-response check failed for {arrivals}, firm {i + 1}")


def validate():
    """Check closed-form solutions, best responses, and accepted figure paths."""
    mono = equilibrium([0.0, 20.0])
    assert abs(mono["rho"] - (1 - math.sqrt(20 / 200))) < 1e-12
    assert abs(mono["profit"][1] - (math.sqrt(200) - math.sqrt(20)) ** 2) < 1e-10
    symmetric = equilibrium([10.0, 10.0])
    assert abs(symmetric["rho"] - 0.6) < 1e-12
    assert max(abs(p - 22.5) for p in symmetric["pay"]) < 1e-12
    assert max(abs(p - 45.0) for p in symmetric["profit"]) < 1e-10
    for mu1 in linspace(0, 25, 500):
        check_equilibrium([mu1, 8, 10, 12])

    errors = {}
    vertex_count = 0
    reference = ROOT / "data" / "four_firm_reference_vertices.csv"
    with reference.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name, series = row["figure"], row["series"]
            x, expected = float(row["x"]), float(row["y"])
            result = equilibrium([x, 8, 10, 12])
            kind, index = series.rsplit("_", 1)
            actual = result[kind][int(index) - 1]
            error = abs(actual - expected)
            key = name + "/" + series
            errors[key] = max(errors.get(key, 0.0), error)
            vertex_count += 1
            if error > 1e-5:
                raise AssertionError(f"Accepted-figure mismatch: {key}, x={x}, error={error}")
    expected_series = {f"fourfirms_{suffix}/{kind}_{i}"
                       for suffix, kind in [("price", "pay"), ("profit", "profit")]
                       for i in range(1, 5)}
    if set(errors) != expected_series or vertex_count != 104:
        raise AssertionError("Expected all eight accepted curves and 104 reference vertices.")
    return dict(monopoly_and_symmetric_checks="passed", best_response_configurations=500,
                accepted_pdf_vertices=vertex_count,
                accepted_pdf_vertex_tolerance_dollars=1e-5,
                maximum_absolute_error_by_series=errors)


def generate(directory):
    xs = linspace(0, 25, 500)
    results = [equilibrium([x, 8, 10, 12]) for x in xs]
    with (directory / "fourfirms_values.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mu1", "completion_rate", "threshold_surplus"] +
                        [f"pay_{i}" for i in range(1, 5)] +
                        [f"profit_{i}" for i in range(1, 5)])
        for x, result in zip(xs, results):
            writer.writerow([x, result["rho"], result["threshold"]] + result["pay"] + result["profit"])

    # Match the accepted 4-by-3-inch panels and their asymmetric margins.
    rectangles = {
        "price": [32.198340 / 288, 30.494646 / 216, 252.967014 / 288, 182.670708 / 216],
        "profit": [37.288283 / 288, 30.494646 / 216, 247.877071 / 288, 182.670708 / 216],
    }
    for kind, suffix, ylabel in [("pay", "price", "Workers' pay rate ($)"),
                                  ("profit", "profit", "Firms hourly profit ($)")]:
        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_axes(rectangles[suffix])
        ax.set_xlabel(r"$\mu_1$")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e0e0e0", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.margins(x=0.03, y=0.03)
        for i in range(4):
            label = rf"firm {i + 1} $p_{i + 1}$" if kind == "pay" else rf"firm {i + 1} $\pi(p_{i + 1})$"
            ax.plot(xs, [r[kind][i] for r in results], color=COLORS[i], label=label)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_yticks([20, 21, 22, 23] if kind == "pay" else [0, 20, 40, 60, 80, 100, 120])
        ax.legend(loc="center right" if kind == "pay" else "upper left",
                  fancybox=False, framealpha=1, edgecolor="black")
        name = "fourfirms_" + suffix
        fig.savefig(directory / (name + ".pdf"),
                    metadata={"Title": name, "Author": "Zhen Lian, Sébastien Martin, Garrett van Ryzin"})
        fig.savefig(directory / (name + ".png"), dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 11, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "lines.linewidth": 0.9,
                         "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.9,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    report = validate()
    generate(args.output_dir)
    report["python_plotting_library"] = "matplotlib " + matplotlib.__version__
    (args.output_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Wrote Figure 6's two PDFs, PNG previews, and numerical CSV to", args.output_dir)


if __name__ == "__main__":
    main()
