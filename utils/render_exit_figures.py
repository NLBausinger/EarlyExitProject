"""Export vector figures from early-exit benchmark CSV files."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

from utils.experiment_state import atomic_write

COLORS = {
    "confidence": "#17649d", "patience": "#a83c32", "e2cm": "#247451",
    "nearest_neighbor": "#713b91", "final": "#424d58",
}
STRATEGIES = {
    "confidence": "Confidence", "patience": "Patience",
    "e2cm": "E²CM", "nearest_neighbor": "Nearest neighbor",
}
FAMILIES = {
    "gaussian": ("Gaussian", "Additive standard deviation"),
    "salt_pepper": ("Salt and pepper", "Replacement probability"),
    "speckle": ("Speckle", "Multiplicative standard deviation"),
    "poisson": ("Poisson", "Midgray standard deviation before clipping"),
}
METRICS = {
    "accuracy": ("Accuracy", "Top-1 accuracy (%)", True),
    "mean_exit_index": ("Mean exit depth", "Mean exit position", False),
    "compute_savings": ("Compute savings", "Estimated savings (%)", True),
    "underthinking_rate": ("Underthinking", "All samples (%)", True),
    "soft_overthinking_rate": ("Soft overthinking", "All samples (%)", True),
    "hard_overthinking_rate": ("Hard overthinking", "All samples (%)", True),
    "oracle_accuracy": ("Oracle accuracy", "Correct exit available (%)", True),
}
LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
DASH = {"linear": "", "mlp": "7 5"}
STYLE = (
    "text{font-family:'Segoe UI',Arial,sans-serif;fill:#202d39}"
    ".title{font-size:36px;font-weight:700}.subtitle{font-size:16px;fill:#455665}"
    ".panel{font-size:20px;font-weight:600}.tick{font-size:12px;fill:#455665}"
    ".axis{font-size:14px;font-weight:500}.legend{font-size:13px}.grid{stroke:#e6ecf1;stroke-width:1}"
)


def number(row, field):
    value = row.get(field)
    if value in (None, ""):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def svg_text(x, y, value, style="", anchor="start", rotation=None):
    transform = f' transform="rotate({rotation} {x} {y})"' if rotation is not None else ""
    return f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}"{transform}>{escape(str(value))}</text>'


def svg_line(x1, y1, x2, y2, color="#536471", *, width=1, dash="", opacity=1):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}" '
            f'opacity="{opacity}"/>')


def bounds(values, *, domain=None):
    values = [x for x in values if x is not None]
    if domain is not None:
        return domain
    if not values:
        return 0.0, 1.0
    low, high = min(values), max(values)
    width = high - low
    margin = (width * 0.09) if width else max(abs(low) * 0.1, 0.01)
    return low - margin, high + margin


def tick_text(x, percent):
    numeric = x * 100 if percent else x
    magnitude = abs(numeric)
    if magnitude < 1e-10:
        return "0"
    if percent and magnitude >= 10:
        return f"{numeric:.0f}"
    if magnitude >= 1:
        return f"{numeric:.3g}"
    return f"{numeric:.2g}"


class Figure:
    def __init__(self, title, subtitle, *, single=False):
        self.width = 1360 if not single else 1020
        self.height = 990 if not single else 650
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            f"<style>{STYLE}</style>",
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            svg_text(70, 65, title, "title"), svg_text(70, 96, subtitle, "subtitle"),
        ]

    def panel(self, position, title, xlabel, ylabel, x_range, y_range,
              *, x_percent=False, y_percent=False, single=False):
        i, j = position
        left, top = (104 + i * 660, 171 + j * 387)
        width, height = (510, 281) if not single else (825, 330)
        low_x, high_x = x_range
        low_y, high_y = y_range
        def point(x, y):
            return (left + width * (x - low_x) / (high_x - low_x),
                    top + height * (high_y - y) / (high_y - low_y))
        self.elements.append(svg_text(left, top - 22, title, "panel"))
        for step in range(6):
            x = low_x + (high_x - low_x) * step / 5
            y = low_y + (high_y - low_y) * step / 5
            px, _ = point(x, 0)
            _, py = point(0, y)
            self.elements.extend((
                svg_line(px, top, px, top + height, "#e6ecf1"),
                svg_line(left, py, left + width, py, "#e6ecf1"),
                svg_text(px, top + height + 22, tick_text(x, x_percent), "tick", "middle"),
                svg_text(left - 12, py + 4, tick_text(y, y_percent), "tick", "end"),
            ))
        self.elements.extend((
            svg_line(left, top, left, top + height),
            svg_line(left, top + height, left + width, top + height),
            svg_text(left + width / 2, top + height + 49, xlabel, "axis", "middle"),
            svg_text(left - 62, top + height / 2, ylabel, "axis", "middle", -90),
        ))
        return point

    def points(self, xy, point, color, *, dash="", line=True, opacity=1, radius=3.3, square=False):
        converted = [point(x, y) for x, y in xy]
        if line and len(converted) > 1:
            path = " ".join(f"{x:.2f},{y:.2f}" for x, y in converted)
            self.elements.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                                 f'stroke-width="2.4" stroke-dasharray="{dash or "none"}" opacity="{opacity}"/>')
        if square:
            self.elements.extend(
                f'<rect x="{x-radius:.2f}" y="{y-radius:.2f}" width="{2*radius}" '
                f'height="{2*radius}" fill="{color}" opacity="{opacity}"/>'
                for x, y in converted
            )
        else:
            self.elements.extend(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity="{opacity}"/>'
                for x, y in converted
            )

    def legend(self, entries, *, single=False):
        columns = 4
        column_width = (self.width - 128) / columns
        base_y = self.height - (51 if len(entries) > columns else 23)
        for i, (label, color, dash) in enumerate(entries):
            x = 70 + (i % columns) * column_width
            y = base_y + 26 * (i // columns)
            self.elements.append(svg_line(x, y - 4, x + 25, y - 4, color, width=2.7, dash=dash))
            self.points([(x + 12.5, y - 4)], lambda a, b: (a, b), color,
                        line=False, radius=3, square=bool(dash))
            self.elements.append(svg_text(x + 34, y, label, "legend"))

    def save(self, path):
        atomic_write(path, lambda stream: stream.write("\n".join([*self.elements, "</svg>"]) + "\n"))


def read_rows(paths):
    unique = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row.get(name) for name in (
                    "dataset", "variant", "checkpoint_sha256", "strategy", "strategy_hyperparameters",
                ))
                if key in unique and unique[key] != row:
                    raise ValueError(f"Conflicting results for {key}. Use one run per model and policy.")
                unique[key] = row
    rows = list(unique.values())
    if not rows or any(not row.get("noise_type") for row in rows):
        raise ValueError("Provide nonempty summaries from the current evaluator.")
    return rows


def selected_or_exploratory(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["checkpoint_sha256"], row["strategy"]].append(row)
    output = []
    for entries in groups.values():
        selected = [r for r in entries if r.get("operating_point") == "validation_selected"]
        output.extend(selected or entries)
    return output


def keys_for(rows):
    return list(dict.fromkeys((r["strategy"], r["exit_head_architecture"]) for r in rows))


def legend_for(rows):
    return [(STRATEGIES[strategy] + " / " + arch, COLORS[strategy], DASH.get(arch, ""))
            for strategy, arch in sorted(keys_for(rows))]


def by_curve(rows):
    series = defaultdict(list)
    for row in rows:
        series[row["strategy"], row["exit_head_architecture"],
               row["checkpoint_sha256"], row["strategy_hyperparameters"]].append(row)
    return series


def figure_grid(dataset, rows, output, metric):
    rows = selected_or_exploratory(rows) if metric != "tradeoff" else rows
    if metric in METRICS:
        title, ylabel, y_percent = METRICS[metric]
        xkey, ykey = "noise_severity", metric
    elif metric == "tradeoff":
        title, ylabel, y_percent = "Accuracy and compute savings", "Top-1 accuracy (%)", True
        xkey, ykey = "compute_savings", "accuracy"
    else:
        title, ylabel, y_percent = "Selected exit depth and oracle depth", "Mean oracle exit", False
        xkey, ykey = "mean_exit_index", "mean_oracle_exit"
    corruption = [row for row in rows if row["noise_type"] in FAMILIES]
    if not corruption:
        return None
    sample_counts = {int(row["sample_count"]) for row in corruption if row.get("sample_count")}
    samples = (f"{next(iter(sample_counts)):,} test images per variant. "
               if len(sample_counts) == 1 else "Sample counts vary by variant. ")
    subtitle = samples + (
        "Each point represents a variant and policy setting. Savings are theoretical."
        if metric == "tradeoff" else
        "Validation-selected settings shown where available. Corruption parameters are family-specific."
    )
    figure = Figure(f"{LABELS.get(dataset, dataset)} · {title}", subtitle)
    y_domain = (0, 1) if y_percent and metric != "compute_savings" else None
    if metric in {"mean_exit_index", "depth"}:
        y_domain = (0, 85)
    values = [number(r, ykey) for r in corruption]
    if metric in {"underthinking_rate", "soft_overthinking_rate", "hard_overthinking_rate"}:
        peak = max((value for value in values if value is not None), default=0.0)
        y_domain = (0.0, min(1.0, max(0.05, math.ceil(21 * peak) / 20)))
    y_range = bounds(values, domain=y_domain)
    for i, (family, (label, x_label)) in enumerate(FAMILIES.items()):
        subset = [r for r in corruption if r["noise_type"] == family]
        if metric == "tradeoff":
            x_label = "Estimated compute savings (%)"
        if metric == "depth":
            x_label = "Mean selected exit"
        x_range = bounds([number(r, xkey) for r in subset],
                         domain=(0, 85) if metric == "depth" else None)
        if xkey == "noise_severity":
            x_range = (max(0.0, x_range[0]), x_range[1])
        point = figure.panel((i % 2, i // 2), label, x_label, ylabel, x_range, y_range,
                             x_percent=metric == "tradeoff", y_percent=y_percent)
        if not subset:
            xmid, ymid = point(sum(x_range) / 2, sum(y_range) / 2)
            figure.elements.append(svg_text(xmid, ymid, "No evaluated variants", "subtitle", "middle"))
            continue
        if metric == "depth":
            figure.elements.append(svg_line(*point(0, 0), *point(85, 85), "#b4bfca", dash="4 5"))
        for (method, arch, _, _), group in by_curve(subset).items():
            xy = [(number(r, xkey), number(r, ykey)) for r in group]
            xy = sorted((x, y) for x, y in xy if x is not None and y is not None)
            exploratory = all(r.get("operating_point") != "validation_selected" for r in group)
            figure.points(xy, point, COLORS[method], dash=DASH.get(arch, ""),
                          line=metric not in {"tradeoff", "depth"},
                          opacity=0.42 if exploratory else 0.9,
                          radius=2.2 if exploratory else 3.6, square=arch == "mlp")
    figure.legend(legend_for(rows))
    name = f"{dataset}_{metric}{'_by_severity' if metric in METRICS else ''}.svg"
    figure.save(output / name)
    return output / name


def head_figures(head_reports, output):
    series = defaultdict(list)
    for item in head_reports:
        key, filename = item.split("=", 1)
        dataset, arch = key.split(":", 1)
        with Path(filename).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        values = [(int(r["exit_number"]), float(r["clean_test_accuracy"])) for r in rows
                  if r["exit_id"] != "final"]
        series[dataset].append((arch, sorted(values)))
    paths = []
    for dataset, entries in series.items():
        figure = Figure(f"{LABELS.get(dataset, dataset)} · Clean per-head accuracy",
                        "Official test set. Each point represents one intermediate classifier.", single=True)
        point = figure.panel((0, 0), "Linear and nonlinear exit heads", "Intermediate exit position",
                             "Top-1 accuracy (%)", (0, max(i for _, values in entries for i, _ in values) + 1), (0, 1), y_percent=True, single=True)
        colors = {"linear": COLORS["confidence"], "mlp": COLORS["nearest_neighbor"]}
        for arch, values in entries:
            figure.points(values, point, colors.get(arch, "#424d58"),
                          dash=DASH.get(arch, ""), radius=2.2, square=arch == "mlp")
        figure.legend([(arch, colors.get(arch, "#424d58"), DASH.get(arch, ""))
                       for arch, _ in entries], single=True)
        path = output / f"{dataset}_clean_head_comparison.svg"
        figure.save(path)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, action="append", required=True)
    parser.add_argument("--head-report", action="append", default=[], metavar="DATASET:ARCH=CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = read_rows(args.summary)
    paths = []
    for dataset in sorted({row["dataset"] for row in records}):
        rows = [row for row in records if row["dataset"] == dataset]
        for metric in (*METRICS, "tradeoff", "depth"):
            path = figure_grid(dataset, rows, args.output_dir, metric)
            if path:
                paths.append(path)
    paths.extend(head_figures(args.head_report, args.output_dir))
    print(f"Saved {len(paths)} vector figures in {args.output_dir}")


if __name__ == "__main__":
    main()

