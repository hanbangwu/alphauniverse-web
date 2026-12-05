import json
from pathlib import Path

from bokeh.layouts import column
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    Div,
    FactorRange,
    TableColumn,
)
from bokeh.palettes import RdBu11
from bokeh.plotting import figure
from bokeh.transform import linear_cmap

REPORTS = Path(__file__).parent / "benchmarks"
WIDTH = {"sizing_mode": "stretch_width"}


def report(script):
    return json.loads((REPORTS / f"{script}.json").read_text())


def heading(found, *details):
    parts = [f"Commit <code>{found['commit']}</code>, {found['date'][:10]}", *details]
    return Div(text="; ".join(parts) + ".", **WIDTH)


def table(rows, names, height=None):
    source = ColumnDataSource({name: [row.get(name) for row in rows] for name in names})
    columns = [TableColumn(field=name, title=name) for name in names]
    return DataTable(
        source=source,
        columns=columns,
        autosize_mode="fit_columns",
        index_position=None,
        height=height or 30 + 26 * len(rows),
        **WIDTH,
    )


def cpus(found):
    return f"{found['environment']['cpu_count']} CPUs visible to the container"


def projection_quality():
    found = report("projection_quality")
    rows = [
        {"neighbors": neighbors, "metric": metric, "value": value}
        for neighbors, values in found["neighbors"].items()
        for metric, value in values.items()
    ]
    source = ColumnDataSource(
        {key: [row[key] for row in rows] for key in ("neighbors", "metric", "value")}
    )
    source.data["factor"] = list(zip(source.data["neighbors"], source.data["metric"]))
    chart = figure(
        x_range=FactorRange(*source.data["factor"]),
        y_range=(0, 1),
        height=300,
        title="Neighbors kept, by k",
        tooltips=[("k", "@neighbors"), ("metric", "@metric"), ("value", "@value")],
        **WIDTH,
    )
    chart.vbar(x="factor", top="value", width=0.8, source=source)
    return column(
        heading(found, f"{found['size']:,} embeddings", cpus(found)),
        chart,
        table(rows, ("neighbors", "metric", "value")),
        **WIDTH,
    )


def flattened(nested, names):
    if not names:
        return [nested]
    return [
        {names[0]: key} | row
        for key, value in nested.items()
        for row in flattened(value, names[1:])
    ]


def text_search_quality():
    found = report("text_search_quality")
    pairs = flattened(found["pairs"], ("pair",))
    rows = flattened(found["phrasings"], ("pair", "method", "side", "phrasing"))
    crossed = flattened(
        found["cross_pairs"], ("method", "labels", "phrasings", "phrasing")
    )
    shapes = [
        {"method": method, "mean overlap@8": rows["mean_overlap@8"]} | rows["overlap@8"]
        for method, rows in found.get("morphology", {}).items()
    ]
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], (row["pair"], row["side"])), []).append(row)
    source = ColumnDataSource(
        {
            "method": [method for method, _ in groups],
            "column": [column for _, column in groups],
            "specificity": [
                sum(row["specificity"] for row in group) / len(group)
                for group in groups.values()
            ],
            "passes": [
                f"{sum(row['passes'] for row in group)}/{len(group)}"
                for group in groups.values()
            ],
        }
    )
    methods = list(dict.fromkeys(method for method, _ in groups))
    chart = figure(
        x_range=FactorRange(*dict.fromkeys(column for _, column in groups)),
        y_range=FactorRange(*reversed(methods)),
        height=80 + 22 * len(methods),
        x_axis_location="above",
        title="Mean specificity (color) and the phrasings that pass (text)",
        tooltips=[
            ("method", "@method"),
            ("specificity", "@specificity"),
            ("passes", "@passes"),
        ],
        **WIDTH,
    )
    chart.rect(
        x="column",
        y="method",
        width=1,
        height=1,
        line_color=None,
        fill_color=linear_cmap("specificity", RdBu11, -0.5, 0.5),
        source=source,
    )
    chart.text(
        x="column",
        y="method",
        text="passes",
        text_align="center",
        text_baseline="middle",
        text_font_size="8pt",
        source=source,
    )
    return column(
        heading(
            found,
            f"{found['galaxies']:,} held-out galaxies",
            f"the {found['half']} half",
            f"{found['random_directions']} random directions",
            f"{found['edits']} edits",
            cpus(found),
        ),
        table(pairs, max(pairs, key=len)),
        chart,
        table(rows, max(rows, key=len), height=400),
        table(
            crossed,
            ("method", "labels", "phrasings", "phrasing", "separation"),
            height=400,
        ),
        *([table(shapes, shapes[0], height=400)] if shapes else []),
        **WIDTH,
    )


def redshift_quality():
    found = report("redshift_quality")
    rows = [
        {"input": name, "survey": survey} | figures
        for name, surveys in found["inputs"].items()
        for survey, figures in surveys.items()
    ]
    return column(
        heading(found, found["device"]),
        table(rows, ("input", "survey", "galaxies", "bias", "nmad", "outlier_rate")),
        **WIDTH,
    )


def neighbor_quality():
    found = report("neighbor_quality")
    geometry = found["geometry"]
    share = f"share of its top {found['neighbors']}"
    agreement = [
        {"features": f"{role} blocks", "search": name, share: value}
        for role in ("token", "aion_prediction")
        for name, value in geometry[role]["blocks"].items()
    ] + [
        {"features": f"{role} {variant}", "search": combination, share: value}
        for role in ("token", "aion_prediction")
        for variant, shares in geometry[role]["joint"].items()
        for combination, value in shares.items()
    ]
    counts = [str(count) for count in found["preserved"]]
    shares = [
        {"factor": (name, search)} | kept
        for name, searches in found["maps"].items()
        for search, kept in searches.items()
    ]
    source = ColumnDataSource({key: [row[key] for row in shares] for key in shares[0]})
    kept = [
        {"map": map_name, "search": search}
        | {f"{count} nearest kept": row[count] for count in counts}
        for row in shares
        for map_name, search in [row["factor"]]
    ]
    chart = figure(
        x_range=FactorRange(*source.data["factor"]),
        y_range=(0, 1.05),
        height=380,
        title=f"Share of each galaxy's {counts[0]} (bars) and {counts[1]} (dots) nearest by each search that a map keeps nearest",
        tooltips=[(f"{count} nearest", f"@{{{count}}}") for count in counts],
        **WIDTH,
    )
    chart.vbar(x="factor", top=counts[0], width=0.8, source=source)
    chart.scatter(x="factor", y=counts[1], size=8, color="black", source=source)
    chart.xaxis.major_label_orientation = 0.8
    return column(
        heading(
            found,
            f"{found['rank']} components per mode",
            f"joint: all modes' components side by side; pca_n: the token joint embedding's first n principal components, n = {', '.join(map(str, found['widths']))}",
            f"{geometry['queries']:,} queries for the geometry, where chance shares {geometry['random']}",
            cpus(found),
        ),
        chart,
        table(kept, list(kept[0])),
        table(agreement, list(agreement[0]), height=600),
        **WIDTH,
    )


def backend_performance():
    found = report("backend_performance")
    requests = found["requests"]
    rows = [
        {"request": name, "cold_ms": round(requests["cold_ms"][name], 1)}
        | {key: round(value, 1) for key, value in figures.items()}
        for name, figures in requests["warm"].items()
    ]
    source = ColumnDataSource(
        {
            "factor": [
                (row["request"], kind) for row in rows for kind in ("cold", "warm p50")
            ],
            "ms": [value for row in rows for value in (row["cold_ms"], row["p50_ms"])],
        }
    )
    chart = figure(
        y_range=FactorRange(*reversed(source.data["factor"])),
        x_axis_type="log",
        x_axis_label="latency (ms, log scale)",
        height=60 + 24 * len(source.data["factor"]),
        title="First request to a fresh server (cold) and to a running one (warm median)",
        tooltips=[("ms", "@ms")],
        **WIDTH,
    )
    chart.hbar(y="factor", left=1, right="ms", height=0.8, source=source)
    server = found["server"]
    return column(
        heading(
            found,
            f"server {server['cpu']} CPU, {server['memory_mb'][0]:,} MB requested",
        ),
        chart,
        table(rows, ("request", "cold_ms", "p50_ms", "p95_ms", "runs")),
        **WIDTH,
    )
