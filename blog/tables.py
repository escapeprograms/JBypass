"""Table data (blog/content/tables.yaml) to HTML: the pinned results table with every series in every cell,
its per-section states as JSON, and the static tables. Scripts only show, hide and outline what is rendered here."""

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from blog.assets import script_json

COLORS = ("red", "blue", "magenta", "green", "orange", "purple")   # box colours; CSS maps each to --box-<name>
SERIES_COLORS = ("ink", "teal", "olive")   # series text colours; CSS maps each to --series-<name>
MISSING = "–"            # en dash for a model with no value in a series
SEPARATOR = "/"               # between the shown series in one cell (CSS gives it its side margins)
LEGEND_SEPARATOR = " / "      # between the series names in the key
MODEL_HEADER = "Model"        # label of the pinned table's first column
LEGEND_PREFIX = "Each cell: "  # before the series order, when more than one series is shown


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    group: str | None         # header shown over consecutive columns of the same group (e.g. Top-k)


@dataclass(frozen=True)
class Model:
    key: str
    label: str


@dataclass(frozen=True)
class Series:
    key: str
    label: str                        # legend word, e.g. "new domain"
    color: str                        # one of SERIES_COLORS: its values' text colour when several are shown
    rows: dict[str, tuple[str, ...]]  # model key -> one string per column; absent model = MISSING


@dataclass(frozen=True)
class Box:
    color: str
    rows: tuple[str, ...]     # model keys
    cols: tuple[str, ...]     # column keys
    series: tuple[str, ...]   # which values inside the cells it wraps


@dataclass(frozen=True)
class State:
    id: str
    caption: str
    rows: tuple[str, ...]     # model keys shown
    series: tuple[str, ...]   # series shown, in declared order
    legend: tuple[str, ...]   # one word per shown series
    boxes: tuple[Box, ...]


@dataclass(frozen=True)
class StaticBox:
    color: str
    rows: tuple[int, int]     # first, last body row (0-based, inclusive)
    cols: tuple[int, int]     # first, last column (0-based, inclusive)


@dataclass(frozen=True)
class StaticTable:
    name: str
    caption: str
    header: tuple[str, ...]
    groups: tuple[str | None, ...]        # per header cell, the group label over it (or None)
    align: str                            # one of l / c per column
    rows: tuple[tuple[str, ...] | str, ...]  # a tuple of cells, or a str = italic section label row
    boxes: tuple[StaticBox, ...]


@dataclass(frozen=True)
class Tables:
    columns: tuple[Column, ...]
    models: tuple[Model, ...]
    series: dict[str, Series]
    states: tuple[State, ...]
    no_script_state: str      # state rendered into the HTML, shown when scripts do not run
    static: dict[str, StaticTable]

    def state(self, state_id: str) -> State:
        return next(s for s in self.states if s.id == state_id)


# ---------- loading and validation ----------

def load_tables(path: Path) -> Tables:
    """Read tables.yaml. ValueError naming the bad key for an unknown model, column, series, box or series
    colour or state, a value that is not a string, a row of the wrong length, or a box outside its state."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _require_keys(data, {"columns", "models", "series", "states", "no_script_state", "static"}, "tables")
    for entry in data["columns"]:
        _require_keys(entry, {"key", "label"}, "column", frozenset({"group"}))
    for entry in data["models"]:
        _require_keys(entry, {"key", "label"}, "model")
    columns = tuple(Column(c["key"], c["label"], c.get("group")) for c in data["columns"])
    models = tuple(Model(m["key"], m["label"]) for m in data["models"])
    series = {key: _series(key, spec, models, len(columns)) for key, spec in data["series"].items()}
    known = _Known(tuple(c.key for c in columns), tuple(m.key for m in models), tuple(series))
    states = tuple(_state(spec, known, series) for spec in data["states"])
    if data["no_script_state"] not in {s.id for s in states}:
        raise ValueError(f"no_script_state names unknown state {data['no_script_state']!r}")
    static = {name: _static_table(name, spec) for name, spec in data["static"].items()}
    return Tables(columns, models, series, states, data["no_script_state"], static)


@dataclass(frozen=True)
class _Known:
    columns: tuple[str, ...]
    models: tuple[str, ...]
    series: tuple[str, ...]


def _require_keys(data: dict, allowed: set[str], where: str, optional: frozenset = frozenset()) -> None:
    missing, unknown = sorted(allowed - set(data)), sorted(set(data) - allowed - optional)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _check_names(names, known, kind: str, where: str) -> tuple:
    bad = [name for name in names if name not in known]
    if bad:
        raise ValueError(f"{where}: unknown {kind} {bad}; known: {list(known)}")
    return tuple(names)


def _check_color(color: str, where: str, known: tuple[str, ...] = COLORS) -> str:
    if color not in known:
        raise ValueError(f"{where}: unknown colour {color!r}; known: {list(known)}")
    return color


def _series(key: str, spec: dict, models: tuple[Model, ...], n_columns: int) -> Series:
    _require_keys(spec, {"label", "color", "rows"}, f"series {key}")
    where = f"series {key}"
    _check_names(spec["rows"], [m.key for m in models], "model", where)
    for model, values in spec["rows"].items():
        if len(values) != n_columns or not all(isinstance(v, str) for v in values):
            raise ValueError(f"{where}, model {model}: need {n_columns} quoted strings, got {values}")
    return Series(key, spec["label"], _check_color(spec["color"], where, SERIES_COLORS),
                  {model: tuple(values) for model, values in spec["rows"].items()})


def _state(spec: dict, known: _Known, series: dict[str, Series]) -> State:
    _require_keys(spec, {"id", "caption", "rows", "series", "boxes"}, "state", frozenset({"legend"}))
    where = f"state {spec['id']}"
    rows = _check_names(spec["rows"], known.models, "model", where)
    shown = _check_names(spec["series"], known.series, "series", where)
    if list(shown) != [s for s in known.series if s in shown]:
        raise ValueError(f"{where}: series {list(shown)} must follow the declared order {list(known.series)}")
    legend = tuple(spec.get("legend", [series[s].label for s in shown]))
    if len(legend) != len(shown):
        raise ValueError(f"{where}: legend {list(legend)} needs one entry per shown series {list(shown)}")
    boxes = tuple(_box(box, known, rows, shown, where) for box in spec["boxes"])
    return State(spec["id"], spec["caption"], rows, shown, legend, boxes)


def _box(spec: dict, known: _Known, rows: tuple, shown: tuple, where: str) -> Box:
    _require_keys(spec, {"color", "rows", "cols"}, f"{where} box", frozenset({"series"}))
    where = f"{where} box"
    return Box(
        color=_check_color(spec["color"], where),
        rows=_check_names(spec["rows"], rows, "model (not shown in this state)", where),
        cols=_check_names(spec["cols"], known.columns, "column", where),
        series=_check_names(spec.get("series", shown), shown, "series (not shown in this state)", where),
    )


def _static_table(name: str, spec: dict) -> StaticTable:
    _require_keys(spec, {"caption", "header", "align", "rows"}, f"static {name}",
                  frozenset({"groups", "boxes"}))
    header = tuple(spec["header"])
    if len(spec["align"]) != len(header) or set(spec["align"]) - {"l", "c"}:
        raise ValueError(f"static {name}: align {spec['align']!r} needs one l or c per header cell")
    rows = tuple(_static_row(row, len(header), name) for row in spec["rows"])
    boxes = tuple(_static_box(box, rows, len(header), name) for box in spec.get("boxes", []))
    groups = _static_groups(spec.get("groups", []), len(header), name)
    return StaticTable(name, spec["caption"], header, groups, spec["align"], rows, boxes)


def _static_row(row, n_columns: int, name: str) -> tuple[str, ...] | str:
    if isinstance(row, dict):
        _require_keys(row, {"section"}, f"static {name} section row")
        return row["section"]
    if len(row) != n_columns or not all(isinstance(v, str) for v in row):
        raise ValueError(f"static {name}: row {row} needs {n_columns} quoted strings")
    return tuple(row)


def _static_groups(specs: list, n_columns: int, name: str) -> tuple[str | None, ...]:
    groups: list[str | None] = [None] * n_columns
    for spec in specs:
        _require_keys(spec, {"label", "cols"}, f"static {name} group")
        first, last = _index_range(spec["cols"], n_columns, f"static {name} group cols")
        groups[first:last + 1] = [spec["label"]] * (last - first + 1)
    return tuple(groups)


def _static_box(spec: dict, rows: tuple, n_columns: int, name: str) -> StaticBox:
    where = f"static {name} box"
    _require_keys(spec, {"color", "rows", "cols"}, where)
    first, last = _index_range(spec["rows"], len(rows), f"{where} rows")
    if any(isinstance(rows[i], str) for i in range(first, last + 1)):
        raise ValueError(f"{where}: rows {spec['rows']} include a section label row")
    return StaticBox(_check_color(spec["color"], where), (first, last),
                     _index_range(spec["cols"], n_columns, f"{where} cols"))


def _index_range(pair: list, size: int, where: str) -> tuple[int, int]:
    if len(pair) != 2 or not 0 <= pair[0] <= pair[1] < size:
        raise ValueError(f"{where}: {pair} is not a [first, last] range within 0..{size - 1}")
    return pair[0], pair[1]


# ---------- citations (a number in the text that is a boxed table value) ----------

def pinned_cite(tables: Tables, state_id: str, row: str, col: str, series: str | None = None) -> tuple[str, str]:
    """(value, colour of the box around it) for one value of a pinned-table state; `series` defaults to
    the state's first. ValueError for an unknown state, row, column or series, a model with no value in
    that series, or a value no box of the state covers."""
    where = f"cite state={state_id!r} row={row!r} col={col!r}"
    states = {s.id: s for s in tables.states}
    _check_names([state_id], states, "state", where)
    state = states[state_id]
    series = state.series[0] if series is None else series
    _check_names([series], tables.series, "series", where)
    columns = [c.key for c in tables.columns]
    _check_names([col], columns, "column", where)
    values = tables.series[series].rows
    _check_names([row], values, f"model (no value in series {series})", where)
    color = _covering_color([b.color for b in state.boxes
                             if row in b.rows and col in b.cols and series in b.series], f"{where} series={series!r}")
    return values[row][columns.index(col)], color


def static_cite(table: StaticTable, row: int, col: int) -> tuple[str, str]:
    """(value, colour of the box around it) for body cell (`row`, `col`) of a static table (0-based, as its
    boxes count). ValueError for a cell outside the body, a section row, or a cell no box covers."""
    where = f"cite table={table.name!r} row={row} col={col}"
    if not (0 <= row < len(table.rows) and 0 <= col < len(table.header)) or isinstance(table.rows[row], str):
        raise ValueError(f"{where}: not a value cell of the table body")
    color = _covering_color([b.color for b in table.boxes
                             if b.rows[0] <= row <= b.rows[1] and b.cols[0] <= col <= b.cols[1]], where)
    return table.rows[row][col], color


def _covering_color(colors: list[str], where: str) -> str:
    if not colors:
        raise ValueError(f"{where}: no box covers this value, so the citation would have no colour")
    return colors[0]


# ---------- HTML ----------

def pinned_table_html(tables: Tables) -> str:
    """The pinned table: every model row, every series in every cell, rendered in `no_script_state`
    (its rows, series, caption and key) so it reads correctly without scripts. A fixed-layout table whose
    column widths (CSS, from `--jb-value-cols`) do not depend on the rows or series shown; the series key
    sits on the caption line so the table never moves between states."""
    state = tables.state(tables.no_script_state)
    header = _header_rows([(MODEL_HEADER, None)] + [(c.label, c.group) for c in tables.columns])
    body = "".join(_pinned_row(tables, model, state) for model in tables.models)
    cols = '<col class="jb-col-model">' + '<col class="jb-col-value">' * len(tables.columns)
    return (
        f'<figure class="jb-pinned" aria-label="Results table" data-series-count="{len(state.series)}">'
        '<div class="jb-pinned-head">'
        f'<figcaption class="jb-pinned-caption" title="{html.escape(plain_text(state.caption))}">'
        f'{_text(state.caption)}'
        '</figcaption>'
        f'<span class="jb-legend"{_hidden(len(state.series) < 2)}>{_legend_html(tables, state)}</span>'
        '<button type="button" class="jb-pinned-toggle" aria-expanded="true" hidden>Hide table</button>'
        '</div>'
        f'<div class="jb-scroll"><table class="jb-table jb-results" style="--jb-value-cols: {len(tables.columns)}">'
        f'<colgroup>{cols}</colgroup><thead>{header}</thead><tbody>{body}</tbody></table></div>'
        '</figure>'
    )


def _pinned_row(tables: Tables, model: Model, state: State) -> str:
    cells = "".join(
        f'<td data-col="{c.key}">{_pinned_cell(tables, model.key, i, state)}</td>'
        for i, c in enumerate(tables.columns)
    )
    hidden = _hidden(model.key not in state.rows)
    return f'<tr data-row="{model.key}"{hidden}><th scope="row">{_text(model.label)}</th>{cells}</tr>'


def _pinned_cell(tables: Tables, model: str, column: int, state: State) -> str:
    parts = []
    for i, series in enumerate(tables.series.values()):
        hidden = _hidden(series.key not in state.series)
        value = series.rows[model][column] if model in series.rows else MISSING
        if i:
            parts.append(f'<span class="jb-sep" data-series="{series.key}"{_separator_hidden(series, state)}>'
                         f'{SEPARATOR}</span>')
        parts.append(f'<span class="jb-val jb-series-{series.color}" data-series="{series.key}"{hidden}>'
                     f'{_text(value)}</span>')
    return "".join(parts)


def _separator_hidden(series: Series, state: State) -> str:
    """A separator precedes its series' value; shown when that value is shown and is not the first shown."""
    return _hidden(series.key not in state.series or series.key == state.series[0])


def _legend_html(tables: Tables, state: State) -> str:
    """The series key: the prefix, then each shown series' name in its colour, in cell order ("" for one series)."""
    keys = [f'<span class="jb-key jb-series-{item["color"]}">{_text(item["label"])}</span>'
            for item in _legend_items(tables, state)]
    return _text(LEGEND_PREFIX) + _text(LEGEND_SEPARATOR).join(keys) if keys else ""


def _legend_items(tables: Tables, state: State) -> list[dict[str, str]]:
    """[{label, color}] per shown series, in cell order; empty for a single-series state (no key)."""
    if len(state.series) < 2:
        return []
    return [{"label": label, "color": tables.series[key].color} for key, label in zip(state.series, state.legend)]


def states_json(tables: Tables) -> str:
    """Every state as JSON for a <script type="application/json"> block (`<` escaped). A box's `series`
    is always filled in; `caption_plain` is `plain_text(caption)` (the caption's `title`); `legend` is the
    key as [{label, color}] (empty for one series), drawn after `legend_prefix` with `legend_separator`
    between the names."""
    return script_json({
        "legend_prefix": LEGEND_PREFIX,
        "legend_separator": LEGEND_SEPARATOR,
        "states": [{
            "id": s.id, "caption": s.caption, "caption_plain": plain_text(s.caption),
            "rows": list(s.rows), "series": list(s.series),
            "legend": _legend_items(tables, s),
            "boxes": [{"color": b.color, "rows": list(b.rows), "cols": list(b.cols), "series": list(b.series)}
                      for b in s.boxes],
        } for s in tables.states],
    })


def static_table_html(table: StaticTable) -> str:
    """A static table with its caption above; boxes become a `data-boxes` attribute (row and column
    index ranges into the body) that boxes.js draws."""
    header = _header_rows(list(zip(table.header, table.groups)), table.align)
    body = "".join(_static_row_html(row, table) for row in table.rows)
    boxes = json.dumps([{"color": b.color, "rows": list(b.rows), "cols": list(b.cols)} for b in table.boxes])
    return (
        f'<figure class="jb-static" id="table-{table.name}">'
        f'<figcaption>{_text(table.caption)}</figcaption>'
        f'<div class="jb-scroll"><table class="jb-table" data-boxes="{html.escape(boxes)}">'
        f'<thead>{header}</thead><tbody>{body}</tbody></table></div></figure>'
    )


def _static_row_html(row: tuple[str, ...] | str, table: StaticTable) -> str:
    if isinstance(row, str):
        return f'<tr class="jb-section-row"><td colspan="{len(table.header)}">{_text(row)}</td></tr>'
    cells = "".join(f'<td class="jb-{a}">{_text(v)}</td>' for v, a in zip(row, table.align))
    return f"<tr>{cells}</tr>"


def _header_rows(cells: list[tuple[str, str | None]], align: str | None = None) -> str:
    """A group row (only if any cell has a group; one spanning <th> per run of the same group) above the
    label row. `align` (l / c per cell) defaults to left for the first cell and centred for the rest."""
    align = align or "l" + "c" * (len(cells) - 1)
    labels = "".join(f'<th scope="col" class="jb-{a}">{_text(label)}</th>' for (label, _), a in zip(cells, align))
    if not any(group for _, group in cells):
        return f"<tr>{labels}</tr>"
    return f'<tr class="jb-group-row">{_group_cells([g for _, g in cells])}</tr><tr>{labels}</tr>'


def _group_cells(groups: list[str | None]) -> str:
    out, i = [], 0
    while i < len(groups):
        j = i
        while j + 1 < len(groups) and groups[j + 1] == groups[i]:
            j += 1
        span = f' colspan="{j - i + 1}"' if j > i else ""
        if groups[i] is None:
            out.append(f"<td{span}></td>")
        else:
            out.append(f'<th scope="colgroup" class="jb-group"{span}>{_text(groups[i])}</th>')
        i = j + 1
    return "".join(out)


def plain_text(text: str) -> str:
    """`text` with each inline math span `\\( ... \\)` flattened to plain letters, for places that cannot
    hold markup (a `title` tooltip): `\\(M_{\\text{ctrl}}\\)` -> `Mctrl`, `\\(N\\)` -> `N`. ValueError for
    math it cannot flatten (any command other than `\\text{...}`, or display math): a backslash left over."""
    flat = _INLINE_MATH.sub(lambda m: _flatten_math(m.group(1)), text)
    if "\\" in flat:
        raise ValueError(f"plain_text: cannot flatten the math in {text!r}")
    return flat


_INLINE_MATH = re.compile(r"\\\((.*?)\\\)")
_TEXT_COMMAND = re.compile(r"\\text\{([^{}]*)\}")


def _flatten_math(math: str) -> str:
    flat = _TEXT_COMMAND.sub(r"\1", math)
    for mark in "_{}":
        flat = flat.replace(mark, "")
    return flat


def _text(value: str) -> str:
    return html.escape(value, quote=False)


def _hidden(flag: bool) -> str:
    return " hidden" if flag else ""
