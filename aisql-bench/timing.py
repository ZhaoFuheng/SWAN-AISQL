"""Where every runner puts its latency clock, and the pieces the runners share to put it there.

The latency of a query is the time the system takes to answer it once it has it. The clock starts when the
system is handed the query, with its data already loaded (tables created, files read into DataFrames, databases
opened or attached), its settings applied and its engine, client or model object built. It stops when the
complete result has been delivered to the runner: every row materialized, or written where the runner reads it.

Outside the clock: starting a process or an interpreter, imports, reading the query file or loading a program,
loading or generating data, statements that only stage data for the query, building the engine or client, the
statements that ask for usage (SWAN's `ai_usage()`), reading the ground truth, scoring, writing result files and
reading the proxy's counters.

  Shell systems (SWAN-AISQL, PLOP, Sema; one shell per query, started without the user's ~/.duckdbrc: `NO_RC`,
  so that nothing but the runner's script reaches it): the runner's script is the setup statements,
  `.timer on`, the query, `.timer off`, then any accounting. The shell prints one `Run Time (s): real ...` line
  to stdout per timed input, which covers running it and writing its result; the latency is the sum of those
  lines (`shell_seconds`), and the wall time of the shell only when it printed none (it failed before the query
  finished). `without_timer` takes the lines out of stdout before a result is read from it. `split_setup` cuts a
  multi-statement query file into the statements that load data and the query, and `timed` puts them back
  together with the timer between them.

  Python systems (LOTUS, BlendSQL, Palimpzest's programs): `time.perf_counter()` before and after the program,
  from the point where its engine or model is built, its module is loaded and its tables are in memory to the
  rows the runner scores. `keep_frames` makes pandas read each file once and `read_named` reads the files a
  program names before the clock starts, for programs that read their files themselves; `loaded_tables` lists
  what a hybrid-bench program asks its loader for.

Standard library only: Palimpzest's own interpreter imports this file too.
"""
from __future__ import annotations

import os
import re

#: a shell is started without ~/.duckdbrc. It runs that file's statements before anything it is given: they could
#: change a setting of the run, or turn the timer on for the setup statements, whose time `shell_seconds` would add
NO_RC = ("-init", os.devnull)

_NUMBER = r"\d+(?:\.\d+)?"
_TIMER_LINE = re.compile(rf"^Run Time \(s\): real ({_NUMBER}) user {_NUMBER} sys {_NUMBER}[ \t]*\r?(?:\n|\Z)", re.M)

#: a call that asks the model, in the text of a statement without its comments and string contents (`statements`)
SWAN_CALL = re.compile(r"\bai_(?:filter|classify|complete|score|agg|embed|image)\s*\(|\bai_join", re.I)
PLOP_CALL = re.compile(r"\bsemantic(?:_\w+)?\s*\(", re.I)  # SEMANTIC(, semantic_string(, semantic_int(, ...
SEMA_CALL = re.compile(r"(?<![\w$])s''", re.I)  # an s'...' semantic string, its contents dropped
ANY_CALL = re.compile("|".join(p.pattern for p in (SWAN_CALL, PLOP_CALL, SEMA_CALL)), re.I)


def shell_seconds(stdout: str) -> float | None:
    """The seconds a shell's timer reports in `stdout`: the sum of the `real` values of its `Run Time (s): real X
    user Y sys Z` lines, or None when it printed none."""
    found = _TIMER_LINE.findall(stdout)
    return sum(float(x) for x in found) if found else None


def without_timer(stdout: str) -> str:
    """`stdout` without the shell's timer lines, so that none of them is read as a row of a result."""
    return _TIMER_LINE.sub("", stdout)


def _own_line(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"


def timed(setup: str, query: str) -> str:
    """The shell script that runs `setup`, then `query` under the shell's timer. Both are passed on as they are
    (a line break is added only where one is missing before a timer line); the last statement of `query` must
    end in its semicolon, or the shell would read `.timer off` as more of it."""
    return _own_line(setup) + ".timer on\n" + _own_line(query) + ".timer off\n"


def _line_end(sql: str, i: int) -> int:
    j = sql.find("\n", i)
    return len(sql) if j < 0 else j + 1


def _quoted_end(sql: str, i: int, quote: str, backslash: bool) -> int:
    """The index after the quoted text that opens at `i`: a doubled quote stays inside, and so does a
    backslash-escaped character in an e'...' string."""
    i += 1
    while i < len(sql):
        if backslash and sql[i] == "\\":
            i += 2
        elif sql[i] == quote:
            if sql.startswith(quote, i + 1):
                i += 2
            else:
                return i + 1
        else:
            i += 1
    return len(sql)


def _comment_end(sql: str, i: int) -> int:
    """The index after the /* ... */ comment that opens at `i` (such comments nest)."""
    depth, i = 1, i + 2
    while i < len(sql) and depth:
        if sql.startswith("/*", i):
            depth, i = depth + 1, i + 2
        elif sql.startswith("*/", i):
            depth, i = depth - 1, i + 2
        else:
            i += 1
    return i


def statements(sql: str) -> list[tuple[str, str]]:
    """`sql` cut into its statements, as (text, code) pairs. The texts joined are `sql` again: a statement's text
    runs from the end of the one before it through its semicolon and the rest of that line when nothing but a
    `--` comment follows on it, so it starts with the comment lines and the dot-command lines (lines that start
    with `.` between statements) written above it; what follows the last statement belongs to it. `code` is the
    statement without comments, dot-command lines and the contents of its quoted texts ('...' with '' inside,
    e'...' with backslash escapes, "..." names), which is where a call is looked for: a semicolon, a quote or a
    function name inside a prompt or a comment is not SQL."""
    out, code, start, i, n = [], [], 0, 0, len(sql)
    while i < n:
        c = sql[i]
        if c == "." and (i == 0 or sql[i - 1] == "\n") and not "".join(code).strip():
            i = _line_end(sql, i)
        elif sql.startswith("--", i):
            i = _line_end(sql, i)
            code.append("\n")
        elif sql.startswith("/*", i):
            i = _comment_end(sql, i)
            code.append(" ")
        elif c in "'\"":
            # e'...' takes backslash escapes; the e of a name that ends before the quote (DATE'...') is no such prefix
            named = i > 1 and (sql[i - 2].isalnum() or sql[i - 2] in "_$")
            escapes = c == "'" and i > 0 and sql[i - 1] in "eE" and not named
            i = _quoted_end(sql, i, c, escapes)
            code.append(c + c)
        elif c == ";":
            end = i + 1
            rest = end
            while rest < n and sql[rest] in " \t\r":
                rest += 1
            if rest == n or sql[rest] == "\n" or sql.startswith("--", rest):
                end = _line_end(sql, rest)
            out.append((sql[start:end], "".join(code).strip() + ";"))
            code, start, i = [], end, end
        else:
            code.append(c)
            i += 1
    rest = "".join(code).strip()
    if rest or not out:
        if start < n:
            out.append((sql[start:], rest))
    else:
        out[-1] = (out[-1][0] + sql[start:], out[-1][1])
    return out


def split_setup(sql: str, call: re.Pattern = ANY_CALL) -> tuple[str, str]:
    """(setup, query) of a multi-statement query file, with setup + query == sql: the query starts at the first
    statement that holds a semantic call (`call`: any system's by default, or one system's) and runs to the end;
    the statements before it only load or stage data. A file with no such call has its last statement as the
    query."""
    parts = statements(sql)
    first = next((k for k, (_, code) in enumerate(parts) if call.search(code)), len(parts) - 1)
    return "".join(text for text, _ in parts[:first]), "".join(text for text, _ in parts[first:])


# keyword arguments that only restate a reader's default: the file read with or without them is the same frame
_RESTATED = {"sep": ",", "delimiter": None, "quotechar": '"'}


def keep_frames(pd) -> None:
    """Make `pd.read_csv` and `pd.read_parquet` (`pd`: the pandas module) read each file once per set of arguments
    and hand out a copy of the frame on every call, so that a program which reads its files itself finds them in
    memory once they have been read (`read_named`), and what it does to its copy stays its own."""
    def remembered(read, restated):
        frames = {}

        def cached(path, *args, **kwargs):
            if not isinstance(path, (str, os.PathLike)) or "iterator" in kwargs or "chunksize" in kwargs:
                return read(path, *args, **kwargs)  # an open file, or a reader of pieces: nothing to keep
            asked = {k: v for k, v in kwargs.items() if not (k in restated and restated[k] == v)}
            key = (os.path.abspath(os.fspath(path)), repr(args), repr(sorted(asked.items())))
            if key not in frames:
                frames[key] = read(path, *args, **kwargs)
            return frames[key].copy()

        cached.reads_files_once = True
        return cached

    for name, restated in (("read_csv", _RESTATED), ("read_parquet", {})):
        if not getattr(getattr(pd, name), "reads_files_once", False):
            setattr(pd, name, remembered(getattr(pd, name), restated))


def read_named(pd, source: str, folder: str) -> None:
    """Read every .csv and .parquet file of `folder` that `source` (a program's text) names, with the readers
    `keep_frames` set up: the program's own read of the same file is then served from memory. A file that cannot
    be read is left for the program to fail on, where the failure is recorded."""
    for name in sorted(set(re.findall(r"""["']([\w.-]+\.(?:csv|parquet))["']""", source))):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            try:
                (pd.read_csv if name.endswith(".csv") else pd.read_parquet)(path)
            except Exception:  # noqa: BLE001
                pass


def loaded_tables(source: str) -> list[str]:
    """The tables a hybrid-bench program (AGENTBENCH/lotus_queries/QN.py) asks its loader for: the name in every
    `load("name")` of its text, in order, once each."""
    return list(dict.fromkeys(re.findall(r"""\bload\(\s*["'](\w+)["']\s*\)""", source)))
