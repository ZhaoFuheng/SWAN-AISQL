#!/usr/bin/env python3
"""Where the runners put the latency clock (timing.py), checked without a model, a proxy or any of the systems:

  - a shell's timer lines give the latency and never reach a result that is read from stdout
  - a query file is cut into the statements that load data and the query, with every character kept: checked on
    every query file the shell runners read, where the timer goes on between two statements
  - the runners' scripts hold the timer lines in the right place, and their latency is the timer's
  - a program that reads its tables itself finds them in memory when its clock starts, in LOTUS's runners and in
    Palimpzest's interpreter, and a failed Palimpzest query is given the wall time of its subprocess
  - the real shells, when they are built here, print one timer line for the timed statement

Run: python3 -m pytest aisql-bench/test_timing.py   (or python3 test_timing.py). The checks of the runners need
pandas and are skipped without it; the check of the real shells needs DUCKDB_BIN, PLOP_BIN or SEMA_BIN (or the
builds at their usual places) and is skipped for a shell that is not there.
"""
import csv
import glob
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timing  # noqa: E402

try:
    import pandas
except ImportError:
    pandas = None

#: the query files a shell runs, and the call that marks the query statement in each
QUERY_FILES = (("AGENTBENCH/swan_queries", timing.SWAN_CALL), ("AGENTBENCH/plop_queries", timing.PLOP_CALL),
               ("AGENTBENCH/plop_gt_queries", timing.PLOP_CALL), ("AGENTBENCH/sema_queries", timing.SEMA_CALL),
               ("MOVIE/plop_queries", timing.PLOP_CALL), ("MOVIE/sema_queries", timing.SEMA_CALL))
TIMER = "Run Time (s): real 2.791 user 2.663265 sys 0.638793\n"


def skipped(why):
    print(f"   (skipped: {why})")


def load(path, name):
    """A script as a module (its main() is not run); its own folder is importable, as when it is run."""
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(os.path.dirname(path))


def write(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)
    return path


def clean_env(**env):
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("SWAN_", "AI_", "LOTUS_", "PLOP_", "SEMA_", "PALIMPZEST_", "BLENDSQL_", "DUCKDB_"))}
    return {**base, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "AI_PROXY_URL": "http://127.0.0.1:9", **env}


# ---- the shell's timer lines ----

def test_the_latency_is_the_sum_of_the_timer_lines():
    assert timing.shell_seconds("") is None and timing.shell_seconds("id\n7\n") is None
    assert timing.shell_seconds("id\n7\n" + TIMER) == 2.791
    two = "a\n1\nRun Time (s): real 0.250 user 0.1 sys 0.0\nb\n2\nRun Time (s): real 1.500 user 1.2 sys 0.1\n"
    assert timing.shell_seconds(two) == 1.75
    assert timing.shell_seconds("n\r\n5\r\nRun Time (s): real 3 user 0 sys 0\r\n") == 3.0  # undecoded line ends
    # words of a row are not a timer line: it starts its line and is the whole line
    assert timing.shell_seconds('text\n"the Run Time (s): real 9.000 user 1 sys 1 was long"\n') is None


def test_a_timer_line_is_never_a_row_of_the_result():
    marker = "===USAGE===\nchat,hits\n3,1\n"
    shown = 'id,text\n7,"two\nlines, and a ; in it"\n8,plain\n'
    out = timing.without_timer(shown + TIMER + marker)
    assert out == shown + marker
    rows = list(csv.reader(io.StringIO(out.split("===USAGE===")[0])))
    assert rows == [["id", "text"], ["7", "two\nlines, and a ; in it"], ["8", "plain"]]
    assert timing.without_timer(TIMER) == "" and timing.without_timer(shown) == shown  # no row, and no timer
    assert timing.without_timer("a\n1\n" + TIMER.rstrip("\n")) == "a\n1\n"  # a last line without its line end
    quoted = 'text\n"it said\nRun Time was long"\n'
    assert timing.without_timer(quoted + TIMER) == quoted


def test_the_timer_wraps_the_query_alone():
    assert timing.timed("CREATE TABLE t AS SELECT 1;\n", "SELECT 2;\n") == \
        "CREATE TABLE t AS SELECT 1;\n.timer on\nSELECT 2;\n.timer off\n"
    assert timing.timed("", "SELECT 2;") == ".timer on\nSELECT 2;\n.timer off\n"  # a missing line end is added
    assert timing.timed("CREATE TABLE t AS SELECT 1;", " SELECT 2;\n") == \
        "CREATE TABLE t AS SELECT 1;\n.timer on\n SELECT 2;\n.timer off\n"


# ---- a query file's statements ----

def test_statements_keep_every_character():
    sql = ("-- a comment; with a semicolon and a quote '\n"
           "CREATE TABLE t AS SELECT 'it''s; here' AS a, e'tab\\t and \\' quote; ' AS b;  -- its own comment; still\n"
           "\n"
           '/* a block; comment\n over lines */ CREATE VIEW "odd;name" AS SELECT * FROM t; SELECT 1;\n'
           ".mode csv\n"
           ".print a;b 'c\n"
           "SELECT 'two\nlines;' AS x\nFROM t;\n"
           "-- the end\n")
    parts = timing.statements(sql)
    assert "".join(text for text, _ in parts) == sql
    assert [code for _, code in parts] == ["CREATE TABLE t AS SELECT '' AS a, e'' AS b;",
                                           'CREATE VIEW "" AS SELECT * FROM t;', "SELECT 1;",
                                           "SELECT '' AS x\nFROM t;"]
    assert parts[0][0].startswith("-- a comment") and parts[0][0].endswith("-- its own comment; still\n")
    assert parts[2][0] == " SELECT 1;\n"  # two statements on one line are cut after the first one's semicolon
    assert parts[3][0].startswith(".mode csv\n.print a;b 'c\nSELECT") and parts[3][0].endswith("-- the end\n")
    # a dot at a line start inside a statement is SQL, not a dot-command line
    assert [code for _, code in timing.statements("SELECT t\n.a FROM t;\n")] == ["SELECT t\n.a FROM t;"]
    assert timing.statements("") == [] and timing.statements("-- only a comment\n") == [("-- only a comment\n", "")]
    assert [code for _, code in timing.statements("SELECT 1;\nSELECT 2")] == ["SELECT 1;", "SELECT 2"]


def test_the_query_starts_at_the_first_statement_that_asks_the_model():
    setup = ("-- uses ai_filter( in a comment only\nCREATE TABLE t AS SELECT * FROM read_csv_auto('ai_filter(.csv');\n"
             "CREATE TEMP TABLE s AS SELECT * FROM t ORDER BY k LIMIT 100;\n")
    for query in ("\n-- the query\nSELECT * FROM s WHERE ai_filter('Is it; so? ' || a || e'\\n Answer yes or no.');\n",
                  "SELECT ai_classify (a, ['x']) FROM s;\nSELECT count(*) FROM s;\n",
                  "SELECT * FROM s WHERE SEMANTIC('Is {s.a} so?');\n", "SELECT semantic_string('x ' || a) FROM s;\n",
                  "SELECT * FROM s WHERE s'Is {a} so; or ''not''?' LIMIT 5;\n"):
        assert timing.split_setup(setup + query) == (setup, query), query
    # one system's call only: another system's spelling is plain SQL to it
    assert timing.split_setup(setup + "SELECT semantic('x');\nSELECT 2;\n", timing.SWAN_CALL)[1] == "SELECT 2;\n"
    assert timing.split_setup(setup + "SELECT semantic('x');\nSELECT 2;\n", timing.PLOP_CALL)[1] == "SELECT semantic('x');\nSELECT 2;\n"
    # no call at all: the last statement; a column called s, a name that ends in s and a typed text are no call
    plain = "CREATE TABLE t AS SELECT 1 AS s;\nSELECT labs.s, DATE '2020-01-01', 'semantic(' FROM t AS labs WHERE s = 'x';\n"
    assert timing.split_setup(plain) == ("CREATE TABLE t AS SELECT 1 AS s;\n", plain.split("\n", 1)[1])
    assert timing.split_setup("") == ("", "")


def _between_statements(text):
    """Whether a shell that has read `text` is between two statements, the way the shells decide it: they know
    '...' with '' inside, "..." names and both comment forms, and nothing of backslash escapes."""
    i, n, pending = 0, len(text), False
    while i < n:
        if text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                return False
            i = j + 2
        elif text[i] in "'\"":
            j = i + 1
            while True:
                j = text.find(text[i], j)
                if j < 0:
                    return False
                if text.startswith(text[i], j + 1):
                    j += 2
                else:
                    break
            i, pending = j + 1, True
        else:
            pending = False if text[i] == ";" else (pending or not text[i].isspace())
            i += 1
    return not pending


def test_every_query_file_is_cut_between_its_setup_and_its_query():
    assert _between_statements("SELECT 'a;b';\n-- it's\n") and not _between_statements("SELECT 'a;\n")
    raw_call = re.compile(r"ai_(filter|classify|complete|score|agg|embed|image)\s*\(|ai_join|semantic\w*\s*\(|\bs'", re.I)
    seen = 0
    for folder, call in QUERY_FILES:
        files = sorted(glob.glob(os.path.join(HERE, folder, "*.sql")))
        assert len(files) in (10, 30), folder
        for path in files:
            with open(path, encoding="utf-8", newline="") as f:
                sql = f.read()
            setup, query = timing.split_setup(sql, call)
            assert setup + query == sql, path
            assert timing.split_setup(sql) == (setup, query), path  # the same cut with any system's call
            before, after = timing.statements(setup), timing.statements(query)
            assert not any(timing.ANY_CALL.search(code) for _, code in before), path
            # the same without this file's own reading of the text: no call in the setup's lines that are not comments
            lines = [line for line in setup.split("\n") if not line.lstrip().startswith("--")]
            assert not raw_call.search("\n".join(lines)), path
            assert query.strip() and call.search(after[0][1]), path
            # every one of these files has ONE query statement; a file with more would be timed over all of them
            assert len(after) == 1, (path, len(after))
            assert after[-1][1].endswith(";") and sql.endswith("\n"), path  # `.timer off` gets a line of its own
            # the shell is between two statements where the timer goes on and where it goes off
            assert _between_statements(setup) and _between_statements(sql), path
            script = timing.timed(setup, query)
            assert script == setup + ".timer on\n" + query + ".timer off\n", path
            seen += 1
    assert seen == 140


# ---- the shell runners ----

FAKE_SHELL = """#!/usr/bin/env python3
# stands in for a DuckDB shell: keeps the script it is given, writes a row to each .once file, prints what it is told
import json, os, re, sys
script = sys.stdin.buffer.read().decode("utf-8")  # as sent: no line end is translated
with open(os.environ["FAKE_SCRIPTS"], "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "script": script}) + "\\n")
for n, path in enumerate(re.findall(r"^\\.once (.+)$", script, re.M)):
    with open(path, "w") as f:
        json.dump([json.loads(os.environ["FAKE_ROW"])] if n == 0 else [{"llm_calls": 3, "cost_usd": 0.5}], f)
sys.stdout.write(os.environ.get("FAKE_STDOUT", ""))
"""


def _scripts(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def _suite(tmp, suite, files, folders=()):
    """A scratch aisql-bench/<suite> holding `files` of the suite, `folders` of it and the shared modules."""
    root = os.path.join(tmp, "aisql-bench", suite)
    os.makedirs(root)
    for f in ("timing.py", "sema_common.py", "swanbench_meter.py", "palimpzest_common.py", "runner_common.py"):
        shutil.copy(os.path.join(HERE, f), os.path.dirname(root))
    for f in files:
        shutil.copy(os.path.join(HERE, suite, f), root)
    for f in folders:
        shutil.copytree(os.path.join(HERE, suite, f), os.path.join(root, f))
    return root


def test_no_shell_reads_the_users_startup_file():
    """~/.duckdbrc is the user's: a shell that reads it can get another setting than the run records, and one that
    finds `.timer on` there times the setup statements too, which `shell_seconds` would add to the query's
    latency. Every shell a runner starts leaves the file out."""
    assert timing.NO_RC == ("-init", os.devnull)
    assert timing.shell_seconds(TIMER.replace("2.791", "0.250") + TIMER) == 0.25 + 2.791  # every timer line counts
    started = 0
    for path in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*", "*.py"))):
        if os.path.basename(path).startswith("test_"):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for launch in re.findall(r"subprocess\.run\(\[((?:binary or )?BIN\b[^\]]*)\]", text):
            started += 1
            assert re.match(r'(binary or )?BIN, (\*(timing\.)?NO_RC|"-init", os\.devnull)', launch), (path, launch)
    assert started == 11, started   # SWAN's eight (setup and query), PLOP's two, Sema's one


def test_a_sembench_swan_query_is_timed_by_the_shell():
    extra = os.environ.get("SWAN_EXTRA_SET")
    os.environ["SWAN_EXTRA_SET"] = "SET threads=2;"
    try:
        for suite, runner, query, row in (("MOVIE", "swan_movie.py", "q1", {"reviewId": "r1"}),
                                          ("ECOMM", "swan_ecomm.py", "q1", {"id": 1}),
                                          ("MMQA", "swan_mmqa.py", "q3a", {"title": "t"})):
            for stdout, timed in ((TIMER, True), ("", False)):
                with tempfile.TemporaryDirectory() as tmp:
                    seen = os.path.join(tmp, "scripts")
                    mod = load(os.path.join(HERE, suite, runner), runner[:-3] + "_timed")
                    mod.BIN = write(os.path.join(tmp, "duckdb"), FAKE_SHELL, 0o755)
                    mod.ENV = clean_env(FAKE_SCRIPTS=seen, FAKE_ROW=json.dumps(row), FAKE_STDOUT=stdout)
                    # the runner's own output files are fixed paths under /tmp: this check keeps its files to itself
                    if suite == "MMQA":
                        mod.OUTF, mod.USEF = os.path.join(tmp, "out.json"), os.path.join(tmp, "usage.json")
                        rows, usage, err, seconds = mod.run_sql(mod.QUERIES[query][0])
                        assert rows == [row] and usage["llm_calls"] == 3, (rows, usage, err)
                        assert seconds == (2.791 if timed else None), seconds
                    else:
                        mod.outf = lambda name: os.path.join(tmp, name + "_out.json")
                        mod.usef = lambda name: os.path.join(tmp, name + "_usage.json")
                        rec, _, _ = mod.run_one(query, "now")
                        assert rec["error"] is None and rec["n_out"] == 1 and rec["llm_calls"] == 3, rec
                        # the timer's seconds when the shell printed them, else the shell's wall time (well under them)
                        assert (rec["latency_s"] == 2.8) if timed else (rec["latency_s"] < 2.8), (suite, rec)
                    script = _scripts(seen)[0]["script"]
                    assert _scripts(seen)[0]["argv"][:2] == ["-init", os.devnull], _scripts(seen)[0]["argv"]  # no ~/.duckdbrc
                    # settings, then the timer, the query's own output file and the query, then the usage statement
                    shape = (r"\.bail on\nSET threads=2;\n\.mode json\n\.timer on\n\.once \S+\n(?s:.+?;)\n\.timer off\n"
                             r"\.once \S+\nSELECT [^\n]+ FROM ai_usage\(\);\n")
                    assert re.fullmatch(shape, script), script
                    timed_part = script.split(".timer on\n")[1].split(".timer off\n")[0]
                    assert "ai_usage" not in timed_part and timing.SWAN_CALL.search(timed_part), timed_part
    finally:
        os.environ.pop("SWAN_EXTRA_SET") if extra is None else os.environ.__setitem__("SWAN_EXTRA_SET", extra)


def test_a_plop_query_is_timed_by_the_shell_and_its_rows_are_the_shells():
    with tempfile.TemporaryDirectory() as tmp:
        root = _suite(tmp, "MOVIE", ["plop_movie.py", "movie_common.py"], ["plop_queries", "gold"])
        shell, seen = write(os.path.join(tmp, "plop"), FAKE_SHELL, 0o755), os.path.join(tmp, "scripts")
        with open(os.path.join(root, "plop_queries", "q1.sql"), encoding="utf-8", newline="") as f:
            text = f.read().replace("clearly positive. ", "clearly positive.\r\n caf\u00e9 ")  # a prompt of two lines
        with open(os.path.join(root, "plop_queries", "q1.sql"), "w", encoding="utf-8", newline="") as f:
            f.write(text)
        p = subprocess.run([sys.executable, "plop_movie.py", "q1"], cwd=root, capture_output=True, text=True,
                           env=clean_env(PLOP_BIN=shell, FAKE_SCRIPTS=seen, FAKE_STDOUT="reviewId\nr1\nr2\n" + TIMER))
        assert p.returncode == 0, p.stderr
        call = _scripts(seen)[0]
        assert call["argv"] == ["-init", os.devnull, "-csv"] and "clearly positive.\r\n caf\u00e9 " in text  # no ~/.duckdbrc
        # the file's text reaches the shell as it is, to the byte: no line end of a prompt is rewritten
        assert call["script"].replace(".timer on\n", "").replace(".timer off\n", "") == text
        timed_part = call["script"].split(".timer on\n")[1].split(".timer off\n")[0]
        assert timed_part.lstrip().startswith("SELECT reviewId FROM reviews WHERE semantic("), timed_part
        assert "CREATE TABLE" not in timed_part
        with open(os.path.join(root, "plop_movie_results.json")) as f:
            rec = json.load(f)["per_query"]["q1"]
        with open(os.path.join(root, "plop_movie_raw.json")) as f:
            assert json.load(f)["q1"]["predicted"] == [["r1"], ["r2"]]  # the timer line is no third row
        assert rec["latency_s"] == 2.8 and rec["n_out"] == 2 and rec["error"] is None, rec


def test_a_run_under_another_configuration_adds_nothing_to_a_results_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = _suite(tmp, "MOVIE", ["plop_movie.py", "movie_common.py"], ["plop_queries", "gold"])
        shell, seen = write(os.path.join(tmp, "plop"), FAKE_SHELL, 0o755), os.path.join(tmp, "scripts")
        env = clean_env(PLOP_BIN=shell, FAKE_SCRIPTS=seen, FAKE_STDOUT="reviewId\nr1\n" + TIMER)

        def run(query, **other):
            return subprocess.run([sys.executable, "plop_movie.py", query], cwd=root, capture_output=True, text=True,
                                  env={**env, **other})

        def state():
            with open(os.path.join(root, "plop_movie_results.json")) as f:
                return f.read(), len(_scripts(seen))

        p = run("q1")
        assert p.returncode == 0, p.stderr
        before = state()
        assert json.loads(before[0])["model"] == "gpt-5.6-luna" and before[1] == 1
        # one more query with other settings, or under a model the file was not written with: nothing is run and
        # the file stays as it is, so its header never names a configuration its queries were not run under
        p = run("q2", AI_MAX_CONCURRENCY="4")
        assert p.returncode != 0 and "another configuration" in p.stderr and "its concurrency is 20" in p.stderr, p.stderr
        assert state() == before
        p = run("q2", PLOP_MODE="none")
        assert p.returncode != 0 and "its mode is costmodel" in p.stderr, p.stderr
        assert state() == before
        p = run("q2", AI_MODEL="some-other-model")            # and a model with no listed price is not priced
        assert p.returncode != 0 and "no token price is listed for the model some-other-model" in p.stderr, p.stderr
        assert state() == before
        p = run("q2")                                         # the configuration that wrote the file adds its query
        assert p.returncode == 0, p.stderr
        after = json.loads(state()[0])
        assert sorted(after["per_query"]) == ["q1", "q2"] and after["mode"] == "costmodel" and after["concurrency"] == "20"


def test_a_sema_query_is_timed_by_the_shell():
    with tempfile.TemporaryDirectory() as tmp:
        S = load(os.path.join(HERE, "sema_common.py"), "sema_common_timed")
        seen = os.path.join(tmp, "scripts")
        S.BIN = write(os.path.join(tmp, "sema"), FAKE_SHELL, 0o755)
        S.ENV = clean_env(FAKE_SCRIPTS=seen, FAKE_STDOUT="n\n5\n" + TIMER)
        path = os.path.join(HERE, "AGENTBENCH", "sema_queries", "Q16.sql")
        script = S.query_script("http://127.0.0.1:1", path)
        p, seconds = S.run_query(script, "-csv", cwd=tmp)
        assert seconds == 2.791 and p.stdout == "n\n5\n" and _scripts(seen)[0]["script"] == script
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        assert script.replace(".timer on\n", "").replace(".timer off\n", "") == S.session("http://127.0.0.1:1") + text
        odd = write(os.path.join(tmp, "odd.sql"), "")  # a prompt of two lines keeps its line end, to the byte
        with open(odd, "w", encoding="utf-8", newline="") as f:
            f.write("SELECT 1 WHERE s'caf\u00e9\r\n{x}';\n")
        sent = S.query_script("http://127.0.0.1:1", odd)
        assert sent.endswith(".timer on\nSELECT 1 WHERE s'caf\u00e9\r\n{x}';\n.timer off\n"), sent
        S.ENV = clean_env(FAKE_SCRIPTS=seen, FAKE_STDOUT="")
        S.run_query(sent, "-csv", cwd=tmp)
        assert "s'caf\u00e9\r\n{x}'" in _scripts(seen)[-1]["script"]
        before, timed_part = script.split(".timer on\n")
        assert before.rstrip().endswith("LIMIT 100;") and "ATTACH" in before
        assert not any(timing.SEMA_CALL.search(code) for _, code in timing.statements(before))
        assert timed_part.lstrip().startswith("WITH") and timed_part.endswith(";\n.timer off\n")
        # no timer line (the shell stopped before the query finished): the wall time of the shell
        S.ENV = clean_env(FAKE_SCRIPTS=seen, FAKE_STDOUT="")
        p, seconds = S.run_query(script, "-csv", cwd=tmp)
        assert 0 < seconds < 2.791 and p.stdout == ""


# ---- tables in memory before the clock starts ----

def test_a_file_is_read_once_and_every_caller_gets_its_own_frame():
    if pandas is None:
        return skipped("needs pandas")
    with tempfile.TemporaryDirectory() as tmp:
        write(os.path.join(tmp, "t.csv"), 'a,b\n1,"x,y"\n2,z\n')
        write(os.path.join(tmp, "u.csv"), "a\n1\n")
        reads = []

        class Readers:  # stands in for the pandas module: the real readers, counted
            @staticmethod
            def read_csv(path, *args, **kwargs):
                reads.append(os.path.basename(path) if isinstance(path, str) else "an open file")
                return pandas.read_csv(path, *args, **kwargs)

            @staticmethod
            def read_parquet(path, *args, **kwargs):
                reads.append(os.path.basename(path))
                return pandas.read_parquet(path, *args, **kwargs)

        timing.keep_frames(Readers)
        timing.keep_frames(Readers)  # a second call changes nothing
        program = "def run(d):\n    return pd.read_csv(os.path.join(d, 't.csv'))  # and 'missing.csv', \"u.csv\"\n"
        timing.read_named(Readers, program, tmp)
        assert reads == ["t.csv", "u.csv"]  # the files the program names that are there, before it runs
        first = Readers.read_csv(os.path.join(tmp, "t.csv"))
        first["c"] = 1  # what a program does to its frame stays its own
        again = Readers.read_csv(os.path.join(tmp, "t.csv"), sep=",", quotechar='"')  # the defaults, spelled out
        assert reads == ["t.csv", "u.csv"] and again.equals(pandas.read_csv(os.path.join(tmp, "t.csv")))
        assert list(again.dtypes) == list(pandas.read_csv(os.path.join(tmp, "t.csv")).dtypes)
        other = Readers.read_csv(os.path.join(tmp, "t.csv"), sep=";")  # another reading of the file is another frame
        assert reads == ["t.csv", "u.csv", "t.csv"] and list(other.columns) == ["a,b"]
        with open(os.path.join(tmp, "t.csv")) as f:  # an open file is passed on to the reader, and nothing is kept
            assert Readers.read_csv(f).equals(again) and reads[-1] == "an open file"
    program = 'a = load("part")\nb = load( \'orders\' )\nc = load("part")\nd = reload("x")'
    assert timing.loaded_tables(program) == ["part", "orders"]


FAKE_PANDAS = """# stands in for pandas in Palimpzest's interpreter: a frame is a list of rows, every read is written down
import os
def _note(what):
    with open(os.environ["FAKE_EVENTS"], "a") as f:
        f.write(what + "\\n")
class DataFrame:
    def __init__(self, columns=("id",), rows=((7,),)):
        self.columns, self.rows = list(columns), [tuple(r) for r in rows]
    def copy(self):
        return DataFrame(self.columns, self.rows)
    def itertuples(self, index=False, name=None):
        return iter(self.rows)
    def __len__(self):
        return len(self.rows)
    def to_csv(self, path, index=False):
        with open(path, "w") as f:
            f.write(",".join(self.columns) + "\\n" + "".join(",".join(map(str, r)) + "\\n" for r in self.rows))
def read_csv(path, **kwargs):
    _note("read " + os.path.basename(path))
    return DataFrame()
read_parquet = read_csv
"""
FAKE_PALIMPZEST = {
    "__init__.py": ("class MaxQuality: pass\nclass MinCost: pass\n"
                    "class QueryProcessorConfig:\n    def __init__(self, **kw): pass\n"),
    "constants.py": "class Model:\n    def __init__(self, name, api_base=None): pass\n",
    "prompts/__init__.py": "",
    "prompts/prompt_factory.py": ("class PromptFactory:\n"
                                  "    BASE_SYSTEM_PROMPT_MAP = {'filter': 'Answer TRUE or FALSE.\\n\\n"
                                  "An example is shown below:\\n---\\nANSWER: TRUE\\n---\\n'}\n"),
}
PZ_PROGRAM = """import os
import pandas as pd
class Stats:
    def __init__(self):
        self.total_execution_time, self.total_cost = 1.25, 0.0
def run(cfg, data_dir):
    with open(os.environ["FAKE_EVENTS"], "a") as f:
        f.write("program\\n")
    frame = pd.read_csv(os.path.join(data_dir, "styles.csv"), sep=",", quotechar='"')
    return {"results": frame, "execution_stats": Stats()}
"""
HYBRID_PROGRAM = """import os
def run(load, lm):
    with open(os.environ["FAKE_EVENTS"], "a") as f:
        f.write("program\\n")
    return load("decades").copy()
"""


def _fakes(tmp, **packages):
    for name, files in packages.items():
        for f, text in (files.items() if isinstance(files, dict) else {"__init__.py": files}.items()):
            write(os.path.join(tmp, "fake", name, f), text)
    return os.path.join(tmp, "fake")


def test_a_palimpzest_program_finds_its_tables_in_memory():
    with tempfile.TemporaryDirectory() as tmp:
        fakes, events = _fakes(tmp, pandas=FAKE_PANDAS, palimpzest=FAKE_PALIMPZEST), os.path.join(tmp, "events")
        write(os.path.join(tmp, "data", "styles.csv"), "id\n7\n")
        write(os.path.join(tmp, "data", "book_review", "decades.csv"), "id\n7\n")
        env = clean_env(PYTHONPATH=fakes, FAKE_EVENTS=events)
        program = write(os.path.join(tmp, "q.py"), PZ_PROGRAM)
        p = subprocess.run([sys.executable, os.path.join(HERE, "palimpzest_exec.py"), program, "run", os.path.join(tmp, "data"),
                            "m", "http://127.0.0.1:9", "20"], capture_output=True, text=True, env=env, cwd=tmp)
        assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        assert out["rows"] == [[7]] and out["columns"] == ["id"] and out["stats"]["total_execution_time"] == 1.25, out
        assert 0 <= out["seconds"] < 1.25  # the program's wall time, not the time Palimpzest counts
        with open(events) as f:  # the file was read once, before the program started; its own read was served
            assert f.read().split("\n")[:-1] == ["read styles.csv", "program"]
        os.remove(events)
        program = write(os.path.join(tmp, "Q1.py"), HYBRID_PROGRAM)
        p = subprocess.run([sys.executable, os.path.join(HERE, "palimpzest_hybrid_exec.py"), program, os.path.join(tmp, "data"),
                            os.path.join(tmp, "out.csv"), "m", "http://127.0.0.1:9", "20"], capture_output=True, text=True, env=env, cwd=tmp)
        assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        assert out["rows"] == 1 and out["seconds"] >= 0 and open(os.path.join(tmp, "out.csv")).read() == "id\n7\n", out
        with open(events) as f:
            assert f.read().split("\n")[:-1] == ["read decades.csv", "program"]


def test_a_failed_palimpzest_query_is_given_the_wall_time_of_its_subprocess():
    P = load(os.path.join(HERE, "palimpzest_common.py"), "palimpzest_common_timed")
    P.PROXY = "http://127.0.0.1:9"  # no counter to read: nothing listens there
    with tempfile.TemporaryDirectory() as tmp:
        ok = '{"columns": ["id"], "rows": [[7]], "stats": {"total_execution_time": 1.25}, "seconds": 2.5}'
        for body, check in (("import time, sys\ntime.sleep(0.3)\nsys.exit(3)\n", lambda r: r["error"] and r["seconds"] >= 0.3),
                            ("import time\ntime.sleep(0.3)\n", lambda r: r["error"] and r["seconds"] >= 0.3),  # no output
                            (f"print('{ok}')\n", lambda r: r["error"] is None and r["seconds"] == 2.5 and r["rows"] == [[7]])):
            P.python = lambda body=body: write(os.path.join(tmp, "python"), "#!/usr/bin/env python3\n" + body, 0o755)
            res = P.run_query("module.py", "run", tmp)
            assert check(res), res
        P.python = lambda: write(os.path.join(tmp, "python"), "#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n", 0o755)
        res = P.run_query("module.py", "run", tmp, timeout=1)
        assert res["error"] == "timeout after 1 s" and 1 <= res["seconds"] < 5, res


FAKE_LOTUS = {
    "__init__.py": ("import os\nimport time\nimport pandas as pd\n"
                    "def _note(what):\n    with open(os.environ['FAKE_EVENTS'], 'a') as f:\n        f.write(what + '\\n')\n"
                    "def _counted(read):\n    def reader(path, *a, **k):\n        _note('read ' + os.path.basename(str(path)))\n"
                    "        if os.path.basename(str(path)) == os.environ.get('FAKE_SLOW_FILE'):\n            time.sleep(1.5)\n"
                    "        return read(path, *a, **k)\n    return reader\n"
                    "pd.read_csv, pd.read_parquet = _counted(pd.read_csv), _counted(pd.read_parquet)\n"
                    "def _sem(self, *a, **k):\n    _note('model')\n    return self\n"
                    "pd.DataFrame.sem_filter = _sem\n"
                    "class settings:\n    @staticmethod\n    def configure(**kw): pass\n"),
    "models.py": ("class _Usage:\n    total_tokens, total_cost = 10, 0.5\n"
                  "class _Stats:\n    physical_usage, cache_hits, operator_cache_hits = _Usage(), 0, 0\n"
                  "class LM:\n    stats = _Stats()\n    def __init__(self, **kw): pass\n"
                  "    def reset_stats(self): pass\n    def reset_cache(self, n): pass\n"),
    "dtype_extensions.py": "class ImageArray(list):\n    pass\n",
}


def _events(path):
    with open(path) as f:
        return f.read().split("\n")[:-1]


def test_a_lotus_query_finds_its_tables_in_memory():
    if pandas is None:
        return skipped("needs pandas")
    with tempfile.TemporaryDirectory() as tmp:
        fakes, events = _fakes(tmp, lotus=FAKE_LOTUS), os.path.join(tmp, "events")
        env = clean_env(PYTHONPATH=fakes, FAKE_EVENTS=events, LOTUS_TAG="t")

        def run(root, runner, *queries, slow):
            """What happened in a run whose read of the file `slow` takes 1.5 s: no query's latency holds it."""
            if os.path.exists(events):
                os.remove(events)
            p = subprocess.run([sys.executable, runner, *queries], cwd=root, capture_output=True, text=True,
                               env={**env, "FAKE_SLOW_FILE": slow})
            assert p.returncode == 0, p.stderr
            results = glob.glob(os.path.join(root, "lotus_*_results.json")) + glob.glob(os.path.join(root, "results", "*_results.json"))
            with open(results[0]) as f:
                recs = json.load(f)["per_query"]
            assert all(recs[q]["error"] is None and recs[q]["latency_s"] <= 1.0 for q in queries), recs
            return _events(events)

        # MOVIE: one table, read before the first query's clock and never again
        root = _suite(tmp, "MOVIE", ["lotus_movie.py", "movie_common.py"], ["gold"])
        write(os.path.join(root, "data", "sf_2000", "Reviews.csv"), "id,reviewId,reviewText\ntaken_3,r1,fine\ntaken_3,r2,bad\n")
        assert run(root, "lotus_movie.py", "q2", "q3", slow="Reviews.csv") == ["read Reviews.csv", "model", "model"]
        with open(os.path.join(root, "lotus_movie_results.json")) as f:
            recs = json.load(f)["per_query"]
        assert recs["q2"]["n_out"] == 2 and recs["q3"]["value"] == 2.0, recs

        # MMQA: the suite's tables, read before the first clock; the ground truth is what it was
        shutil.rmtree(os.path.join(tmp, "aisql-bench"))
        root = _suite(tmp, "MMQA", ["lotus_mmqa.py"], ["ground_truth"])
        with open(os.path.join(root, "lotus_mmqa.py")) as f:
            tables = re.findall(r'"(\w+)"', re.search(r"^TABLES = \(([^)]*)\)", f.read(), re.M).group(1))
        for t in tables:
            write(os.path.join(root, "files", "mmqa", "data", "sf_200", t + ".csv"), "title,text\nA,a\nB,b\n")
        got = run(root, "lotus_mmqa.py", "q3a", "q3f", slow="lizzy_caplan_text_data.csv")
        assert len(tables) == 6 and sorted(got[:6]) == sorted(f"read {t}.csv" for t in tables) and got[6:] == ["model", "model"], got
        with open(os.path.join(root, "lotus_mmqa_raw.json")) as f:
            raw = json.load(f)
        with open(os.path.join(HERE, "MMQA", "ground_truth", "q3a.json")) as f:
            assert raw["q3a"]["predicted"] == ["A", "B"] and raw["q3a"]["gold"] == json.load(f)["ground_truth"]

        # ECOMM: the script reads its file itself; it is read once, before its clock, and the script's read is served
        shutil.rmtree(os.path.join(tmp, "aisql-bench"))
        root = _suite(tmp, "ECOMM", ["lotus_ecomm.py", "ecomm_common.py"], ["ground_truth"])
        write(os.path.join(root, "data", "sf_500", "styles.csv"), "id\n1\n2\n")
        write(os.path.join(root, "lotus_queries", "q1.py"),
              "import os\nimport pandas as pd\ndef run(data_dir):\n"
              "    with open(os.environ['FAKE_EVENTS'], 'a') as f:\n        f.write('program\\n')\n"
              "    frame = pd.read_csv(os.path.join(data_dir, 'styles.csv'))\n"
              "    assert 'seen' not in frame.columns  # what an earlier run did to its frame\n    frame['seen'] = 1\n"
              "    return frame.sem_filter('x {id}')['id']\n")
        assert run(root, "lotus_ecomm.py", "q1", "q1", slow="styles.csv") == ["read styles.csv", "program", "model", "program", "model"]
        with open(os.path.join(root, "lotus_ecomm_raw.json")) as f:
            raw = json.load(f)
        with open(os.path.join(HERE, "ECOMM", "ground_truth", "q1.json")) as f:
            assert raw["q1"]["predicted"] == ["1", "2"] and raw["q1"]["gold"] == json.load(f)["ground_truth"][:3000]

        # the hybrid bench: the tables a program loads, read before its clock
        shutil.rmtree(os.path.join(tmp, "aisql-bench"))
        root = _suite(tmp, "AGENTBENCH", ["lotus_agentbench.py"])
        write(os.path.join(root, "dataset", "book_review", "decades.csv"), "decade\n1990\n")
        write(os.path.join(root, "lotus_queries", "Q1.py"),
              "import os\ndef run(load, lm):\n"
              "    with open(os.environ['FAKE_EVENTS'], 'a') as f:\n        f.write('program\\n')\n"
              "    return load(\"decades\").sem_filter('x {decade}')\n")
        assert run(root, "lotus_agentbench.py", "Q1", slow="decades.csv") == ["read decades.csv", "program", "model"]
        with open(os.path.join(root, "results", "t_agentbench_results.json")) as f:
            assert json.load(f)["per_query"]["Q1"]["rows"] == 1


# ---- the real shells ----

def _shells():
    here = lambda *p: os.path.abspath(os.path.join(HERE, *p))  # noqa: E731
    swan = os.environ.get("DUCKDB_BIN") or next((b for b in (here("..", "build", "release", "duckdb"),
                                                             here("..", "build", "reldebug", "duckdb")) if os.path.exists(b)), "")
    return (("SWAN-AISQL", swan), ("PLOP", os.environ.get("PLOP_BIN") or here("..", "..", "Morrila", "build", "release", "duckdb")),
            ("Sema", os.environ.get("SEMA_BIN") or here("..", "..", "Sema", "build", "release", "duckdb")))


def test_the_shells_print_one_timer_line_for_the_timed_statement():
    env = {**os.environ, "DUCKDB_AGENT_MODE": "0"}
    setup, query = "CREATE TABLE t AS SELECT range AS i FROM range(100000);\n", "SELECT count(*) AS n, 'a;b' AS s\nFROM t;\n"
    for name, shell in _shells():
        if not os.path.isfile(shell):
            skipped(f"no {name} shell at {shell or 'build/release/duckdb'}")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda script, *args: subprocess.run([shell, "-init", os.devnull, *args], input=script, text=True,  # noqa: E731
                                                       capture_output=True, env=env, cwd=tmp)
            # rows on stdout, as the PLOP and Sema runners and SWAN's hybrid-bench runner read them
            for args, head in ((["-csv"], ""), ([], ".mode csv\n.headers on\n")):
                p = run(head + timing.timed(setup, query) + ".print ===USAGE===\nSELECT 42 AS x;\n", *args)
                assert p.returncode == 0 and p.stdout.count("Run Time (s): real ") == 1, (name, p.stdout, p.stderr)
                assert timing.shell_seconds(p.stdout) is not None and timing.shell_seconds(p.stdout) >= 0
                rows, usage = timing.without_timer(p.stdout).split("===USAGE===")
                assert list(csv.reader(io.StringIO(rows))) == [["n", "s"], ["100000", "a;b"]], (name, p.stdout)
                assert list(csv.reader(io.StringIO(usage.strip()))) == [["x"], ["42"]], (name, p.stdout)
            if name == "SWAN-AISQL":  # rows in a file, as its SemBench runners read them: the timer goes on before .once
                out, use = os.path.join(tmp, "out.json"), os.path.join(tmp, "use.json")
                p = run(f".bail on\n\n.mode json\n{setup}.timer on\n.once {out}\n{query}.timer off\n.once {use}\nSELECT 42 AS x;\n")
                assert p.returncode == 0 and p.stdout.count("Run Time (s): real ") == 1, (name, p.stdout, p.stderr)
                assert timing.shell_seconds(p.stdout) is not None and timing.without_timer(p.stdout).strip() == "", (name, p.stdout)
                with open(out) as f, open(use) as g:
                    assert json.load(f) == [{"n": 100000, "s": "a;b"}] and json.load(g) == [{"x": 42}], name
            # a query that fails is still timed; a failure before it leaves no timer line (the runner's wall time then)
            p = run(".bail on\n" + timing.timed(setup, "SELECT * FROM no_such_table;\n"))
            assert p.returncode != 0 and timing.shell_seconds(p.stdout) is not None, (name, p.stdout)
            p = run(".bail on\n" + timing.timed("SELECT * FROM no_such_table;\n", query))
            assert p.returncode != 0 and timing.shell_seconds(p.stdout) is None, (name, p.stdout)


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
