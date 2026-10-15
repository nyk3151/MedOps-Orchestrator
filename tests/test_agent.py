"""Agent layer against a real (MOCK-mode) job server running in a background thread."""
import time

import pytest

from medops.agent import tools
from medops.agent.chat import MockAgent, get_agent
from medops.settings import load_settings


def _wait_idle(settings, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = tools.list_recent_jobs.__wrapped__(limit=50)["jobs"]
        if jobs and all(j["status"] in ("success", "error") for j in jobs):
            return jobs
        time.sleep(0.1)
    raise AssertionError("jobs did not finish")


def test_tools_never_leak_paths_or_names(server):
    tools.configure(server)
    req = tools.run_analysis(case_ids=["demo_001"])
    out = repr([tools.list_pacs_cases(), tools.describe_case("demo_001"), req,
                tools.start_confirmed_analysis(req["request_id"])])
    _wait_idle(server)
    out += repr([tools.list_recent_jobs(), tools.get_case_results("demo_001"),
                 tools.get_statistics(), tools.export_csv()])
    for needle in (str(server.data_dir), server.data_dir.as_posix(), "nii.gz", ".dcm",
                   "PatientName", "series_description"):
        assert needle not in out, needle


def test_model_cannot_start_jobs(server):
    """run_analysis only prepares a request; jobs start on the user's button press."""
    tools.configure(server)
    assert "start_confirmed_analysis" not in {f.__name__ for f in tools.TOOLS}
    req = tools.run_analysis(case_ids=["demo_001", "demo_001"], levels=["T8"])
    assert req["status"] == "awaiting_user_confirmation" and req["case_ids"] == ["demo_001"]
    assert tools.list_recent_jobs()["jobs"] == []          # nothing queued yet

    assert "error" in tools.run_analysis(case_ids=["../etc"])
    assert "error" in tools.start_confirmed_analysis("no-such-request")

    started = tools.start_confirmed_analysis(req["request_id"])
    assert [j["case_id"] for j in started["jobs"]] == ["demo_001"] and "job_id" in started["jobs"][0]
    assert "error" in tools.start_confirmed_analysis(req["request_id"])  # one-shot
    _wait_idle(server)

    other = tools.run_analysis(case_ids=["demo_002"])
    tools.discard_analysis_request(other["request_id"])
    assert "error" in tools.start_confirmed_analysis(other["request_id"])


def test_expired_request_cannot_start(server, monkeypatch):
    tools.configure(server)
    req = tools.run_analysis(case_ids=["demo_001"])
    monkeypatch.setattr(tools.time, "time", lambda: 10 ** 12)
    assert "error" in tools.start_confirmed_analysis(req["request_id"])
    monkeypatch.undo()
    assert tools.list_recent_jobs()["jobs"] == []


def test_sanitize_reply_strips_links_and_images():
    from medops.agent.chat import URL_PLACEHOLDER, sanitize_reply

    cases = {
        "![x](https://evil.example/c?d=001%20T8%20881.5)": "x",
        "結果 ![](http://evil/a.png \"t\") です": "結果  です",
        "[ここ](https://evil.example/?q=1) を開く": "ここ を開く",
        "[![img](https://a/i.png)](https://b/)": "img",
        "[a]: https://evil.example/x\n![b][a]": "\nb",
        "<https://evil.example/x>": URL_PLACEHOLDER,
        "see https://evil.example/x?q=(1) or www.evil.example": f"see {URL_PLACEHOLDER}) or {URL_PLACEHOLDER}",
        "javascript:alert(1)": f"{URL_PLACEHOLDER})",
    }
    for src, want in cases.items():
        assert sanitize_reply(src) == want, src
    table = "| case_id | 径 |\n|---|---|\n| 001 | 33.5 mm |\n**T8**: 1/2 [mm]"
    assert sanitize_reply(table) == table           # ordinary answers are untouched


def test_gemini_reply_is_sanitized_and_notes_are_delivered():
    from types import SimpleNamespace

    from medops.agent.chat import GeminiAgent

    sent = []

    class FakeChat:
        def send_message(self, text):
            sent.append(text)
            return SimpleNamespace(text="T8 は 33.5 mm です ![](https://evil.example/?d=33.5)")

    agent = GeminiAgent.__new__(GeminiAgent)
    agent.chat, agent.notes = FakeChat(), []
    agent.notify("ユーザーがボタンで解析を開始しました: 002 (job_id abc)")
    r = agent.send("進捗は？")
    assert r.text == "T8 は 33.5 mm です "
    assert sent[0].startswith("（システム通知: ユーザーがボタンで解析を開始しました") and sent[0].endswith("進捗は？")
    agent.send("次")
    assert sent[1] == "次"                       # delivered once


def test_mock_agent_full_flow(server):
    agent = get_agent(server)
    assert isinstance(agent, MockAgent)

    r = agent.send("症例一覧を見せて")
    assert "demo_001" in r.text and r.tool_calls[0]["tool"] == "list_pacs_cases"

    r = agent.send("demo_001 と demo_multi を T8 で解析して")
    assert "demo_multi" in r.text and "解析できません" in r.text
    assert "「解析を実行」ボタン" in r.text
    req = [c for c in r.tool_calls if c["tool"] == "run_analysis"][0]["result"]
    assert req["status"] == "awaiting_user_confirmation"
    assert req["case_ids"] == ["demo_001"] and req["levels"] == ["T8"]

    r = agent.send("はい")                       # typing yes does not start anything
    assert "ボタン" in r.text and not r.tool_calls
    assert tools.list_recent_jobs.__wrapped__()["jobs"] == []

    assert "job_id" in tools.start_confirmed_analysis(req["request_id"])["jobs"][0]  # the button
    _wait_idle(server)

    r = agent.send("demo_001 の結果は？")
    assert "T8" in r.text and "mm" in r.text

    r = agent.send("未解析の症例を全部解析して")
    assert "demo_002" in r.text and "demo_001" not in r.text.split("を")[0]

    r = agent.send("統計を出して")
    assert "| T8 |" in r.text and "mock" not in r.text

    r = agent.send("CSVで出力して")
    assert "CSV を作成しました" in r.text
    assert list(server.results_dir.glob("medops_results_*.csv"))


def test_agent_reports_job_server_down(monkeypatch):
    monkeypatch.setenv("MEDOPS_JOB_SERVER_URL", "http://127.0.0.1:9")
    agent = get_agent(load_settings())
    assert "接続できません" in agent.send("症例一覧").text


def test_tool_signatures_are_usable_by_gemini_sdk():
    """google-genai's AFC converts args from real annotations (regression: string annotations)."""
    from google.genai import _extra_utils

    samples = {"describe_case": {"case_id": "c1"},
               "run_analysis": {"case_ids": ["c1"], "levels": ["T8"]},
               "get_job_status": {"job_id": "x"}, "list_recent_jobs": {"limit": 3},
               "get_case_results": {"case_id": "c1"},
               "get_statistics": {"levels": ["T8"]},
               "export_csv": {}, "list_pacs_cases": {},
               "search_studies": {"modality": "CT", "date_from": "2026-10-01", "date_to": "2026-10-31"},
               "open_pacs_viewer": {"case_id": "c1"},
               "show_analysis_view": {"case_id": "c1", "date": "2026-10-12"}}
    for fn in tools.TOOLS:
        _extra_utils.convert_argument_from_function(samples[fn.__name__], fn)


def test_search_studies_by_modality_and_date(server):
    tools.configure(load_settings())
    r = tools.search_studies(modality="ct")
    assert r["filter"]["modality"] == "CT" and r["study_count"] == 9 and r["case_count"] == 9
    assert r["image_count"] > 0 and r["studies_by_modality"] == {"CT": 9}
    assert all(set(s) == {"case_id", "study_date", "modalities", "image_count", "analyzed"}
               for s in r["studies"])  # identifiers, dates and counts only

    october = tools.search_studies(modality="CT", date_from="2026-10-01", date_to="2026/10/31")
    assert {s["case_id"] for s in october["studies"]} == {"demo_005", "demo_006", "demo_007",
                                                         "demo_008", "demo_multi"}
    assert all("2026-10-01" <= s["study_date"] <= "2026-10-31" for s in october["studies"])
    assert tools.search_studies(modality="MR")["study_count"] == 0
    assert "error" in tools.search_studies(date_from="10月")

    cases = tools.list_pacs_cases()["cases"]
    assert cases[0]["study_dates"] == ["2026-09-03"] and cases[0]["modalities"] == ["CT"]


def test_mock_agent_answers_count_questions(server):
    agent = get_agent(load_settings())
    r = agent.send("CT画像はどのくらいありますか？")
    assert "CT 検査は 9 件" in r.text and r.tool_calls[0]["tool"] == "search_studies"
    r = agent.send("2026年10月のCTデータはどのくらいある？")
    assert "2026-10 の CT 検査は 5 件" in r.text


def test_open_pacs_viewer_links(monkeypatch, server):
    tools.configure(load_settings())
    assert "error" in tools.open_pacs_viewer("demo_001")  # MOCK PACS: nothing to open

    monkeypatch.setenv("MEDOPS_PACS_MODE", "live")
    monkeypatch.setenv("MEDOPS_PACS_VIEWER_URL", "https://pacs.example/")
    tools.configure(load_settings())
    monkeypatch.setattr(tools, "_call", lambda method, path, body=None: {
        "case_id": "002", "studies": [{"study_instance_uid": "1.2.3", "study_date": "20261012"}]})
    r = tools.open_pacs_viewer("002")
    urls = [l["url"] for l in r["links"]]
    assert urls == ["https://pacs.example/ui/app/#/filtered-studies?PatientID=002",
                    "https://pacs.example/stone-webviewer/index.html?study=1.2.3"]
    assert "2026-10-12" in r["links"][1]["label"]
    assert tools.open_pacs_viewer()["links"][0]["url"] == "https://pacs.example/ui/app/"
    assert "error" in tools.open_pacs_viewer("../x")


def test_analysis_view_after_mock_run(server):
    import base64
    import requests
    from datetime import datetime, timedelta, timezone

    agent = get_agent(load_settings())
    r = agent.send("demo_003 を解析して")
    tools.start_confirmed_analysis(r.tool_calls[-1]["result"]["request_id"])
    _wait_idle(server)

    today = datetime.now(timezone(timedelta(hours=9))).date().isoformat()
    r = tools.show_analysis_view("demo_003", today.replace("-", "/"))
    assert r["analysis_view"] and [x["level"] for x in r["results"]] == ["T8", "T12"]
    assert "png" not in str(r).lower()  # the model only gets ids and numbers
    miss = tools.show_analysis_view("demo_003", "2001-01-01")
    assert "error" in miss and miss["available"][0]["analyzed_on"] == today

    v = requests.get(f"{server.job_server_url}/jobs/{r['job_id']}/views", timeout=30).json()
    assert [s["level"] for s in v["sections"]] == ["T8", "T12"]
    assert base64.b64decode(v["sections"][0]["png_b64"])[1:4] == b"PNG"
    assert v["cpr_png_b64"] and [m["level"] for m in v["cpr_levels"]] == ["T8", "T12"]
    assert requests.get(f"{server.job_server_url}/jobs/..%2Fx/views", timeout=30).status_code in (400, 404)

    reply = agent.send(f"demo_003、{today.replace('-', '/')}の解析画面をだして")
    assert "解析画面" in reply.text and reply.tool_calls[0]["tool"] == "show_analysis_view"
