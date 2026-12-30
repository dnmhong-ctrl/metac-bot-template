"""Offline tests: a fake Gemini server, no keys, nothing is posted."""
import asyncio, json, os
from datetime import datetime, timezone, timedelta
import httpx, pytest
os.environ.setdefault("METACULUS_TOKEN", "test-token-not-real")
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion
import ask_twice_bot as b

def server(answers, quota_out=(), log=None, garbage_first=False):
    state = {"n": 0, "garbage": garbage_first}
    def handle(req):
        if req.url.path.endswith("/models"):
            names = ["gemini-3.8-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash-tts", "gemini-embedding-2"]
            return httpx.Response(200, json={"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]} for n in names]})
        model = req.url.path.split("/")[-1].split(":")[0]
        body = json.loads(req.content); prompt = body["contents"][0]["parts"][0]["text"]
        if log is not None: log.append((model, "tools" in body, prompt))
        assert "key" not in str(req.url)
        if model in quota_out: return httpx.Response(429, json={})
        if "tools" in body: text = "Fact, 2026-12-01."
        elif state["garbage"]: state["garbage"] = False; text = "I think maybe."
        else: text = "Reasons.\n" + json.dumps(answers[state["n"] % len(answers)]); state["n"] += 1
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})
    return b.Gemini("SECRET", 0, httpx.MockTransport(handle))

base = dict(id_of_post=1, id_of_question=1, page_url="https://example.test/1", background_info="b", resolution_criteria="r", fine_print="f")
def go(g, q): return asyncio.run(b.build_bot(g, False, False).forecast_question(q))

def test_binary_median_lenses_and_models():
    log = []; r = go(server([{"probability_percent": p} for p in (10, 30, 80)], log=log), BinaryQuestion(question_text="Will X?", **base))
    assert r.prediction == pytest.approx(0.30)
    think = [x for x in log if not x[1]]
    assert len(think) == 3 and len([x for x in log if x[1]]) == 2
    assert len({x[0] for x in think}) == 3
    assert {l.split(".")[0] for l in b.LENSES} == {l.split(".")[0] for l in b.LENSES if any(l in x[2] for x in think)}

def test_multiple_choice():
    r = go(server([{"probabilities_percent": {"A": 70, "B, or C": 30, "Other": 0}}]), MultipleChoiceQuestion(question_text="Which?", options=["A", "B, or C", "Other"], **base))
    p = {o.option_name: o.probability for o in r.prediction.predicted_options}
    assert sum(p.values()) == pytest.approx(1) and p["A"] > p["B, or C"] > p["Other"] > 0

def pct(v): return {"percentiles": dict(zip(("10","20","40","60","80","90"), v))}
def test_numeric():
    q = NumericQuestion(question_text="How many?", lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True, **base)
    r = go(server([pct([10, 20, 30, 40, 50, 60])]), q)
    cdf = r.prediction.get_cdf(); assert len(cdf) == 201 and all(x.percentile <= y.percentile for x, y in zip(cdf, cdf[1:]))

def test_date():
    n = datetime(2027, 1, 1, tzinfo=timezone.utc)
    q = DateQuestion(question_text="When?", lower_bound=n, upper_bound=n + timedelta(days=364), open_lower_bound=False, open_upper_bound=True, **base)
    r = go(server([pct(["2027-02-01", "2027-03-01", "2027-04-01", "2027-06-01", "2027-08-01", "2027-10-01"])]), q)
    assert len(r.prediction.get_cdf()) == 201

def test_falls_back_when_quota_is_used_up():
    log = []; r = go(server([{"probability_percent": 40}], quota_out=("gemini-3.8-flash", "gemini-2.5-pro"), log=log), BinaryQuestion(question_text="Will X?", **base))
    assert r.prediction == pytest.approx(0.4)
    assert sum(x[0] == "gemini-3.8-flash" for x in log) == 1

def test_retries_unreadable_answer():
    r = go(server([{"probability_percent": 55}], garbage_first=True), BinaryQuestion(question_text="Will X?", **base)); assert r.prediction == pytest.approx(0.55)

def test_no_search_still_forecasts():
    async def no(*a, search=False, _f=None, **k):
        if search: raise b.NoModelAvailable("none")
        return 'x {"probability_percent": 20}', "m"
    g = server([]); g.ask = no
    assert go(g, BinaryQuestion(question_text="Will X?", **base)).prediction == pytest.approx(0.2)

@pytest.mark.parametrize("t", ["none", '{"probability_percent": 140}', '{"probability_percent": true}'])
def test_bad_binary(t):
    with pytest.raises((ValueError, KeyError)): b.read_binary(t)
def test_clip(): assert b.read_binary('{"probability_percent": 0}') == 0.02 and b.read_binary('{"probability_percent": "99.9%"}') == 0.98
def test_bad_percentiles():
    with pytest.raises(ValueError): b.read_percentiles(json.dumps(pct([10, 20, 20, 40, 50, 60])))
