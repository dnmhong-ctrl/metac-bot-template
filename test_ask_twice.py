"""Offline tests: a fake Gemini server, no keys, nothing is posted."""
import asyncio, json, os
from datetime import datetime, timezone, timedelta
import httpx, pytest
os.environ.setdefault("METACULUS_TOKEN", "test-token-not-real")
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion
import ask_twice_bot as b, web_reader as w

def server(answers, quota_out=(), log=None, garbage_first=False):
    state = {"n": 0, "garbage": garbage_first}
    def handle(req):
        if req.url.path.endswith("/models"):
            names = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.8-flash-tts", "gemini-embedding-2"]
            return httpx.Response(200, json={"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]} for n in names]})
        model = req.url.path.split("/")[-1].split(":")[0]
        body = json.loads(req.content); prompt = body["contents"][0]["parts"][0]["text"]
        planning = "Write short web search queries" in prompt
        if log is not None: log.append((model, planning, prompt))
        assert "key" not in str(req.url)
        if model in quota_out: return httpx.Response(429, json={})
        if planning: text = '{"latest": ["news a", "news b"], "against": ["rate c", "doubt d"]}'
        elif state["garbage"]: state["garbage"] = False; text = "I think maybe."
        else: text = "Reasons.\n" + json.dumps(answers[state["n"] % len(answers)]); state["n"] += 1
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})
    return b.Gemini("SECRET", 0, httpx.MockTransport(handle))

base = dict(id_of_post=1, id_of_question=1, page_url="https://example.test/1", background_info="b", resolution_criteria="r", fine_print="f")
class Search:
    def __init__(self, fail=False): self.asked, self.fail = [], fail
    def _search(self, q):
        self.asked.append(q)
        if self.fail: raise OSError("down")
        return [{"title": "# T", "url": "https://x.test", "description": f"# Head\n![a](b) [Result](c) for {q}"}]
READ = []
async def reader(url, question): READ.append(url); return "The official count is 42."
def go(g, q, s=None): return asyncio.run(b.build_bot(g, False, False, s or Search(), reader).forecast_question(q))

def test_binary_median_lenses_and_models():
    log = []; s = Search(); r = go(server([{"probability_percent": p} for p in (10, 30, 80)], log=log), BinaryQuestion(question_text="Will X?", **base), s)
    assert s.asked == ["news a", "news b", "rate c", "doubt d"]
    assert all("Result for doubt d" in x[2] for x in log if not x[1])
    assert r.prediction == pytest.approx(0.30)
    think = [x for x in log if not x[1]]
    assert len(think) == 3 and len([x for x in log if x[1]]) == 1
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
    log = []; r = go(server([{"probability_percent": 40}], quota_out=("gemini-3.8-flash", "gemini-3.6-flash"), log=log), BinaryQuestion(question_text="Will X?", **base))
    assert r.prediction == pytest.approx(0.4)
    assert sum(x[0] == "gemini-3.8-flash" for x in log) == 1

def test_retries_unreadable_answer():
    r = go(server([{"probability_percent": 55}], garbage_first=True), BinaryQuestion(question_text="Will X?", **base)); assert r.prediction == pytest.approx(0.55)

def test_no_search_still_forecasts():
    q = BinaryQuestion(question_text="Will X?", **base)
    assert go(server([{"probability_percent": 20}]), q, Search(fail=True)).prediction == pytest.approx(0.2)

def test_models_listed_once():
    g = server([]); n = []; real = g._http.get
    async def count(*a, **k): n.append(1); await asyncio.sleep(0); return await real(*a, **k)
    g._http.get = count
    async def many(): await asyncio.gather(*(g.forecast_models() for _ in range(5)))
    asyncio.run(many()); assert len(n) == 1

@pytest.mark.parametrize("t", ["none", '{"probability_percent": 140}', '{"probability_percent": true}'])
def test_bad_binary(t):
    with pytest.raises((ValueError, KeyError)): b.read_binary(t)
def test_tidy_hit():
    t = b.tidy_hit({"title": "# Hi", "url": "u", "description": "# A\n| x | [link](http://y) ![p](q)\n" + "z" * 900})
    assert t.startswith("- Hi (u): A x link z") and "\n" not in t and len(t) < 620
def test_clip(): assert b.read_binary('{"probability_percent": 0}') == 0.02 and b.read_binary('{"probability_percent": "99.9%"}') == 0.98
def test_bad_percentiles():
    for bad in ([10, 20, 15, 40, 50, 60], [5] * 6):
        with pytest.raises(ValueError): b.read_percentiles(json.dumps(pct(bad)))
def test_ties_from_the_real_run():
    real = [1801180800.0, 1803859200.0, 1807747200.0, 1811462400.0, 1811548800.0, 1811548800.0]
    for vals in (real, [1801267200.0, 1803772800.0, 1807747200.0, 1811462400.0, 1811462400.0, 1811462400.0], [1, 1, 2, 3, 4, 5]):
        out = b.spread_ties(vals)
        assert all(y > x for x, y in zip(out, out[1:])) and max(abs(x - y) for x, y in zip(out, vals)) <= max(vals) - min(vals)
    lo = datetime(2027, 1, 1, tzinfo=timezone.utc)
    q = DateQuestion(question_text="When?", lower_bound=lo, upper_bound=datetime(2027, 5, 28, tzinfo=timezone.utc), open_lower_bound=False, open_upper_bound=True, **base)
    d = ["2027-01-29", "2027-03-01", "2027-04-15", "2027-05-28", "2027-05-29", "2027-05-29"]
    assert len(go(server([pct(d)]), q).prediction.get_cdf()) == 201

def test_named_source_is_read_first_and_comment_stays_short():
    READ.clear(); log = []
    q = BinaryQuestion(question_text="Will X?", **(base | {"resolution_criteria": "Per [BLS](https://bls.gov/x) and https://www.metaculus.com/q/1."}))
    r = go(server([{"probability_percent": 30}], log=log), q)
    assert READ[0] == "https://bls.gov/x" and "https://x.test" in READ and len(READ) == 2
    assert "Source named in the question: https://bls.gov/x" in log[-1][2] and "count is 42" in log[-1][2]
    assert "https://bls.gov/x" in r.explanation and "count is 42" not in r.explanation

def test_rest_seconds():
    R = httpx.Response
    assert b.rest_seconds(R(429, text='{"retryDelay": "31s"}')) == 33 and b.rest_seconds(R(429, text="x PerDay y")) == 21600
    assert b.rest_seconds(R(404)) == 3600 and b.rest_seconds(R(429)) == 65

def test_one_good_forecast_is_enough():
    r = go(server([{"probability_percent": 40}] + [{"no": 1}] * 9), BinaryQuestion(question_text="Will X?", **base))
    assert r.prediction == pytest.approx(0.4)

def test_widen():
    q = NumericQuestion(question_text="n", lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True, **base)
    pts = b.read_percentiles(json.dumps(pct([10, 20, 30, 40, 50, 60])))
    assert [round(p.value, 1) for p in b.widen(pts, q)] == [7.5, 18.5, 29.5, 40.5, 51.5, 62.5]
    near = b.read_percentiles(json.dumps(pct([1, 2, 50, 60, 70, 80])))
    v = [p.value for p in b.widen(near, q)]; assert min(v) > 0 and v == sorted(v)

def test_reader():
    html = "<nav>menu 1</nav><script>x=1</script><h1>Jobs report</h1><p>The unemployment rate was 4.3 percent in November.</p><table><tr><td>Nov</td><td>4.3</td></tr></table>"
    t = httpx.MockTransport(lambda r: httpx.Response(200, html=html))
    out = asyncio.run(w.read_page("https://bls.gov/x", "What will the unemployment rate be?", t))
    assert "4.3 percent" in out and "Nov ; 4.3" in out and "menu" not in out and "x=1" not in out
    assert asyncio.run(w.read_page("https://a.b/x", "q", httpx.MockTransport(lambda r: httpx.Response(403)))) == ""
    assert not w.readable("http://127.0.0.1/a") and not w.readable("http://localhost/") and not w.readable("file:///etc/passwd")
    assert len(w.best_parts([f"line {i} " + "word " * 50 for i in range(100)], "word")) < 2600
