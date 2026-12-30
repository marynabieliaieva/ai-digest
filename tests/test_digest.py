import json
import os
import sys
import tempfile
import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import digest as d  # noqa: E402

RSS = {"id": "x", "name": "X", "evidence": "lab", "kind": "rss", "feed": "https://x.org/feed"}
FEED = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Good &amp;amp; new</title><link>https://x.org/a</link><category>Research</category><pubDate>Tue, 22 Dec 2026 14:02:46 +0000</pubDate><description>&lt;p&gt;Text&lt;/p&gt;</description></item>
<item><title>Ad</title><link>https://x.org/b</link><category>Product</category><pubDate>Tue, 22 Dec 2026 14:02:46 +0000</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link></item></channel></rss>"""
RDF = """<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<item rdf:about="u"><title>Paper</title><link>https://n.com/1</link><dc:date>2026-12-16</dc:date></item></rdf:RDF>"""
ARXIV = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2612.00001v2</id><published>2026-12-22T10:00:00Z</published><title>LLM agent
 harness benchmark</title><summary>We test 120 tasks and reach 57.5% success.</summary><author><name>A B</name></author><arxiv:comment>12 pages, accepted at ICLR 2027. Code online</arxiv:comment></entry>
<entry><id>http://arxiv.org/abs/2612.00002v1</id><published>2026-12-22T10:00:00Z</published><title>Gone</title><summary>This paper has been withdrawn</summary></entry></feed>"""
LIST = """<nav><a href="/blog">Blog</a></nav><ul>
<li><a href="/blog/one"><h3>First study of agents</h3></a><p>Dec 10, 2026</p><a href="/blog/one">Read post</a></li>
<li><a href="/blog/two"><span>Dec 8, 2026</span><span>Second study of agents</span></a></li>
<li><a href="https://evil.org/blog">x</a></li></ul>"""


class Parsing(unittest.TestCase):
    def test_rss_keeps_only_allowed_categories_and_safe_links(self):
        got = d.parse_feed(FEED, {**RSS, "categories": ["Research"]})
        self.assertEqual([(i["url"], i["date"], i["abstract"]) for i in got], [("https://x.org/a", "2026-12-22", "Text")])
        self.assertEqual(len(d.parse_feed(FEED, RSS)), 2)

    def test_rdf(self):
        self.assertEqual(d.parse_feed(RDF, RSS)[0]["date"], "2026-12-16")

    def test_arxiv_skips_withdrawn_and_reads_acceptance(self):
        got = d.parse_arxiv(ARXIV, {**RSS, "id": "arxiv"})
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["url"], "https://arxiv.org/abs/2612.00001")
        self.assertEqual(got[0]["note"], "accepted at ICLR 2027")

    def test_listing_dates_before_and_after_title(self):
        got = d.parse_listing(LIST, {**RSS, "feed": "https://x.org/blog", "pattern": r"/blog/[a-z0-9-]+"})
        self.assertEqual([(i["title"], i["date"]) for i in got],
                         [("First study of agents", "2026-12-10"), ("Second study of agents", "2026-12-08")])

    def test_entities_are_refused(self):
        with self.assertRaises(ValueError):
            d.parse_xml('<!DOCTYPE a [<!ENTITY x "y">]><a>&x;</a>')

    def test_date_in_url(self):
        self.assertEqual(d.date_in_url("https://metr.org/blog/2026-12-22-control/"), "2026-12-22")


class Numbers(unittest.TestCase):
    nums = d.source_numbers("In 2026 we ran 1,240 tasks (57.50%) on 7-8B models, 735 of 861; 20000 calls")

    def test_same_number_in_russian_notation(self):
        for s in ("1 240 задач", "1240 задач", "57,5%", "735 из 861", "7–8 миллиардов", "20 000 вызовов", "в 3 раза"):
            self.assertEqual(d.ungrounded(s, self.nums), [], s)

    def test_invented_number_is_caught(self):
        for s in ("1 250 задач", "58%", "57,6%", "в 12 раз"):
            self.assertTrue(d.ungrounded(s, self.nums), s)


class Freshness(unittest.TestCase):
    def run_collect(self, seen, rows):
        with mock.patch.object(d, "fetch_source", return_value=rows):
            return d.collect([RSS], seen, date(2026, 12, 27))[0]

    def test_old_and_seen_are_dropped(self):
        rows = [d.item(RSS, f"https://x.org/{n}", f"t{n}", dt, "") for n, dt in enumerate(["2026-12-26", "2026-11-01", "2026-12-25"])]
        seen = {"items": {rows[2]["id"]: "2026-12-25"}, "sources": {}}
        self.assertEqual([i["title"] for i in self.run_collect(seen, rows)], ["t0"])

    def test_undated_are_new_only_after_first_meeting(self):
        a, b = (d.item(RSS, f"https://x.org/{n}", n, None, "") for n in "ab")
        seen = {"items": {}, "sources": {}}
        self.assertEqual(self.run_collect(seen, [a]), [])
        self.assertEqual([i["title"] for i in self.run_collect(seen, [a, b])], ["b"])

    def test_broken_source_does_not_stop_the_day(self):
        with mock.patch.object(d, "fetch_source", side_effect=RuntimeError("503")):
            got, health = d.collect([RSS], {"items": {}, "sources": {}}, date(2026, 12, 27))
        self.assertEqual((got, health["x"]["ok"]), ([], False))


def reply(content, finish="stop"):
    return BytesIO(json.dumps({"model": "m/real", "usage": {"cost": 0.01}, "choices": [
        {"finish_reason": finish, "message": {"content": content}}]}).encode())


class Ask(unittest.TestCase):
    schema = {"type": "object", "required": ["a"], "properties": {
        "a": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "object", "properties": {}}}}}

    def run_ask(self, *answers):
        with mock.patch.object(d.urllib.request, "urlopen", side_effect=answers) as u, mock.patch.object(d.time, "sleep"), \
                mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            try:
                return d.ask("p", self.schema, "m/m"), u.call_count
            except RuntimeError as e:
                return str(e), u.call_count

    def test_bad_answers_are_retried(self):
        self.assertEqual(self.run_ask(reply('{"a": [1'), reply('{"a": []}'), reply('{"a": [1, 2, 3]}')), ({"a": [1, 2]}, 3))
        self.assertEqual(self.run_ask(reply('{"a": [1]}', "length"), TimeoutError(), reply('{"a": [1]}')), ({"a": [1]}, 3))

    def test_no_money_is_not_retried(self):
        err, calls = self.run_ask(d.urllib.error.HTTPError("u", 402, "x", {}, BytesIO(b"Insufficient credits")))
        self.assertIn("402 Insufficient credits", err)
        self.assertEqual(calls, 1)

    def test_schema_fits_every_provider(self):
        s = json.dumps(d.portable(d.SUMMARY_SCHEMA))
        self.assertNotIn("Items", s)
        self.assertEqual(s.count('"type": "object"'), s.count('"additionalProperties": false'))


def fake_model(req, timeout):
    """Вместо OpenRouter: проверяет запрос и отвечает заготовкой."""
    assert req.full_url == d.OPENROUTER and req.get_header("Authorization") == "Bearer x"
    q = json.loads(req.data)
    assert q["model"] == "@preset/default"
    assert "tools" not in q, "у модели не должно быть инструментов"
    if "picks" in q["response_format"]["json_schema"]["schema"]["properties"]:
        o = {"picks": [{"n": 2, "category": "agents", "is_research": True}, {"n": 2, "category": "agents", "is_research": True},
                       {"n": 99, "category": "agents", "is_research": True}, {"n": 0, "category": "evals", "is_research": False}]}
    else:
        o = {"is_research": True, "title_ru": "Название", "gist": "Вывод.", "what": "Что.", "why": "Зачем.", "how": ["120 задач.", "888 задач."],
             "results": [{"head": "Успех", "text": "57,5%."}, {"head": "Рост", "text": "На 999%."}], "nuances": ["Хуже на 777%."],
             "limits": [], "outcome": "Итог.", "practice": "Совет.", "terms": []}
    return reply(json.dumps(o))


class WholeRun(unittest.TestCase):
    def test_day_is_written_and_invented_number_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            src = [{**RSS, "id": "arxiv", "kind": "arxiv", "cats": ["cs.AI"], "evidence": "preprint"}, RSS]
            d.save(data / "sources.json", {"active": src})
            today = d.datetime.now(d.TZ).date().isoformat()
            fetch = lambda url, **k: (ARXIV.replace("2026-12-22", today) if "api/query" in url
                                      else "<p>" + "Study of 120 tasks. " * 200 if "/html/" in url
                                      else FEED.replace("Tue, 22 Dec 2026", d.datetime.now(d.TZ).strftime("%a, %d %b %Y")))
            env = {"OPENROUTER_API_KEY": "x"}
            with mock.patch.multiple(d, DATA=data, STATE=t / "seen.json", get=fetch), mock.patch.dict(os.environ, env), \
                    mock.patch.object(d.time, "sleep"), mock.patch.object(sys, "argv", ["digest"]), \
                    mock.patch.object(d.urllib.request, "urlopen", fake_model):
                self.assertEqual(d.main(), 0)
                day = json.loads((data / "days" / f"{today}.json").read_text())
                self.assertEqual(len(day["items"]), 1)
                it = day["items"][0]
                self.assertEqual((it["results"], it["how"], it["nuances"]),
                                 ([{"head": "Успех", "text": "57,5%."}], ["120 задач."], []))
                self.assertEqual(day["items"][0]["basis"], "full")
                self.assertEqual(d.main(), 0)  # повторный запуск не создаёт дублей
                self.assertEqual(len(json.loads((data / "days" / f"{today}.json").read_text())["items"]), 1)
            self.assertEqual(json.loads((data / "index.json").read_text())["days"][0]["count"], 1)


class Memory(unittest.TestCase):
    long = "A randomised trial of something with a long title"

    def test_known_title_is_not_read_again(self):
        c = lambda i, t: {"id": i, "title": t}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d, "DATA", Path(tmp)):
            d.save(Path(tmp) / "days" / "2026-12-01.json", {"day": "x", "items": [c("a", self.long), c("b", "Heart failure")]})
            seen = {"items": {}}
            got = d.drop_known([c("1", self.long.upper() + "."), c("2", "Heart failure"), c("3", self.long + " two"),
                                c("4", self.long + " two")], seen, "2026-12-30")
        self.assertEqual(([i["id"] for i in got], set(seen["items"])), (["2", "3"], {"1", "4"}))

    def test_crash_keeps_what_was_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cands = [{"id": str(n), "title": f"{self.long} {n}"} for n in (1, 2)]
            with mock.patch.multiple(d, DATA=t, STATE=t / "seen.json", WORKERS=1,
                                     summarize=mock.Mock(side_effect=[cands[0], KeyboardInterrupt])), \
                    self.assertRaises(KeyboardInterrupt):
                d.summarize_all(cands, "m", {"items": {}}, date(2026, 12, 30))
            seen = json.loads((t / "seen.json").read_text("utf-8"))["items"]
            day = json.loads(next((t / "days").glob("*.json")).read_text("utf-8"))["items"]
        self.assertEqual(([i["id"] for i in day], "1" in seen, "2" in seen), (["1"], True, False))


class NoLimit(unittest.TestCase):
    def cands(self, n):
        return [d.item(RSS, f"https://x.org/{k}", f"t{k}", "2026-12-26", "") for k in range(n)]

    def test_every_suitable_item_is_taken(self):
        def fake(prompt, schema, model):
            return {"picks": [{"n": k, "category": "agents", "is_research": True} for k in range(prompt.count("</источник>"))]}
        with mock.patch.object(d, "ask", side_effect=fake):
            got, judged, failed = d.pick(self.cands(95), "m")
        self.assertEqual((len({g["id"] for g in got}), len(judged), failed), (95, 95, 0))

    def test_unfinished_items_come_back_tomorrow(self):
        c, seen = self.cands(30), {"items": {}}
        ok = {i["id"] for i in c[:5]}

        def fake(it, model):
            if it["id"] in ok:
                return it
            raise RuntimeError("limit")
        with mock.patch.object(d, "summarize", side_effect=fake), mock.patch.object(d, "checkpoint"):
            done, missed = d.summarize_all(c, "m", seen, date(2026, 12, 27))
        self.assertEqual((len(done), missed, set(seen["items"])), (5, 25, ok))


class Shipped(unittest.TestCase):
    def test_site_data_is_valid(self):
        src = json.loads((d.DATA / "sources.json").read_text("utf-8"))
        ids = {s["id"] for s in src["active"]}
        for p in (d.DATA / "days").glob("*.json"):
            for i in json.loads(p.read_text("utf-8"))["items"]:
                self.assertIn(i["source"], ids)
                self.assertIn(i["category"], d.CATEGORIES)
                self.assertTrue(i["url"].startswith("https://") and i["gist"])
                self.assertTrue(all(i[k] for k in ("what", "why", "how", "outcome")) and all(r["head"] and r["text"] for r in i["results"]))


if __name__ == "__main__":
    unittest.main()
