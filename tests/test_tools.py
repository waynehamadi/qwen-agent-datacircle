"""Offline tests: the tools against a local stand-in for the API on 127.0.0.1, by each tool's own call, by its plain
function, and run by an Assistant on a scripted OpenAI-compatible model, also on 127.0.0.1."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
import qwen_agent.llm.base as llm_base
from qwen_agent.agents import Assistant
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, is_tool_schema, register_tool

import qwen_agent_datacircle as dc
from qwen_agent_datacircle import _api

PLAN = {"api": "Employee email", "rank": 1, "provider": "Hunter", "plan": "Starter", "score": 80.1, "perThousand": 4.9,
        "page": "https://datacircle.dev/x", "terms": "long", "aggregators": ["a"]}
BRIEF = {key: value for key, value in PLAN.items() if key not in ("terms", "aggregators")}
SEEN = []
BUSY = []
ASKED = []


@register_tool("test_add")
class Add(BaseTool):
    """An app's own tool beside ours."""
    description = "Adds two numbers."
    parameters = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}

    def call(self, params, **kwargs):
        args = json.loads(params)
        return f"SUM {args['a'] + args['b']}"


def text_of(content):
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content or [])


def results_of(messages):
    """The tool results the model got: native tool messages', each <tool_response> of the nous prompt's, or each
    ✿RESULT✿ of the qwen prompt's (in the assistant's message, or the user's where Qwen-Agent merges them)."""
    native = [m["content"] for m in messages if m.get("role") == "tool"]
    users = "\n".join(text_of(m.get("content")) for m in messages if m.get("role") == "user")
    said = "\n".join(text_of(m.get("content")) for m in messages if m.get("role") in ("user", "assistant"))
    return (native + [part.strip() for part in re.findall(r"(?s)<tool_response>(.*?)</tool_response>", users)]
            + [part.strip() for part in re.findall(r"(?s)✿RESULT✿: (.*?)(?=✿|$)", said)])


class Handler(BaseHTTPRequestHandler):
    """The API's stand-in on GET, the scripted model's on POST /v1/chat/completions: the first user message's
    `CALL <tool> <json>` lines are the tool calls it makes, those with no result yet at once (native tool_calls when the
    request has tools, else the nous prompt's <tool_call> blocks, or the qwen prompt's ✿FUNCTION✿ one a turn), then
    `DONE <results>` once the request holds them all."""

    def log_message(self, *args):
        pass

    def reply(self, status, body, headers=None, kind="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        for key, value in {"Content-Type": kind, "Content-Length": str(len(data)), **(headers or {})}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        SEEN.append((url.path, query, self.headers.get("User-Agent")))
        if url.path == "/v1/plans" and query.get("query") == "busy" and not BUSY:
            BUSY.append(1)
            return self.reply(429, {"error": "slow down"}, {"Retry-After": "1"})
        if url.path == "/v1/apis":
            return self.reply(200, [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3, "extra": 1},
                                    {"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}])
        if url.path == "/v1/apis/email-finder/best":
            return self.reply(200, {"api": "Employee email", "slug": "email-finder", "total": 1, "plans": [PLAN]})
        if url.path.startswith("/v1/apis/"):
            return self.reply(404, {"error": "no API has the slug nope", "slugs": ["email-finder", "linkedin-profile"]})
        if url.path == "/v1/plans" and query.get("query") == "down":
            return self.reply(503, {"error": "down for a minute"})
        if url.path == "/v1/plans":
            return self.reply(200, {"total": 1, "offset": 0, "plans": [PLAN]})
        if url.path == "/v1/providers/bright-data":
            return self.reply(200, {"provider": "Bright Data", "slug": "bright-data", "website": "https://brightdata.com",
                                    "apis": [{"api": "Employee email", "slug": "email-finder", "rank": 7, "sheetPage": "s",
                                              "plans": [dict(PLAN, rank=9, plan="B"), dict(PLAN, rank=7, plan="A")]}]})
        return self.reply(404, {"error": "no provider has this slug"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        ASKED.append(body)
        messages = body.get("messages", [])
        results = results_of(messages)
        text = text_of(next(m["content"] for m in messages if m.get("role") == "user"))
        calls = [{"id": f"call_{index}", "type": "function", "function": {"name": line.split(" ", 2)[1],
                                                                          "arguments": line.split(" ", 2)[2]}}
                 for index, line in enumerate(line for line in text.splitlines() if line.startswith("CALL "))][len(results):]
        content = None
        if not calls:
            content = "DONE " + " | ".join(results)
        elif not body.get("tools"):
            qwen = "✿FUNCTION✿" in text_of(messages[0].get("content"))  # its prompt takes one call a turn
            content = "\n".join(("✿FUNCTION✿: %s\n✿ARGS✿: %s" if qwen else
                                 '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>')
                                % (call["function"]["name"], call["function"]["arguments"]) for call in calls[:1 if qwen else None])
            calls = []
        if not body.get("stream"):
            message = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
            return self.reply(200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body.get("model"),
                                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
        chunks = [{"role": "assistant", "content": content or ""}]
        for index, call in enumerate(calls):
            chunks.append({"tool_calls": [{"index": index, "id": call["id"], "type": "function",
                                           "function": {"name": call["function"]["name"], "arguments": ""}}]})
            chunks.append({"tool_calls": [{"index": index, "function": {"arguments": call["function"]["arguments"]}}]})
        events = "".join("data: " + json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1,
                                                "model": body.get("model"),
                                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"
                         for delta in chunks)
        self.reply(200, events + "data: [DONE]\n\n", kind="text/event-stream")


@pytest.fixture(scope="module", autouse=True)
def stand_in():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = _api.BASE_URL
    _api.BASE_URL = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    _api.BASE_URL = base
    server.shutdown()


def test_registered_with_schemas():
    assert dc.NAMES == ["datacircle_list_apis", "datacircle_best_plans", "datacircle_search_plans", "datacircle_provider"]
    for name, cls in zip(dc.NAMES, [dc.DatacircleListApis, dc.DatacircleBestPlans, dc.DatacircleSearchPlans,
                                    dc.DatacircleProvider]):
        assert TOOL_REGISTRY[name] is cls
        tool = cls()
        assert tool.name == name and "datacircle.dev" in tool.description
        assert is_tool_schema({"name": tool.name, "description": tool.description, "parameters": tool.parameters})
    assert dc.DatacircleBestPlans().parameters["required"] == ["slug"]
    assert dc.DatacircleSearchPlans().parameters["properties"]["sort"]["enum"] == ["score", "provider", "price"]


def test_each_tool():
    listed = json.loads(dc.DatacircleListApis().call('{"query": "email", "limit": 1}'))
    assert listed == {"total": 1, "apis": [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3}]}
    best = json.loads(dc.DatacircleBestPlans().call({"slug": "email-finder", "limit": 1}))
    assert best["plans"] == [BRIEF]
    assert SEEN[-1][1] == {"limit": "1"} and SEEN[-1][2] == f"qwen-agent-datacircle/{dc.__version__}"
    found = json.loads(dc.DatacircleSearchPlans().call("{api: 'email-finder', query: 'hunter', sort: 'price', limit: '5', offset: 2}"))
    assert found["plans"] == [BRIEF]
    assert SEEN[-1][1] == {"api": "email-finder", "query": "hunter", "sort": "price", "limit": "5", "offset": "2"}
    sold = json.loads(dc.DatacircleProvider().call('{"slug": "Bright Data"}'))
    assert SEEN[-1][0] == "/v1/providers/bright-data"
    assert sold["apis"] == [{"api": "Employee email", "slug": "email-finder", "rank": 7, "plans": 2,
                             "best": {"plan": "A", "score": 80.1, "perThousand": 4.9, "page": "https://datacircle.dev/x"}}]
    assert json.loads(dc.DatacircleListApis().call(""))["total"] == 2


def test_plain_functions():
    assert dc.best_plans("email-finder")["plans"] == [BRIEF]
    assert dc.list_apis()["total"] == 2
    assert dc.search_plans(query="hunter")["total"] == 1
    assert dc.provider("bright-data")["provider"] == "Bright Data"
    with pytest.raises(dc.DatacircleError) as refused:
        dc.best_plans("nope")
    assert refused.value.status == 404 and "email-finder, linkedin-profile" in str(refused.value)


def test_refusals():
    unknown = json.loads(dc.DatacircleBestPlans().call('{"slug": "nope"}'))
    assert "the slugs: email-finder, linkedin-profile" in unknown["error"]
    before = len(SEEN)
    for cls, params, words in [(dc.DatacircleBestPlans, '{"slug": "email-finder", "limit": 0}', "limit must be from 1 to 50, not 0"),
                               (dc.DatacircleBestPlans, '{"slug": " "}', "Give an API's slug"),
                               (dc.DatacircleSearchPlans, '{"sort": "cheap"}', "sort must be score, provider or price"),
                               (dc.DatacircleSearchPlans, '{"offset": -1}', "offset must be 0 or more"),
                               (dc.DatacircleListApis, '{"limit": true}', "limit must be a whole number"),
                               (dc.DatacircleProvider, "{}", "Give a provider's slug"),
                               (dc.DatacircleProvider, "{slug", "The arguments must be a JSON object"),
                               (dc.DatacircleProvider, '["bright-data"]', "The arguments must be a JSON object")]:
        refused = json.loads(cls().call(params))
        assert words in refused["error"], (cls, refused)
    assert len(SEEN) == before
    down = json.loads(dc.DatacircleSearchPlans().call('{"query": "down"}'))
    assert "503" in down["error"] and "down for a minute" in down["error"]


def test_waits_once_on_429():
    found = json.loads(dc.DatacircleSearchPlans().call('{"query": "busy"}'))
    assert found["total"] == 1 and BUSY


@pytest.mark.parametrize("native", [False, True])
def test_assistant_runs_the_tools(stand_in, native):
    """Qwen-Agent's default prompt (nous since 0.0.20, qwen before), or the model's native tool calls."""
    generate_cfg = {"use_raw_api": True} if native else {}
    if native and "use_raw_api" not in open(llm_base.__file__).read():
        pytest.skip("this Qwen-Agent has no use_raw_api")
    llm = {"model": "scripted", "model_server": stand_in, "api_key": "scripted", "generate_cfg": generate_cfg}
    bot = Assistant(llm=llm, function_list=dc.NAMES + ["test_add"])
    messages = [{"role": "user", "content": 'CALL datacircle_best_plans {"slug": "email-finder", "limit": 1}\n'
                                            'CALL datacircle_provider {"slug": "Bright Data"}\n'
                                            'CALL datacircle_best_plans {"slug": "nope"}\n'
                                            'CALL test_add {"a": 2, "b": 3}'}]
    responses = bot.run_nonstream(messages)
    sent = ASKED[-2]
    given = json.dumps([t["function"]["name"] for t in sent.get("tools") or []]) if native else \
        text_of(sent["messages"][0]["content"])
    assert all(name in given for name in dc.NAMES + ["test_add"])
    results = results_of(ASKED[-1]["messages"])
    assert json.loads(results[0])["plans"] == [BRIEF]
    assert json.loads(results[1])["provider"] == "Bright Data"
    assert "no API has the slug nope" in json.loads(results[2])["error"]
    assert results[3] == "SUM 5"
    assert responses[-1]["content"].startswith("DONE ")


def test_function_list_by_config_and_instance(stand_in):
    llm = {"model": "scripted", "model_server": stand_in, "api_key": "scripted"}
    bot = Assistant(llm=llm, function_list=[{"name": "datacircle_best_plans"}, dc.DatacircleProvider()])
    assert {"datacircle_best_plans", "datacircle_provider"} <= set(bot.function_map)
    responses = bot.run_nonstream([{"role": "user", "content": 'CALL datacircle_provider {"slug": "bright-data"}'}])
    assert json.loads(results_of(ASKED[-1]["messages"])[0])["slug"] == "bright-data"
    assert responses[-1]["content"].startswith("DONE ")
