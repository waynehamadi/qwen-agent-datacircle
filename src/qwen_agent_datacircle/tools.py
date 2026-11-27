"""Four Qwen-Agent tools on Datacircle's open API, https://api.datacircle.dev/v1: no key, no account.

Each is a BaseTool registered by register_tool under its name when this module is imported, so an Agent's function_list
takes it by name ('datacircle_best_plans'), by a config ({'name': 'datacircle_best_plans'}) or as an instance. Its
parameters are a JSON schema, which Qwen-Agent gives the model in its function-calling prompt (nous or qwen), in a
ReAct prompt or as a native tool of the model's API (use_raw_api). Each call makes one HTTPS GET and gives the model the
API's answer as JSON text; a refusal (an unknown slug, a number out of range, the API out of reach) is {"error": ...} in
the API's words or the tool's, so the model can call again.
"""

import json
import urllib.parse
from typing import Any, Dict, Optional, Union

import json5
from qwen_agent.tools.base import BaseTool, register_tool

from qwen_agent_datacircle import _api

NAMES = ["datacircle_list_apis", "datacircle_best_plans", "datacircle_search_plans", "datacircle_provider"]


def _best(plans: Any) -> Optional[Dict[str, Any]]:
    """A provider's best plan on an API: its lowest rank, a plan with no score having none."""
    ranked = sorted(plans, key=lambda plan: plan.get("rank") if isinstance(plan.get("rank"), (int, float)) else float("inf"))
    return _api.brief(ranked[0], ["plan", "score", "perThousand", "page"]) if ranked else None


def list_apis(query: Optional[str] = None, limit: Optional[int] = None) -> Dict[str, Any]:
    """Every API on the sheet, those whose name or slug holds the most words of query first: {"total", "apis"}."""
    count = _api.whole("limit", limit, 1, 200) or 20
    apis = _api.get("/apis")
    words = [word for word in str(query or "").lower().replace("-", " ").split() if word]
    held = []
    for index, api in enumerate(apis):
        name = f"{api.get('api', '')} {str(api.get('slug', '')).replace('-', ' ')}".lower()
        matched = sum(word in name for word in words)
        if matched or not words:
            held.append((-matched, index, api))
    found = [_api.brief(api, _api.API_KEYS) for _, _, api in sorted(held, key=lambda h: h[:2])]
    return {"total": len(found), "apis": found[:count]}


def best_plans(slug: Optional[str] = None, limit: Optional[int] = None) -> Dict[str, Any]:
    """One API's plans best first by score, each with its rank."""
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give an API's slug, like 'email-finder'. The list of APIs gives every slug.")
    answer = _api.get(f"/apis/{urllib.parse.quote(made)}/best", {"limit": _api.whole("limit", limit, 1, 50)})
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def search_plans(api: Optional[str] = None, query: Optional[str] = None, sort: Optional[str] = None,
                 limit: Optional[int] = None, offset: Optional[int] = None) -> Dict[str, Any]:
    """Every plan, or one API's, or those whose provider or plan name holds every word of query: {"total", "offset", "plans"}."""
    order = str(sort).strip().lower() if sort not in (None, "") else None
    if order is not None and order not in ("score", "provider", "price"):
        raise _api.DatacircleError(f"sort must be score, provider or price, not {sort!r}")
    params = {"api": api, "query": query, "sort": order, "limit": _api.whole("limit", limit, 1, 50),
              "offset": _api.whole("offset", offset, 0)}
    answer = _api.get("/plans", params)
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def provider(slug: Optional[str] = None) -> Dict[str, Any]:
    """One provider's APIs, its rank on each and its best plan there. A name is made a slug."""
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give a provider's slug or name, like 'bright-data' or 'Bright Data'")
    answer = _api.get(f"/providers/{urllib.parse.quote(made)}")
    apis = [{**_api.brief(entry, ["api", "slug", "rank", "bestPage"]), "plans": len(entry.get("plans") or []),
             "best": _best(entry.get("plans") or [])} for entry in answer.get("apis") or []]
    return {**answer, "apis": apis}


def _text(value: Any) -> Optional[str]:
    """A text argument as the API takes it: a number made text, null left out."""
    return None if value is None else str(value)


def _schema(properties: Dict[str, Any], required: Optional[list] = None) -> Dict[str, Any]:
    """Parameters as Qwen-Agent checks them (is_tool_schema): type, properties and required, no other key."""
    return {"type": "object", "properties": properties, "required": required or []}


_PRICE = " perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency."
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 50, "description": "How many plans to give, 1 to 50. 10 when left out."}


class _DatacircleTool(BaseTool):
    """One call of the API: call() reads the model's arguments (JSON text or a dict) and gives JSON text."""

    def answer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def call(self, params: Union[str, dict] = "{}", **kwargs) -> str:
        try:
            args = params if isinstance(params, dict) else (json5.loads(params) if str(params or "").strip() else {})
        except ValueError:
            return json.dumps({"error": f"The arguments must be a JSON object, not {str(params)[:200]!r}"})
        if not isinstance(args, dict):
            return json.dumps({"error": f"The arguments must be a JSON object, not {str(params)[:200]!r}"})
        try:
            return json.dumps(self.answer(args), ensure_ascii=False)
        except _api.DatacircleError as error:
            return json.dumps({"error": str(error)}, ensure_ascii=False)


@register_tool("datacircle_list_apis")
class DatacircleListApis(_DatacircleTool):
    description = ("Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many "
                   "plans and providers it has and its best plan. Use it first to find an API's slug. Gives total, the "
                   "APIs found, and apis, up to limit of them.")
    parameters = _schema({
        "query": {"type": "string", "description": "Words of the API's name or slug, like 'email' or 'linkedin "
                  "profile': the APIs that hold the most of them come first. The sheet's order when left out."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200, "description": "How many APIs to give, 1 to 200. "
                  "20 when left out."},
    })

    def answer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return list_apis(_text(args.get("query")), args.get("limit"))


@register_tool("datacircle_best_plans")
class DatacircleBestPlans(_DatacircleTool):
    description = ("Gives an API's plans best first by their score out of 100 on Datacircle's benchmark "
                   "(https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page: the "
                   "best providers of an API." + _PRICE)
    parameters = _schema({
        "slug": {"type": "string", "description": "The API's slug, like 'email-finder' or 'linkedin-profile'. The "
                 "list of APIs gives every slug."},
        "limit": _LIMIT,
    }, ["slug"])

    def answer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return best_plans(_text(args.get("slug")), args.get("limit"))


@register_tool("datacircle_search_plans")
class DatacircleSearchPlans(_DatacircleTool):
    description = ("Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or "
                   "plan name, sorted by score, provider or price. Gives total, offset and up to limit plans." + _PRICE)
    parameters = _schema({
        "api": {"type": "string", "description": "Only this API's plans: its name or slug, like 'email-finder'. A "
                "provider's name goes in query, never here. Every API when left out."},
        "query": {"type": "string", "description": "Words that must all appear in the provider's or plan's name, "
                  "like 'bright data'."},
        "sort": {"type": "string", "enum": ["score", "provider", "price"], "description": "score (best first, the "
                 "default), provider (A to Z) or price ($ per 1,000, lowest first)."},
        "limit": _LIMIT,
        "offset": {"type": "integer", "minimum": 0, "description": "How many found plans to skip first. 0 when left out."},
    })

    def answer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return search_plans(_text(args.get("api")), _text(args.get("query")), args.get("sort"), args.get("limit"),
                            args.get("offset"))


@register_tool("datacircle_provider")
class DatacircleProvider(_DatacircleTool):
    description = ("Gives each API one provider sells and its rank on each on Datacircle's benchmark "
                   "(https://datacircle.dev), with its best plan there.")
    parameters = _schema({
        "slug": {"type": "string", "description": "The provider's slug, like 'bright-data', or its name, like 'Bright "
                 "Data': the name is made a slug."},
    }, ["slug"])

    def answer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return provider(_text(args.get("slug")))
