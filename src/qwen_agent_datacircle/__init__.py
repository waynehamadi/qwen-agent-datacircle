"""Qwen-Agent tools for Datacircle's open API (https://api.datacircle.dev/v1): find the best GTM APIs. No key, no account.

Importing this package registers four tools with Qwen-Agent, so an agent takes them by name:

    import qwen_agent_datacircle
    from qwen_agent.agents import Assistant

    bot = Assistant(llm=llm_cfg, function_list=qwen_agent_datacircle.NAMES)
"""

from qwen_agent_datacircle._api import BASE_URL, DatacircleError
from qwen_agent_datacircle.tools import (
    NAMES,
    DatacircleBestPlans,
    DatacircleListApis,
    DatacircleProvider,
    DatacircleSearchPlans,
    best_plans,
    list_apis,
    provider,
    search_plans,
)

__version__ = "0.1.0"

__all__ = [
    "BASE_URL",
    "best_plans",
    "DatacircleBestPlans",
    "DatacircleError",
    "DatacircleListApis",
    "DatacircleProvider",
    "DatacircleSearchPlans",
    "list_apis",
    "NAMES",
    "provider",
    "search_plans",
]
