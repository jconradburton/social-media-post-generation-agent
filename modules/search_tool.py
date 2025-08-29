import os
from typing import Optional
import yaml
from tavily import TavilyClient

CONFIG_PATH = os.getenv("POSTGEN_CONFIG", "config.yaml")

def load_config(path: Optional[str] = None):
    path = path or CONFIG_PATH
    with open(path, "r") as f:
        return yaml.safe_load(f)

def search_web(query: str, max_results: int = 5) -> str:
    cfg = load_config()
    provider = (cfg.get("search", {}).get("provider") or "none").lower()
    if provider != "tavily":
        return ""

    api_key_env = cfg["search"]["tavily_api_key_env"]
    api_key = os.getenv(api_key_env, "")
    if not api_key:
        return ""

    client = TavilyClient(api_key=api_key)
    res = client.search(query=query, max_results=max_results)
    bullets = []
    for item in res.get("results", []):
        bullets.append(f"- {item.get('title','')} — {item.get('url','')}")
    return "\n".join(bullets)
