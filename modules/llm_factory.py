import os
from typing import Optional
import yaml

from langchain_openai import ChatOpenAI  # needs OPENAI_API_KEY
from langchain_community.llms import HuggingFaceHub, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

CONFIG_PATH = os.getenv("POSTGEN_CONFIG", "config.yaml")

def load_config(path: Optional[str] = None):
    path = path or CONFIG_PATH
    with open(path, "r") as f:
        return yaml.safe_load(f)

def make_llm(cfg=None):
    cfg = cfg or load_config()
    backend = (cfg.get("backend") or "hf_local").lower()

    if backend == "openai":
        model = cfg["openai"]["model"]
        temperature = float(cfg["openai"].get("temperature", 0.7))
        llm = ChatOpenAI(model=model, temperature=temperature)
        name = f"openai:{model}"
        return llm, name

    if backend == "huggingface_hub":
        repo_id = cfg["huggingface_hub"]["repo_id"]
        temperature = float(cfg["huggingface_hub"].get("temperature", 0.7))
        max_new_tokens = int(cfg["huggingface_hub"].get("max_new_tokens", 400))
        llm = HuggingFaceHub(
            repo_id=repo_id,
            model_kwargs={"temperature": temperature, "max_new_tokens": max_new_tokens}
        )
        name = f"hf_hub:{repo_id}"
        return llm, name

    # Default: local HF model
    repo_id = cfg["hf_local"]["repo_id"]
    temperature = float(cfg["hf_local"].get("temperature", 0.7))
    max_new_tokens = int(cfg["hf_local"].get("max_new_tokens", 400))

    tok = AutoTokenizer.from_pretrained(repo_id)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
    gen = pipeline(
        "text2text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    llm = HuggingFacePipeline(pipeline=gen)
    name = f"hf_local:{repo_id}"
    return llm, name
