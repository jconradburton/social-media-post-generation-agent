import os
from typing import List, Optional
import yaml
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

CONFIG_PATH = os.getenv("POSTGEN_CONFIG", "config.yaml")

def load_config(path: Optional[str] = None):
    path = path or CONFIG_PATH
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_embeddings(cfg=None):
    cfg = cfg or load_config()
    model = cfg["embeddings"]["model"]
    return HuggingFaceEmbeddings(model_name=model)

def _split_docs(docs_texts: List[str]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120, separators=["\n\n", "\n", " ", ""]
    )
    texts = []
    for t in docs_texts:
        texts.extend(splitter.split_text(t))
    return texts

def _chroma(kb_dir="kb", index_name="posts"):
    os.makedirs(kb_dir, exist_ok=True)
    persist_directory = os.path.join(kb_dir, index_name)
    return persist_directory

def init_vectorstore(kb_dir="kb", index_name="posts"):
    # For Chroma we don’t need to precreate; will instantiate as needed
    return True

def add_to_kb(texts, kb_dir="kb", index_name="posts"):
    emb = get_embeddings()
    persist_directory = _chroma(kb_dir, index_name)
    # Ensure DB exists by creating/merging
    vs = Chroma(collection_name=index_name, embedding_function=emb, persist_directory=persist_directory)
    vs.add_texts(_split_docs(texts))
    vs.persist()
    return True

def ingest_files(paths: List[str], kb_dir: str = "kb", index_name: str = "posts"):
    """
    Ingests .txt, .md, and .pdf files into the FAISS knowledge base.
    Returns True if at least one file was added.
    """
    collected_texts: List[str] = []
    for p in paths:
        if not p:
            continue
        lp = p.lower()
        try:
            if lp.endswith(".txt") or lp.endswith(".md"):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    collected_texts.append(f.read())
            elif lp.endswith(".pdf"):
                loader = PyPDFLoader(p)
                pages = loader.load()
                collected_texts.extend([pg.page_content for pg in pages])
            # silently ignore other types
        except Exception as e:
            # don't crash on a single bad file
            print(f"[ingest_files] Skipping {p}: {e}")

    if not collected_texts:
        return False

    return add_to_kb(collected_texts, kb_dir=kb_dir, index_name=index_name)

def retrieve(query, k=4, kb_dir="kb", index_name="posts"):
    emb = get_embeddings()
    persist_directory = _chroma(kb_dir, index_name)
    if not os.path.exists(persist_directory):
        return []
    vs = Chroma(collection_name=index_name, embedding_function=emb, persist_directory=persist_directory)
    docs = vs.similarity_search(query, k=k)
    return [d.page_content for d in docs]
