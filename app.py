import os
import time
import base64
import gradio as gr
from pathlib import Path

from modules.llm_factory import make_llm, load_config
from modules.rag_manager import retrieve, add_to_kb, ingest_files
from modules.search_tool import search_web
from modules.analytics import estimate_word_count, suggest_hashtags, readability_hint

from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from modules.visuals import generate_visual_openai  # safe to import even if you don't use it

# ===========================
# 🔑 API KEYS (set via env or here for testing)
# ===========================
# os.environ["OPENAI_API_KEY"] = "your-openai-key"
# os.environ["TAVILY_API_KEY"] = "your-tavily-key"   # only if you use search

CFG = load_config()
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

# ===========================
# 🧠 Prompt
# ===========================
POST_TEMPLATE = """
You are a skilled {platform} content creator.

Topic: {topic}
Audience: {audience}
Tone: {tone}
Platform: {platform}
Post style: {post_type}
Length preference: {length_instruction}

Use the following context (if provided):
{retrieved_context}

Write a {post_type} style post that is {length_instruction}, clear, and tailored for {platform}.
Avoid repeating the input directly. Make it natural, insightful, and value-driven.
"""

prompt = PromptTemplate.from_template(POST_TEMPLATE)

def length_instruction(platform: str, custom_length: int | None) -> str:
    if custom_length and custom_length > 0:
        return f"around {int(custom_length)} words"
    pl = (platform or "").lower()
    if pl == "linkedin":
        return "short-form post under 280 words"
    if pl == "blog":
        return "long-form post of 700 to 900 words"
    return "medium-length post"

# Init LLM
print("🔧 Initializing LLM backend from config.yaml ...")
LLM, LLM_NAME = make_llm(CFG)
print(f"✅ LLM ready: {LLM_NAME}")

# Chain (modern LangChain style)
parser = StrOutputParser()
chain = prompt | LLM | parser

def _save_txt(post_text: str) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = OUTPUTS_DIR / f"post_{ts}.txt"
    path.write_text(post_text, encoding="utf-8")
    return str(path)

# ===========================
# 🤖 Generate Post
# ===========================
def generate_post(platform, topic, audience, tone, post_type, custom_length,
                  use_search, use_kb, kb_query, approve_kb,
                  want_visual, visual_type, visual_prompt, visual_size):

    # Build context (search + KB)
    length = length_instruction(platform, custom_length)
    context_blocks = []

    if use_search:
        web = search_web(topic)
        if web:
            context_blocks.append("Recent links:\n" + web)

    if use_kb and kb_query:
        hits = retrieve(kb_query, k=4)
        if hits:
            context_blocks.append("From your prior posts:\n" + "\n---\n".join(hits))

    retrieved_context = "\n\n".join(context_blocks) if context_blocks else ""

    # Generate post
    inputs = {
        "platform": platform,
        "topic": topic,
        "audience": audience,
        "tone": tone,
        "post_type": post_type,
        "length_instruction": length,
        "retrieved_context": retrieved_context
    }

    try:
        post = chain.invoke(inputs)
    except Exception as e:
        return f"❌ Error generating post: {e}", "", "", None

    # Insights
    insights = f"Words: {estimate_word_count(post)} | {readability_hint(post)}\nHashtags: {suggest_hashtags(topic)}"
    model_info = f"Model: {LLM_NAME}"

    # Optionally save to KB
    if approve_kb:
        try:
            add_to_kb([post])
            insights += "\n✓ Saved to knowledge base."
        except Exception as e:
            insights += f"\n⚠️ Failed to save to KB: {e}"

    # Optionally generate a visual
    image_path = None
    if want_visual:
        # Build a reasonable prompt if none provided
        effective_prompt = visual_prompt.strip() if visual_prompt else (
            f"{visual_type} illustrating: {topic}. Clean, modern style suitable for a {platform} post."
        )
        try:
            image_path = generate_visual_openai(effective_prompt, size=visual_size)
        except Exception as e:
            insights += f"\n⚠️ Visual generation failed: {e}"

    return post, insights, model_info, image_path

# ===========================
# 💾 Save Post as .txt (after reviewing)
# ===========================
def save_post_as_txt(post_text):
    if not post_text or not post_text.strip():
        return None, "Nothing to save."
    try:
        path = _save_txt(post_text)
        return path, f"Saved to {path}"
    except Exception as e:
        return None, f"Error saving: {e}"

# ===========================
# 📚 KB ingest
# ===========================
def upload_files(files):
    try:
        if not files:
            return "No files selected."
        paths = [f.name for f in files]
        ok = ingest_files(paths)
        return "Added to KB." if ok else "No files added."
    except Exception as e:
        return f"❌ Error ingesting files: {e}"

# ===========================
# 🖼️ UI
# ===========================
def build_ui():
    # Theme & title
    theme = gr.themes.Soft()
    title = CFG["app"]["title"]
    desc = CFG["app"]["description"]

    with gr.Blocks(title=title, theme=theme, css="""
        .desc { opacity: 0.9; }
    """) as demo:

        gr.Markdown(f"# {title}\n<span class='desc'>{desc}</span>")
        gr.Markdown(
            "🔑 Optional keys: `OPENAI_API_KEY`, `TAVILY_API_KEY`  •  "
            "Backend in `config.yaml` → `backend: openai | huggingface_hub | hf_local`"
        )

        with gr.Tab("Generate"):
            with gr.Row():
                platform = gr.Dropdown(["LinkedIn", "Blog"], label="Platform", value="LinkedIn")
                post_type = gr.Dropdown(
                    ["Personal journey / story", "Technical / educational", "Thought leadership / opinion",
                     "Industry news / summary", "Motivational / advice", "Celebration / announcement"],
                    label="Post style",
                    value="Technical / educational"
                )
            topic = gr.Textbox(label="Topic", placeholder="e.g., RAG in production for insurance claims")
            with gr.Row():
                audience = gr.Textbox(label="Audience", value="engineering managers and product leaders")
                tone = gr.Textbox(label="Tone", value="professional and optimistic")
                custom_length = gr.Number(label="Target word count (optional)", value=0)

            with gr.Accordion("Context options", open=False):
                with gr.Row():
                    use_search = gr.Checkbox(label="Add web context (Tavily)", value=False)
                    use_kb = gr.Checkbox(label="Use your knowledge base (RAG)", value=True)
                kb_query = gr.Textbox(label="KB query", placeholder="e.g., my prior posts on GenAI + claims")
                approve_kb = gr.Checkbox(label="After generation, save this post to KB", value=False)

            with gr.Accordion("Visuals (optional)", open=False):
                want_visual = gr.Checkbox(label="Generate a visual (image/diagram)", value=False)
                visual_type = gr.Dropdown(["image", "diagram"], value="image", label="Visual type")
                visual_prompt = gr.Textbox(label="Visual prompt (optional)", placeholder="If empty, we'll derive from topic")
                visual_size = gr.Dropdown(["1024x1024", "512x512", "256x256"], value="256x256", label="Image size")

            generate_btn = gr.Button("✍️ Generate", variant="primary")

            out_post = gr.Textbox(label="Draft", lines=14, show_copy_button=True)
            out_insights = gr.Textbox(label="Insights", lines=3)
            out_model = gr.Textbox(label="Runtime", lines=1)
            out_image = gr.Image(label="Generated visual (if any)", type="filepath")

            # Save controls
            with gr.Row():
                save_txt_btn = gr.Button("💾 Save as .txt")
                saved_file = gr.File(label="Download file")
                save_status = gr.Markdown("")

            # Wire actions
            generate_btn.click(
                fn=generate_post,
                inputs=[platform, topic, audience, tone, post_type, custom_length,
                        use_search, use_kb, kb_query, approve_kb,
                        want_visual, visual_type, visual_prompt, visual_size],
                outputs=[out_post, out_insights, out_model, out_image]
            )

            save_txt_btn.click(
                fn=save_post_as_txt,
                inputs=[out_post],
                outputs=[saved_file, save_status]
            )

            gr.Examples(
                examples=[
                    ["LinkedIn", "Technical / educational", "Vector search vs keyword search", "data engineers"],
                    ["LinkedIn", "Personal journey / story", "Imposter syndrome in a new role", "engineers & PMs"],
                    ["Blog", "Industry news / summary", "AI regulation updates this quarter", "exec audience"],
                ],
                inputs=[platform, post_type, topic, audience],
                label="Quick presets"
            )

        with gr.Tab("Knowledge Base"):
            gr.Markdown("Upload your prior posts (.txt, .md, .pdf). We’ll index them locally for RAG.")
            file_uploader = gr.File(label="Upload files", file_count="multiple", type="filepath")
            kb_btn = gr.Button("Add to KB")
            kb_status = gr.Textbox(label="Status")
            kb_btn.click(fn=upload_files, inputs=[file_uploader], outputs=[kb_status])

        with gr.Tab("Settings"):
            gr.Markdown("**Config** is in `config.yaml` — set `backend` to `openai`, `huggingface_hub`, or `hf_local`.")
            gr.Markdown("**Keys** (set as environment variables): `OPENAI_API_KEY`, `TAVILY_API_KEY`.")
            gr.Markdown(f"**Current model**: `{LLM_NAME}`")

    return demo

if __name__ == "__main__":
    print("\n🚀 Starting Smart Post Generator...")
    print("   Optional keys:")
    print("   - OPENAI_API_KEY → https://platform.openai.com/api-keys")
    print("   - TAVILY_API_KEY → https://app.tavily.com/sign-up\n")
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
    print("\n✅ If browser didn’t open: http://127.0.0.1:7860")
