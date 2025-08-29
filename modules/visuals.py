import os, base64, time
from pathlib import Path

def generate_visual_openai(prompt: str, size: str = "1024x1024") -> str:
    """
    Uses OpenAI Images API to generate a visual and stores it under ./outputs/.
    Requires OPENAI_API_KEY to be set.
    """
    from openai import OpenAI
    client = OpenAI()

    resp = client.images.generate(
        model="dall-e-2",
        prompt=prompt,
        size=size
    )
    b64 = resp.data[0].b64_json
    img_bytes = base64.b64decode(b64)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"visual_{ts}.png"
    with open(path, "wb") as f:
        f.write(img_bytes)
    return str(path)
