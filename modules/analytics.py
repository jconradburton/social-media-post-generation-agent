import re

def estimate_word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))

def suggest_hashtags(topic: str, n: int = 6) -> str:
    words = re.findall(r"[A-Za-z0-9]+", topic)
    tags = [f"#{w.capitalize()}" for w in words if len(w) > 2]
    return " ".join(tags[:n])

def readability_hint(text: str) -> str:
    wc = estimate_word_count(text)
    sentences = max(1, text.count(".") + text.count("!") + text.count("?"))
    avg = wc / sentences
    if avg > 30:
        return "Long sentences detected; consider shorter sentences for LinkedIn."
    if avg < 10:
        return "Very short sentences; consider adding detail for blog posts."
    return "Balanced sentence length."
