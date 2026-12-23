import os

from google import genai


def load_env(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Reads KEY=VALUE lines from .env into os.environ (existing variables win)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    os.environ.setdefault(k.strip(), v)


load_env()

# Бере ключ автоматично зі змінної середовища GEMINI_API_KEY (з файлу .env)
client = genai.Client()

for model in client.models.list():
    print(model.name, "-", model.display_name)
