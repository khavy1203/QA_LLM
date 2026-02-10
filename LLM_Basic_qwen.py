import requests
import json
import sys

def stream_ollama(prompt, model="qwen2.5:3b"):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True
    }

    with requests.post(url, json=payload, stream=True) as r:
        r.raise_for_status()

        for line in r.iter_lines():
            if not line:
                continue

            data = json.loads(line.decode("utf-8"))

            if "response" in data:
                # in ra từng token / chunk ngay lập tức
                print(data["response"], end="", flush=True)

            if data.get("done", False):
                print()  # xuống dòng khi xong
                break


if __name__ == "__main__":
    prompt = "Explain why naive LLM-based QA suffers from hallucination."
    stream_ollama(prompt)
