#!/usr/bin/env python3
"""
screenshot_to_deepseek.py

1. Takes a screenshot
2. Sends it to a local vision model (llava) to extract the question text
3. Sends the extracted text to deepseek-r1:32b for a detailed answer

Requirements:
    pip install pillow requests

Ollama models needed:
    ollama pull llava          (or llava:13b / llava-llama3 for better OCR)
    ollama pull deepseek-r1:32b

Usage:
    python screenshot_to_deepseek.py
    python screenshot_to_deepseek.py --delay 3
    python screenshot_to_deepseek.py --region
    python screenshot_to_deepseek.py --vision-model llava-llama3
    python screenshot_to_deepseek.py --solver-model deepseek-r1:7b
"""

import argparse
import base64
import sys
import time
from io import BytesIO

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: run  pip install requests")

try:
    from PIL import ImageGrab, Image
except ImportError:
    sys.exit("Missing dependency: run  pip install pillow")


OLLAMA_HOST = "http://localhost:11434"

# ── screenshot helpers ────────────────────────────────────────────────────────

def capture_fullscreen() -> Image.Image:
    img = ImageGrab.grab()
    print(f"[screenshot] full screen  ({img.width}×{img.height})")
    return img


def capture_region() -> Image.Image:
    print("Enter the region to capture (pixels):")
    try:
        left   = int(input("  left   : "))
        top    = int(input("  top    : "))
        right  = int(input("  right  : "))
        bottom = int(input("  bottom : "))
    except ValueError:
        sys.exit("Invalid coordinates.")
    img = ImageGrab.grab(bbox=(left, top, right, bottom))
    print(f"[screenshot] region  ({img.width}×{img.height})")
    return img


def image_to_base64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── ollama helpers ────────────────────────────────────────────────────────────

def ollama_vision(b64_image: str, prompt: str, model: str) -> str:
    """Send image + prompt to a vision model, return text."""
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [b64_image],
        "stream": False,
    }
    print(f"[vision] querying {model} …")
    try:
        r = requests.post(url, json=payload, timeout=180)
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit(f"[error] Cannot reach Ollama at {OLLAMA_HOST}. Is 'ollama serve' running?")
    except requests.exceptions.HTTPError as e:
        sys.exit(f"[error] Ollama HTTP {e.response.status_code}: {e.response.text}")
    return r.json().get("response", "").strip()


def ollama_text(prompt: str, model: str) -> str:
    """Send a text-only prompt, stream tokens to stdout, return full response."""
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
    }
    print(f"[solver] querying {model} …\n")
    print("─" * 60)

    full = []
    try:
        with requests.post(url, json=payload, timeout=300, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                import json
                chunk = json.loads(line)
                token = chunk.get("response", "")
                print(token, end="", flush=True)
                full.append(token)
                if chunk.get("done"):
                    break
    except requests.exceptions.ConnectionError:
        sys.exit(f"\n[error] Cannot reach Ollama at {OLLAMA_HOST}.")
    except requests.exceptions.HTTPError as e:
        sys.exit(f"\n[error] Ollama HTTP {e.response.status_code}: {e.response.text}")

    print("\n" + "─" * 60)
    return "".join(full).strip()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Screenshot → vision OCR → DeepSeek solver"
    )
    parser.add_argument("--vision-model", default="llava",
        help="Vision model for OCR (default: llava). Try llava-llama3 for better results.")
    parser.add_argument("--solver-model", default="deepseek-r1:32b",
        help="Text model for answering (default: deepseek-r1:32b).")
    parser.add_argument("--delay", type=float, default=0,
        help="Seconds to wait before capturing (lets you switch windows).")
    parser.add_argument("--region", action="store_true",
        help="Capture a specific screen region.")
    parser.add_argument("--save", metavar="PATH",
        help="Save the screenshot to a file (e.g. shot.png).")
    args = parser.parse_args()

    # ── 1. Screenshot ──────────────────────────────────────────────────────
    if args.delay > 0:
        print(f"[screenshot] capturing in {args.delay:.0f}s …")
        time.sleep(args.delay)

    img = capture_region() if args.region else capture_fullscreen()

    if args.save:
        img.save(args.save)
        print(f"[screenshot] saved → {args.save}")

    b64 = image_to_base64(img)

    # ── 2. Vision: extract question text ──────────────────────────────────
    ocr_prompt = (
        "You are an OCR and question-extraction assistant. "
        "Look at this screenshot and extract ONLY the math or academic question(s) visible. "
        "Reproduce the question text exactly, including all numbers, equations, and instructions. "
        "Do NOT answer the question. Do NOT add commentary. Just output the raw question text."
    )

    extracted = ollama_vision(b64, ocr_prompt, args.vision_model)

    print("\n[extracted question]\n" + "─" * 60)
    print(extracted)
    print("─" * 60 + "\n")

    if not extracted:
        sys.exit("[error] Vision model returned empty text. Try a different --vision-model.")

    # ── 3. Solver: send to DeepSeek ───────────────────────────────────────
    solver_prompt = (
        "You are a helpful math tutor. Solve the following question step by step, "
        "showing all work clearly. Give the final answer explicitly at the end.\n\n"
        f"Question:\n{extracted}"
    )

    print("[answer]")
    ollama_text(solver_prompt, args.solver_model)


if __name__ == "__main__":
    main()
