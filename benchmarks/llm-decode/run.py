#!/usr/bin/env python3
"""Collect LLM latency events from a running llama-server.

Sends every prompt in prompts.txt once, in order, with the same system prompt
and temperature 0, and writes a JSONL event stream. It does no arithmetic:
analyze.py turns the events into percentiles.

Events written (one JSON object per line):
  run_start      metadata for the result file (see docs/methodology.md)
  request_sent   turn index and a monotonic timestamp
  first_token    first streamed token (answer or reasoning text)
  response_done  timestamp, finish reason, stream flags and server timings
  mem            /proc/meminfo values, sampled every 0.5 s during the run
  run_end

Response text is not stored.

Usage:
  python3 run.py --label nanbeige-q4 --model "<file>" --model-source "<repo>" \
      --binary "<image or commit>" --other-load "none" --out ../raw/x.jsonl
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))


def read_first_line(path):
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return None


def power_mode():
    """Return the nvpmodel mode id and name without sudo.

    `sudo nvpmodel -q` is the documented way; agents have no sudo, so this
    reads the mode id nvpmodel stores and looks its name up in nvpmodel.conf.
    """
    status = read_first_line("/var/lib/nvpmodel/status")  # e.g. "pmode:0002"
    if not status or ":" not in status:
        return None
    mode_id = int(status.split(":")[1])
    name = None
    try:
        with open("/etc/nvpmodel.conf") as f:
            for line in f:
                line = line.strip()
                if line.startswith("< POWER_MODEL ") and f"ID={mode_id} " in line:
                    name = line.split("NAME=")[1].split()[0]
    except OSError:
        pass
    return {"id": mode_id, "name": name, "source": "/var/lib/nvpmodel/status"}


def meminfo():
    wanted = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            if key in wanted:
                out[key] = int(rest.split()[0])  # kB
    return out


class Recorder:
    def __init__(self, path):
        self.f = open(path, "w")
        self.lock = threading.Lock()

    def write(self, event, **fields):
        rec = {"event": event, "t": time.monotonic(), **fields}
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def close(self):
        self.f.close()


def sample_memory(rec, stop):
    while not stop.is_set():
        rec.write("mem", **meminfo())
        stop.wait(0.5)


def one_turn(rec, endpoint, system_prompt, prompt, turn, max_tokens, *, observe=None,
             cache_prompt=True, timeout=600):
    body = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    rec.write("request_sent", turn=turn)
    got_first = False
    has_content = False
    has_reasoning = False
    tail = ""
    timings = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "timings" in chunk:
                timings = chunk["timings"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                if not got_first and (delta.get("content") or delta.get("reasoning_content")):
                    rec.write("first_token", turn=turn)
                    got_first = True
                content = delta.get("content") or ""
                if observe and content:
                    observe(content)
                has_content |= bool(content.strip())
                # Some templates put reasoning tags in the content stream.
                # Keep just enough overlap to detect tags split across chunks.
                window = tail + content
                has_reasoning |= bool(delta.get("reasoning_content")) or (
                    "<think>" in window or "</think>" in window
                )
                tail = window[-7:]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    result = dict(finish_reason=finish, timings=timings, has_content=has_content,
                  has_reasoning=has_reasoning)
    rec.write("response_done", turn=turn, **result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--endpoint", default="http://localhost:8000")
    p.add_argument("--label", required=True, help="configuration name, e.g. nanbeige-q4")
    p.add_argument("--model", required=True, help="model file name and quantization")
    p.add_argument("--model-source", required=True, help="where the model file comes from")
    p.add_argument("--binary", required=True, help="llama.cpp build: image digest or commit")
    p.add_argument("--server-args", default="", help="llama-server arguments, for the record")
    p.add_argument("--other-load", required=True, help="what else was running")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    p.add_argument("--system-prompt", default=os.path.join(HERE, "system_prompt.txt"))
    p.add_argument("--out", required=True, help="JSONL output path (keep under benchmarks/raw/)")
    a = p.parse_args()

    with open(a.system_prompt) as f:
        system_prompt = f.read().strip()  # byte-identical on every request
    with open(a.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rec = Recorder(a.out)
    rec.write(
        "run_start",
        date=date.today().isoformat(),
        l4t=read_first_line("/etc/nv_tegra_release"),
        power_mode=power_mode(),
        label=a.label,
        model=a.model,
        model_source=a.model_source,
        binary=a.binary,
        server_args=a.server_args,
        other_load=a.other_load,
        loadavg=read_first_line("/proc/loadavg"),
        temperature=0,
        max_tokens=a.max_tokens,
        n_prompts=len(prompts),
    )
    stop = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(rec, stop), daemon=True)
    sampler.start()
    try:
        for i, prompt in enumerate(prompts):
            one_turn(rec, a.endpoint, system_prompt, prompt, i, a.max_tokens)
    finally:
        stop.set()
        sampler.join()
        rec.write("run_end")
        rec.close()


if __name__ == "__main__":
    main()
