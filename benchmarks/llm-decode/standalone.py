"""Protocol v2 single-slot comparison of standalone Nanbeige4.3 deployments."""
import argparse
import grp
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import dflash2 as host
import run

HERE = Path(__file__).parent
EDGE = "TensorRT Edge-LLM v0.12.1@23aa9e4da4a549f15cf0357e0ab1b1d26071132e + TensorRT 11.4.1.31"
SOURCE = "Nanbeige/Nanbeige4.3-3B@2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"
GGUF = "Nanbeige4.3-3B-Q4_K_M.gguf"
FLAGS = "-c 2048 -np 1 -ngl 999 -ub 128 -b 512 -fa on --cache-ram 0 --no-context-shift -lv 4"
EDGE_FLAGS = "build1 standalone, batch 1, input 512, KV 2048, FP16 KV, CUDA graphs"
LIMIT = 256


def workload(port):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(port / "build1/tokenizer.json"))
    system = (HERE / "system_prompt.txt").read_text().strip()
    prompts = (HERE / "prompts.txt").read_text().splitlines()
    # Fixed system + user branch of the provider's non-thinking template.
    def render(question):
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{question}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = [tok.encode(render(q.strip()), add_special_tokens=False).ids for q in prompts if q.strip()]
    if len(ids) != 24 or max(map(len, ids)) > 512:
        raise ValueError("expected the 24-turn workload within the engine profile")
    return tok, ids


def request(rec, i, ids, edge, tok, abort):
    body = dict(prompt=ids, temperature=0, top_k=1, max_tokens=LIMIT, stream=True,
                stream_options={"include_usage": True})
    body["reuse_context" if edge else "cache_prompt"] = False
    req = urllib.request.Request(host.URL + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    parts, usage, timings = [], {}, {}
    finish = None
    complete = False
    rec.write("request_sent", turn=i, prompt_tokens=len(ids))
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            if abort:
                raise RuntimeError(abort[0])
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                complete = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError("stream_error")
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices", []):
                text = choice.get("text") or ""
                if text:
                    if not parts:
                        rec.write("first_token", turn=i)
                    rec.write("chunk", turn=i)
                    parts.append(text)
                finish = choice.get("finish_reason") or finish
    rec.write("response_done", turn=i, finish=finish, usage=usage, timings=timings,
              complete=complete)
    output = "".join(parts)
    n = len(tok.encode(output, add_special_tokens=False).ids)
    flags = []
    if not complete:
        flags.append("incomplete_stream")
    if finish != "stop":
        flags.append(finish or "missing_finish")
    if not output.strip():
        flags.append("empty")
    if re.search(r"</?think>|^We (need|should) (to )?(answer|respond)", output.strip(), re.I):
        flags.append("reasoning")
    if re.search(r"(.{12,}?)\1{3,}", output, re.S):
        flags.append("loop")
    if usage.get("prompt_tokens") != len(ids):
        flags.append("prompt_count_mismatch")
    cached = timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if cached is None:
        flags.append("cache_unverified")
    elif cached:
        flags.append("unexpected_reuse")
    fact = bool(re.search(host.FACTS[i], output, re.I)) if i in host.FACTS else None
    rec.write("terminal", turn=i, status="failed" if flags else "succeeded", reasons=flags,
              digest=hashlib.sha256(output.encode()).hexdigest(), fact=fact,
              visible_tokens=n, cached=cached)
    return not any(k in flags for k in ("prompt_count_mismatch", "cache_unverified",
                                         "unexpected_reuse", "empty"))


def start_llama():
    folder = Path(os.getenv("MODELS_DIR", Path.home() / "models")) / "nanbeige"
    return host.docker("run", "-d", "--pull=never", "--runtime", "nvidia",
                       "--user", f"{os.getuid()}:{os.getgid()}",
                       "--group-add", str(grp.getgrnam("video").gr_gid),
                       "--group-add", str(grp.getgrnam("render").gr_gid),
                       "-e", "HOME=/tmp", "-e", "NVIDIA_DISABLE_REQUIRE=1",
                       "-p", "127.0.0.1:8000:8080", "-v", f"{folder.resolve()}:/models:ro",
                       host.IMAGE, "-m", "/models/" + GGUF, "--host", "0.0.0.0",
                       "--port", "8080", *FLAGS.split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=["q4-before", "edge", "q4-after"])
    p.add_argument("--port-dir", type=Path, required=True)
    p.add_argument("--other-load", required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--trim-client", action="store_true",
                   help="return unused tokenizer setup memory to glibc before preflight")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    edge = a.label == "edge"
    tok, prompts = workload(a.port_dir)
    if a.trim_client:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    if a.out.exists() or a.out.with_suffix(".log").exists():
        p.error("use a fresh output path")
    if host.docker("ps", "-q") or run.read_first_line(host.SENSORS["gpu_load"]) != "0":
        p.error("expected idle GPU and no running containers")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            p.error("port in use")
    if (run.power_mode() or {}).get("name") != "MAXN_SUPER":
        p.error("expected MAXN_SUPER")
    mem = run.meminfo()
    if mem["MemAvailable"] < 4900000 or mem["SwapFree"] < 1250 * 1024:
        p.error("insufficient pre-load headroom")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rec = run.Recorder(a.out)
    log = a.out.with_suffix(".log")
    stop, abort = threading.Event(), []
    pid = cid = proc = None
    rec.write("run_start", protocol_version=2, scope="component", label=a.label,
              date=run.date.today().isoformat(), model="Nanbeige4.3-3B RTN INT4 g128" if edge else GGUF,
              model_source=SOURCE if edge else host.TARGET, binary=EDGE if edge else host.IMAGE,
              server_args=EDGE_FLAGS if edge else FLAGS, temperature=0, max_tokens=LIMIT,
              other_load=a.other_load, l4t=run.read_first_line("/etc/nv_tegra_release"),
              power_mode=run.power_mode(), n_prompts=len(prompts), workload="standalone", trim_client=a.trim_client,
              input_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())

    def sample():
        while not stop.wait(.5):
            reason = host.snapshot(rec, pid, context=True)
            if run.meminfo()["MemAvailable"] < 1500 * 1024:
                reason = "low_memory"
            if reason and not abort:
                abort.append(reason)
                if proc is not None and proc.poll() is None:
                    proc.terminate()

    monitor = threading.Thread(target=sample)
    host.snapshot(rec, None)
    monitor.start()
    attempted = 0
    try:
        rec.write("launch")
        if edge:
            with log.open("wb") as f:
                proc = subprocess.Popen([sys.executable, HERE / "serve_edge.py", a.port_dir],
                                        stdout=f, stderr=subprocess.STDOUT)
            pid = proc.pid
            for _ in range(90):
                if abort or proc.poll() is not None:
                    raise RuntimeError("load_failed")
                try:
                    with urllib.request.urlopen(host.URL + "/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("startup_timeout")
        else:
            cid = start_llama()
            pid = host.docker("inspect", "-f", "{{.State.Pid}}", cid)
            host.wait_ready(cid, abort)
        rec.write("ready")
        if a.audit:
            with a.out.with_suffix(".loaded.json").open("w") as out:
                subprocess.run(["bash", a.audit, "--tegra-secs", "2"], stdout=out,
                               env={**os.environ, "PATH": "/usr/bin:/bin"}, check=True)
        for i, ids in enumerate(prompts):
            if abort:
                raise RuntimeError(abort[0])
            attempted += 1
            try:
                ok = request(rec, i, ids, edge, tok, abort)
            except Exception as exc:
                status = "timed_out" if isinstance(exc, TimeoutError) else "failed"
                rec.write("terminal", turn=i, status=status, reasons=[type(exc).__name__])
                raise
            if not ok:
                raise RuntimeError("request_validation_failed")
        rec.write("workload_end")
    except BaseException as exc:
        rec.write("abort", reason=abort[0] if abort else type(exc).__name__)
        raise
    finally:
        for i in range(attempted, len(prompts)):
            rec.write("terminal", turn=i, status="cancelled", reasons=["not_attempted"])
        try:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=90)
            if cid:
                host.docker("stop", "--timeout", "-1", cid)
                with log.open("w") as f:
                    subprocess.run(["docker", "logs", cid], stdout=f,
                                   stderr=subprocess.STDOUT, check=True)
                host.docker("rm", cid)
        except Exception as exc:
            rec.write("abort", reason="cleanup_" + type(exc).__name__)
            raise
        finally:
            stop.set()
            monitor.join()
            host.snapshot(rec, None)
            rec.write("run_end", power_mode=run.power_mode(), warnings=abort)
            rec.close()


if __name__ == "__main__":
    main()
