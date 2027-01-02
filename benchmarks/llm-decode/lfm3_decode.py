#!/usr/bin/env python3
"""Protocol-v2 LFM3 decode / drafter collector and summarizer for llama.cpp.

Run mode mirrors ``benchmarks/llm-decode/dflash2.py`` + ``run.py``:
launches the pinned llama.cpp image with the selected LFM3 target GGUF and
optional DFlash2/DSpark draft GGUF, runs the 24 spoken prompts from
``prompts.txt`` (Turn 0 cold, Turns 1-23 warm) with ``temperature=0`` and
``enable_thinking=False``, and writes a protocol-v2 JSONL event stream.
Server responses are never stored in the JSONL; the optional
``--save-replies`` file (under a local scratch directory outside git) stores
per-turn text for greedy comparison.

Smoke mode (``--smoke-only [--write-runtime-env PATH]``) starts the pinned
llama-server container, waits for ``/health``, sends one tiny greedy completion,
verifies GPU offload in the saved server log and inspects Docker OOM/exit state
before removing the container, then optionally writes ``LLAMA_IMAGE=<image>``
atomically to ``--write-runtime-env``.

Summary mode (``--summarize <run.jsonl> [--reference <ref>]``) prints a JSON
object plus a concise table with warm percentiles, cold Turn 0 latencies,
output sanity counts (/23), memory/swap/OC3 peaks, warm-only draft acceptance
from per-turn timing records and exact greedy reply matches (turn + prompt
SHA-256 verified).

Pure Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import grp
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

IMAGE = ("ghcr.io/ggml-org/llama.cpp@sha256:"
         "48b1b70584dddab6823b23d9cb7c1dc6ecf4559ba44d30ae6fc623bf6009e4f3")
PINNED_PROMPTS_DIR = Path(__file__).resolve().parent
LIMIT_DEFAULT = 256
COLD_LOAD_TIMEOUT_S = 120
LOOP_RE = re.compile(r"(.{12,}?)\1{3,}", re.S)
OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU")
DRAFT_ACCEPT_RE = re.compile(
    r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\),\s*mean len\s*=\s*([\d.]+)")
DRAFT_STATS_MEAN_RE = re.compile(r"#mean acc len\s*=\s*([\d.]+)")
DRAFT_NMAX_RE = re.compile(r"\bn_max=(\d+)")

SYS = Path("/sys")
SENSORS: dict[str, Path] = {
    "gpu_hz": SYS / "class/devfreq/17000000.gpu/cur_freq",
    "emc_hz": SYS / "class/devfreq/bwmgr/cur_freq",
    "gpu_load": SYS / "devices/platform/17000000.gpu/load",
}
for _zone in SYS.glob("class/thermal/thermal_zone*"):
    try:
        _type = (_zone / "type").read_text().strip()
    except OSError:
        _type = _zone.name
    SENSORS[_type or _zone.name] = _zone / "temp"
for _cpu in SYS.glob("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
    SENSORS[_cpu.parent.parent.name + "_khz"] = _cpu
for _counter in SYS.glob("class/hwmon/*/oc*_event_cnt"):
    SENSORS[_counter.name] = _counter


# ---------------------------------------------------------------------------
# Small helpers (protocol-v2 compatible)
# ---------------------------------------------------------------------------

def read_first_line(path) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return None


def power_mode() -> dict | None:
    status = read_first_line("/var/lib/nvpmodel/status")
    if not status or ":" not in status:
        return None
    try:
        mode_id = int(status.split(":")[1])
    except ValueError:
        return None
    name = None
    try:
        with open("/etc/nvpmodel.conf", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("< POWER_MODEL ") and f"ID={mode_id} " in line:
                    name = line.split("NAME=")[1].split()[0]
    except OSError:
        pass
    return {"id": mode_id, "name": name, "source": "/var/lib/nvpmodel/status"}


def meminfo() -> dict[str, int]:
    wanted = ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree")
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                key, rest = line.split(":", 1)
                if key in wanted:
                    out[key] = int(rest.split()[0])
    except OSError:
        pass
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def percentile(values, q: float):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(float(vals[0]), 2)
    k = (len(vals) - 1) * (q / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(float(vals[int(k)]), 2)
    return round(float(vals[lo] + (vals[hi] - vals[lo]) * (k - lo)), 2)


class Recorder:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, event: str, **fields):
        rec = {"event": event, "t": time.monotonic(), **fields}
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def close(self):
        self.f.close()


def docker(*args: str, timeout: float | None = 90) -> str:
    return subprocess.check_output(
        ["docker", *args], text=True, timeout=timeout).strip()


# ---------------------------------------------------------------------------
# Sensors / process sampling
# ---------------------------------------------------------------------------

def read_drm_driver_kib(pid) -> int | None:
    if not pid:
        return None
    clients: dict[str, int] = {}
    try:
        fdinfo = Path(f"/proc/{pid}/fdinfo")
        fds = list(fdinfo.glob("*"))
    except OSError:
        return None
    for fd in fds:
        try:
            fields = dict(
                line.split(":", 1)
                for line in fd.read_text(errors="replace").splitlines()
                if line.startswith("drm-"))
        except OSError:
            continue
        sizes = [
            int(v.split()[0]) for k, v in fields.items()
            if k.startswith("drm-resident-") and v.endswith("KiB")
        ]
        if sizes and "drm-client-id" in fields:
            clients[fields["drm-client-id"]] = sum(sizes)
    return sum(clients.values()) if clients else None


def read_proc_metrics(pid) -> dict:
    proc: dict[str, float | int] = {}
    if not pid:
        return proc
    driver = read_drm_driver_kib(pid)
    if driver is not None:
        proc["driver_kib"] = driver
    for filename in ("smaps_rollup", "status"):
        try:
            text = Path(f"/proc/{pid}/{filename}").read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            key = line.split(":")[0]
            if key in ("Pss", "RssAnon"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    proc[key] = int(parts[1])
    return proc


# ---------------------------------------------------------------------------
# Server launch / teardown
# ---------------------------------------------------------------------------

def resolve_prompt_path(explicit: str | None, filename: str) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    return PINNED_PROMPTS_DIR / filename


def server_layout(model_path: Path, draft_model_path: Path | None):
    model = model_path.resolve()
    mounts = [(model.parent, "/models")]
    model_arg = f"/models/{model.name}"
    draft_arg = None
    if draft_model_path is not None:
        draft = draft_model_path.resolve()
        if draft.parent == model.parent:
            draft_arg = f"/models/{draft.name}"
        else:
            mounts.append((draft.parent, "/draft-models"))
            draft_arg = f"/draft-models/{draft.name}"
    return model_arg, draft_arg, mounts


def build_server_args(*, context: int, spec_type: str | None,
                       draft_arg: str | None,
                       extra_server_args: list[str]) -> list[str]:
    args = [
        "-c", str(context), "-np", "1", "-ngl", "999", "-ub", "128",
        "-b", "512", "--jinja", "-lv", "4", "-fa", "on", "--cache-ram", "0",
    ]
    if draft_arg is not None:
        args += [
            "--spec-type", spec_type or "draft-dflash2",
            "--spec-draft-model", draft_arg,
            "--spec-draft-ngl", "999",
        ]
    args += list(extra_server_args or [])
    return args


def build_docker_run_args(*, image: str, port: int, model_arg: str,
                           mounts, server_args: list[str]) -> list[str]:
    try:
        video_gid = grp.getgrnam("video").gr_gid
    except KeyError:
        video_gid = None
    try:
        render_gid = grp.getgrnam("render").gr_gid
    except KeyError:
        render_gid = None
    args = [
        "run", "-d", "--pull=never", "--runtime", "nvidia",
        "--user", f"{os.getuid()}:{os.getgid()}",
    ]
    if video_gid is not None:
        args += ["--group-add", str(video_gid)]
    if render_gid is not None:
        args += ["--group-add", str(render_gid)]
    args += [
        "-e", "HOME=/tmp",
        "-e", "NVIDIA_DISABLE_REQUIRE=1",
        "-p", f"127.0.0.1:{port}:8080",
    ]
    # Honor a supervising wrapper's Docker resource/accounting environment.
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_MEM"):
        args += ["--memory", os.environ["ANIMULA_WATCHDOG_DOCKER_MEM"]]
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_SWAP"):
        args += ["--memory-swap", os.environ["ANIMULA_WATCHDOG_DOCKER_SWAP"]]
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_OOM_ADJ"):
        args += ["--oom-score-adj",
                 os.environ["ANIMULA_WATCHDOG_DOCKER_OOM_ADJ"]]
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_LABEL"):
        args += ["--label", os.environ["ANIMULA_WATCHDOG_DOCKER_LABEL"]]
    for host_dir, container_dir in mounts:
        args += ["-v", f"{host_dir}:{container_dir}:ro"]
    args += [
        image, "-m", model_arg,
        "--host", "0.0.0.0", "--port", "8080",
        *server_args,
    ]
    return args


def wait_ready(cid: str, abort: list, url: str, timeout_s: float = COLD_LOAD_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if abort:
            raise RuntimeError(abort[0])
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            try:
                running = docker("inspect", "-f", "{{.State.Running}}", cid)
            except subprocess.SubprocessError:
                running = "false"
            if running != "true":
                raise RuntimeError("load_failed")
            time.sleep(1)
    raise TimeoutError("startup_timeout")


def docker_state(cid: str) -> dict:
    """Inspect Docker State.OOMKilled/ExitCode before removal."""
    state = {"ok": False, "oom_killed": None, "exit_code": None,
             "error": None}
    try:
        out = docker(
            "inspect", "-f",
            "{{.State.OOMKilled}} {{.State.ExitCode}}",
            cid, timeout=30)
    except Exception as exc:  # noqa: BLE001
        state["error"] = f"{type(exc).__name__}: {exc}"
        return state
    parts = out.strip().split()
    if len(parts) >= 1:
        state["oom_killed"] = parts[0].strip().lower() == "true"
    if len(parts) >= 2:
        try:
            state["exit_code"] = int(parts[1])
        except ValueError:
            state["exit_code"] = parts[1]
    state["ok"] = state["oom_killed"] is not None
    return state


def stop_and_capture(cid: str, log_path: Path, warnings: list[str]) -> dict:
    """Bounded graceful stop, save logs, inspect state, then rm."""
    stopped = False
    try:
        docker("stop", "-t", "30", cid, timeout=60)
        stopped = True
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_stop_" + type(exc).__name__)
        try:
            docker("kill", cid, timeout=30)
            warnings.append("docker_kill_fallback")
        except Exception as kill_exc:  # noqa: BLE001
            warnings.append("docker_kill_" + type(kill_exc).__name__)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            subprocess.run(["docker", "logs", cid], stdout=log,
                           stderr=subprocess.STDOUT, timeout=90)
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_logs_" + type(exc).__name__)
    state = docker_state(cid)
    if state.get("ok"):
        if state.get("oom_killed"):
            warnings.append("docker_oom_kill")
        exit_code = state.get("exit_code")
        if exit_code is not None and exit_code not in (0, 143):
            warnings.append(f"docker_exit_{exit_code}")
    try:
        docker("rm", "-f", cid, timeout=30)
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_rm_" + type(exc).__name__)
    if not stopped:
        warnings.append("docker_stop_failed")
    return state


# ---------------------------------------------------------------------------
# One streaming chat turn
# ---------------------------------------------------------------------------

def one_turn(rec: Recorder, url: str, system_prompt: str, prompt: str,
              turn: int, max_tokens: int, *, enable_thinking: bool = False,
              observe=None, cache_prompt: bool = True,
              timeout: float = 600) -> dict:
    body = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    prompt_sha = sha256_text(prompt)
    rec.write("request_sent", turn=turn, prompt_sha256=prompt_sha)
    got_first = False
    has_content = False
    has_reasoning = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tail = ""
    timings = None
    finish = None
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(payload)
            if "timings" in chunk:
                timings = chunk["timings"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                c = delta.get("content") or ""
                if rc:
                    reasoning_parts.append(rc)
                    has_reasoning = True
                if not got_first and (c or rc):
                    rec.write("first_token", turn=turn,
                               prompt_sha256=prompt_sha)
                    got_first = True
                if c:
                    if observe:
                        observe(c)
                    content_parts.append(c)
                    has_content |= bool(c.strip())
                    rec.write("chunk", turn=turn,
                               prompt_sha256=prompt_sha)
                window = tail + c
                if "<think>" in window or "</think>" in window:
                    has_reasoning = True
                tail = window[-7:]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    text = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    result = {
        "finish_reason": finish,
        "timings": timings,
        "has_content": has_content,
        "has_reasoning": bool(has_reasoning or reasoning.strip()),
        "content": text,
        "reasoning_content": reasoning,
        "saw_done": saw_done,
        "prompt_sha256": prompt_sha,
    }
    rec.write("response_done", turn=turn, finish_reason=finish,
               timings=timings, has_content=has_content,
               has_reasoning=result["has_reasoning"],
               saw_done=saw_done, prompt_sha256=prompt_sha)
    return result


# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------

def run_collection(a: argparse.Namespace) -> int:
    model_path = Path(a.model_path).expanduser()
    draft_path = Path(a.draft_model_path).expanduser() if a.draft_model_path else None
    if not model_path.is_file():
        print(f"lfm3_decode: model not found: {model_path}", file=sys.stderr)
        return 2
    if draft_path is not None and not draft_path.is_file():
        print(f"lfm3_decode: draft model not found: {draft_path}", file=sys.stderr)
        return 2
    if draft_path is not None and not a.spec_type:
        print("lfm3_decode: --draft-model-path requires --spec-type",
              file=sys.stderr)
        return 2
    if draft_path is None and a.spec_type:
        print("lfm3_decode: --spec-type requires --draft-model-path",
              file=sys.stderr)
        return 2
    prompts_path = resolve_prompt_path(a.prompts, "prompts.txt")
    system_path = resolve_prompt_path(a.system_prompt, "system_prompt.txt")
    prompts_text = prompts_path.read_text(encoding="utf-8")
    system_text = system_path.read_text(encoding="utf-8")
    system_prompt = system_text.strip()
    prompts = [line.strip() for line in prompts_text.splitlines()
               if line.strip()]
    prompts_sha256 = sha256_text(prompts_text)
    system_prompt_sha256 = sha256_text(system_text)
    url = f"http://127.0.0.1:{a.port}"
    out_path = Path(a.out).expanduser()

    # Preflight (a supervisor normally checks first; keep the collector safe too).
    if docker("ps", "-q", timeout=30):
        print("lfm3_decode: expected no running containers", file=sys.stderr)
        return 2
    load = read_first_line(SENSORS["gpu_load"]) if "gpu_load" in SENSORS else None
    if load is not None and load != "0":
        print("lfm3_decode: expected idle GPU", file=sys.stderr)
        return 2
    if (power_mode() or {}).get("name") != "MAXN_SUPER":
        print("lfm3_decode: expected MAXN_SUPER power mode", file=sys.stderr)
        return 2
    mem = meminfo()
    if mem.get("MemAvailable", 0) / 1024.0 < float(a.min_preload_avail_mib):
        print(
            f"lfm3_decode: insufficient pre-load memory: "
            f"{mem.get('MemAvailable', 0) / 1024.0:.1f} MiB available "
            f"< {float(a.min_preload_avail_mib):.1f} MiB",
            file=sys.stderr)
        return 2
    if (mem.get("SwapTotal", 0) > 0
            and mem.get("SwapFree", 0) / 1024.0 < float(a.min_swap_free_mib)):
        print(
            f"lfm3_decode: insufficient free swap: "
            f"{mem.get('SwapFree', 0) / 1024.0:.1f} MiB free "
            f"< {float(a.min_swap_free_mib):.1f} MiB",
            file=sys.stderr)
        return 2

    model_arg, draft_arg, mounts = server_layout(model_path, draft_path)
    server_args = build_server_args(
        context=a.context, spec_type=a.spec_type, draft_arg=draft_arg,
        extra_server_args=a.extra_server_arg)
    enable_thinking = str(a.enable_thinking).lower() == "true"
    model_label = model_path.name + (
        f" + {draft_path.name}" if draft_path is not None else "")

    rec = Recorder(out_path)
    stop = threading.Event()
    abort: list[str] = []
    state = {"pid": None}
    warnings: list[str] = []

    rec.write(
        "run_start", protocol_version=2, scope="component",
        label=a.label, date=date.today().isoformat(),
        model=model_label, model_source="local GGUF",
        binary=a.image, server_args=" ".join(server_args),
        other_load=a.other_load,
        l4t=read_first_line("/etc/nv_tegra_release"),
        power_mode=power_mode(),
        temperature=0, max_tokens=a.max_tokens,
        enable_thinking=enable_thinking,
        context=a.context, n_prompts=len(prompts),
        spec_type=a.spec_type,
        draft_model=(draft_path.name if draft_path is not None else None),
        extra_server_args=list(a.extra_server_arg),
        prompts_path=str(prompts_path),
        system_prompt_path=str(system_path),
        prompts_sha256=prompts_sha256,
        system_prompt_sha256=system_prompt_sha256,
        port=a.port,
        min_preload_avail_mib=float(a.min_preload_avail_mib),
        min_swap_free_mib=float(a.min_swap_free_mib),
        max_used_mib=float(a.max_used_mib),
    )

    def snapshot(rec_: Recorder, pid, *, write: bool = True):
        values = {k: read_first_line(p) for k, p in SENSORS.items()}
        mem_now = meminfo()
        mode = read_first_line("/var/lib/nvpmodel/status")
        proc = read_proc_metrics(pid)
        if write:
            rec_.write("mem", **mem_now, mode=mode, sensors=values, **proc)
        if mode != "pmode:0002":
            return "power_mode_drift"
        if mem_now.get("SwapTotal", 0) and (
                mem_now.get("SwapFree", 0) < float(a.min_swap_free_mib) * 1024):
            return "low_swap"
        if mem_now.get("MemAvailable", 0) < 512 * 1024:
            return "low_memory"
        if (mem_now.get("MemTotal", 0) - mem_now.get("MemAvailable", 0)) > (
                float(a.max_used_mib) * 1024):
            return "memory_cap"
        return None

    def sampler():
        while not stop.wait(0.5):
            reason = snapshot(rec, state["pid"])
            if reason and not abort:
                abort.append(reason)

    monitor = threading.Thread(target=sampler, daemon=True)
    initial_error = snapshot(rec, None)
    monitor.start()

    cid = None
    attempted = 0
    docker_state_info: dict = {}
    replies_handle = None
    if a.save_replies:
        replies_path = Path(a.save_replies).expanduser()
        replies_path.parent.mkdir(parents=True, exist_ok=True)
        replies_handle = open(replies_path, "w", encoding="utf-8")

    def close_replies():
        nonlocal replies_handle
        if replies_handle is not None:
            replies_handle.close()
            replies_handle = None

    try:
        if initial_error:
            abort.append(initial_error)
            raise RuntimeError(initial_error)
        run_args = build_docker_run_args(
            image=a.image, port=a.port, model_arg=model_arg, mounts=mounts,
            server_args=server_args)
        rec.write("launch", image=a.image, server_args=server_args,
                   mounts=[(str(h), c) for h, c in mounts],
                   docker_args=run_args)
        cid = docker(*run_args, timeout=120)
        rec.write("container", container=cid)
        try:
            state["pid"] = docker("inspect", "-f", "{{.State.Pid}}", cid)
        except subprocess.SubprocessError:
            state["pid"] = None
        wait_ready(cid, abort, url)
        rec.write("ready")

        for i, prompt in enumerate(prompts):
            if abort:
                raise RuntimeError(abort[0])
            attempted += 1
            try:
                result = one_turn(
                    rec, url, system_prompt, prompt, i, a.max_tokens,
                    enable_thinking=enable_thinking, cache_prompt=True)
            except Exception as exc:  # noqa: BLE001
                status = "timed_out" if isinstance(exc, TimeoutError) else "failed"
                rec.write("terminal", turn=i, status=status,
                           reasons=[type(exc).__name__],
                           digest=None, reply_sha256=None,
                           prompt_sha256=sha256_text(prompt),
                           finish_reason=None, empty=None,
                           reasoning_leak=None, loop=None,
                           non_stop_finish=None)
                raise
            text = result["content"]
            reasoning = result["reasoning_content"]
            finish = result["finish_reason"]
            timings = result.get("timings") or {}
            empty = not text.strip()
            reasoning_leak = bool(
                result["has_reasoning"]
                or reasoning.strip()
                or "<think>" in text or "</think>" in text)
            loop = bool(LOOP_RE.search(text))
            non_stop_finish = finish != "stop"
            incomplete_stream = not bool(result.get("saw_done"))
            reasons = []
            if not result.get("saw_done"):
                reasons.append("incomplete_stream")
            if empty:
                reasons.append("empty")
            if reasoning_leak:
                reasons.append("reasoning_leak")
            if non_stop_finish:
                reasons.append(finish or "missing_finish")
            if loop:
                reasons.append("loop")
            prompt_sha = sha256_text(prompt)
            reply_sha = sha256_text(text)
            rec.write("terminal", turn=i,
                       status="failed" if reasons else "succeeded",
                       reasons=reasons, digest=reply_sha,
                       reply_sha256=reply_sha, prompt_sha256=prompt_sha,
                       finish_reason=finish, empty=empty,
                       reasoning_leak=reasoning_leak, loop=loop,
                       non_stop_finish=non_stop_finish,
                       incomplete_stream=incomplete_stream,
                       timings=timings,
                       draft_n=timings.get("draft_n"),
                       draft_n_accepted=timings.get("draft_n_accepted"),
                       visible_chars=len(text))
            if replies_handle is not None:
                replies_handle.write(json.dumps({
                    "turn": i,
                    "prompt_sha256": prompt_sha,
                    "reply_sha256": reply_sha,
                    "text": text,
                    "finish_reason": finish,
                    "reasoning_leak": reasoning_leak,
                    "loop": loop,
                    "empty": empty,
                }) + "\n")
                replies_handle.flush()
        rec.write("workload_end")
    except BaseException as exc:  # noqa: BLE001
        rec.write("abort", reason=abort[0] if abort else type(exc).__name__)
        raise
    finally:
        for i in range(attempted, len(prompts)):
            rec.write("terminal", turn=i, status="cancelled",
                       reasons=["not_attempted"], digest=None,
                       reply_sha256=None,
                       prompt_sha256=sha256_text(prompts[i]),
                       finish_reason=None, empty=None,
                       reasoning_leak=None, loop=None,
                       non_stop_finish=None)
        close_replies()
        if cid:
            docker_state_info = stop_and_capture(
                cid, out_path.with_suffix(".log"), warnings) or {}
        stop.set()
        monitor.join(timeout=10)
        snapshot(rec, None)
        all_warnings = list(abort) + list(warnings)
        rec.write("run_end", power_mode=power_mode(),
                   warnings=all_warnings)
        rec.close()
    # Never report a clean run when container cleanup detected an OOM kill or
    # an unexpected non-zero container exit.
    if (docker_state_info.get("oom_killed")
            or "docker_oom_kill" in warnings):
        print("lfm3_decode: container was OOM-killed during run",
              file=sys.stderr)
        return 137
    docker_exit = docker_state_info.get("exit_code")
    if (docker_state_info.get("ok")
            and docker_exit not in (None, 0, 143)):
        print(f"lfm3_decode: container exited with code {docker_exit}",
              file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Smoke-only mode
# ---------------------------------------------------------------------------

def smoke_preflight(a: argparse.Namespace) -> str | None:
    if docker("ps", "-q", timeout=30):
        return "expected no running containers"
    load = read_first_line(SENSORS["gpu_load"]) if "gpu_load" in SENSORS else None
    if load is not None and load != "0":
        return "expected idle GPU"
    if (power_mode() or {}).get("name") != "MAXN_SUPER":
        return "expected MAXN_SUPER power mode"
    mem = meminfo()
    avail_mib = mem.get("MemAvailable", 0) / 1024.0
    if avail_mib < float(a.min_preload_avail_mib):
        return (f"insufficient pre-load memory: {avail_mib:.1f} MiB available "
                f"< {float(a.min_preload_avail_mib):.1f} MiB")
    if (mem.get("SwapTotal", 0) > 0
            and mem.get("SwapFree", 0) / 1024.0 < float(a.min_swap_free_mib)):
        return (f"insufficient free swap: "
                f"{mem.get('SwapFree', 0) / 1024.0:.1f} MiB free "
                f"< {float(a.min_swap_free_mib):.1f} MiB")
    return None


def smoke_completion(url: str, system_prompt: str, prompt: str,
                      *, max_tokens: int = 16, timeout: float = 180.0) -> dict:
    """One tiny greedy streaming completion used by ``--smoke-only``."""
    body = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": int(max_tokens),
        "stream": True,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    content_parts: list[str] = []
    saw_done = False
    finish_reason = None
    status = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(payload)
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                c = delta.get("content") or ""
                if c:
                    content_parts.append(c)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    return {
        "status": int(status) if status is not None else None,
        "content": "".join(content_parts),
        "saw_done": saw_done,
        "finish_reason": finish_reason,
    }


def run_smoke(a: argparse.Namespace) -> int:
    model_path = Path(a.model_path).expanduser()
    if not model_path.is_file():
        print(f"lfm3_decode: model not found: {model_path}", file=sys.stderr)
        return 2
    draft_path = (Path(a.draft_model_path).expanduser()
                   if a.draft_model_path else None)
    if draft_path is not None and not draft_path.is_file():
        print(f"lfm3_decode: draft model not found: {draft_path}",
              file=sys.stderr)
        return 2
    if draft_path is not None and not a.spec_type:
        print("lfm3_decode: --draft-model-path requires --spec-type",
              file=sys.stderr)
        return 2
    if draft_path is None and a.spec_type:
        print("lfm3_decode: --spec-type requires --draft-model-path",
              file=sys.stderr)
        return 2

    prompts_path = resolve_prompt_path(a.prompts, "prompts.txt")
    system_path = resolve_prompt_path(a.system_prompt, "system_prompt.txt")
    system_prompt = system_path.read_text(encoding="utf-8").strip()
    prompts = [line.strip() for line in
               prompts_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not prompts:
        print("lfm3_decode: no prompts found", file=sys.stderr)
        return 2

    preflight_error = smoke_preflight(a)
    if preflight_error is not None:
        print(f"lfm3_decode: {preflight_error}", file=sys.stderr)
        return 2

    if a.out:
        log_path = Path(a.out).expanduser().with_suffix(".log")
    elif a.write_runtime_env:
        log_path = Path(a.write_runtime_env).expanduser().parent / "smoke.log"
    else:
        log_path = Path.cwd() / "lfm3-smoke.log"
    url = f"http://127.0.0.1:{a.port}"

    model_arg, draft_arg, mounts = server_layout(model_path, draft_path)
    server_args = build_server_args(
        context=a.context, spec_type=a.spec_type, draft_arg=draft_arg,
        extra_server_args=a.extra_server_arg)
    run_args = build_docker_run_args(
        image=a.image, port=a.port, model_arg=model_arg, mounts=mounts,
        server_args=server_args)

    warnings: list[str] = []
    cid = None
    error: str | None = None
    docker_state_info: dict = {}
    completion: dict = {}
    offload_verified = False
    try:
        cid = docker(*run_args, timeout=120)
        wait_ready(cid, [], url)
        completion = smoke_completion(
            url, system_prompt, prompts[0], max_tokens=16)
        if completion.get("status") != 200:
            error = f"http_status_{completion.get('status')}"
        elif not (completion.get("content") or "").strip():
            error = "empty_content"
        elif not completion.get("saw_done"):
            error = "incomplete_stream"
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        warnings.append(f"smoke_{type(exc).__name__}")
    finally:
        if cid:
            docker_state_info = stop_and_capture(cid, log_path, warnings)

    if docker_state_info.get("ok"):
        if docker_state_info.get("oom_killed"):
            error = error or "docker_oom_kill"
        elif docker_state_info.get("exit_code") not in (None, 0, 143):
            error = error or f"docker_exit_{docker_state_info.get('exit_code')}"

    if log_path.is_file():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        match = OFFLOAD_RE.search(log_text)
        if match is None:
            if error is None:
                error = "gpu_offload_unverified"
        else:
            offload_verified = int(match.group(1)) == int(match.group(2))
            if not offload_verified and error is None:
                error = (f"gpu_offload_partial_"
                         f"{match.group(1)}_of_{match.group(2)}")
    elif error is None:
        error = "server_log_missing"

    runtime_env_written = None
    if error is None and a.write_runtime_env:
        target = Path(a.write_runtime_env).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(f"LLAMA_IMAGE={a.image}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        runtime_env_written = str(target)

    summary = {
        "smoke_only": True,
        "ok": error is None,
        "error": error,
        "image": a.image,
        "model_path": str(model_path),
        "draft_model_path": str(draft_path) if draft_path else None,
        "spec_type": a.spec_type,
        "server_args": server_args,
        "port": a.port,
        "log": str(log_path),
        "warnings": warnings,
        "docker_state": docker_state_info,
        "completion": {k: v for k, v in completion.items() if k != "content"},
        "content_chars": len(completion.get("content") or ""),
        "gpu_offload_verified": offload_verified,
        "write_runtime_env": runtime_env_written,
    }
    if a.out:
        out_path = Path(a.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"event": "smoke_summary", **summary}) + "\n",
            encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if error is not None:
        print(f"lfm3_decode: smoke failed: {error}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Summary mode
# ---------------------------------------------------------------------------

def load_jsonl_with_stats(path: Path) -> tuple[list[dict], int]:
    events = []
    malformed = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                malformed += 1
    return events, malformed


def load_jsonl(path: Path) -> list[dict]:
    return load_jsonl_with_stats(path)[0]


def load_reference(path: Path) -> dict[int, str]:
    """Load turn -> reply SHA-256 from a run JSONL or a replies JSONL."""
    digests: dict[int, str] = {}
    for rec in load_jsonl(path):
        if "event" in rec:
            if rec.get("event") == "terminal":
                turn = rec.get("turn")
                digest = rec.get("reply_sha256") or rec.get("digest")
                if turn is not None and digest:
                    digests[int(turn)] = digest
        else:
            turn = rec.get("turn")
            digest = rec.get("reply_sha256") or rec.get("digest")
            if turn is not None and digest:
                digests[int(turn)] = digest
    return digests


def load_reference_records(path: Path) -> dict[int, dict]:
    """Load turn -> {reply_sha256, prompt_sha256} from run/replies JSONL."""
    records: dict[int, dict] = {}
    for rec in load_jsonl(path):
        if "event" in rec:
            if rec.get("event") != "terminal":
                continue
        turn = rec.get("turn")
        if turn is None:
            continue
        digest = rec.get("reply_sha256") or rec.get("digest")
        prompt_sha = rec.get("prompt_sha256")
        if digest is None and prompt_sha is None:
            continue
        records[int(turn)] = {
            "reply_sha256": digest,
            "prompt_sha256": prompt_sha,
        }
    return records


def parse_draft_acceptance(log_path: Path) -> dict:
    result = {
        "server_log": str(log_path),
        "server_log_found": log_path.is_file(),
        "draft_acceptance_rate": None,
        "mean_accepted_length": None,
        "draft_accepted": None,
        "draft_generated": None,
        "draft_requests": 0,
    }
    if not log_path.is_file():
        return result
    text = log_path.read_text(encoding="utf-8", errors="replace")
    accepted_total = 0
    generated_total = 0
    requests = 0
    for match in DRAFT_ACCEPT_RE.finditer(text):
        accepted_total += int(match.group(2))
        generated_total += int(match.group(3))
        requests += 1
    if requests:
        result["draft_requests"] = requests
        result["draft_accepted"] = accepted_total
        result["draft_generated"] = generated_total
        if generated_total > 0:
            result["draft_acceptance_rate"] = round(
                accepted_total / generated_total, 5)
    means = DRAFT_STATS_MEAN_RE.findall(text)
    if means:
        try:
            result["mean_accepted_length"] = float(means[-1])
        except ValueError:
            pass
    # Never fabricate mean_accepted_length from a fixed n_max formula: it is
    # only reported when the server log/ timings provide explicit counts.
    return result


def _oc_deltas(mem_events: list[dict]) -> dict[str, int | None]:
    counters: dict[str, list[int]] = {"oc1": [], "oc2": [], "oc3": []}
    for m in mem_events:
        for key, value in (m.get("sensors") or {}).items():
            base = key.split("/")[-1]
            match = re.match(r"^(oc[123])_event_cnt$", base)
            if not match or value is None:
                continue
            try:
                counters[match.group(1)].append(int(value))
            except (TypeError, ValueError):
                pass
    return {
        name: (max(vals) - min(vals) if vals else None)
        for name, vals in counters.items()
    }



def summarize_run(run_path: Path, reference_path: Path | None = None) -> dict:
    events, malformed_lines = load_jsonl_with_stats(run_path)
    start = next((e for e in events if e.get("event") == "run_start"), {})
    run_end = next(
        (e for e in reversed(events) if e.get("event") == "run_end"), None)
    by: dict[str, list[dict]] = {}
    for event in events:
        by.setdefault(event.get("event"), []).append(event)

    sent = {e["turn"]: e["t"] for e in by.get("request_sent", [])
            if "turn" in e}
    first = {e["turn"]: e["t"] for e in by.get("first_token", [])
             if "turn" in e}
    done = {e["turn"]: e for e in by.get("response_done", [])
            if "turn" in e}
    terminal = {e["turn"]: e for e in by.get("terminal", [])
                if "turn" in e}

    def turn_timings(turn: int) -> dict:
        timings = (done.get(turn) or {}).get("timings")
        if not timings:
            timings = (terminal.get(turn) or {}).get("timings")
        return timings or {}

    planned = start.get("n_prompts")
    if planned is None:
        planned = len(terminal) if terminal else 0
    planned = int(planned)
    turns_attempted = sum(
        1 for e in terminal.values() if e.get("status") != "cancelled")
    turns_succeeded = sum(
        1 for e in terminal.values() if e.get("status") == "succeeded")
    turns_failed = sum(
        1 for e in terminal.values()
        if e.get("status") in ("failed", "timed_out"))
    turns_cancelled = sum(
        1 for e in terminal.values() if e.get("status") == "cancelled")
    turns_not_attempted = max(0, planned - turns_attempted)
    run_end_present = run_end is not None
    expected_turn_ids = set(range(planned))
    observed_turn_ids = set(terminal.keys())
    missing_turn_ids = sorted(expected_turn_ids - observed_turn_ids)
    unexpected_turn_ids = sorted(observed_turn_ids - expected_turn_ids)

    warm_turns = sorted(t for t in terminal if t != 0)
    valid_warm = [t for t in warm_turns
                   if terminal[t].get("status") == "succeeded"]
    warm_n = len(valid_warm)

    ttft = [round((first[t] - sent[t]) * 1000.0, 3)
            for t in valid_warm if t in first and t in sent]
    e2e = [round((done[t]["t"] - sent[t]) * 1000.0, 3)
           for t in valid_warm if t in done and t in sent]
    decode = []
    for t in valid_warm:
        rate = turn_timings(t).get("predicted_per_second")
        if rate is not None:
            decode.append(float(rate))

    cold_ttft = (round((first[0] - sent[0]) * 1000.0, 3)
                  if 0 in first and 0 in sent else None)
    cold_e2e = (round((done[0]["t"] - sent[0]) * 1000.0, 3)
                 if 0 in done and 0 in sent else None)
    cold_decode = None
    if 0 in done:
        cold_decode = turn_timings(0).get("predicted_per_second")

    # Aggregate warm-turn throughput across successful warm turns.  These are
    # warm prefix-cache turns, so prefill reflects only the uncached suffix.
    prefill_rates: list[float] = []
    prompt_n_total = 0.0
    prompt_ms_total = 0.0
    predicted_n_total = 0.0
    predicted_ms_total = 0.0
    for t in valid_warm:
        timings = turn_timings(t)
        prefill_rate = timings.get("prompt_per_second")
        if prefill_rate is not None:
            prefill_rates.append(float(prefill_rate))
        prompt_n = timings.get("prompt_n")
        prompt_ms = timings.get("prompt_ms")
        if prompt_n is not None and prompt_ms is not None:
            prompt_n_total += float(prompt_n)
            prompt_ms_total += float(prompt_ms)
        predicted_n = timings.get("predicted_n")
        predicted_ms = timings.get("predicted_ms")
        if predicted_n is not None and predicted_ms is not None:
            predicted_n_total += float(predicted_n)
            predicted_ms_total += float(predicted_ms)
    prefill_tok_s_p50 = percentile(prefill_rates, 50)
    prefill_tok_s_agg = (
        round(prompt_n_total / (prompt_ms_total / 1000.0), 2)
        if prompt_ms_total > 0 else None)
    decode_tok_s_agg = (
        round(predicted_n_total / (predicted_ms_total / 1000.0), 2)
        if predicted_ms_total > 0 else None)

    def flag_count(flag: str) -> int:
        return sum(1 for t in warm_turns if terminal[t].get(flag))

    empty_count = flag_count("empty")
    reasoning_count = flag_count("reasoning_leak")
    loop_count = flag_count("loop")
    cutoff_count = sum(
        1 for t in warm_turns
        if terminal[t].get("non_stop_finish")
        or terminal[t].get("finish_reason") not in (None, "stop"))
    warm_denom = 23

    mem_events = by.get("mem", [])
    used = [(m.get("MemTotal", 0) - m.get("MemAvailable", 0)) / 1024.0
            for m in mem_events]
    avail = [m.get("MemAvailable", 0) / 1024.0 for m in mem_events]
    swap_used = [(m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1024.0
                  for m in mem_events]
    peak_used_mib = round(max(used), 2) if used else None
    min_mem_avail_mib = round(min(avail), 2) if avail else None
    swap_delta_mib = (round(max(swap_used) - swap_used[0], 2)
                       if swap_used else None)

    oc = _oc_deltas(mem_events)
    oc1_delta, oc2_delta, oc3_delta = oc["oc1"], oc["oc2"], oc["oc3"]
    available_oc = [v for v in (oc1_delta, oc2_delta, oc3_delta)
                     if v is not None]
    if not available_oc:
        throttle_observed = "unknown"
        throttle_evidence = "no oc1/oc2/oc3_event_cnt samples in trace"
    elif any(v > 0 for v in available_oc):
        throttle_observed = "true"
        throttle_evidence = (
            f"oc_event_cnt deltas oc1={oc1_delta} oc2={oc2_delta} "
            f"oc3={oc3_delta}")
    else:
        throttle_observed = "false"
        throttle_evidence = (
            f"oc_event_cnt deltas unchanged oc1={oc1_delta} oc2={oc2_delta} "
            f"oc3={oc3_delta}")

    cache_ns = []
    for t in valid_warm:
        cache_n = turn_timings(t).get("cache_n")
        if cache_n is not None:
            cache_ns.append(int(cache_n))
    if cache_ns:
        prefix_cache_state = (
            "warm_prefix_cache_hit" if any(x > 0 for x in cache_ns)
            else "warm_no_prefix_cache_hit")
    else:
        prefix_cache_state = "unknown"

    # Warm-only draft acceptance from successful warm turns' timing records.
    # Only count a turn when BOTH draft_n and draft_n_accepted are present;
    # never silently treat a missing acceptance count as 0.
    warm_draft_accepted = 0
    warm_draft_generated = 0
    warm_draft_records = 0
    for t in valid_warm:
        timings = turn_timings(t)
        dn = timings.get("draft_n")
        da = timings.get("draft_n_accepted")
        if dn is None or da is None:
            continue
        warm_draft_records += 1
        warm_draft_generated += int(dn)
        warm_draft_accepted += int(da)
    draft_configured = bool(
        start.get("draft_model") or start.get("spec_type"))
    server_draft = parse_draft_acceptance(run_path.with_suffix(".log"))
    if warm_draft_records > 0 and warm_draft_generated > 0:
        draft_acceptance_rate = round(
            warm_draft_accepted / warm_draft_generated, 5)
        draft_accepted = warm_draft_accepted
        draft_generated = warm_draft_generated
        draft_source = "warm_turns_timings"
    else:
        draft_acceptance_rate = None
        draft_accepted = None
        draft_generated = None
        draft_source = "unavailable"

    # Never fall back to the cumulative whole-server-log mean: it mixes cold
    # and extra turns.  Only emit a mean accepted length when every warm turn
    # carries an explicit per-turn value (or enough counts to derive it).
    mean_accepted_length = None
    mean_accepted_length_source = "unavailable"
    warm_mean_lengths: list[float] = []
    for t in valid_warm:
        timings = turn_timings(t)
        mal = timings.get("mean_accepted_length")
        if mal is None:
            mal = timings.get("draft_mean_accepted_length")
        if mal is None:
            steps = timings.get("draft_n_steps")
            da = timings.get("draft_n_accepted")
            if (steps is not None and da is not None
                    and int(steps) > 0):
                mal = 1.0 + int(da) / int(steps)
        if mal is None:
            warm_mean_lengths = []
            break
        warm_mean_lengths.append(float(mal))
    if (warm_mean_lengths
            and len(warm_mean_lengths) == len(valid_warm)):
        mean_accepted_length = round(
            sum(warm_mean_lengths) / len(warm_mean_lengths), 5)
        mean_accepted_length_source = "warm_turns_timings"

    warnings: list[str] = []

    def add_warning(warning: str | None) -> None:
        if warning and warning not in warnings:
            warnings.append(warning)

    for warning in (run_end or {}).get("warnings", []) or []:
        add_warning(str(warning))
    if malformed_lines > 0:
        add_warning("malformed_jsonl")
    if missing_turn_ids:
        add_warning("missing_turns")
    if unexpected_turn_ids:
        add_warning("unexpected_turns")
    if (missing_turn_ids or unexpected_turn_ids
            or not run_end_present or turns_attempted < planned
            or malformed_lines > 0):
        add_warning("incomplete_run")
    if turns_failed > 0:
        add_warning("turn_failures_present")
    if warm_n < 20:
        add_warning("insufficient_samples")
    if draft_configured and warm_draft_generated == 0:
        add_warning("draft_unverified")

    reference_records = (
        load_reference_records(reference_path) if reference_path else {})
    paired = []
    matched = 0
    prompt_mismatches: list[int] = []
    if reference_path:
        for t in valid_warm:
            digest = (terminal[t].get("reply_sha256")
                      or terminal[t].get("digest"))
            ref = reference_records.get(t)
            if ref is None or not digest:
                continue
            paired.append(t)
            ref_prompt = ref.get("prompt_sha256")
            cur_prompt = terminal[t].get("prompt_sha256")
            prompt_ok = True
            if ref_prompt is not None and cur_prompt != ref_prompt:
                prompt_ok = False
                prompt_mismatches.append(t)
            if digest == ref.get("reply_sha256") and prompt_ok:
                matched += 1
        if prompt_mismatches:
            add_warning("prompt_mismatch")

    valid_samples_per_metric = {
        "ttft_ms": len(ttft),
        "decode_tok_s": len(decode),
        "e2e_ms": len(e2e),
    }

    summary = {
        "run_jsonl": str(run_path),
        "label": start.get("label"),
        "model": start.get("model"),
        "prompts_sha256": start.get("prompts_sha256"),
        "system_prompt_sha256": start.get("system_prompt_sha256"),
        "warm_n": warm_n,
        "warm_turns": len(warm_turns),
        "turns_planned": planned,
        "turns_attempted": turns_attempted,
        "turns_succeeded": turns_succeeded,
        "turns_failed": turns_failed,
        "turns_cancelled": turns_cancelled,
        "turns_not_attempted": turns_not_attempted,
        "malformed_lines": malformed_lines,
        "run_end_present": run_end_present,
        "expected_turn_ids": sorted(expected_turn_ids),
        "observed_turn_ids": sorted(observed_turn_ids),
        "missing_turn_ids": missing_turn_ids,
        "unexpected_turn_ids": unexpected_turn_ids,
        "valid_samples_per_metric": valid_samples_per_metric,
        "ttft_ms_p50": percentile(ttft, 50),
        "ttft_ms_p90": percentile(ttft, 90),
        "ttft_ms_p99": percentile(ttft, 99),
        "decode_tok_s_p50": percentile(decode, 50),
        "decode_tok_s_p90": percentile(decode, 90),
        "decode_tok_s_p99": percentile(decode, 99),
        "prefill_tok_s_p50": prefill_tok_s_p50,
        "prefill_tok_s_agg": prefill_tok_s_agg,
        "decode_tok_s_agg": decode_tok_s_agg,
        "e2e_ms_p50": percentile(e2e, 50),
        "e2e_ms_p90": percentile(e2e, 90),
        "e2e_ms_p99": percentile(e2e, 99),
        "p99_note": ("NIST type-7 linear interpolation; p99 is descriptive "
                      "for small warm sample counts"),
        "cold_turn0_ttft_ms": cold_ttft,
        "cold_turn0_decode_tok_s": cold_decode,
        "cold_turn0_e2e_ms": cold_e2e,
        "empty_count": empty_count,
        "cutoff_count": cutoff_count,
        "reasoning_leak_count": reasoning_count,
        "loop_count": loop_count,
        "warm_denominator": warm_denom,
        "empty_over": f"{empty_count}/{warm_denom}",
        "cutoffs_over": f"{cutoff_count}/{warm_denom}",
        "reasoning_leak_over": f"{reasoning_count}/{warm_denom}",
        "loops_over": f"{loop_count}/{warm_denom}",
        "peak_used_mib": peak_used_mib,
        "min_mem_avail_mib": min_mem_avail_mib,
        "swap_delta_mib": swap_delta_mib,
        "oc1_delta": oc1_delta,
        "oc2_delta": oc2_delta,
        "oc3_delta": oc3_delta,
        "throttle_observed": throttle_observed,
        "throttle_evidence": throttle_evidence,
        "prefix_cache_state": prefix_cache_state,
        "draft_acceptance_rate": draft_acceptance_rate,
        "draft_acceptance_source": draft_source,
        "mean_accepted_length": mean_accepted_length,
        "mean_accepted_length_source": mean_accepted_length_source,
        "draft_accepted": draft_accepted,
        "draft_generated": draft_generated,
        "draft_warm_records": warm_draft_records,
        "draft_timing_turns": warm_draft_records,
        "draft_requests": server_draft["draft_requests"],
        "server_log_found": server_draft["server_log_found"],
        "server_log_draft_accepted": server_draft["draft_accepted"],
        "server_log_draft_generated": server_draft["draft_generated"],
        "server_log_draft_acceptance_rate":
            server_draft["draft_acceptance_rate"],
        "server_log_mean_accepted_length":
            server_draft["mean_accepted_length"],
        "greedy_compared": len(paired),
        "greedy_matches": matched if reference_path else None,
        "greedy_match_over": (f"{matched}/{warm_denom}"
                                if reference_path else None),
        "prompt_mismatches": prompt_mismatches,
        "warnings": warnings,
    }
    return summary


def print_summary(summary: dict) -> None:
    print(json.dumps(summary, indent=2))
    def fmt(value):
        return "n/a" if value is None else str(value)
    print("")
    print(f"warm n: {summary['warm_n']}")
    print(
        f"ttft_ms: p50={fmt(summary['ttft_ms_p50'])} "
        f"p90={fmt(summary['ttft_ms_p90'])} "
        f"p99={fmt(summary['ttft_ms_p99'])}")
    print(
        f"decode tok/s: p50={fmt(summary['decode_tok_s_p50'])} "
        f"p90={fmt(summary['decode_tok_s_p90'])}")
    print(
        f"aggregate warm tok/s: prefill_p50={fmt(summary['prefill_tok_s_p50'])} "
        f"prefill_agg={fmt(summary['prefill_tok_s_agg'])} "
        f"decode_agg={fmt(summary['decode_tok_s_agg'])}")
    print(
        f"e2e_ms: p50={fmt(summary['e2e_ms_p50'])} "
        f"p90={fmt(summary['e2e_ms_p90'])} "
        f"p99={fmt(summary['e2e_ms_p99'])}")
    print(
        f"cold turn 0: ttft_ms={fmt(summary['cold_turn0_ttft_ms'])} "
        f"decode_tok_s={fmt(summary['cold_turn0_decode_tok_s'])} "
        f"e2e_ms={fmt(summary['cold_turn0_e2e_ms'])}")
    print(f"empty: {summary['empty_over']}")
    print(f"cutoffs (non_stop_finish): {summary['cutoffs_over']}")
    print(f"reasoning_leak: {summary['reasoning_leak_over']}")
    print(f"loops: {summary['loops_over']}")
    print(
        f"memory: peak_used_mib={fmt(summary['peak_used_mib'])} "
        f"min_mem_avail_mib={fmt(summary['min_mem_avail_mib'])} "
        f"swap_delta_mib={fmt(summary['swap_delta_mib'])} "
        f"oc1_delta={summary['oc1_delta']} oc2_delta={summary['oc2_delta']} "
        f"oc3_delta={summary['oc3_delta']}")
    print(
        f"throttle: observed={summary['throttle_observed']} "
        f"({summary['throttle_evidence']})")
    print(f"prefix_cache_state: {summary['prefix_cache_state']}")
    print(
        f"draft: acceptance_rate={fmt(summary['draft_acceptance_rate'])} "
        f"mean_accepted_length={fmt(summary['mean_accepted_length'])} "
        f"source={summary['draft_acceptance_source']} "
        f"mean_source={summary['mean_accepted_length_source']} "
        f"(log_found={summary['server_log_found']})")
    print(f"warnings: {', '.join(summary['warnings']) or 'none'}")
    print(f"greedy match: {fmt(summary['greedy_match_over'])} "
          f"(compared={summary['greedy_compared']})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Protocol-v2 LFM3 llama.cpp collector/summarizer")
    p.add_argument("--model-path", help="target GGUF path (required in run mode)")
    p.add_argument("--label", help="run label (required in run mode)")
    p.add_argument("--out", help="output JSONL path (required in run mode)")
    p.add_argument("--prompts", default=None,
                   help="prompts file (default: pinned prompts.txt next to this helper)")
    p.add_argument("--system-prompt", default=None,
                   help="system prompt file (default: pinned system_prompt.txt next to this helper)")
    p.add_argument("--image", default=IMAGE,
                   help="llama.cpp container image/digest")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=LIMIT_DEFAULT)
    p.add_argument("--enable-thinking", choices=["false", "true"],
                   default="false")
    p.add_argument("--draft-model-path", default=None)
    p.add_argument("--spec-type", choices=["draft-dflash2", "draft-dspark"],
                   default=None)
    p.add_argument("--extra-server-arg", action="append", default=[],
                   help="repeatable extra llama-server argument "
                        "(use --extra-server-arg=--flag for flag values)")
    p.add_argument("--min-preload-avail-mib", type=float, default=3800.0)
    p.add_argument("--min-swap-free-mib", type=float, default=750.0)
    p.add_argument("--max-used-mib", type=float, default=7100.0)
    p.add_argument("--other-load", default="t3-idle")
    p.add_argument("--save-replies", default=None,
                   help="optional local JSONL with per-turn reply text")
    p.add_argument("--summarize", default=None,
                   help="summarize an existing run JSONL (no GPU/model)")
    p.add_argument("--reference", default=None,
                   help="reference run/replies JSONL for greedy match")
    p.add_argument("--smoke-only", action="store_true",
                   help="launch llama-server, verify /health + one tiny greedy "
                        "completion + GPU offload, then clean up")
    p.add_argument("--write-runtime-env", default=None,
                   help="with --smoke-only: atomically write LLAMA_IMAGE=<image> "
                        "to this path when smoke passes")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.summarize:
        run_path = Path(a.summarize).expanduser()
        if not run_path.is_file():
            print(f"lfm3_decode: run JSONL not found: {run_path}",
                  file=sys.stderr)
            return 2
        ref_path = Path(a.reference).expanduser() if a.reference else None
        if ref_path is not None and not ref_path.is_file():
            print(f"lfm3_decode: reference not found: {ref_path}",
                  file=sys.stderr)
            return 2
        summary = summarize_run(run_path, ref_path)
        print_summary(summary)
        return 0
    if a.smoke_only:
        if not a.model_path:
            parser.error("--smoke-only requires --model-path")
        return run_smoke(a)
    missing = [name for name in ("model_path", "label", "out")
               if not getattr(a, name)]
    if missing:
        parser.error("run mode requires " + ", ".join(
            "--" + name.replace("_", "-") for name in missing))
    return run_collection(a)


if __name__ == "__main__":
    raise SystemExit(main())
