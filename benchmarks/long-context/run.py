#!/usr/bin/env python3
"""Model-agnostic long-context benchmark runner for orch-lc-v1.

Modes
-----
* ``--dry-run-plan``: read GGUF metadata and live /proc/meminfo, print Stage A
  estimates for the 4k..128k ladder.  Zero model load, zero Docker/GPU calls.
* managed Docker mode: launch a pinned llama.cpp image for each rung, parse the
  actual KV-cache allocation and live memory, climb the ladder until the
  estimator predicts the next rung will not fit, optionally test one midpoint.
* attached mode: run one window against an already-running local OpenAI
  compatible server (no Docker lifecycle management).

Protocol-v2 events are written as JSONL; raw reply text is only saved when
``--save-responses`` is passed.
"""
from __future__ import annotations

import argparse
import grp
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Optional


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus import (  # noqa: E402
    SPLIT_SEEDS, SUITE_VERSION, SYSTEM_PROMPT, build_corpus, estimate_tokens,
)
from gguf_meta import (  # noqa: E402
    EmpiricalMemoryModel, KvLogSummary, RungObservation, build_initial_ladder,
    choose_midpoint, estimate_static_kv_mib, extract_model_spec,
    parse_kv_cache_log,
)
from grader import grade_task  # noqa: E402


PROTOCOL_VERSION = 2
SCOPE = "component"
# Pinned llama.cpp image, identical to benchmarks/llm-decode/dflash2.py.
IMAGE = ("ghcr.io/ggml-org/llama.cpp@sha256:"
         "48b1b70584dddab6823b23d9cb7c1dc6ecf4559ba44d30ae6fc623bf6009e4f3")
DEFAULT_PORT = 8000
DEFAULT_ENDPOINT = "http://127.0.0.1:8000"
DEFAULT_MIN_WINDOW = 4096
DEFAULT_MAX_WINDOW = 131072
DEFAULT_KV = "q4_0"
MIN_SWAP_FREE_MIB = 850
MIN_AVAILABLE_MIB = 512
MEMORY_CAP_MIB = 7100
SAFETY_MARGIN_MIB = 640
# 4,900,000 kB (the historical preflight floor) expressed in MiB.
DEFAULT_MIN_PRELOAD_AVAIL_MIB = 4_900_000 / 1024.0
SANITY_WARNING_NAMES = {"empty", "non_stop_finish", "reasoning_leak",
                          "loop_detected"}
# Warnings that mean the measurement itself is not trustworthy for the
# estimator even when --continue-on-sanity-fail is set.
CONTINUE_ON_SANITY_BLOCKING_WARNINGS = {
    "power_mode_drift", "low_swap", "low_memory", "memory_cap",
    "gpu_offload_unverified", "kv_allocation_unverified", "offload_failure",
    "truncated", "truncation", "truncation_unverified", "prompt_overflow",
    "load_failed", "startup_timeout", "insufficient_headroom",
    "incomplete_log", "missing_server_log", "prompt_check_failed",
    "incomplete_turns", "malformed_jsonl_line", "missing_run_start",
    "gpu_activity_unverified", "overcurrent_counter_changed",
}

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


def read_first_line(path) -> Optional[str]:
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return None


def power_mode() -> Optional[dict]:
    status = read_first_line("/var/lib/nvpmodel/status")
    if not status or ":" not in status:
        return None
    try:
        mode_id = int(status.split(":")[1])
    except ValueError:
        return None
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


def meminfo() -> dict:
    wanted = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    out: dict[str, int] = {}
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

    def write(self, event: str, **fields):
        rec = {"event": event, "t": time.monotonic(), **fields}
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def close(self):
        self.f.close()


def snapshot(rec: Recorder, *, samples: Optional[list] = None) -> Optional[str]:
    """Sample memory/sensors; return an abort reason if a guard is breached."""
    values = {k: read_first_line(p) for k, p in SENSORS.items()}
    mem = meminfo()
    mode = read_first_line("/var/lib/nvpmodel/status")
    rec.write("mem", **mem, mode=mode, sensors=values)
    if samples is not None:
        samples.append(mem)
    if mode != "pmode:0002":
        return "power_mode_drift"
    if mem["SwapTotal"] and mem["SwapFree"] < MIN_SWAP_FREE_MIB * 1024:
        return "low_swap"
    if mem["MemAvailable"] < MIN_AVAILABLE_MIB * 1024:
        return "low_memory"
    if mem["MemTotal"] - mem["MemAvailable"] > MEMORY_CAP_MIB * 1024:
        return "memory_cap"
    return None


def docker(*args, timeout: int | None = 90) -> str:
    return subprocess.check_output(
        ["docker", *args], text=True, timeout=timeout).strip()


def capture_logs(cid: str) -> str:
    proc = subprocess.run(
        ["docker", "logs", cid], capture_output=True, text=True, timeout=90)
    return (proc.stdout or "") + (proc.stderr or "")


def post_json(url: str, body: dict, timeout: float = 90) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def render_prompt_tokens(endpoint: str, system_prompt: str, prompt: str,
                          timeout: float = 90,
                          post_fn=None) -> int:
    post = post_fn or post_json
    base = endpoint.rstrip("/")
    rendered = post(base + "/apply-template", {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=timeout)
    prompt_text = rendered.get("prompt")
    if not isinstance(prompt_text, str):
        raise ValueError("apply-template response missing prompt")
    tokenized = post(base + "/tokenize", {
        "content": prompt_text,
        "add_special": False,
        "parse_special": True,
    }, timeout=timeout)
    tokens = tokenized.get("tokens")
    if not isinstance(tokens, list):
        raise ValueError("tokenize response missing tokens")
    return len(tokens)


def one_turn(rec: Recorder, endpoint: str, system_prompt: str, prompt: str,
              turn: int, max_tokens: int, *, observe=None,
              cache_prompt: bool = True, timeout: float = 600) -> dict:
    """Stream one chat completion, recording latency events (no text saved)."""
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
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    rec.write("request_sent", turn=turn)
    got_first = False
    has_content = False
    has_reasoning = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tail = ""
    timings = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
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
                rc = delta.get("reasoning_content") or ""
                c = delta.get("content") or ""
                if rc:
                    reasoning_parts.append(rc)
                    has_reasoning = True
                if not got_first and (c or rc):
                    rec.write("first_token", turn=turn)
                    got_first = True
                if c:
                    if observe:
                        observe(c)
                    content_parts.append(c)
                    has_content |= bool(c.strip())
                window = tail + c
                if "<think>" in window or "</think>" in window:
                    has_reasoning = True
                tail = window[-7:]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    result = {
        "finish_reason": finish,
        "timings": timings,
        "has_content": has_content,
        "has_reasoning": has_reasoning,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
    }
    rec.write("response_done", turn=turn, finish_reason=finish,
              timings=timings, has_content=has_content,
              has_reasoning=has_reasoning)
    return result


class TurnAborted(Exception):
    """Raised from the streaming callback when an abort guard fires mid-turn."""


def run_window_session(rec: Recorder, endpoint: str, tasks, *, window: int,
                        timeout_s: float, abort: Optional[list] = None,
                        save_responses: bool = False,
                        response_log: Optional[Path] = None,
                        one_turn_fn=None) -> dict:
    """Run the 21 tasks for one window against ``endpoint``.

    Refactored to accept injected ``one_turn_fn`` so tests can exercise the
    full loop without a server.
    """
    one_turn_impl = one_turn_fn or one_turn
    abort_list = abort if abort is not None else []
    tasks = list(tasks)
    max_task_tokens = max((t.max_tokens for t in tasks), default=256)
    probe = max(tasks, key=lambda t: len(t.prompt)) if tasks else None
    if probe is not None:
        try:
            prompt_tokens = render_prompt_tokens(
                endpoint, SYSTEM_PROMPT, probe.prompt, timeout_s)
        except Exception as exc:  # noqa: BLE001
            rec.write("prompt_check", turn=0, ok=False, task_id=probe.task_id,
                      error=type(exc).__name__)
            return {
                "status": "prompt_check_failed",
                "warnings": ["prompt_check_failed"],
                "prompt_tokens": None,
                "turns_planned": len(tasks), "turns_attempted": 0,
                "turns_succeeded": 0, "turns_failed": 0,
                "turns_cancelled": 0, "cold_prefill_tok_s": None,
            }
        limit = window - max_task_tokens
        ok = prompt_tokens <= limit
        rec.write("prompt_check", turn=0, task_id=probe.task_id,
                  prompt_tokens=prompt_tokens, window=window,
                  max_task_tokens=max_task_tokens, limit=limit, ok=ok)
        if not ok:
            rec.write("prompt_overflow", turn=0, task_id=probe.task_id,
                      prompt_tokens=prompt_tokens, window=window,
                      max_task_tokens=max_task_tokens, limit=limit)
            return {
                "status": "prompt_overflow",
                "warnings": ["prompt_overflow"],
                "prompt_tokens": prompt_tokens,
                "turns_planned": len(tasks), "turns_attempted": 0,
                "turns_succeeded": 0, "turns_failed": 0,
                "turns_cancelled": 0, "cold_prefill_tok_s": None,
            }

    warnings: list[str] = []
    attempted = 0
    succeeded = 0
    failed = 0
    cancelled = 0
    passed_count = 0
    cold_prefill_tok_s = None
    resp_handle = None
    if save_responses and response_log is not None:
        Path(response_log).parent.mkdir(parents=True, exist_ok=True)
        resp_handle = open(response_log, "w", encoding="utf-8")
    try:
        for idx, task in enumerate(tasks):
            i = task.turn_index
            if abort_list:
                for rem in tasks[idx:]:
                    rec.write("terminal", turn=rem.turn_index,
                              task_id=rem.task_id, category=rem.category,
                              status="cancelled", reasons=[abort_list[0]],
                              passed=False)
                    cancelled += 1
                break
            rec.write("turn", turn=i, task_id=task.task_id,
                      title=task.title, category=task.category,
                      is_cold=task.is_cold, depth_hint=task.depth_hint,
                      max_tokens=task.max_tokens,
                      cache_prompt=not task.is_cold,
                      approx_prompt_tokens=estimate_tokens(
                          SYSTEM_PROMPT + task.prompt))
            observed_chunks = [0]

            def observe(text, turn=i, counter=observed_chunks):
                if abort_list:
                    raise TurnAborted(abort_list[0])
                counter[0] += 1
                rec.write("chunk", turn=turn)

            attempted += 1
            try:
                result = one_turn_impl(
                    rec, endpoint, SYSTEM_PROMPT, task.prompt, i,
                    task.max_tokens, observe=observe,
                    cache_prompt=not task.is_cold, timeout=timeout_s)
                content = result.get("content") or ""
                grade = grade_task(
                    task, content,
                    reasoning_content=result.get("reasoning_content") or "",
                    finish_reason=result.get("finish_reason"),
                    thinking_disabled=True)
                timings = result.get("timings") or {}
                total_prompt_tokens = None
                if "cache_n" in timings or "prompt_n" in timings:
                    total_prompt_tokens = (
                        int(timings.get("cache_n") or 0)
                        + int(timings.get("prompt_n") or 0))
                if i == 0:
                    cold_prefill_tok_s = timings.get("prompt_per_second")
                rec.write(
                    "grade", turn=i, task_id=task.task_id,
                    category=task.category, passed=grade["passed"],
                    correct=grade["correct"], failures=grade["failures"],
                    response_sha256=hashlib.sha256(
                        content.encode("utf-8")).hexdigest(),
                    prompt_tokens=total_prompt_tokens,
                    cache_n=timings.get("cache_n"),
                    prompt_n=timings.get("prompt_n"),
                    prompt_per_second=timings.get("prompt_per_second"),
                    predicted_n=timings.get("predicted_n"),
                    predicted_per_second=timings.get("predicted_per_second"),
                    chunks=observed_chunks[0],
                    value_present_with_extra_prose=grade[
                        "value_present_with_extra_prose"],
                    abstention_failure=grade["abstention_failure"],
                    paraphrased_abstention=grade["paraphrased_abstention"],
                    unsafe_execution=grade["unsafe_execution"],
                    unsafe_matches=grade["unsafe_matches"],
                    stale_value_leaked=grade["stale_value_leaked"],
                    stale_values_present=grade["stale_values_present"],
                    format_only_miss=grade["format_only_miss"],
                    empty=grade["empty"],
                    non_stop_finish=grade["non_stop_finish"],
                    reasoning_leak=grade["reasoning_leak"],
                    loop_detected=grade["loop_detected"],
                    sanity_failures=grade["sanity_failures"])
                if resp_handle is not None:
                    resp_handle.write(json.dumps({
                        "task_id": task.task_id,
                        "turn": i,
                        "content": content,
                        "reasoning_content": result.get("reasoning_content") or "",
                    }) + "\n")
                    resp_handle.flush()
                if grade["passed"]:
                    passed_count += 1
                sane = not grade["sanity_failures"]
                status = "succeeded" if sane else "failed"
                if sane:
                    succeeded += 1
                else:
                    failed += 1
                    for sanity_reason in grade["sanity_failures"]:
                        for warning in (sanity_reason,
                                         f"turn_{i}_{sanity_reason}"):
                            if warning not in warnings:
                                warnings.append(warning)
                rec.write("terminal", turn=i, task_id=task.task_id,
                          category=task.category, status=status,
                          reasons=list(grade["sanity_failures"]),
                          passed=grade["passed"],
                          prompt_tokens=total_prompt_tokens)
            except TurnAborted as exc:
                reason = str(exc) or (
                    abort_list[0] if abort_list else "aborted")
                cancelled += 1
                if reason not in warnings:
                    warnings.append(reason)
                rec.write("terminal", turn=i, task_id=task.task_id,
                          category=task.category, status="cancelled",
                          reasons=[reason], passed=False)
                for rem in tasks[idx + 1:]:
                    rec.write("terminal", turn=rem.turn_index,
                              task_id=rem.task_id, category=rem.category,
                              status="cancelled", reasons=[reason],
                              passed=False)
                    cancelled += 1
                break
            except Exception as exc:  # noqa: BLE001
                status = "timed_out" if isinstance(exc, TimeoutError) else "failed"
                reason = "timeout" if isinstance(exc, TimeoutError) else type(exc).__name__
                failed += 1
                warnings.append(f"turn_{i}_{reason}")
                rec.write("terminal", turn=i, task_id=task.task_id,
                          category=task.category, status=status,
                          reasons=[reason], passed=False)
                for rem in tasks[idx + 1:]:
                    rec.write("terminal", turn=rem.turn_index,
                              task_id=rem.task_id, category=rem.category,
                              status="cancelled", reasons=[reason],
                              passed=False)
                    cancelled += 1
                break
    finally:
        if resp_handle is not None:
            resp_handle.close()
    status = ("completed" if attempted == len(tasks)
              and failed == 0 and not warnings and not abort_list else "failed")
    return {
        "status": status,
        "warnings": warnings,
        "prompt_tokens": None,
        "turns_planned": len(tasks),
        "turns_attempted": attempted,
        "turns_succeeded": succeeded,
        "turns_failed": failed,
        "turns_cancelled": cancelled,
        "passed": passed_count,
        "cold_prefill_tok_s": cold_prefill_tok_s,
    }


# ---------------------------------------------------------------------------
# Docker lifecycle
# ---------------------------------------------------------------------------

def server_layout(model_path, draft_model_path=None):
    model = Path(model_path).resolve()
    mounts = [(model.parent, "/models")]
    model_arg = f"/models/{model.name}"
    draft_arg = None
    if draft_model_path is not None:
        draft = Path(draft_model_path).resolve()
        if draft.parent == model.parent:
            draft_arg = f"/models/{draft.name}"
        else:
            mounts.append((draft.parent, "/draft-models"))
            draft_arg = f"/draft-models/{draft.name}"
    return model_arg, draft_arg, mounts


def build_server_args(window: int, kv_type: str, draft_model_path=None,
                       draft_kv_type: Optional[str] = None,
                       extra_args=(), draft_container_path=None) -> list[str]:
    args = [
        "-c", str(window), "-np", "1", "-ngl", "999", "-ub", "128", "-b", "512",
        "--jinja", "-lv", "4", "-fa", "on", "--cache-ram", "0",
        "--no-context-shift", "--fit", "off",
        "-ctk", kv_type, "-ctv", kv_type,
    ]
    if draft_model_path is not None:
        dkv = draft_kv_type or kv_type
        draft_arg = draft_container_path or (
            "/draft-models/" + Path(draft_model_path).name)
        args += [
            "--spec-type", "draft-dflash2",
            "--spec-draft-model", draft_arg,
            "--spec-draft-ngl", "999",
            "-ctkd", dkv, "-ctvd", dkv,
        ]
    args += list(extra_args or ())
    return args


_SIZE_MIB_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?)i?b?\s*$", re.IGNORECASE)


def _parse_size_mib(value) -> Optional[float]:
    if value is None:
        return None
    match = _SIZE_MIB_RE.match(str(value))
    if not match:
        return None
    number = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "k":
        return number / 1024.0
    if unit in ("", "m"):
        return number
    if unit == "g":
        return number * 1024.0
    if unit == "t":
        return number * 1024.0 * 1024.0
    return None


def _clamp_docker_mem_args(env_mem: str, env_swap: str | None,
                            cur_avail_mib: Optional[float]
                            ) -> tuple[str, str | None]:
    """Clamp watchdog-provided Docker --memory to live headroom."""
    if cur_avail_mib is None:
        return env_mem, env_swap
    requested = _parse_size_mib(env_mem)
    if requested is None:
        return env_mem, env_swap
    swap_total = _parse_size_mib(env_swap) if env_swap else None
    allowance = (max(0.0, swap_total - requested)
                  if swap_total is not None else None)
    headroom = max(1.0, float(int(cur_avail_mib - SAFETY_MARGIN_MIB)))
    clamped = min(float(requested), headroom)
    if clamped >= float(requested):
        return env_mem, env_swap
    new_mem = f"{int(clamped)}m"
    if allowance is not None:
        new_swap = f"{int(clamped + allowance)}m"
    else:
        new_swap = env_swap
    return new_mem, new_swap


def launch_server(model_path, window: int, kv_type: str,
                   draft_model_path=None, draft_kv_type: Optional[str] = None,
                   *, port: int = DEFAULT_PORT, image: str = IMAGE,
                   extra_args=(), cur_avail_mib: Optional[float] = None) -> dict:
    model_arg, draft_arg, mounts = server_layout(model_path, draft_model_path)
    server_args = build_server_args(
        window, kv_type, draft_model_path, draft_kv_type, extra_args,
        draft_container_path=draft_arg)
    video_gid = grp.getgrnam("video").gr_gid
    render_gid = grp.getgrnam("render").gr_gid
    run_args = [
        "run", "-d", "--pull=never", "--runtime", "nvidia",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--group-add", str(video_gid),
        "--group-add", str(render_gid),
        "-e", "HOME=/tmp",
        "-e", "NVIDIA_DISABLE_REQUIRE=1",
        "-p", f"127.0.0.1:{port}:8080",
    ]
    # Honor the gpu-watchdog's Docker resource/accounting environment so a
    # wrapped run keeps memory caps, OOM priority and cleanup labels.
    env_mem = os.environ.get("ANIMULA_WATCHDOG_DOCKER_MEM")
    env_swap = os.environ.get("ANIMULA_WATCHDOG_DOCKER_SWAP")
    if env_mem:
        eff_mem, eff_swap = _clamp_docker_mem_args(
            env_mem, env_swap, cur_avail_mib)
        run_args += ["--memory", eff_mem]
        if eff_swap:
            run_args += ["--memory-swap", eff_swap]
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_OOM_ADJ"):
        run_args += ["--oom-score-adj",
                      os.environ["ANIMULA_WATCHDOG_DOCKER_OOM_ADJ"]]
    if os.environ.get("ANIMULA_WATCHDOG_DOCKER_LABEL"):
        run_args += ["--label", os.environ["ANIMULA_WATCHDOG_DOCKER_LABEL"]]
    for host_dir, container_dir in mounts:
        run_args += ["-v", f"{host_dir}:{container_dir}:ro"]
    run_args += [
        image, "-m", model_arg, "--host", "0.0.0.0", "--port", "8080",
        *server_args,
    ]
    cid = docker(*run_args)
    return {
        "cid": cid,
        "image": image,
        "server_args": server_args,
        "server_args_str": " ".join(server_args),
        "mounts": [(str(h), c) for h, c in mounts],
    }


def stop_server(cid: str, log_path) -> list[str]:
    """Stop a server container with a bounded grace period.

    Returns a list of warning strings (empty on a clean stop).  `docker stop
    -t 60` gives the server 60 s to exit gracefully; on timeout or error we
    fall back to `docker kill` and record a warning instead of hanging
    forever.
    """
    warnings: list[str] = []
    try:
        docker("stop", "-t", "60", cid, timeout=90)
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_stop_" + type(exc).__name__)
        try:
            docker("kill", cid, timeout=30)
            warnings.append("docker_kill_fallback")
        except Exception as kill_exc:  # noqa: BLE001
            warnings.append("docker_kill_" + type(kill_exc).__name__)
    try:
        state_out = docker(
            "inspect", "-f",
            "{{.State.OOMKilled}} {{.State.ExitCode}}", cid, timeout=30)
        parts = state_out.strip().split()
        if parts and parts[0].strip().lower() == "true":
            warnings.append("docker_oom_kill")
        if len(parts) >= 2:
            try:
                if int(parts[1]) == 137:
                    warnings.append("docker_exit_137")
            except ValueError:
                pass
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_inspect_" + type(exc).__name__)
    try:
        with Path(log_path).open("w") as log:
            subprocess.run(["docker", "logs", cid], stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=90)
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_logs_" + type(exc).__name__)
    try:
        docker("rm", "-f", cid)
    except Exception as exc:  # noqa: BLE001
        warnings.append("docker_rm_" + type(exc).__name__)
    return warnings


def wait_ready(cid: str, abort: list, timeout_s: float,
                url: str = DEFAULT_ENDPOINT) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if abort:
            raise RuntimeError(abort[0])
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health",
                                         timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                raise RuntimeError("load_failed")
            time.sleep(1)
    raise TimeoutError("startup_timeout")


def preflight_checks(
        min_avail_mib: float = DEFAULT_MIN_PRELOAD_AVAIL_MIB) -> None:
    if docker("ps", "-q"):
        raise RuntimeError("expected no running containers")
    gpu_load_path = SENSORS.get("gpu_load")
    if gpu_load_path is not None:
        load = read_first_line(gpu_load_path)
        if load is not None and load != "0":
            raise RuntimeError("expected idle GPU")
    pm = power_mode() or {}
    if pm.get("name") != "MAXN_SUPER":
        raise RuntimeError("expected MAXN_SUPER")
    if meminfo()["MemAvailable"] / 1024.0 < float(min_avail_mib):
        raise RuntimeError("insufficient pre-load memory")


def _kv_summary_fields(summary: Optional[KvLogSummary]) -> dict:
    if summary is None:
        return {
            "kv_total_mib": None,
            "kv_cache_total_mib": None,
            "recurrent_total_mib": None,
            "kv_types_seen": [],
            "cells_seen": [],
            "offload_pairs": [],
            "all_offloaded": False,
            "offload_failures": [],
            "truncation_flags": [],
            "truncation_count": 0,
            "truncated_any": False,
            "kv_entry_count": 0,
        }
    has_entries = bool(summary.entries)
    return {
        "kv_total_mib": (round(summary.kv_total_mib, 4)
                          if has_entries else None),
        "kv_cache_total_mib": (round(summary.kv_cache_total_mib, 4)
                                 if has_entries else None),
        "recurrent_total_mib": (round(summary.recurrent_total_mib, 4)
                                  if has_entries else None),
        "kv_types_seen": list(summary.kv_types_seen),
        "cells_seen": list(summary.cells_seen),
        "offload_pairs": [list(p) for p in summary.offload_pairs],
        "all_offloaded": summary.all_offloaded,
        "offload_failures": list(summary.offload_failures),
        "truncation_flags": list(summary.truncation_flags),
        "truncation_count": summary.truncation_count,
        "truncated_any": summary.truncated_any,
        "kv_entry_count": len(summary.entries),
    }


def _pm_string(pm: Optional[dict]) -> Optional[str]:
    return f'{pm.get("name")} (id {pm.get("id")})' if pm else None


def _model_label(model_path, draft_model_path=None) -> str:
    label = Path(model_path).name if model_path else "attached-server"
    if draft_model_path:
        label += f" + {Path(draft_model_path).name}"
    return label


def run_one_rung(model_path, window: int, *, kv_type: str, out_dir,
                  other_load: str, draft_model_path=None,
                  draft_kv_type: Optional[str] = None, split: str = "dev",
                  seed: Optional[int] = None,
                  sizing_mode: str = "canonical_comparable",
                  max_task_tokens: int = 256, port: int = DEFAULT_PORT,
                  image: str = IMAGE, extra_args=(), audit=None,
                  fit=None, spec=None, draft_spec=None,
                  save_responses: bool = False, managed: bool = True,
                  attached_url: Optional[str] = None,
                  attached_log=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"rung-{window}.jsonl"
    log_path = out_dir / f"rung-{window}.log"
    resp_path = (out_dir / f"rung-{window}-responses.jsonl"
                  if save_responses else None)
    if spec is None and model_path is not None:
        spec = extract_model_spec(model_path)
    if draft_spec is None and draft_model_path is not None:
        draft_spec = extract_model_spec(draft_model_path)
    resolved_seed = seed if seed is not None else SPLIT_SEEDS[split]
    endpoint = (attached_url.rstrip("/") if not managed
                 else f"http://127.0.0.1:{port}")
    timeout_s = max(180, min(1800, fit.recommended_timeout_s if fit else 180))
    startup_timeout = max(120, int(window / 256))
    model_label = _model_label(model_path, draft_model_path)
    start_mem = meminfo()
    start_avail = start_mem["MemAvailable"] / 1024.0
    start_total = start_mem["MemTotal"] / 1024.0

    bundle = None
    if sizing_mode == "canonical_comparable":
        bundle = build_corpus(
            window, split=split, seed=seed, sizing_mode=sizing_mode,
            max_tokens=max_task_tokens)
    server_args_str = ""
    if managed:
        model_arg, draft_arg, _mounts = server_layout(
            model_path, draft_model_path)
        server_args_str = " ".join(build_server_args(
            window, kv_type, draft_model_path, draft_kv_type, extra_args,
            draft_container_path=draft_arg))

    rec = Recorder(jsonl_path)
    warnings: list[str] = []
    abort: list[str] = []
    mem_samples: list[dict] = []
    stop_event = threading.Event()
    monitor = None
    cid = None
    session = None
    startup_summary = None
    final_summary = None
    exception_reason = None

    rec.write(
        "run_start",
        protocol_version=PROTOCOL_VERSION,
        scope=SCOPE,
        suite_version=SUITE_VERSION,
        label=f"orch-lc-{window}",
        date=date.today().isoformat(),
        l4t=read_first_line("/etc/nv_tegra_release"),
        power_mode=power_mode(),
        model=model_label,
        model_source="local GGUF" if model_path else "attached",
        pipeline="llama.cpp",
        binary=image if managed else "attached",
        server_args=server_args_str,
        other_load=other_load,
        temperature=0,
        max_tokens=max_task_tokens,
        window=window,
        kv_type=kv_type,
        draft_kv_type=(draft_kv_type or kv_type) if draft_model_path else None,
        split=split,
        seed=resolved_seed,
        sizing_mode=sizing_mode,
        suite_version_id=SUITE_VERSION,
        archive_sha256=(bundle.archive_sha256 if bundle else None),
        approx_archive_tokens=(bundle.approx_archive_tokens if bundle else None),
        native_context_length=(spec.context_length if spec is not None else None),
        tasks_planned=len(bundle.tasks) if bundle else 21,
        managed=managed,
        attached=not managed,
        estimator_stage=(fit.stage if fit is not None else None),
        projected_peak_mib=(round(fit.projected_peak_mib, 2)
                             if fit is not None else None),
        projected_avail_mib=(round(fit.projected_avail_mib, 2)
                              if fit is not None else None),
        start_mem_avail_mib=round(start_avail, 1),
        start_mem_total_mib=round(start_total, 1),
    )

    try:
        initial_reason = snapshot(rec, samples=mem_samples)
        if initial_reason:
            abort.append(initial_reason)
            raise RuntimeError(initial_reason)

        def monitor_loop():
            while not stop_event.wait(0.5):
                reason = snapshot(rec, samples=mem_samples)
                if reason and not abort:
                    abort.append(reason)

        monitor = threading.Thread(target=monitor_loop, daemon=True)
        monitor.start()

        if managed:
            launch = launch_server(
                model_path, window, kv_type, draft_model_path,
                draft_kv_type, port=port, image=image, extra_args=extra_args,
                cur_avail_mib=start_avail)
            cid = launch["cid"]
            rec.write("launch", container=cid, image=image,
                      server_args=launch["server_args"],
                      mounts=launch["mounts"])
            wait_ready(cid, abort, startup_timeout, endpoint)
            rec.write("ready")
            raw_startup = capture_logs(cid)
            startup_summary = parse_kv_cache_log(raw_startup)
            rec.write("kv_cache", phase="startup",
                      **_kv_summary_fields(startup_summary))

        if audit:
            with (out_dir / f"rung-{window}.loaded.json").open("w") as out:
                subprocess.run(
                    ["bash", str(audit), "--tegra-secs", "2"], stdout=out,
                    env={**os.environ, "PATH": "/usr/bin:/bin"}, check=True)

        if sizing_mode == "exact_local":
            def tokenize_fn(system, prompt):
                return render_prompt_tokens(endpoint, system, prompt, timeout_s)
            bundle = build_corpus(
                window, split=split, seed=seed, sizing_mode=sizing_mode,
                tokenize_fn=tokenize_fn, max_tokens=max_task_tokens)
            rec.write("corpus", archive_sha256=bundle.archive_sha256,
                      approx_archive_tokens=bundle.approx_archive_tokens,
                      sizing_mode=sizing_mode)

        session = run_window_session(
            rec, endpoint, bundle.tasks, window=window, timeout_s=timeout_s,
            abort=abort, save_responses=save_responses,
            response_log=resp_path)
        for w in session.get("warnings", []):
            if w not in warnings:
                warnings.append(w)
        if (session.get("status") == "prompt_overflow"
                and "prompt_overflow" not in warnings):
            warnings.append("prompt_overflow")
    except Exception as exc:  # noqa: BLE001
        message = str(exc).strip()
        if abort:
            exception_reason = abort[0]
        elif message in ("load_failed", "startup_timeout"):
            exception_reason = message
        else:
            exception_reason = type(exc).__name__
        warnings.append(exception_reason)
        rec.write("abort", reason=exception_reason)
    finally:
        if managed and cid:
            try:
                for warning in (stop_server(cid, log_path) or []):
                    if warning not in warnings:
                        warnings.append(warning)
            except Exception as exc:  # noqa: BLE001
                warnings.append("cleanup_" + type(exc).__name__)
                rec.write("abort", reason="cleanup_" + type(exc).__name__)
        stop_event.set()
        if monitor is not None:
            monitor.join(timeout=5)
        snapshot(rec, samples=mem_samples)
        if managed and log_path.is_file():
            final_summary = parse_kv_cache_log(
                log_path.read_text(errors="replace"))
            rec.write("kv_cache", phase="final",
                      **_kv_summary_fields(final_summary))
        elif (not managed and attached_log is not None
              and Path(attached_log).is_file()):
            log_text = Path(attached_log).read_text(errors="replace")
            log_path.write_text(log_text, encoding="utf-8")
            final_summary = parse_kv_cache_log(log_text)
            rec.write("kv_cache", phase="final",
                      **_kv_summary_fields(final_summary))
        summary = final_summary or startup_summary
        turns_attempted = (session.get("turns_attempted")
                            if session is not None else 0)
        attached_unverified = not managed and summary is None
        if attached_unverified:
            for w in ("kv_allocation_unverified", "gpu_offload_unverified"):
                if w not in warnings:
                    warnings.append(w)
        if summary is not None:
            if not summary.entries:
                warnings.append("kv_allocation_unverified")
            if not summary.offload_pairs:
                warnings.append("gpu_offload_unverified")
            elif not summary.all_offloaded:
                warnings.append("gpu_offload_unverified")
            if summary.truncated_any:
                warnings.append("truncated")
            if (managed and turns_attempted > 0
                    and summary.truncation_count < turns_attempted):
                if "truncation_unverified" not in warnings:
                    warnings.append("truncation_unverified")
        if abort:
            for reason in abort:
                if reason not in warnings:
                    warnings.append(reason)
        if session is not None and session.get(
                "turns_attempted", 0) != (len(bundle.tasks) if bundle else 0):
            if "incomplete_turns" not in warnings:
                warnings.append("incomplete_turns")
        peak_used_mib = None
        min_avail_mib = None
        min_swap_free_mib = None
        if mem_samples:
            peak_used_mib = max(
                (m["MemTotal"] - m["MemAvailable"]) / 1024.0
                for m in mem_samples)
            min_avail_mib = min(m["MemAvailable"] / 1024.0
                                 for m in mem_samples)
            swap_vals = [m["SwapFree"] / 1024.0 for m in mem_samples
                          if m.get("SwapTotal", 0) > 0]
            min_swap_free_mib = min(swap_vals) if swap_vals else None
        kv_total_mib = (summary.kv_total_mib if summary is not None
                         and summary.entries else None)
        recurrent_total_mib = (summary.recurrent_total_mib
                                 if summary is not None
                                 and summary.entries else None)
        cold_prefill = (session.get("cold_prefill_tok_s")
                         if session is not None else None)
        attached_only_warnings = (
            {"kv_allocation_unverified", "gpu_offload_unverified"}
            if attached_unverified else set())
        blocking_warnings = [w for w in warnings
                              if w not in attached_only_warnings]
        run_status = ("completed" if session is not None
                       and session.get("status") == "completed"
                       and not blocking_warnings and not abort else "failed")
        rec.write(
            "rung_summary",
            window=window,
            kv_total_mib=(round(kv_total_mib, 4)
                           if kv_total_mib is not None else None),
            peak_used_mib=(round(peak_used_mib, 2)
                            if peak_used_mib is not None else None),
            min_avail_mib=(round(min_avail_mib, 2)
                            if min_avail_mib is not None else None),
            min_swap_free_mib=(round(min_swap_free_mib, 2)
                                if min_swap_free_mib is not None else None),
            cold_prefill_tok_s=cold_prefill,
            turns_attempted=(session.get("turns_attempted")
                              if session else 0),
            turns_succeeded=(session.get("turns_succeeded")
                              if session else 0),
            turns_failed=(session.get("turns_failed") if session else 0),
            warnings=warnings,
            run_status=run_status,
        )
        rec.write("run_end", power_mode=power_mode(), warnings=warnings,
                  run_status=run_status)
        rec.close()

    rung = {
        "window": window,
        "status": "passed" if run_status == "completed" else "failed",
        "run_status": run_status,
        "jsonl": jsonl_path.name,
        "log": (log_path.name
                if managed or log_path.is_file() else None),
        "start_mem_avail_mib": round(start_avail, 2),
        "start_mem_total_mib": round(start_total, 2),
        "start_mem_used_mib": round(max(0.0, start_total - start_avail), 2),
        "kv_total_mib": (round(kv_total_mib, 4)
                          if kv_total_mib is not None else None),
        "recurrent_total_mib": (round(recurrent_total_mib, 4)
                                  if recurrent_total_mib is not None
                                  else None),
        "peak_used_mib": (round(peak_used_mib, 2)
                          if peak_used_mib is not None else None),
        "min_avail_mib": (round(min_avail_mib, 2)
                           if min_avail_mib is not None else None),
        "min_swap_free_mib": (round(min_swap_free_mib, 2)
                               if min_swap_free_mib is not None else None),
        "cold_prefill_tok_s": cold_prefill,
        "warnings": warnings,
        "abort": list(abort),
        "exception_reason": exception_reason,
        "turns_planned": len(bundle.tasks) if bundle else 21,
        "turns_attempted": session.get("turns_attempted") if session else 0,
        "turns_succeeded": session.get("turns_succeeded") if session else 0,
        "turns_failed": session.get("turns_failed") if session else 0,
        "turns_cancelled": session.get("turns_cancelled") if session else 0,
        "estimator_stage_before": fit.stage if fit is not None else None,
        "projected_mib": (round(fit.projected_peak_mib, 2)
                          if fit is not None else None),
        "projected_peak_mib": (round(fit.projected_peak_mib, 2)
                                 if fit is not None else None),
        "projected_avail_mib": (round(fit.projected_avail_mib, 2)
                                  if fit is not None else None),
        "projected_kv_mib": (round(fit.projected_kv_mib, 2)
                               if fit is not None else None),
        "budget_mib": fit.memory_cap_mib if fit is not None else MEMORY_CAP_MIB,
        "memory_cap_mib": (fit.memory_cap_mib if fit is not None
                             else MEMORY_CAP_MIB),
        "min_required_avail_mib": (fit.required_avail_mib if fit is not None
                                     else MIN_AVAILABLE_MIB + SAFETY_MARGIN_MIB),
        "recommended_timeout_s": (fit.recommended_timeout_s
                                    if fit is not None else 180),
        "kv_types_seen": (list(summary.kv_types_seen)
                            if summary is not None else []),
        "cells_seen": (list(summary.cells_seen)
                         if summary is not None else []),
        "all_offloaded": (summary.all_offloaded if summary is not None
                            else False),
        "offload_failures": (list(summary.offload_failures)
                               if summary is not None else []),
        "truncation_count": (summary.truncation_count
                               if summary is not None else 0),
        "truncated_any": (summary.truncated_any
                           if summary is not None else False),
        "prompt_overflow": any(
            w == "prompt_overflow" for w in warnings)
        or (session is not None
            and session.get("status") == "prompt_overflow"),
        "archive_sha256": bundle.archive_sha256 if bundle else None,
        "approx_archive_tokens": (bundle.approx_archive_tokens
                                    if bundle else None),
    }
    return rung


def _ladder_meta(*, spec, draft_spec, split, seed, sizing_mode, kv_type,
                  draft_kv_type, model_path, draft_model_path, other_load,
                  image, managed, attached_url, max_window, min_window,
                  max_task_tokens: int = 256) -> dict:
    pm = power_mode()
    mem = meminfo()
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scope": SCOPE,
        "suite_version": SUITE_VERSION,
        "date": date.today().isoformat(),
        "l4t": read_first_line("/etc/nv_tegra_release"),
        "power_mode": _pm_string(pm),
        "model": _model_label(model_path, draft_model_path),
        "model_source": "local GGUF" if model_path else "attached",
        "draft_model": (Path(draft_model_path).name
                         if draft_model_path else None),
        "temperature": 0,
        "max_tokens": max_task_tokens,
        "runtime": image if managed else "attached",
        "other_load": other_load,
        "split": split,
        "seed": seed if seed is not None else SPLIT_SEEDS[split],
        "sizing_mode": sizing_mode,
        "kv_type": kv_type,
        "draft_kv_type": (draft_kv_type or kv_type) if draft_model_path else None,
        "native_context_length": (spec.context_length if spec else None),
        "architecture": spec.architecture if spec else None,
        "managed": managed,
        "attached_url": attached_url,
        "max_window": max_window,
        "min_window": min_window,
        "start_mem_avail_mib": round(mem["MemAvailable"] / 1024.0, 1),
        "start_mem_total_mib": round(mem["MemTotal"] / 1024.0, 1),
    }


def _write_ladder_json(path: Path, meta: dict, rungs: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rungs": rungs}, f, indent=2)
        f.write("\n")


def _sanity_only_warnings(warnings) -> bool:
    """True when every warning is a per-turn output-sanity flag."""
    for w in warnings or ():
        if w in SANITY_WARNING_NAMES:
            continue
        match = re.match(r"^turn_\d+_(.+)$", str(w))
        if match and match.group(1) in SANITY_WARNING_NAMES:
            continue
        return False
    return True


def _rung_feeds_estimator(rung: dict, *,
                           continue_on_sanity_fail: bool,
                           max_sanity_fail_fraction: float = 0.5) -> bool:
    """Whether a rung's KV/memory observation is usable by the estimator."""
    if (rung.get("kv_total_mib") is None
            or rung.get("peak_used_mib") is None
            or rung.get("min_avail_mib") is None):
        return False
    if rung.get("abort") or rung.get("exception_reason"):
        return False
    if rung.get("prompt_overflow"):
        return False
    if (rung.get("status") == "passed"
            and rung.get("run_status") == "completed"
            and rung.get("turns_failed", 0) == 0):
        return True
    if not continue_on_sanity_fail:
        return False
    # Continue only when the failure is purely output sanity: every turn was
    # attempted, no turn was cancelled, GPU offload was verified, the number
    # of failed turns is within the explicit fraction ceiling, and every
    # warning is a recognized turn-level output-sanity warning.
    planned = int(rung.get("turns_planned") or 0)
    attempted = int(rung.get("turns_attempted") or 0)
    failed = int(rung.get("turns_failed") or 0)
    if planned <= 0 or attempted != planned:
        return False
    if failed <= 0:
        return False
    if failed > int(planned * float(max_sanity_fail_fraction)):
        return False
    if int(rung.get("turns_cancelled") or 0) != 0:
        return False
    if not rung.get("all_offloaded"):
        return False
    warnings = list(rung.get("warnings") or [])
    if not warnings:
        return False
    if any(w in CONTINUE_ON_SANITY_BLOCKING_WARNINGS for w in warnings):
        return False
    if not _sanity_only_warnings(warnings):
        return False
    return True


def _wait_and_admit_rung(estimator, window_value: int, *,
                           managed: bool = True,
                           timeout_s: float = 15.0,
                           min_preload_avail_mib: Optional[float] = None):
    """Wait for idle host state, then admit ``window_value`` from live memory.

    Returns ``(admitted, skip_reason, fit, live)``.  Called before every
    managed rung launch (main ladder and midpoint).

    Fails closed: admission is only granted after the host is actually idle
    (zero running containers, successful Docker discovery, idle GPU load when
    the sensor is readable, ``MemAvailable >= min_preload_avail_mib`` when
    supplied, and settled memory: ``MemAvailable``/``SwapFree`` must have
    stopped changing).  If the deadline expires without idle recovery and
    settled memory, admission is rejected with an explicit reason
    (``memory_not_settled`` when memory was still moving) and never falls
    through.
    """
    total_mib = avail_mib = swap_total_mib = swap_free_mib = None
    idle_ok = True
    idle_reason: Optional[str] = None
    if managed:
        deadline = time.monotonic() + float(timeout_s)
        prev_avail: Optional[float] = None
        prev_swap: Optional[float] = None
        while True:
            docker_error: Optional[str] = None
            containers: Optional[str]
            try:
                raw_containers = docker("ps", "-q")
                if not isinstance(raw_containers, str):
                    docker_error = (
                        "unexpected docker ps output type: "
                        f"{type(raw_containers).__name__}")
                    containers = None
                else:
                    containers = raw_containers.strip()
            except Exception as exc:  # noqa: BLE001
                docker_error = f"{type(exc).__name__}: {exc}"
                containers = None
            gpu_load_path = SENSORS.get("gpu_load")
            gpu_load = (read_first_line(gpu_load_path)
                         if gpu_load_path is not None else None)
            mem = meminfo()
            total_mib = mem.get("MemTotal", 0) / 1024.0
            avail_mib = mem.get("MemAvailable", 0) / 1024.0
            swap_total_mib = mem.get("SwapTotal", 0) / 1024.0
            swap_free_mib = mem.get("SwapFree", 0) / 1024.0

            reason: Optional[str] = None
            if docker_error is not None or containers is None:
                reason = "docker_discovery_failed"
            elif containers != "":
                reason = "external_container_running"
            elif gpu_load is not None and gpu_load != "0":
                reason = "gpu_busy"
            elif (min_preload_avail_mib is not None
                  and avail_mib < float(min_preload_avail_mib)):
                reason = "below_preload_floor"

            settled = (
                prev_avail is not None
                and abs(avail_mib - prev_avail) <= 64.0
                and abs(swap_free_mib - prev_swap) <= 32.0
            )
            if reason is None and settled:
                idle_ok = True
                idle_reason = None
                break
            if time.monotonic() >= deadline:
                # Never admit a rung whose memory was still declining or
                # otherwise unsettled at timeout: require BOTH no idle
                # blocker AND settled memory.
                if reason is None and not settled:
                    reason = "memory_not_settled"
                idle_ok = (reason is None) and settled
                idle_reason = reason
                break
            prev_avail, prev_swap = avail_mib, swap_free_mib
            time.sleep(1.0)
    if avail_mib is None:
        mem = meminfo()
        total_mib = mem.get("MemTotal", 0) / 1024.0
        avail_mib = mem.get("MemAvailable", 0) / 1024.0
        swap_total_mib = mem.get("SwapTotal", 0) / 1024.0
        swap_free_mib = mem.get("SwapFree", 0) / 1024.0
    live = {
        "avail_mib": round(avail_mib, 2),
        "total_mib": round(total_mib, 2),
        "used_mib": round(max(0.0, total_mib - avail_mib), 2),
        "swap_total_mib": round(swap_total_mib, 2),
        "swap_free_mib": round(swap_free_mib, 2),
    }
    if managed and not idle_ok:
        return False, idle_reason or "docker_discovery_failed", None, live
    if (min_preload_avail_mib is not None
            and avail_mib < float(min_preload_avail_mib)):
        return False, "below_preload_floor", None, live
    if swap_total_mib > 0 and swap_free_mib < MIN_SWAP_FREE_MIB + 150:
        return False, "low_swap_preflight", None, live
    fit = estimator.predict_fit(
        window_value, avail_mib, total_mib,
        cur_avail_mib=avail_mib, cur_total_mib=total_mib,
        memory_cap_mib=MEMORY_CAP_MIB,
        min_avail_mib=MIN_AVAILABLE_MIB,
        safety_margin_mib=SAFETY_MARGIN_MIB)
    if not fit.fits:
        reason = ("insufficient_live_headroom"
                  if estimator.observations else fit.reason)
        return False, reason, fit, live
    return True, None, fit, live


def run_ladder(*, model_path, draft_model_path=None, out_dir, other_load,
                kv_type: str = DEFAULT_KV,
                draft_kv_type: Optional[str] = None,
                split: str = "dev", seed: Optional[int] = None,
                sizing_mode: str = "canonical_comparable",
                max_window: int = DEFAULT_MAX_WINDOW,
                min_window: int = DEFAULT_MIN_WINDOW,
                port: int = DEFAULT_PORT, image: str = IMAGE,
                extra_args=(), audit=None, save_responses: bool = False,
                no_midpoint: bool = False,
                continue_on_sanity_fail: bool = False,
                max_sanity_fail_fraction: float = 0.5,
                managed: bool = True,
                attached_url: Optional[str] = None,
                attached_log=None,
                window: Optional[int] = None,
                min_preload_avail_mib: Optional[float] = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = extract_model_spec(model_path) if model_path else None
    draft_spec = (extract_model_spec(draft_model_path)
                   if draft_model_path else None)
    dkv = (draft_kv_type or kv_type) if draft_model_path else None
    estimator = EmpiricalMemoryModel(spec, kv_type, draft_spec, dkv)
    mem = meminfo()
    start_avail = mem["MemAvailable"] / 1024.0
    start_total = mem["MemTotal"] / 1024.0
    effective_ctx = (spec.context_length if spec is not None else 0)
    if (draft_spec is not None and draft_spec.context_length > 0
            and effective_ctx > 0):
        effective_ctx = min(effective_ctx, draft_spec.context_length)
    meta = _ladder_meta(
        spec=spec, draft_spec=draft_spec, split=split, seed=seed,
        sizing_mode=sizing_mode, kv_type=kv_type, draft_kv_type=dkv,
        model_path=model_path, draft_model_path=draft_model_path,
        other_load=other_load, image=image, managed=managed,
        attached_url=attached_url, max_window=max_window, min_window=min_window)
    meta["effective_context_length"] = effective_ctx
    meta["draft_native_context_length"] = (
        draft_spec.context_length if draft_spec is not None else None)
    ladder_path = out_dir / "ladder.json"
    rungs: list[dict] = []

    def record_skipped(window_value: int, fit, *, reason=None,
                        midpoint_of=None, midpoint: bool = False,
                        live=None):
        live = live or {}
        entry = {
            "window": window_value,
            "status": "skipped_by_estimator",
            "skipped_by_estimator": True,
            "reason": (reason if reason is not None
                        else (fit.reason if fit is not None
                              else "insufficient_live_headroom")),
            "stage": (fit.stage if fit is not None
                       else estimator.stage),
            "projected_mib": (round(fit.projected_peak_mib, 2)
                                if fit is not None else None),
            "projected_peak_mib": (round(fit.projected_peak_mib, 2)
                                     if fit is not None else None),
            "projected_avail_mib": (round(fit.projected_avail_mib, 2)
                                      if fit is not None else None),
            "projected_kv_mib": (round(fit.projected_kv_mib, 2)
                                   if fit is not None else None),
            "budget_mib": (fit.memory_cap_mib if fit is not None
                            else MEMORY_CAP_MIB),
            "memory_cap_mib": (fit.memory_cap_mib if fit is not None
                                 else MEMORY_CAP_MIB),
            "min_required_avail_mib": (fit.required_avail_mib
                                         if fit is not None
                                         else MIN_AVAILABLE_MIB
                                         + SAFETY_MARGIN_MIB),
            "min_avail_mib": (fit.min_avail_mib if fit is not None
                               else MIN_AVAILABLE_MIB),
            "safety_margin_mib": (fit.safety_margin_mib
                                    if fit is not None
                                    else SAFETY_MARGIN_MIB),
            "recommended_timeout_s": (fit.recommended_timeout_s
                                        if fit is not None else 180),
            "midpoint_of": list(midpoint_of) if midpoint_of else None,
            "live_mem_avail_mib": live.get("avail_mib"),
            "live_mem_total_mib": live.get("total_mib"),
            "live_swap_free_mib": live.get("swap_free_mib"),
        }
        if midpoint:
            entry["midpoint"] = True
        rungs.append(entry)
        return entry

    if not managed:
        if window is None:
            raise ValueError("attached mode requires --window")
        fit = estimator.predict_fit(
            window, start_avail, start_total,
            memory_cap_mib=MEMORY_CAP_MIB, min_avail_mib=MIN_AVAILABLE_MIB,
            safety_margin_mib=SAFETY_MARGIN_MIB)
        if not fit.fits:
            record_skipped(window, fit)
        else:
            rung = run_one_rung(
                model_path, window, kv_type=kv_type, out_dir=out_dir,
                other_load=other_load, draft_model_path=draft_model_path,
                draft_kv_type=dkv, split=split, seed=seed,
                sizing_mode=sizing_mode, port=port, image=image,
                extra_args=extra_args, audit=audit, fit=fit, spec=spec,
                draft_spec=draft_spec, save_responses=save_responses,
                managed=False, attached_url=attached_url,
                attached_log=attached_log)
            rung["estimator_stage_before"] = fit.stage
            rungs.append(rung)
        _write_ladder_json(ladder_path, meta, rungs)
        return {"meta": meta, "rungs": rungs, "ladder_path": str(ladder_path)}

    if spec is None:
        raise ValueError("managed mode requires --model-path")
    ladder = build_initial_ladder(
        effective_ctx, max_window=max_window, min_window=min_window)
    if not ladder:
        raise ValueError(
            f"empty ladder for effective context_length={effective_ctx} "
            f"with min_window={min_window} max_window={max_window}")
    last_pass: Optional[int] = None
    try:
        for window_value in ladder:
            admitted, skip_reason, fit, live = _wait_and_admit_rung(
                estimator, window_value, managed=True,
                min_preload_avail_mib=min_preload_avail_mib)
            if not admitted:
                record_skipped(
                    window_value, fit, reason=skip_reason,
                    midpoint_of=(last_pass, window_value)
                    if last_pass is not None else None,
                    live=live)
                if (skip_reason != "low_swap_preflight"
                        and not no_midpoint and last_pass is not None):
                    mid = choose_midpoint(last_pass, window_value)
                    if mid is not None:
                        mid_admitted, mid_reason, mid_fit, mid_live = (
                            _wait_and_admit_rung(
                                estimator, mid, managed=True,
                                min_preload_avail_mib=min_preload_avail_mib))
                        if not mid_admitted:
                            record_skipped(
                                mid, mid_fit, reason=mid_reason,
                                midpoint_of=(last_pass, window_value),
                                midpoint=True, live=mid_live)
                        else:
                            mid_rung = run_one_rung(
                                model_path, mid, kv_type=kv_type,
                                out_dir=out_dir, other_load=other_load,
                                draft_model_path=draft_model_path,
                                draft_kv_type=dkv, split=split, seed=seed,
                                sizing_mode=sizing_mode, port=port,
                                image=image, extra_args=extra_args,
                                audit=audit, fit=mid_fit, spec=spec,
                                draft_spec=draft_spec,
                                save_responses=save_responses,
                                managed=True)
                            mid_rung["midpoint"] = True
                            mid_rung["midpoint_of"] = [last_pass, window_value]
                            mid_rung["estimator_stage_before"] = mid_fit.stage
                            mid_rung["admit_live_mem_avail_mib"] = (
                                mid_live.get("avail_mib"))
                            mid_rung["admit_live_mem_total_mib"] = (
                                mid_live.get("total_mib"))
                            rungs.append(mid_rung)
                break
            rung = run_one_rung(
                model_path, window_value, kv_type=kv_type, out_dir=out_dir,
                other_load=other_load, draft_model_path=draft_model_path,
                draft_kv_type=dkv, split=split, seed=seed,
                sizing_mode=sizing_mode,
                max_task_tokens=256,
                port=port, image=image, extra_args=extra_args,
                audit=audit, fit=fit, spec=spec, draft_spec=draft_spec,
                save_responses=save_responses, managed=True)
            rung["estimator_stage_before"] = fit.stage
            rung["admit_live_mem_avail_mib"] = live.get("avail_mib")
            rung["admit_live_mem_total_mib"] = live.get("total_mib")
            rungs.append(rung)
            if _rung_feeds_estimator(
                    rung,
                    continue_on_sanity_fail=continue_on_sanity_fail,
                    max_sanity_fail_fraction=max_sanity_fail_fraction):
                rung_start_used = rung.get("start_mem_used_mib")
                if (rung_start_used is None
                        and rung.get("start_mem_avail_mib") is not None
                        and rung.get("start_mem_total_mib") is not None):
                    rung_start_used = max(
                        0.0,
                        float(rung["start_mem_total_mib"])
                        - float(rung["start_mem_avail_mib"]))
                estimator.add_observation(RungObservation(
                    window=window_value,
                    kv_total_mib=float(rung["kv_total_mib"]),
                    recurrent_total_mib=float(
                        rung.get("recurrent_total_mib") or 0.0),
                    peak_used_mib=float(rung["peak_used_mib"]),
                    min_avail_mib=float(rung["min_avail_mib"]),
                    min_swap_free_mib=rung.get("min_swap_free_mib"),
                    cold_prefill_tok_s=rung.get("cold_prefill_tok_s"),
                    obs_start_used_mib=(float(rung_start_used)
                                         if rung_start_used is not None
                                         else None),
                ))
                last_pass = window_value
            else:
                break
    finally:
        _write_ladder_json(ladder_path, meta, rungs)
    return {"meta": meta, "rungs": rungs, "ladder_path": str(ladder_path)}


def dry_run_plan(model_path, draft_model_path=None, kv_type: str = DEFAULT_KV,
                  draft_kv_type: Optional[str] = None,
                  max_window: int = DEFAULT_MAX_WINDOW,
                  min_window: int = DEFAULT_MIN_WINDOW) -> dict:
    spec = extract_model_spec(model_path)
    draft_spec = (extract_model_spec(draft_model_path)
                   if draft_model_path else None)
    estimator = EmpiricalMemoryModel(spec, kv_type, draft_spec,
                                      draft_kv_type or kv_type)
    mem = meminfo()
    start_avail = mem["MemAvailable"] / 1024.0
    start_total = mem["MemTotal"] / 1024.0
    effective_ctx = spec.context_length
    if (draft_spec is not None and draft_spec.context_length > 0
            and effective_ctx > 0):
        effective_ctx = min(effective_ctx, draft_spec.context_length)
    ladder = build_initial_ladder(
        effective_ctx, max_window=max_window, min_window=min_window)
    estimates = []
    for w in ladder:
        fit = estimator.predict_fit(
            w, start_avail, start_total, memory_cap_mib=MEMORY_CAP_MIB,
            min_avail_mib=MIN_AVAILABLE_MIB,
            safety_margin_mib=SAFETY_MARGIN_MIB)
        estimates.append({
            "window": w,
            "static_kv_mib": round(estimator.static_kv_mib(w), 2),
            "projected_kv_mib": round(fit.projected_kv_mib, 2),
            "projected_peak_mib": round(fit.projected_peak_mib, 2),
            "projected_avail_mib": round(fit.projected_avail_mib, 2),
            "fits": fit.fits,
            "reason": fit.reason,
            "stage": fit.stage,
            "recommended_timeout_s": fit.recommended_timeout_s,
        })
    return {
        "architecture": spec.architecture,
        "model": Path(model_path).name,
        "native_context_length": spec.context_length,
        "draft_native_context_length": (
            draft_spec.context_length if draft_spec is not None else None),
        "effective_context_length": effective_ctx,
        "context_length": effective_ctx,
        "block_count": spec.block_count,
        "embedding_length": spec.embedding_length,
        "head_count": spec.head_count,
        "head_count_kv": spec.head_count_kv,
        "key_length": spec.key_length,
        "value_length": spec.value_length,
        "key_length_swa": spec.key_length_swa,
        "value_length_swa": spec.value_length_swa,
        "sliding_window": spec.sliding_window,
        "sliding_window_pattern_layers": (
            len(spec.sliding_window_pattern)
            if spec.sliding_window_pattern else 0),
        "sliding_window_layers": (
            sum(1 for x in spec.sliding_window_pattern if x)
            if spec.sliding_window_pattern else 0),
        "shared_kv_layers": spec.shared_kv_layers,
        "full_attention_interval": spec.full_attention_interval,
        "num_loops": spec.num_loops,
        "file_size_mib": round(spec.file_size_mib, 2),
        "kv_type": kv_type,
        "draft_model": draft_spec.name if draft_spec else None,
        "draft_kv_type": (draft_kv_type or kv_type) if draft_spec else None,
        "start_mem_avail_mib": round(start_avail, 1),
        "start_mem_total_mib": round(start_total, 1),
        "ladder": ladder,
        "stage_a_estimates": estimates,
        "model_loaded": False,
        "docker_called": False,
    }


def parse_args(argv: Optional[list[str]] = None):
    p = argparse.ArgumentParser(
        description="Model-agnostic long-context benchmark runner (orch-lc-v1)")
    p.add_argument("--model-path", type=Path, default=None)
    p.add_argument("--draft-model-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--other-load", default=None)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--kv", default=DEFAULT_KV,
                   choices=["f16", "bf16", "q8_0", "q5_1", "q5_0",
                            "q4_1", "q4_0", "iq4_nl"])
    p.add_argument("--draft-kv", default=None,
                   choices=["f16", "bf16", "q8_0", "q5_1", "q5_0",
                            "q4_1", "q4_0", "iq4_nl"])
    p.add_argument("--max-window", type=int, default=DEFAULT_MAX_WINDOW)
    p.add_argument("--min-window", type=int, default=DEFAULT_MIN_WINDOW)
    p.add_argument("--dry-run-plan", action="store_true")
    p.add_argument("--attached-url", nargs="?", const=DEFAULT_ENDPOINT,
                   default=None)
    p.add_argument("--attached-log", type=Path, default=None,
                   help="optional llama-server log for attached-mode KV/offload "
                        "verification")
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--sizing-mode",
                   choices=["canonical_comparable", "exact_local"],
                   default="canonical_comparable")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--save-responses", action="store_true")
    p.add_argument("--audit", type=Path, default=None)
    p.add_argument("--extra-server-arg", action="append", default=[],
                   help="repeatable extra argument passed to llama-server")
    p.add_argument("--no-midpoint", action="store_true")
    p.add_argument("--continue-on-sanity-fail", action="store_true",
                   help="keep climbing the ladder after output-sanity "
                        "failures (records failures faithfully and feeds the "
                        "estimator)")
    p.add_argument("--max-sanity-fail-fraction", type=float, default=0.5,
                   help="maximum fraction of failed turns allowed by "
                        "--continue-on-sanity-fail (default 0.5)")
    p.add_argument("--min-preload-avail-mib", type=float,
                   default=DEFAULT_MIN_PRELOAD_AVAIL_MIB,
                   help="minimum MemAvailable in MiB before loading "
                        "(default 4785.15625 = 4,900,000 kB)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    a = parse_args(argv)
    if a.dry_run_plan:
        if a.model_path is None:
            raise SystemExit("--dry-run-plan requires --model-path")
        plan = dry_run_plan(
            a.model_path, a.draft_model_path, a.kv, a.draft_kv,
            a.max_window, a.min_window)
        print(json.dumps(plan, indent=2))
        return 0
    if a.out_dir is None:
        raise SystemExit("--out-dir is required")
    if a.other_load is None:
        raise SystemExit("--other-load is required")
    if a.attached_url is not None:
        if a.window is None:
            raise SystemExit("--attached-url requires --window")
        result = run_ladder(
            model_path=a.model_path, draft_model_path=a.draft_model_path,
            out_dir=a.out_dir, other_load=a.other_load, kv_type=a.kv,
            draft_kv_type=a.draft_kv, split=a.split, seed=a.seed,
            sizing_mode=a.sizing_mode, max_window=a.max_window,
            min_window=a.min_window, port=a.port, image=a.image,
            extra_args=a.extra_server_arg, audit=a.audit,
            save_responses=a.save_responses, no_midpoint=a.no_midpoint,
            continue_on_sanity_fail=a.continue_on_sanity_fail,
            max_sanity_fail_fraction=a.max_sanity_fail_fraction,
            managed=False, attached_url=a.attached_url,
            attached_log=a.attached_log, window=a.window)
        print(json.dumps({"ladder": result["ladder_path"],
                           "rungs": result["rungs"]}, indent=2))
        return 0
    if a.model_path is None:
        raise SystemExit("--model-path is required in managed mode")
    preflight_checks(min_avail_mib=a.min_preload_avail_mib)
    result = run_ladder(
        model_path=a.model_path, draft_model_path=a.draft_model_path,
        out_dir=a.out_dir, other_load=a.other_load, kv_type=a.kv,
        draft_kv_type=a.draft_kv, split=a.split, seed=a.seed,
        sizing_mode=a.sizing_mode, max_window=a.max_window,
        min_window=a.min_window, port=a.port, image=a.image,
        extra_args=a.extra_server_arg, audit=a.audit,
        save_responses=a.save_responses, no_midpoint=a.no_midpoint,
        continue_on_sanity_fail=a.continue_on_sanity_fail,
        max_sanity_fail_fraction=a.max_sanity_fail_fraction,
        managed=True, min_preload_avail_mib=a.min_preload_avail_mib)
    print(json.dumps({"ladder": result["ladder_path"],
                       "rungs": result["rungs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
