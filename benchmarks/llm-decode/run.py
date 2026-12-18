#!/usr/bin/env python3
"""Collect LLM latency events from a running llama-server (protocol_version 2).

Sends every prompt in prompts.txt once, in order, with the same system prompt,
and writes a JSONL event stream. It does no arithmetic on latencies:
analyze.py turns the events into percentiles. Prompt and response text are
never written to the JSONL file; output-sanity checks run in memory only.

Events written (one JSON object per line, `t` is a monotonic timestamp):
  run_start            metadata for the result file (see docs/methodology.md)
  telemetry            memory, swap, thermal zones, clocks, throttle flags,
                       GPU/NvMap footprint and top PSS, every --sample-interval
  server_launch_start  --pre-launch-cmd started (sampler is already running)
  server_launch_done   ... and exited 0
  server_launch_failed ... or failed, timed out or could not start
  turn_not_attempted   a planned turn that never started
  request_sent         turn index
  first_token          first non-empty answer or reasoning delta
  chunk_received       every non-empty delta chunk (for inter-chunk latency)
  turn_done            ALWAYS emitted once per attempted turn, with a terminal
                       status, timings, usage, prefix-cache state, sanity flags
  run_end              run_status, power_mode_end, warnings, turn counts

Exit code: 0 completed, 2 partial, 1 failed, 130 aborted.

Usage:
  python3 run.py --label nanbeige-q4 --model "<file>" --model-source "<repo>" \
      --binary "<image or commit>" --other-load "none" --out ../raw/x.jsonl
"""
import argparse
import glob
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_VERSION = 2
ENABLE_THINKING = False  # requests always send enable_thinking=false
EXPECTED_POWER_MODE = "MAXN_SUPER"
NVMAP_CLIENTS = "/sys/kernel/debug/nvmap/iovmm/clients"
BUF_CAP_CHARS = 200_000  # in-memory only, for the loop detector

EXIT_CODES = {"completed": 0, "partial": 2, "failed": 1, "aborted": 130}


# --------------------------------------------------------------------------
# Host readers (all work without sudo; anything unreadable is omitted/None)
# --------------------------------------------------------------------------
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
    except (OSError, IndexError):
        pass
    return {"id": mode_id, "name": name, "source": "/var/lib/nvpmodel/status"}


def meminfo():
    wanted = {
        "MemTotal": "mem_total_kb",
        "MemAvailable": "mem_available_kb",
        "SwapTotal": "swap_total_kb",
        "SwapFree": "swap_free_kb",
    }
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            if key in wanted:
                out[wanted[key]] = int(rest.split()[0])  # kB
    return out


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def read_thermals():
    """{zone type: degrees C} from /sys/class/thermal (no sudo)."""
    out = {}
    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        ztype = read_first_line(os.path.join(zone, "type"))
        milli = read_int(os.path.join(zone, "temp"))
        if not ztype or milli is None:
            continue
        key = ztype
        if key in out:  # duplicate type names: disambiguate by zone number
            key = f"{ztype}#{os.path.basename(zone)[len('thermal_zone'):]}"
        out[key] = round(milli / 1000.0, 1)
    return out


def read_clocks():
    """{node name: kHz} for readable CPU/GPU/EMC frequency nodes."""
    out = {}
    for path in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        v = read_int(path)  # already kHz
        if v is not None:
            out["cpu" + path.split("/cpu")[2].split("/")[0]] = v
    for path in sorted(glob.glob("/sys/class/devfreq/*/cur_freq")):
        name = os.path.basename(os.path.dirname(path)).lower()
        kind = "gpu" if "gpu" in name else "emc" if ("emc" in name or "mc" == name) else None
        v = read_int(path)  # Hz
        if kind and v is not None:
            out[kind] = v // 1000
    if "emc" not in out:
        v = read_int("/sys/kernel/debug/bpmp/debug/clk/emc/rate")  # Hz, usually root-only
        if v is not None:
            out["emc"] = v // 1000
    return out


THROTTLE_GLOBS = (
    "/sys/devices/platform/*/throttle*",
    "/sys/devices/platform/*/*/throttle*",
    "/sys/devices/platform/*/*/*/throttle*",
)


def discover_throttle_nodes():
    nodes = []
    for pattern in THROTTLE_GLOBS:
        for path in glob.glob(pattern):
            if os.path.isfile(path) and read_int(path) is not None:
                nodes.append(path)
    return sorted(set(nodes))


def _parse_size_mib(token):
    m = re.fullmatch(r"(\d+)([KkMmGg]?)[Bb]?", token)
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2).lower()
    return n / 1024.0 if unit in ("", "k") else n if unit == "m" else n * 1024.0


def read_nvmap_mib():
    """Total NvMap iovmm allocation in MiB, or None if unreadable/unparsable."""
    try:
        with open(NVMAP_CLIENTS) as f:
            text = f.read()
    except OSError:
        return None
    rows = 0
    total = 0.0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].lower().startswith("total"):
            for tok in reversed(parts[1:]):
                v = _parse_size_mib(tok)
                if v is not None:
                    return round(v, 1)
        if len(parts) >= 3 and parts[-2].isdigit():
            v = _parse_size_mib(parts[-1])
            if v is not None:
                total += v
                rows += 1
    return round(total, 1) if rows else None


def read_smi_mib():
    """Sum of nvidia-smi compute-app memory in MiB, or None if not reported."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    vals = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if not re.fullmatch(r"\d+(\.\d+)?", line):
            return None  # "[N/A]" etc.: attribution unavailable, never 0
        vals.append(float(line))
    return round(sum(vals), 1) if vals else None


def top_pss_mib():
    """(largest per-process PSS in MiB or None, note or None) from smaps_rollup."""
    best = None
    unreadable = 0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Pss:"):
                        kb = int(line.split()[1])
                        if best is None or kb > best:
                            best = kb
                        break
        except PermissionError:
            unreadable += 1
        except OSError:  # process exited or kernel thread
            continue
    note = f"{unreadable} process(es) unreadable (permission denied)" if unreadable else None
    return (round(best / 1024.0, 1) if best is not None else None), note


# --------------------------------------------------------------------------
# Recorder and telemetry sampler
# --------------------------------------------------------------------------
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


class Sampler:
    """Background telemetry sampler; never raises into the main thread."""

    def __init__(self, rec, interval):
        self.rec = rec
        self.interval = interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.throttle_nodes = discover_throttle_nodes()
        self.throttle_baseline = {}
        self.smi_ok = None  # unknown until first probe
        self.n_samples = 0
        self.any_throttle = False
        self.any_throttle_known = False
        self.pss_unreadable = False
        self.gpu_unavailable = True

    def start(self):
        self._sample_safely()  # synchronous pre-launch sample, before the thread starts
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join()
        self._sample_safely()  # final sample at run end

    def _run(self):
        while not self.stop.is_set():
            self._sample_safely()
            self.stop.wait(self.interval)

    def _sample_safely(self):
        try:
            self.sample()
        except Exception:  # telemetry must never kill the run
            pass

    def _throttle(self):
        """(True|False|"unknown", source|None) from readable hw throttle nodes."""
        readable = 0
        for path in self.throttle_nodes:
            v = read_int(path)
            if v is None:
                continue
            readable += 1
            if "count" in os.path.basename(path):
                base = self.throttle_baseline.setdefault(path, v)
                if v > base:
                    return True, path
            elif v != 0:
                return True, path
        if readable:
            return False, f"sysfs:{readable} throttle node(s)"
        return "unknown", None

    def _gpu(self):
        v = read_nvmap_mib()
        if v is not None:
            return "nvmap:iovmm-clients", v
        if self.smi_ok is not False:
            v = read_smi_mib()
            self.smi_ok = v is not None
            if v is not None:
                return "nvidia-smi:compute-apps", v
        return "none", None

    def sample(self):
        mem = meminfo()
        thr, thr_src = self._throttle()
        gpu_src, gpu_mib = self._gpu()
        pss, pss_note = top_pss_mib()
        self.n_samples += 1
        if thr is True:
            self.any_throttle = True
        if thr != "unknown":
            self.any_throttle_known = True
        if pss_note:
            self.pss_unreadable = True
        if gpu_mib is not None:
            self.gpu_unavailable = False
        self.rec.write(
            "telemetry",
            **mem,
            thermals_c=read_thermals(),
            clocks_khz=read_clocks(),
            throttle_observed=thr,
            throttle_source=thr_src,
            gpu_source=gpu_src,
            gpu_used_mib=gpu_mib,
            top_pss_mib=pss,
            pss_note=pss_note,
        )


# --------------------------------------------------------------------------
# Output-sanity helpers (in memory only; text is never written)
# --------------------------------------------------------------------------
def detect_loop(text, n=4, min_words=20, frac=0.5):
    """True if most of the text is made of repeated n-gram shingles."""
    words = text.split()
    if len(words) >= min_words:
        grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    elif len(text) >= 200:  # no whitespace to speak of: character shingles
        n = 16
        grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    else:
        return False
    counts = Counter(grams)
    repeated = sum(1 for g in grams if counts[g] >= 3)
    return repeated / len(grams) >= frac


def prefix_cache_state(timings):
    if not isinstance(timings, dict):
        return "unknown"
    cache_n, prompt_n = timings.get("cache_n"), timings.get("prompt_n")
    if not isinstance(cache_n, (int, float)) or not isinstance(prompt_n, (int, float)):
        return "unknown"
    if cache_n == 0:
        return "cold"
    if prompt_n == 0:
        return "full"
    return "partial"


def is_timeout(exc):
    return isinstance(exc, (socket.timeout, TimeoutError))


# --------------------------------------------------------------------------
# One streamed turn
# --------------------------------------------------------------------------
def one_turn(rec, endpoint, system_prompt, prompt, turn, max_tokens,
             temperature=0.0, seed=None, turn_timeout=600.0):
    """Run one turn. Always emits exactly one turn_done. Returns (status, reason)."""
    body = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
    }
    if seed is not None:
        body["seed"] = seed
    status, reason = "failed", "unknown"
    finish = timings = usage = None
    got_first = content_seen = reasoning_seen = False
    buf, buflen = [], 0
    started = time.monotonic()
    rec.write("request_sent", turn=turn)
    try:
        req = urllib.request.Request(
            endpoint + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=turn_timeout) as resp:
            for raw in resp:
                if time.monotonic() - started > turn_timeout:
                    raise TimeoutError("turn deadline exceeded")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise RuntimeError("server_error")
                if chunk.get("timings"):
                    timings = chunk["timings"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or ""
                    if text or thought:
                        if not got_first:
                            rec.write("first_token", turn=turn)
                            got_first = True
                        rec.write("chunk_received", turn=turn)
                        content_seen = content_seen or bool(text)
                        reasoning_seen = reasoning_seen or bool(thought)
                        if buflen < BUF_CAP_CHARS:
                            buf.append(text + thought)
                            buflen += len(text) + len(thought)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        if finish is None:
            status, reason = "outcome_unknown", "stream_ended_without_finish_reason"
        else:
            status, reason = "succeeded", None
    except KeyboardInterrupt:
        status, reason = "cancelled", "interrupted"
        raise
    except urllib.error.HTTPError as e:
        status, reason = "failed", f"http_{e.code}"
    except urllib.error.URLError as e:
        if is_timeout(e.reason):
            status, reason = "timed_out", "timeout"
        else:
            status, reason = "failed", "connection_error"
    except json.JSONDecodeError:
        status, reason = "failed", "json_error"
    except RuntimeError as e:
        status, reason = "failed", str(e)
    except Exception as e:
        if is_timeout(e):
            status, reason = "timed_out", "timeout"
        elif isinstance(e, (ConnectionError, http.client.HTTPException)):
            # request was sent; the server may or may not have finished it
            status, reason = "outcome_unknown", "connection_lost"
        else:
            status, reason = "failed", f"unexpected_{type(e).__name__}"
    finally:
        text_all = "".join(buf)
        sanity = {
            "truncated": finish == "length",
            "thinking_leaked": reasoning_seen and not ENABLE_THINKING,
            "loop_detected": detect_loop(text_all),
            "empty_response": status == "succeeded" and not content_seen,
        }
        del text_all, buf
        rec.write(
            "turn_done",
            turn=turn,
            status=status,
            failure_reason=reason,
            finish_reason=finish,
            timings=timings,
            usage=usage,
            prefix_cache_state=prefix_cache_state(timings),
            output_sanity=sanity,
        )
    return status, reason


# --------------------------------------------------------------------------
# Pre-launch hook
# --------------------------------------------------------------------------
def run_pre_launch(rec, cmd, timeout):
    """Run the pre-launch command. Returns (ok, reason)."""
    rec.write("server_launch_start", cmd=cmd)
    started = time.monotonic()
    reason = None
    try:
        r = subprocess.run(shlex.split(cmd), timeout=timeout)
        if r.returncode != 0:
            reason = f"exit_{r.returncode}"
    except subprocess.TimeoutExpired:
        reason = "timeout"
    except (OSError, ValueError) as e:
        reason = f"cannot_start_{type(e).__name__}"
    elapsed = round(time.monotonic() - started, 3)
    if reason is None:
        rec.write("server_launch_done", elapsed_s=elapsed)
        return True, None
    rec.write("server_launch_failed", elapsed_s=elapsed, failure_reason=reason)
    return False, reason


def compute_run_status(planned, succeeded, pre_launch_failed, aborted):
    if aborted:
        return "aborted"
    if pre_launch_failed or succeeded == 0:
        return "failed"
    return "completed" if succeeded == planned else "partial"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--label", required=True, help="configuration name, e.g. nanbeige-q4")
    p.add_argument("--model", required=True, help="model file name and quantization")
    p.add_argument("--model-source", required=True, help="where the model file comes from")
    p.add_argument("--binary", required=True, help="llama.cpp build: image digest or commit")
    p.add_argument("--server-args", default="", help="llama-server arguments, for the record")
    p.add_argument("--other-load", required=True, help="what else was running")
    p.add_argument("--scope", choices=("component", "harness", "end-to-end"),
                   default="component", help="what the run isolates (default component)")
    p.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0)")
    p.add_argument("--seed", type=int, default=None, help="sampling seed; record it when temperature > 0")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--sample-interval", type=float, default=0.5,
                   help="telemetry sampling interval in seconds (default 0.5)")
    p.add_argument("--start-mem-avail-mib", type=float, default=None,
                   help="clean MemAvailable (MiB) measured before the server was launched; "
                        "default: read from /proc/meminfo at run start")
    p.add_argument("--pre-launch-cmd", default=None,
                   help="command (no shell) that launches the server, run after telemetry "
                        "starts so load-time memory is captured, e.g. 'serve.sh nanbeige-q4'")
    p.add_argument("--pre-launch-timeout", type=float, default=900.0,
                   help="seconds before --pre-launch-cmd is treated as failed (default 900)")
    p.add_argument("--turn-timeout", type=float, default=600.0,
                   help="per-turn timeout in seconds (default 600)")
    p.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    p.add_argument("--system-prompt", default=os.path.join(HERE, "system_prompt.txt"))
    p.add_argument("--out", required=True, help="JSONL output path (keep under benchmarks/raw/)")
    a = p.parse_args()
    if a.sample_interval <= 0 or a.turn_timeout <= 0:
        p.error("--sample-interval and --turn-timeout must be positive")

    with open(a.system_prompt) as f:
        system_prompt = f.read().strip()  # byte-identical on every request
    with open(a.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    planned = len(prompts)

    # Start memory is read before anything (including --pre-launch-cmd) runs.
    start_mem = a.start_mem_avail_mib
    if start_mem is None:
        start_mem = round(meminfo()["mem_available_kb"] / 1024.0, 1)
    start_mem_source = "pre_launch" if (a.start_mem_avail_mib is not None or a.pre_launch_cmd) else "run_start"
    if a.temperature == 0:
        sampling = "temp=0"
    elif a.seed is not None:
        sampling = f"temp={a.temperature:g}, seed={a.seed}"
    else:
        sampling = f"temp={a.temperature:g}"

    # Turn SIGTERM into the same clean abort path as Ctrl-C.
    def _term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rec = Recorder(a.out)
    power_start = power_mode()
    rec.write(
        "run_start",
        protocol_version=PROTOCOL_VERSION,
        date=date.today().isoformat(),
        scope=a.scope,
        l4t=read_first_line("/etc/nv_tegra_release"),
        power_mode=power_start,
        label=a.label,
        model=a.model,
        model_source=a.model_source,
        binary=a.binary,
        server_args=a.server_args,
        other_load=a.other_load,
        loadavg=read_first_line("/proc/loadavg"),
        temperature=a.temperature,
        seed=a.seed,
        sampling=sampling,
        max_tokens=a.max_tokens,
        n_prompts=planned,
        sample_interval_s=a.sample_interval,
        start_mem_avail_mib=start_mem,
        start_mem_source=start_mem_source,
    )

    sampler = Sampler(rec, a.sample_interval)
    sampler.start()  # before the server launches, so load peaks are captured

    counts = Counter()
    failure_reasons = Counter()
    attempted = 0
    aborted = False
    pre_launch_failed = False
    try:
        if a.pre_launch_cmd:
            ok, why = run_pre_launch(rec, a.pre_launch_cmd, a.pre_launch_timeout)
            if not ok:
                pre_launch_failed = True
                failure_reasons[f"pre_launch_{why}"] += 1
        if not pre_launch_failed:
            for i, prompt in enumerate(prompts):
                attempted += 1
                status, reason = one_turn(
                    rec, a.endpoint, system_prompt, prompt, i, a.max_tokens,
                    a.temperature, a.seed, a.turn_timeout,
                )
                counts[status] += 1
                if status != "succeeded":
                    failure_reasons[reason or "unknown"] += 1
    except KeyboardInterrupt:
        aborted = True
        if attempted and sum(counts.values()) < attempted:
            # the interrupted turn emitted its own turn_done(cancelled)
            counts["cancelled"] += 1
    finally:
        sampler.finish()

    not_attempted = planned - attempted
    why_not = "pre_launch_failed" if pre_launch_failed else "aborted"
    for i in range(attempted, planned):
        rec.write("turn_not_attempted", turn=i, reason=why_not)

    # Warnings
    warnings = []
    power_end = power_mode()
    for pm in (power_start, power_end):
        if pm is None or pm.get("name") is None:
            if "power_mode_unknown" not in warnings:
                warnings.append("power_mode_unknown")
        elif pm["name"] != EXPECTED_POWER_MODE and "non_maxn_power" not in warnings:
            warnings.append("non_maxn_power")
    if power_start and power_end and power_start.get("id") != power_end.get("id"):
        warnings.append("power_mode_changed")
    if sampler.any_throttle:
        warnings.append("throttling_observed")
    elif not sampler.any_throttle_known:
        warnings.append("throttle_unknown")
    if pre_launch_failed:
        warnings.append("pre_launch_failed")
    if aborted:
        warnings.append("interrupted")
    if a.temperature != 0 and a.seed is None:
        warnings.append("nonzero_temperature_without_seed")
    if sampler.gpu_unavailable:
        warnings.append("gpu_attribution_unavailable")
    if sampler.pss_unreadable:
        warnings.append("pss_partially_unreadable")
    if counts["timed_out"]:
        warnings.append("turn_timeouts")
    if counts["failed"] + counts["outcome_unknown"]:
        warnings.append("turn_failures")
    # Per-turn output-sanity flags are summarised by analyze.py; the run-level
    # warning list only carries what this process observed directly.

    succeeded = counts["succeeded"]
    run_status = compute_run_status(planned, succeeded, pre_launch_failed, aborted)
    rec.write(
        "run_end",
        run_status=run_status,
        power_mode_end=power_end,
        warnings=warnings,
        turns_planned=planned,
        turns_attempted=attempted,
        turns_succeeded=succeeded,
        turns_failed=counts["failed"] + counts["timed_out"] + counts["outcome_unknown"],
        turn_status_counts=dict(counts),
        turns_cancelled=counts["cancelled"],
        turns_not_attempted=not_attempted,
        failure_counts_by_reason=dict(failure_reasons),
        telemetry_samples=sampler.n_samples,
    )
    rec.close()
    return EXIT_CODES[run_status]


if __name__ == "__main__":
    raise SystemExit(main())
