"""Collect one Nanbeige4.3 component run, from pre-load through shutdown."""
import argparse
import grp
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import kv_context
import run

HERE = Path(__file__).parent
IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:48b1b70584dddab6823b23d9cb7c1dc6ecf4559ba44d30ae6fc623bf6009e4f3"
TARGET = "Nanbeige/Nanbeige4.3-3B-GGUF@fe50591c889c2beeb957f0bc39a9bec23783846f"
DRAFT = "Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF@45d094369a6b9a069431a3b2dd83dcb8bd4d32fc"
DRAFT_FILE = "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
URL = "http://127.0.0.1:8000"
FACTS = {10: r"\b(eight|8)\s+minutes?", 16: r"\b(3|three)\b", 17: r"\bcanberra\b"}
SYS = Path("/sys")
SENSORS = {
    "gpu_hz": SYS / "class/devfreq/17000000.gpu/cur_freq",
    "emc_hz": SYS / "class/devfreq/bwmgr/cur_freq",
    "gpu_load": SYS / "devices/platform/17000000.gpu/load",
}
for zone in SYS.glob("class/thermal/thermal_zone*"):
    SENSORS[run.read_first_line(zone / "type") or zone.name] = zone / "temp"
for cpu in SYS.glob("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
    SENSORS[cpu.parent.parent.name + "_khz"] = cpu
for counter in SYS.glob("class/hwmon/*/oc*_event_cnt"):
    SENSORS[counter.name] = counter


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=90).strip()


def snapshot(rec, pid, *, context=False):
    values = {k: run.read_first_line(p) for k, p in SENSORS.items()}
    proc = {}
    if pid:
        # Do not double-count shared client fds or add driver memory to system RAM.
        clients = {}
        for fd in Path(f"/proc/{pid}/fdinfo").glob("*"):
            try:
                fields = dict(line.split(":", 1) for line in fd.read_text().splitlines()
                              if line.startswith("drm-"))
            except OSError:
                continue
            sizes = [int(v.split()[0]) for k, v in fields.items()
                     if k.startswith("drm-resident-") and v.endswith("KiB")]
            if sizes and "drm-client-id" in fields:
                clients[fields["drm-client-id"]] = sum(sizes)
        if clients:
            proc["driver_kib"] = sum(clients.values())
        for filename in ("smaps_rollup", "status"):
            try:
                for line in Path(f"/proc/{pid}/{filename}").read_text().splitlines():
                    key = line.split(":")[0]
                    if key in ("Pss", "RssAnon"):
                        proc[key] = int(line.split()[1])
            except OSError:
                pass
    mem = run.meminfo()
    mode = run.read_first_line("/var/lib/nvpmodel/status")
    rec.write("mem", **mem, mode=mode, sensors=values, **proc)
    if mode != "pmode:0002":
        return "power_mode_drift"
    swap_floor = kv_context.MIN_SWAP_MIB if context else 750
    if mem["SwapTotal"] and mem["SwapFree"] < swap_floor * 1024:
        return "low_swap"
    if context and mem["MemAvailable"] < kv_context.MIN_AVAILABLE_MIB * 1024:
        return "low_memory"
    if max(mem["MemTotal"] - mem["MemAvailable"],
           proc.get("driver_kib", 0) + proc.get("RssAnon", 0)) > 7100 * 1024:
        return "memory_cap"


def wait_ready(cid, abort):
    for _ in range(120):
        if abort:
            raise RuntimeError(abort[0])
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                raise RuntimeError("load_failed")
            time.sleep(1)
    raise TimeoutError("startup_timeout")


def check_turn(rec, i, system, prompt, abort):
    chunks = []

    def observe(text):
        if abort:
            raise RuntimeError(abort[0])
        rec.write("chunk", turn=i)
        chunks.append(text)

    result = run.one_turn(rec, URL, system, prompt, i, 256, observe=observe)
    text = "".join(chunks)
    flags = []
    if not text.strip():
        flags.append("empty")
    if result["has_reasoning"]:
        flags.append("reasoning")
    if result["finish_reason"] != "stop":
        flags.append(result["finish_reason"] or "missing_finish")
    if re.search(r"(.{12,}?)\1{3,}", text, re.S):
        flags.append("loop")
    # Only the fixed synthetic suite is supported. No reply text is persisted.
    fact = bool(re.search(FACTS[i], text, re.I)) if i in FACTS else None
    rec.write("terminal", turn=i, status="failed" if flags else "succeeded",
              reasons=flags, fact=fact, digest=hashlib.sha256(text.encode()).hexdigest())


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)


def retrieval(rec, size, code):
    """Untimed synthetic check, after the fixed workload. Reserve space for chat framing."""
    filler = " The shelf holds books and maps."
    step = len(post("/tokenize", {"content": filler, "add_special": False})["tokens"])
    side = filler * ((size - 64) // (2 * step))
    prompt = (f"{side} The only locker code is {code}.{side}"
              " What is the locker code? Reply with only the digits.")
    r = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 16, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    rec.write("retrieval", size=size, tokens=r["usage"]["prompt_tokens"],
              exact=r["choices"][0]["message"]["content"].strip() == code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("label", choices=[f"q{q}{cache}-{s}" for q in (4, 6)
                                    for cache in ("", "-ram0")
                                    for s in ("before", "dflash2", "after")])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--other-load", required=True)
    p.add_argument("--audit", type=Path, help="Optional local Jetson memory audit script")
    p.add_argument("--window", type=int, help="Run synthetic retrieval at this context size")
    p.add_argument("--kv", choices=["q8_0", "q5_1", "q4_0"])
    p.add_argument("--seed", type=int, default=743)
    a = p.parse_args()
    if (a.window is not None) != (a.kv is not None):
        p.error("--window and --kv must be used together")
    if a.window is not None and (a.label != "q4-ram0-dflash2" or a.window < 4096
                                 or a.window % 256):
        p.error("use q4-ram0-dflash2 and a multiple of 256 >= 4096")
    if a.out.exists():
        p.error("output already exists")
    quant = "Q4_K_M" if a.label.startswith("q4") else "Q6_K"
    file = f"Nanbeige4.3-3B-{quant}.gguf"
    model, source = file, TARGET
    args = ["-c", str(a.window or 2048), "-np", "1", "-ngl", "999", "-ub", "128", "-b", "512",
            "--jinja", "-lv", "4", "-fa", "on"]
    if "-ram0-" in a.label:
        args += ["--cache-ram", "0"]
    if a.label.endswith("-dflash2"):
        args += ["--spec-type", "draft-dflash2", "--spec-draft-model", "/models/" + DRAFT_FILE,
                 "--spec-draft-n-max", "7", "--spec-draft-ngl", "999"]
        model += " + " + DRAFT_FILE
        source += " + " + DRAFT
    system = (HERE / "system_prompt.txt").read_text().strip()
    prompts = [s.strip() for s in (HERE / "prompts.txt").read_text().splitlines() if s.strip()]
    if a.window:
        args += ["--no-context-shift", "--fit", "off", "-ctk", a.kv, "-ctv", a.kv,
                 "-ctkd", a.kv, "-ctvd", a.kv]
        prompts = kv_context.KEYS
        a.label = f"q4-dflash2-{a.kv}-{a.window}-{a.seed}"
    folder = Path(os.getenv("MODELS_DIR", Path.home() / "models")) / "nanbeige"
    if docker("ps", "-q") or run.read_first_line(SENSORS["gpu_load"]) != "0":
        p.error("expected idle GPU and no running containers")
    if (run.power_mode() or {}).get("name") != "MAXN_SUPER":
        p.error("expected MAXN_SUPER")
    if run.meminfo()["MemAvailable"] <= 4_900_000:
        p.error("insufficient pre-load memory")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rec = run.Recorder(a.out)
    rec.write("run_start", protocol_version=2, scope="component", label=a.label,
              date=run.date.today().isoformat(), model=model, model_source=source,
              binary=IMAGE, server_args=" ".join(args), other_load=a.other_load,
              l4t=run.read_first_line("/etc/nv_tegra_release"), power_mode=run.power_mode(),
              temperature=0, max_tokens=kv_context.LIMIT if a.window else 256,
              window=a.window, kv=a.kv, archive_seed=a.seed if a.window else None,
              n_prompts=len(prompts))
    stop, abort = threading.Event(), []
    pid = cid = None

    def sample():
        while not stop.wait(0.5):
            reason = snapshot(rec, pid, context=bool(a.window))
            if reason and not abort:
                abort.append(reason)

    monitor = threading.Thread(target=sample)
    error = snapshot(rec, None, context=bool(a.window))
    monitor.start()
    attempted = 0
    try:
        if error:
            abort.append(error)
            raise RuntimeError(error)
        rec.write("launch")
        cid = docker("run", "-d", "--pull=never", "--runtime", "nvidia",
                     "--user", f"{os.getuid()}:{os.getgid()}",
                     "--group-add", str(grp.getgrnam("video").gr_gid),
                     "--group-add", str(grp.getgrnam("render").gr_gid),
                     "-e", "HOME=/tmp",
                     "-e", "NVIDIA_DISABLE_REQUIRE=1", "-p", "127.0.0.1:8000:8080",
                     "-v", f"{folder.resolve()}:/models:ro", IMAGE, "-m", "/models/" + file,
                     "--host", "0.0.0.0", "--port", "8080", *args)
        pid = docker("inspect", "-f", "{{.State.Pid}}", cid)
        wait_ready(cid, abort)
        rec.write("ready")
        if a.audit:
            with a.out.with_suffix(".loaded.json").open("w") as out:
                subprocess.run(["bash", a.audit, "--tegra-secs", "2"], stdout=out,
                               env={**os.environ, "PATH": "/usr/bin:/bin"}, check=True)
        if a.window:
            if abort:
                raise RuntimeError(abort[0])
            kv_context.half_check(rec, post, a.window, a.seed)
            archive = kv_context.build(post, a.window, a.seed)
        for i, prompt in enumerate(prompts):
            if abort:
                raise RuntimeError(abort[0])
            attempted += 1
            try:
                if a.window:
                    if not kv_context.lookup(rec, URL, i, archive, a.window, abort):
                        abort.append("unexpected_fill_or_cache")
                else:
                    check_turn(rec, i, system, prompt, abort)
            except Exception as exc:
                status = "timed_out" if isinstance(exc, TimeoutError) else "failed"
                rec.write("terminal", turn=i, status=status, reasons=[type(exc).__name__])
                raise
        rec.write("workload_end")
        if a.window:
            return
        for size, code in [(1024, "832751"), (2048, "419286")]:
            if abort:
                raise RuntimeError(abort[0])
            retrieval(rec, size, code)
    except BaseException as exc:
        rec.write("abort", reason=abort[0] if abort else type(exc).__name__)
        raise
    finally:
        for i in range(attempted, len(prompts)):
            rec.write("terminal", turn=i, status="cancelled", reasons=["not_attempted"])
        try:
            if cid:
                # Graceful SIGTERM only. Never force-kill a request in flight.
                docker("stop", "--timeout", "-1", cid)
                with a.out.with_suffix(".log").open("w") as log:
                    subprocess.run(["docker", "logs", cid], stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                docker("rm", cid)
        except Exception as exc:
            rec.write("abort", reason="cleanup_" + type(exc).__name__)
            raise
        finally:
            stop.set()
            monitor.join()
            snapshot(rec, None, context=bool(a.window))
            rec.write("run_end", power_mode=run.power_mode(), warnings=abort)
            rec.close()


if __name__ == "__main__":
    main()
