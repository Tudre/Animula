"""Linux guard for this specific Jetson profile. Run only under GPU exclusion."""

import json
import ctypes, os, subprocess, time, sys
from pathlib import Path
lib = ctypes.CDLL(None, use_errno=True)

def snapshot():
    m = {k[:-1]: int(v[0]) // 1024 for k, *v in map(str.split, open('/proc/meminfo'))}
    return (m['MemAvailable'], m['SwapFree'], m['MemFree'], m['Cached'])

def gpu():
    return int(Path('/sys/devices/platform/17000000.gpu/load').read_text())

def mode():
    return Path('/var/lib/nvpmodel/status').read_text().strip()
name = sys.argv[1]
limit = 300 if name.startswith('build') else 60
sources = {'mode': Path('/var/lib/nvpmodel/status')}
for folder, pattern in [('/sys/class/thermal', 'thermal_zone*/temp'), ('/sys/class/hwmon', 'hwmon*/oc*_event_cnt'), ('/sys/class/devfreq', '*/cur_freq'), ('/sys/devices/system/cpu/cpufreq', 'policy*/scaling_cur_freq')]:
    for path in Path(folder).glob(pattern):
        key = path.parent.name + '/' + path.name
        if pattern.endswith('/temp'):
            key = (path.parent / 'type').read_text().strip()
        sources[key] = path

def read(p):
    try:
        return p.read_text().strip()
    except OSError:
        return 'unknown'
therm = open(name + '.thermal', 'x', buffering=1)

def sample(t):
    print(json.dumps(dict(t=t, **{k: read(p) for k, p in sources.items()})), file=therm)
sample(-1)
last = -1
f = open(name + '.mem', 'x', buffering=1)
a, b, *_ = snapshot()
print('preflight MiB', a, b, mode(), gpu(), flush=True)
if a < 4600 or b < 1250 or mode() != 'pmode:0002' or (gpu() != 0):
    sys.exit('preflight failed')
if lib.mlockall(1 | 2):
    sys.exit(f'mlockall error {ctypes.get_errno()}')
print('resident watcher', next((x.strip() for x in open('/proc/self/status') if x.startswith('VmLck:'))), flush=True)
start = time.monotonic()
p = subprocess.Popen(sys.argv[2:], start_new_session=True)
seen = set()
stop = None
prev = start
try:
    while p.poll() is None:
        t = time.monotonic()
        a, b, free, cache = snapshot()
        print(round(t - start, 3), a, b, free, cache, gpu(), file=f)
        if a < 1800 or b < 1000 or t - start > limit or (t - prev > 1.5) or (mode() != 'pmode:0002'):
            stop = (a, b, round(t - start, 3), round(t - prev, 3))
            break
        if int((t - start) * 20) % 3 == 0:
            try:
                with open(f'/proc/{p.pid}/maps') as maps:
                    for line in maps:
                        if '/model.safetensors' in line and ('/int4/' in line or '/draft4/' in line):
                            seen.add((line.split()[-1].split('/')[-2], line.split()[1]))
            except (FileNotFoundError, ProcessLookupError):
                pass
        prev = t
        if t - last > 0.5:
            sample(round(t - start, 3))
            last = t
        time.sleep(0.025)
finally:
    if p.poll() is None:
        print('guard stop', stop, flush=True)
        p.terminate()
        p.wait()
    sample(round(time.monotonic() - start, 3))
    f.close()
    print('maps', sorted(seen), 'status', p.returncode, 'exit MiB', snapshot(), flush=True)
sys.exit(3 if stop else p.returncode)
