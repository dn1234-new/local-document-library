"""A model per stage, chosen from the machine at start (roadmap item "model per stage").

    python src/models.py        # print the machine, the profile and the model for every stage

Not every step needs the large model. Writing and checking an answer is hard; rewriting a search
query or turning a follow-up into a full question is easy. At start the app reads the machine
(memory, CPU cores, GPUs) and the models installed in Ollama, picks a profile, and fixes which
model runs each stage. The plan is printed once and recorded in every trace, so results from
different machines can be compared. It does not change during a run, except for the cascade:
when a small model's query rewrite still finds nothing, the next rewrite uses the large model
(stage "rewrite_large").

Profiles (memory thresholds are first guesses):
  small     under 24 GB    every stage qwen2.5:7b
  standard  24 to 48 GB    every stage qwen2.5:14b
  large     over 48 GB     large stages the biggest installed of qwen2.5:72b/32b/14b, small stages qwen2.5:7b
Why one model under 48 GB: measured on a 32 GB Mac (2026-12-09, tests/check_stages.py), Ollama kept
only three models in memory even with OLLAMA_MAX_LOADED_MODELS=4, so each switch to a small model
unloaded and reloaded one: questions needing query rewrites went from 6.6 s to 10.5 s (median) with
the same accuracy, and the relevance/usefulness grades on qwen2.5:3b lost accuracy (IRS 17 -> 16
right, OpenStax 15 -> 14). RAG_MODEL_PROFILE or RAG_STAGE_MODELS still choose a small model anywhere.
The support check (src/selfcheck.py) is its own stage, run by config.GRADE_MODEL.

Ollama keeps at most OLLAMA_MAX_LOADED_MODELS models loaded (default 3 per GPU). If the plan needs
more models than that, Ollama would unload and reload them during a run, which is slower than
using the large model for the small stages, so the small stages then use the large model and the
plan says how to raise the limit. A model that is not installed is never downloaded here: the
next best installed model is used and the plan names the `ollama pull` command.

Overrides (one global setting each):
  RAG_MODEL_PROFILE=small|standard|large|single   (single = the large model for every stage)
  RAG_STAGE_MODELS="rewrite=qwen2.5:3b,grade_useful=qwen2.5:3b"   (one model per named stage)
"""
import json
import os
import platform
import subprocess
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# Which stages are hard (the large model) and which are easy (the small model). Every model call
# goes through rag.ask(prompt, stage=...); a stage not listed here uses the large model.
SMALL_STAGES = {"rewrite", "condense", "web_query", "describe"}
CHECK_STAGES = {"support_grader"}
PROFILES = {
    "small": {"large": ["qwen2.5:7b", "qwen2.5:14b"], "small": None},     # None: the large model
    "standard": {"large": [config.CHAT_MODEL], "small": None},
    "large": {"large": ["qwen2.5:72b", "qwen2.5:32b", config.CHAT_MODEL], "small": ["qwen2.5:7b", config.SMALL_MODEL]},
}
STANDARD_MIN_GB, LARGE_MIN_GB = 24, 48   # first guesses: 14B + embeddings + checker need about 18 GB


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:   # noqa: BLE001  (not a Mac, sysctl missing)
        return None


def _launchctl(name: str) -> str | None:
    """An Ollama setting made for the Mac app with `launchctl setenv`."""
    try:
        out = subprocess.run(["launchctl", "getenv", name], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None
    except Exception:   # noqa: BLE001
        return None


def ollama_setting(name: str) -> str | None:
    """An Ollama server setting as this machine sets it: the environment, or launchctl on a Mac.
    Only a guess at what the running server uses (it reads them when it starts)."""
    v = os.environ.get(name)
    if v is None and platform.system() == "Darwin":
        v = _launchctl(name)
    return v


@lru_cache(maxsize=1)
def probe() -> dict:
    """Memory, CPU cores (performance cores separately on Apple Silicon) and GPUs."""
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memory = int(_sysctl("hw.memsize") or 0)
    cores = os.cpu_count() or 1
    try:
        usable = len(os.sched_getaffinity(0))   # Linux: the cores this process may use
    except AttributeError:
        usable = cores
    perf = _sysctl("hw.perflevel0.physicalcpu") if platform.system() == "Darwin" else None
    gpus = 0
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        gpus = 1   # Apple Silicon: one GPU sharing the unified memory
    else:
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpus = sum(1 for line in out.stdout.splitlines() if line.startswith("GPU "))
        except Exception:   # noqa: BLE001  (no NVIDIA driver)
            gpus = 0
    return {"memory_gb": round(memory / 2 ** 30, 1), "cpu_cores": usable,
            "performance_cores": int(perf) if perf and perf.isdigit() else None, "gpus": gpus,
            "system": f"{platform.system()} {platform.machine()}"}


def installed() -> dict[str, int] | None:
    """{model name: size in bytes} from Ollama's /api/tags, or None if Ollama cannot be reached."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_URL}/api/tags", timeout=3) as r:
            data = json.load(r)
    except Exception:   # noqa: BLE001
        return None
    out = {}
    for m in data.get("models", []):
        name = m.get("name") or m.get("model")
        if name:
            out[name] = int(m.get("size") or 0)
            if name.endswith(":latest"):
                out[name[:-len(":latest")]] = out[name]
    return out


def _first_installed(choices: list[str], have: dict | None) -> tuple[str, str | None]:
    """The first choice that is installed, and a note naming the pull command if the first is not."""
    if have is None:
        return choices[0], None   # Ollama not reachable: assume the first choice (it fails visibly later)
    for c in choices:
        if c in have:
            return c, (None if c == choices[0] else f"{choices[0]} is not installed (ollama pull {choices[0]}); using {c}")
    return config.CHAT_MODEL, f"none of {', '.join(choices)} is installed (ollama pull {choices[0]}); using {config.CHAT_MODEL}"


def _overrides() -> dict[str, str]:
    out = {}
    for part in os.environ.get("RAG_STAGE_MODELS", "").split(","):
        if "=" in part:
            stage, model = (x.strip() for x in part.split("=", 1))
            if stage and model:
                out[stage] = model
    return out


def choose_profile(memory_gb: float) -> str:
    want = os.environ.get("RAG_MODEL_PROFILE", "").strip().lower()
    if want in PROFILES or want == "single":
        return want
    if memory_gb and memory_gb < STANDARD_MIN_GB:
        return "small"
    return "large" if memory_gb > LARGE_MIN_GB else "standard"


@lru_cache(maxsize=1)
def plan() -> dict:
    """The fixed plan for this run: profile, machine, the large/small/check models and notes."""
    machine = probe()
    have = installed()
    profile = choose_profile(machine["memory_gb"])
    notes = []
    p = PROFILES["standard" if profile == "single" else profile]
    large, note = _first_installed(p["large"], have)
    notes += [note] if note else []
    small = large
    if profile != "single" and p["small"]:
        small, note = _first_installed(p["small"], have)
        notes += [note] if note else []
    check = config.GRADE_MODEL if config.SELF_CORRECT and config.GRADE_MODEL else None
    if check and have is not None and check not in have:
        notes.append(f"{check} is not installed (ollama pull {check}); the chat model checks support")
        check = None
    overrides = _overrides()
    models = {config.EMBED_MODEL, large, small, *(m for m in [check] if m), *overrides.values()}
    limit = int(ollama_setting("OLLAMA_MAX_LOADED_MODELS") or 0) or 3 * max(1, machine["gpus"])
    if len(models) > limit and small != large:
        notes.append(f"{len(models)} models would exceed Ollama's limit of {limit} loaded at once, so the small "
                     f"stages use {large}. To use {small} too: launchctl setenv OLLAMA_MAX_LOADED_MODELS "
                     f"{len(models)} (Mac app; restart Ollama), or set it in Ollama's environment")
        small = large
    return {"profile": profile, "machine": machine, "large": large, "small": small, "check": check,
            "overrides": overrides, "ollama_parallel": int(ollama_setting("OLLAMA_NUM_PARALLEL") or 1),
            "notes": notes}


def for_stage(stage: str) -> str:
    """The model that runs a stage. "rewrite_large" is the cascade's second rewrite: always large."""
    pl = plan()
    if stage in pl["overrides"]:
        return pl["overrides"][stage]
    if stage in CHECK_STAGES:
        return pl["check"] or pl["large"]
    if stage in SMALL_STAGES:
        return pl["small"]
    return pl["large"]


def all_models() -> list[str]:
    """Every chat model the plan uses (for warm-up), large first."""
    pl = plan()
    out = [pl["large"]]
    for m in [pl["small"], pl["check"], *pl["overrides"].values()]:
        if m and m not in out:
            out.append(m)
    return out


def summary() -> dict:
    """What goes into each trace."""
    pl = plan()
    return {k: pl[k] for k in ("profile", "large", "small", "check", "overrides", "ollama_parallel")}


def line() -> str:
    pl = plan()
    m = pl["machine"]
    cores = f"{m['cpu_cores']} cores" + (f" ({m['performance_cores']} performance)" if m["performance_cores"] else "")
    small = ", ".join(sorted(SMALL_STAGES))
    text = (f"Models: answers and grades = {pl['large']}; {small} = {pl['small']}"
            + (f"; support check = {pl['check']}" if pl["check"] else "")
            + "".join(f"; {s} = {mod}" for s, mod in pl["overrides"].items())
            + f" (profile {pl['profile']}, {m['memory_gb']} GB, {cores}, {m['gpus']} GPU)")
    return text + "".join(f"\n  note: {n}" for n in pl["notes"])


_shown = False


def announce() -> None:
    """Print the plan once per process (servers, terminal, tests)."""
    global _shown
    if not _shown:
        _shown = True
        print(f"[models] {line()}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    print(line())
    print(json.dumps(plan(), indent=1))
