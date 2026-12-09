"""Offline check of the model-per-stage plan (src/models.py). No Ollama: the machine and the
installed models are faked.   python tests/test_models.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import models  # noqa: E402

failures = 0
ALL = {"qwen3-embedding:4b": 1, "qwen2.5:14b": 1, "qwen2.5:7b": 1, "qwen2.5:3b": 1, "bespoke-minicheck": 1}


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def setup(memory_gb=32, have=ALL, loaded_limit="4", parallel=None, gpus=1, env=None):
    for k in ("RAG_MODEL_PROFILE", "RAG_STAGE_MODELS"):
        os.environ.pop(k, None)
    os.environ.update(env or {})
    models.probe.cache_clear()
    models.plan.cache_clear()
    models.probe = lambda: {"memory_gb": memory_gb, "cpu_cores": 10, "performance_cores": 8, "gpus": gpus,
                            "system": "test"}
    models.probe.cache_clear = lambda: None
    models.installed = lambda: have
    settings = {"OLLAMA_MAX_LOADED_MODELS": loaded_limit, "OLLAMA_NUM_PARALLEL": parallel}
    models.ollama_setting = lambda name: settings.get(name)
    return models.plan()


p = setup()
check("32 GB = standard profile", p["profile"] == "standard", p)
check("standard: large stages on the 14B", models.for_stage("write") == "qwen2.5:14b" and
      models.for_stage("pick") == "qwen2.5:14b" and models.for_stage("grade_relevance") == "qwen2.5:14b")
check("standard: easy stages on the 3B", all(models.for_stage(s) == "qwen2.5:3b"
                                             for s in ("rewrite", "condense", "web_query", "describe")))
check("cascade: the second rewrite runs on the large model", models.for_stage("rewrite_large") == "qwen2.5:14b")
check("support check on the grader model", models.for_stage("support_grader") == "bespoke-minicheck")
check("an unknown stage uses the large model", models.for_stage("something_new") == "qwen2.5:14b")
check("warm-up list: every chat model once, large first",
      models.all_models() == ["qwen2.5:14b", "qwen2.5:3b", "bespoke-minicheck"], models.all_models())
check("the plan line names the profile, the models and the machine",
      all(x in models.line() for x in ("profile standard", "qwen2.5:3b", "32 GB", "8 performance")), models.line())

p = setup(loaded_limit=None)
check("Ollama's default limit (3 per GPU): 4 models would swap, so easy stages use the large model",
      p["small"] == "qwen2.5:14b" and any("OLLAMA_MAX_LOADED_MODELS" in n for n in p["notes"]), p)
p = setup(loaded_limit=None, gpus=2)
check("two GPUs: the default limit is 6, the 3B is used", p["small"] == "qwen2.5:3b", p)

p = setup(memory_gb=16)
check("16 GB = small profile, 7B for large stages", p["profile"] == "small" and p["large"] == "qwen2.5:7b", p)
p = setup(memory_gb=16, have={k: 1 for k in ALL if k != "qwen2.5:7b"})
check("a missing model is not downloaded: the next choice is used and the pull command named",
      p["large"] == "qwen2.5:14b" and any("ollama pull qwen2.5:7b" in n for n in p["notes"]), p)
p = setup(memory_gb=64)
check("64 GB = large profile; no 32B/72B installed, so the 14B", p["profile"] == "large" and p["large"] == "qwen2.5:14b"
      and p["small"] == "qwen2.5:7b", p)

p = setup(env={"RAG_MODEL_PROFILE": "single"})
check("RAG_MODEL_PROFILE=single: one model for every stage", p["small"] == p["large"] == "qwen2.5:14b", p)
p = setup(env={"RAG_STAGE_MODELS": "grade_useful=qwen2.5:3b, grade_relevance=qwen2.5:3b"})
check("RAG_STAGE_MODELS names a model per stage",
      models.for_stage("grade_useful") == "qwen2.5:3b" and models.for_stage("grade_relevance") == "qwen2.5:3b"
      and models.for_stage("write") == "qwen2.5:14b", p["overrides"])

p = setup(have={k: 1 for k in ALL if k != "bespoke-minicheck"})
check("grader not installed: no check model, the large model checks support",
      p["check"] is None and models.for_stage("support_grader") == "qwen2.5:14b"
      and any("ollama pull bespoke-minicheck" in n for n in p["notes"]), p)
p = setup(have=None)
check("Ollama not reachable: the profile's first choices are assumed", p["large"] == "qwen2.5:14b", p)

p = setup(parallel="4")
check("Ollama's parallel setting is read into the plan", p["ollama_parallel"] == 4, p)
check("summary for the trace", set(models.summary()) == {"profile", "large", "small", "check", "overrides",
                                                          "ollama_parallel"}, models.summary())
check("the standard large model is config.CHAT_MODEL", setup()["large"] == config.CHAT_MODEL)

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
