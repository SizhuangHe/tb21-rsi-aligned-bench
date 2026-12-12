"""Copy an arm's harness dir and apply the identical model patch (both arms).

Mirrors ahe/evolve.py:apply_agent_yaml_patch (deep merge into code_agent.yaml),
using the values of code_agent_patch in configs/experiments/exp-simple-code-gpt54.yaml
except that reasoning effort comes from --effort.
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml


def deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--effort", required=True)
    p.add_argument("--api-type", default="openai_responses")
    p.add_argument("--summary", default="detailed")
    p.add_argument("--drop-sampling", action="store_true",
                   help="remove temperature/top_p from llm_config (both arms)")
    a = p.parse_args(argv)
    if a.dst.exists():
        sys.exit(f"{a.dst} exists; use a new OUT name")
    shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    cfg_path = a.dst / "code_agent.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    patch = {
        "tool_call_mode": "openai",
        "llm_config": {
            "api_type": a.api_type,
            "stream": True,
            "reasoning": {"effort": a.effort, "summary": a.summary},
        },
    }
    cfg = deep_merge(cfg, patch)
    if a.drop_sampling:
        cfg["llm_config"].pop("temperature", None)
        cfg["llm_config"].pop("top_p", None)
    cfg_path.write_text(yaml.dump(cfg, default_flow_style=False, allow_unicode=True))
    print(f"patched {cfg_path}: reasoning={cfg['llm_config']['reasoning']} api_type={a.api_type}")


if __name__ == "__main__":
    main()
