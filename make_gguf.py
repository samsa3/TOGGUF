#!/usr/bin/env python3
"""Convert a Hugging Face safetensors model to a quantized GGUF and upload it.

Usage:
    export HF_TOKEN=...            # a NEW token with write access
    python make_gguf.py --workdir /path/with/lots/of/space
    python make_gguf.py --workdir /path --no-upload

Needs: git, cmake, a C++ compiler, and `pip install huggingface_hub`.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SOURCE_REPO = "samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-ST"
TARGET_REPO = "samsau3b/Swift-Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp.git"


def run(*cmd):
    cmd = [str(c) for c in cmd]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def check_space(api, workdir, model_dir, bf16, quantized):
    """Stop early if the disk cannot hold what is still missing."""
    info = api.model_info(SOURCE_REPO, files_metadata=True)
    total = sum(f.size or 0 for f in info.siblings)
    have = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) if model_dir.exists() else 0

    need = max(total - have, 0)
    if not quantized.exists():
        need += int(total * 0.4)          # quantized file
        if not bf16.exists():
            need += int(total * 1.05)     # intermediate BF16 GGUF
    free = shutil.disk_usage(workdir).free
    print(f"Model: {total / 1e9:.0f} GB | need about {need / 1e9:.0f} GB | free {free / 1e9:.0f} GB")
    if free < need:
        sys.exit("Not enough disk space. Choose another --workdir.")


def setup_llama_cpp(workdir):
    repo = workdir / "llama.cpp"
    if not repo.exists():
        run("git", "clone", "--depth", "1", LLAMA_CPP_URL, repo)

    # Separate venv so llama.cpp's pinned packages do not touch your training env
    python = repo / ".venv" / "bin" / "python"
    ready = repo / ".venv" / ".ready"
    if not ready.exists():
        run(sys.executable, "-m", "venv", repo / ".venv")
        run(python, "-m", "pip", "install", "-r", repo / "requirements.txt")
        ready.touch()

    run("cmake", "-S", repo, "-B", repo / "build", "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", repo / "build", "--parallel", os.cpu_count() or 4,
        "--target", "llama-quantize", "llama-cli")
    return repo, python


def fix_tokenizer_config(model_dir):
    """Newer transformers saves extra_special_tokens as a list; older versions need another key."""
    path = model_dir / "tokenizer_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    tokens = config.get("extra_special_tokens")
    if isinstance(tokens, list):
        del config["extra_special_tokens"]
        merged = config.get("additional_special_tokens", []) + tokens
        config["additional_special_tokens"] = list(dict.fromkeys(merged))
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Patched tokenizer_config.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workdir", default="gguf_work")
    parser.add_argument("--quant", default="Q4_K_M", help="e.g. Q4_K_M, Q5_K_M, Q6_K")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    missing = [tool for tool in ("git", "cmake") if not shutil.which(tool)]
    if missing:
        sys.exit(f"Please install first: {', '.join(missing)}")

    workdir = Path(args.workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    model_dir = workdir / "model"
    name = TARGET_REPO.split("/")[1].removesuffix("-GGUF")
    bf16 = workdir / f"{name}-BF16.gguf"
    quantized = workdir / f"{name}-{args.quant}.gguf"

    api = HfApi()  # reads HF_TOKEN or your saved login
    check_space(api, workdir, model_dir, bf16, quantized)
    repo, python = setup_llama_cpp(workdir)

    if not quantized.exists():
        if not bf16.exists():
            snapshot_download(SOURCE_REPO, local_dir=model_dir)
            fix_tokenizer_config(model_dir)
            partial = bf16.with_name(bf16.name + ".partial")
            run(python, repo / "convert_hf_to_gguf.py", model_dir,
                "--outtype", "bf16", "--outfile", partial)
            partial.rename(bf16)  # only a finished file gets the real name

        partial = quantized.with_name(quantized.name + ".partial")
        run(repo / "build" / "bin" / "llama-quantize", bf16, partial, args.quant)
        partial.rename(quantized)

    print(f"\nCreated {quantized} ({quantized.stat().st_size / 1e9:.1f} GB)")

    if not args.no_upload:
        api.create_repo(TARGET_REPO, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(quantized), path_in_repo=quantized.name,
                        repo_id=TARGET_REPO)
        print(f"Uploaded to https://huggingface.co/{TARGET_REPO}")

    print("\nTest it with:")
    print(f"  {repo / 'build' / 'bin' / 'llama-cli'} -m {quantized} --jinja -c 8192 -ngl 0")


if __name__ == "__main__":
    main()