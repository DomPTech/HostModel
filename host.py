import socket
import subprocess
import shutil
from typing import Any
import sys
from pathlib import Path

# C:\Users\Public\Desktop\Agents\Gemma4-31B

try:
    from huggingface_hub import scan_cache_dir
except ImportError:
    print("Error: 'huggingface_hub' is required to search local models.")
    print("Please install it with: pip install huggingface_hub")
    sys.exit(1)

def prompt_with_default(label: str, default: Any) -> str:
    raw = input(f"{label} [{default}]: ").strip()
    return raw if raw else default

def prompt_int(label: str, default: int) -> int:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            print("Please enter a valid integer.")

def prompt_bool(label: str, default: bool = False) -> bool:
    default_hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{label} [{default_hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please answer with 'y' or 'n'.")

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def select_model_from_cache() -> str:
    """Scans the local HF cache and lets the user choose a model."""
    print("\n🔍 Scanning local Hugging Face cache...")
    try:
        cache_info = scan_cache_dir()
        # Filter only for model repositories
        models = [repo for repo in cache_info.repos if repo.repo_type == "model"]
    except Exception as e:
        print(f"Warning: Could not read cache directory ({e}). Falling back to manual entry.")
        return prompt_with_default("Model ID or path", "C:\\Users\\Public\\Desktop\\Agents\\Gemma4-31B")

    if not models:
        print("No models found in your local Hugging Face cache.")
        return prompt_with_default("Model ID or path (Enter manually)", "C:\\Users\\Public\\Desktop\\Agents\\Gemma4-31B")

    print("\n--- Found Cached Models ---")
    for idx, repo in enumerate(models, 1):
        # Format the size into GB for readability
        size_gb = repo.size_on_disk / (1024**3)
        print(f"[{idx}] {repo.repo_id} ({size_gb:.2f} GB)")
    print(f"[{len(models) + 1}] Enter a custom model repo or path manually")

    while True:
        choice = input(f"\nSelect a model [1-{len(models) + 1}]: ").strip()
        if not choice:
            # Default to the first model found if they just hit Enter
            selected_repo = models[0]
            break
        try:
            choice_int = int(choice)
            if 1 <= choice_int <= len(models):
                selected_repo = models[choice_int - 1]
                break
            elif choice_int == len(models) + 1:
                return prompt_with_default("Model ID or path", "C:\\Users\\Public\\Desktop\\Agents\\Gemma4-31B")
        except ValueError:
            pass
        print(f"Invalid choice. Please enter a number between 1 and {len(models) + 1}.")

    # Get the latest revision/snapshot directory path for transformers to serve
    if selected_repo.revisions:
        # Sort by last modified date to get the freshest snapshot
        latest_revision = sorted(selected_repo.revisions, key=lambda r: r.last_modified)[-1]
        snapshot_path = str(latest_revision.snapshot_path)
        print(f"Selected: {selected_repo.repo_id}")
        print(f"📂 Path: {snapshot_path}")
        return snapshot_path
    
    # Fallback to repo ID if for some reason snapshots aren't extracted cleanly
    return selected_repo.repo_id


def main():
    cli_path = shutil.which("transformers")
    preflight_cmd = [
        "transformers",
        "serve",
        "--help",
    ]
    
    preflight_result = subprocess.run(preflight_cmd, capture_output=True, text=True)
    if preflight_result.returncode != 0:
        print("Error: Transformers Serve CLI is unavailable or serving extras are missing.")
        print("Please install them with: pip install 'transformers[serving]'")
        if preflight_result.stderr.strip():
            print("Details:")
            print(preflight_result.stderr.strip())
        sys.exit(1)
    if cli_path is None:
        print("Warning: 'transformers' executable was not found on PATH.")
        print("Using Python module invocation for serving instead.")

    print("\nProvide serve settings (press Enter to keep defaults).\n")
    
    model = select_model_from_cache()
        
    host = prompt_with_default("Host interface", "localhost")
    port = prompt_int("Port", 8095)
    dtype = prompt_with_default("Dtype", "auto")
    model_timeout = prompt_int("Model timeout in seconds (-1 disables unload)", 300)
    continuous_batching = prompt_bool("Enable continuous batching", default=False)

    local_ip = get_local_ip()
    
    print("\n" + "="*60)
    print("STARTING MODEL SERVER")
    print("="*60)
    print(f"Model: {model}")
    print(f"Host: {host}")
    print(f"Local IP: {local_ip}")
    print(f"Port: {port}")
    print("-" * 60)

    cmd = [
        "transformers",
        "serve",
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--model-timeout", str(model_timeout),
        "--reasoning", "on",
        "--quantization", "bnb-4bit",
    ]

    if continuous_batching:
        cmd.append("--continuous-batching")

    cmd.extend([
        "--trust-remote-code",
        model,
    ])
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nShutting down server...")

if __name__ == "__main__":
    main()