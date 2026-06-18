from __future__ import annotations

import argparse
import getpass
import glob
import importlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = SCRIPT_DIR / "strategic_game_maze"
DEFAULT_DOWNLOAD_DIR = SCRIPT_DIR / "models"
DEFAULT_PREPARED_DATA_DIR = SCRIPT_DIR / "maze_training_data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "ministral_maze_lora"

SOURCE_MODEL_REPO = "mistralai/Ministral-8B-Instruct-2410"
DEFAULT_APPLE_TRAIN_MODEL_REPO = "mlx-community/Ministral-8B-Instruct-2410-4bit"
DEFAULT_HF_TOKEN = ""

VALID_TASK_MODES = {"scratch", "expand"}
VALID_OUTPUT_CHARS = {"#", ".", "S", "G"}

SYSTEM_PROMPT = (
    "/no_think\n"
    "You are a maze generation assistant for procedural content generation. "
    "Generate only ASCII maze grids using '#', '.', 'S', and 'G'. "
    "'#' is a wall, '.' is a traversable floor tile, 'S' is the single start "
    "tile, and 'G' is the single goal tile. Always return only the maze grid. "
    "Do not include reasoning, markdown, explanations, or <think> tags."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model-repo", default=SOURCE_MODEL_REPO)
    parser.add_argument(
        "--train-model-repo",
        default=None,
        help=(
            "Repo to train from. On Apple Silicon the default is a 4-bit MLX "
            "conversion of the requested Ministral model."
        ),
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--prepared-data-dir", type=Path, default=DEFAULT_PREPARED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=20000,
        help="Maximum number of source maze rows to use from strategic_game_maze.",
    )
    parser.add_argument(
        "--valid-examples",
        type=int,
        default=500,
        help="How many source maze rows to reserve for validation.",
    )
    parser.add_argument(
        "--task-modes",
        default="scratch,expand",
        help="Comma-separated task list. Supported: scratch, expand",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=50,
        help="Target size for the synthetic expansion task.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iters", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Save LoRA adapter checkpoints every N iterations.",
    )
    parser.add_argument(
        "--resume-adapter-file",
        type=Path,
        default=None,
        help="Resume training from a specific adapter checkpoint.",
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help=(
            "Resume from the latest numbered adapter checkpoint in the output "
            "folder and run only the remaining iterations."
        ),
    )
    parser.add_argument(
        "--steps-per-eval",
        type=int,
        default=100,
        help="Run validation every N iterations.",
    )
    parser.add_argument(
        "--val-batches",
        type=int,
        default=25,
        help="Number of validation batches per evaluation.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum training sequence length passed to MLX LoRA.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Lower default for local Apple Silicon memory limits.",
    )
    parser.add_argument(
        "--skip-source-download",
        action="store_true",
        help="Skip downloading the original Hugging Face repo.",
    )
    parser.add_argument(
        "--skip-train-model-download",
        action="store_true",
        help="Skip downloading the MLX training repo.",
    )
    parser.add_argument(
        "--skip-data-prep",
        action="store_true",
        help="Reuse existing train.jsonl and valid.jsonl if present.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Only download and prepare data; do not launch fine-tuning.",
    )
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install missing Python dependencies into the current environment.",
    )
    return parser.parse_args()


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def choose_train_repo(explicit_repo: str | None) -> str:
    if explicit_repo:
        return explicit_repo
    if is_apple_silicon():
        return DEFAULT_APPLE_TRAIN_MODEL_REPO
    return SOURCE_MODEL_REPO


def parse_task_modes(raw_value: str) -> list[str]:
    modes = [mode.strip().lower() for mode in raw_value.split(",") if mode.strip()]
    if not modes:
        raise RuntimeError("At least one task mode must be selected.")
    invalid = [mode for mode in modes if mode not in VALID_TASK_MODES]
    if invalid:
        raise RuntimeError(
            f"Unsupported task mode(s): {', '.join(invalid)}. "
            f"Supported modes: {', '.join(sorted(VALID_TASK_MODES))}"
        )
    return modes


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_free_space_gb(path: Path) -> float:
    total, used, free = shutil.disk_usage(path)
    return free / (1024**3)


def print_header(args: argparse.Namespace, train_repo: str, task_modes: list[str]) -> None:
    print("Source model repo :", args.source_model_repo)
    print("Train model repo  :", train_repo)
    print("Dataset dir       :", args.dataset_dir)
    print("Prepared data dir :", args.prepared_data_dir)
    print("Output dir        :", args.output_dir)
    print("Task modes        :", ", ".join(task_modes))
    if "expand" in task_modes:
        print("Expand target     :", f"{args.target_size}x{args.target_size}")
    print(f"Free disk space   : {get_free_space_gb(SCRIPT_DIR):.2f} GiB")
    if is_apple_silicon():
        print(
            "Platform          : Apple Silicon detected, defaulting to MLX-based "
            "4-bit LoRA fine-tuning."
        )


def missing_modules_for_pipeline(train_repo: str) -> list[str]:
    required = ["huggingface_hub", "pyarrow"]
    if is_apple_silicon() or "mlx" in train_repo.lower():
        required.append("mlx_lm")

    missing: list[str] = []
    for module_name in required:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing.append(module_name)
    return missing


def install_missing_modules(missing: list[str]) -> None:
    install_targets: list[str] = []
    if "huggingface_hub" in missing:
        install_targets.append("huggingface_hub")
    if "pyarrow" in missing:
        install_targets.append("pyarrow")
    if "mlx_lm" in missing:
        install_targets.append("mlx-lm[train]")

    if not install_targets:
        return

    print("\nInstalling missing dependencies:")
    for target in install_targets:
        print(" -", target)

    subprocess.run([sys.executable, "-m", "pip", "install", *install_targets], check=True)


def require_modules(train_repo: str, install_deps: bool) -> dict[str, Any]:
    missing = missing_modules_for_pipeline(train_repo)
    if missing and install_deps:
        install_missing_modules(missing)
        missing = missing_modules_for_pipeline(train_repo)

    if missing:
        raise RuntimeError(
            "Missing required packages: "
            f"{', '.join(missing)}\n\n"
            "Install them with:\n"
            f'  {sys.executable} -m pip install "mlx-lm[train]" pyarrow huggingface_hub\n'
        )

    imported = {
        "huggingface_hub": importlib.import_module("huggingface_hub"),
        "pyarrow.parquet": importlib.import_module("pyarrow.parquet"),
    }
    if is_apple_silicon() or "mlx" in train_repo.lower():
        imported["mlx_lm"] = importlib.import_module("mlx_lm")
    return imported


def prompt_for_hf_token() -> str:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or DEFAULT_HF_TOKEN
    )
    if token:
        return token

    print(
        "\nNo Hugging Face token found in HF_TOKEN or HUGGINGFACE_TOKEN.\n"
        "Paste your token below. Input is hidden."
    )
    token = getpass.getpass("HF token: ").strip()
    if not token:
        raise RuntimeError("A Hugging Face token is required.")
    return token


def download_repo(snapshot_download: Any, repo_id: str, token: str, download_root: Path) -> Path:
    local_path = download_root / repo_id.replace("/", "__")
    ensure_dir(local_path)
    print(f"\nDownloading repo: {repo_id}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        local_dir=str(local_path),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return local_path


def detect_columns(schema_names: Iterable[str]) -> tuple[str, str, str | None, str | None]:
    original_names = list(schema_names)
    normalized = {name.lower().strip(): name for name in original_names}

    def first_match(*needles: str) -> str | None:
        for original in original_names:
            lowered = original.lower().strip()
            if all(needle in lowered for needle in needles):
                return original
        return None

    maze_col = first_match("maze", "sequence") or first_match("maze") or normalized.get("maze")
    path_col = first_match("path", "sequence") or first_match("path") or normalized.get("path")
    length_col = first_match("length")
    width_col = first_match("width")

    if not maze_col or not path_col:
        raise RuntimeError(
            "Could not detect maze/path columns in parquet schema. "
            f"Available columns: {original_names}"
        )

    return maze_col, path_col, length_col, width_col


def to_char_grid(maze_value: Any) -> list[list[str]]:
    if not maze_value:
        return []

    if isinstance(maze_value, list) and maze_value and isinstance(maze_value[0], list):
        return [[str(cell) for cell in row] for row in maze_value]

    if isinstance(maze_value, list):
        return [[char for char in str(row)] for row in maze_value]

    return [[char for char in line] for line in str(maze_value).splitlines()]


def normalize_path(path_value: Any) -> list[tuple[int, int]]:
    if not isinstance(path_value, list):
        return []

    points: list[tuple[int, int]] = []
    for point in path_value:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            points.append((int(point[0]), int(point[1])))
    return points


def grid_to_text(grid: list[list[str]]) -> str:
    return "\n".join("".join(row) for row in grid)


def validate_grid_characters(grid: list[list[str]]) -> None:
    for row in grid:
        for char in row:
            if char not in VALID_OUTPUT_CHARS:
                raise RuntimeError(f"Unexpected output character in grid: {char!r}")


def dataset_maze_to_training_grid(
    maze_value: Any,
    path_value: Any,
) -> tuple[list[list[str]], list[tuple[int, int]]]:
    source_grid = to_char_grid(maze_value)
    path = normalize_path(path_value)

    if not source_grid:
        raise RuntimeError("Encountered empty maze in dataset.")
    if len(path) < 2:
        raise RuntimeError("Encountered dataset row without a usable path.")

    grid: list[list[str]] = []
    for row in source_grid:
        grid.append(["#" if cell == "#" else "." for cell in row])

    start_r, start_c = path[0]
    goal_r, goal_c = path[-1]
    grid[start_r][start_c] = "S"
    grid[goal_r][goal_c] = "G"
    validate_grid_characters(grid)
    return grid, path


def try_dataset_maze_to_training_grid(
    maze_value: Any,
    path_value: Any,
) -> tuple[list[list[str]], list[tuple[int, int]]] | None:
    try:
        return dataset_maze_to_training_grid(maze_value=maze_value, path_value=path_value)
    except RuntimeError:
        return None


def compute_block_edges(source_size: int, target_size: int) -> list[int]:
    edges = [round(index * target_size / source_size) for index in range(source_size + 1)]
    edges[0] = 0
    edges[-1] = target_size
    for index in range(1, len(edges)):
        if edges[index] <= edges[index - 1]:
            edges[index] = min(target_size, edges[index - 1] + 1)
    edges[-1] = target_size
    return edges


def carve_corridor(
    grid: list[list[str]],
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    row, col = start
    target_row, target_col = end

    while row != target_row:
        grid[row][col] = "."
        row += 1 if target_row > row else -1
    while col != target_col:
        grid[row][col] = "."
        col += 1 if target_col > col else -1
    grid[row][col] = "."


def expand_training_grid(
    base_grid: list[list[str]],
    path: list[tuple[int, int]],
    target_size: int,
) -> list[list[str]]:
    base_height = len(base_grid)
    base_width = len(base_grid[0]) if base_grid else 0
    if base_height == 0 or base_width == 0:
        raise RuntimeError("Base grid is empty.")
    if target_size < max(base_height, base_width):
        raise RuntimeError("Target size must be at least as large as the source maze size.")

    row_edges = compute_block_edges(base_height, target_size)
    col_edges = compute_block_edges(base_width, target_size)

    expanded = [["#" for _ in range(target_size)] for _ in range(target_size)]

    for row in range(base_height):
        r0, r1 = row_edges[row], row_edges[row + 1]
        for col in range(base_width):
            c0, c1 = col_edges[col], col_edges[col + 1]
            if base_grid[row][col] != "#":
                for rr in range(r0, r1):
                    for cc in range(c0, c1):
                        expanded[rr][cc] = "."

    mapped_path: list[tuple[int, int]] = []
    for row, col in path:
        r0, r1 = row_edges[row], row_edges[row + 1]
        c0, c1 = col_edges[col], col_edges[col + 1]
        mapped_path.append(((r0 + r1 - 1) // 2, (c0 + c1 - 1) // 2))

    for start, end in zip(mapped_path, mapped_path[1:]):
        carve_corridor(expanded, start, end)

    start_r, start_c = mapped_path[0]
    goal_r, goal_c = mapped_path[-1]
    expanded[start_r][start_c] = "S"
    expanded[goal_r][goal_c] = "G"
    validate_grid_characters(expanded)
    return expanded


def build_scratch_generation_example(
    maze_grid: list[list[str]],
    length_value: Any,
    width_value: Any,
) -> dict[str, Any]:
    height = int(length_value) if length_value is not None else len(maze_grid)
    width = int(width_value) if width_value is not None else len(maze_grid[0])
    maze_text = grid_to_text(maze_grid)

    user_prompt = (
        "Generate a brand new solvable ASCII maze from scratch.\n"
        f"Height: {height}\n"
        f"Width: {width}\n"
        "Use only '#', '.', 'S', and 'G'.\n"
        "Rules:\n"
        "- exactly one S\n"
        "- exactly one G\n"
        "- maze must be solvable from S to G\n"
        "- return only the maze grid"
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": maze_text},
        ]
    }


def build_expand_generation_example(
    source_maze_grid: list[list[str]],
    expanded_maze_grid: list[list[str]],
    target_size: int,
) -> dict[str, Any]:
    source_text = grid_to_text(source_maze_grid)
    target_text = grid_to_text(expanded_maze_grid)

    user_prompt = (
        "Expand the following solvable ASCII maze into a larger solvable maze.\n"
        f"Source size: {len(source_maze_grid)}x{len(source_maze_grid[0])}\n"
        f"Target size: {target_size}x{target_size}\n"
        "Use only '#', '.', 'S', and 'G'.\n"
        "Rules:\n"
        "- keep the same overall maze style\n"
        "- preserve exactly one S and one G\n"
        "- the expanded maze must be solvable from S to G\n"
        "- return only the new larger maze grid\n\n"
        f"Source maze:\n{source_text}"
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_text},
        ]
    }


def iter_parquet_files(dataset_dir: Path, seed: int) -> list[Path]:
    files = [Path(path) for path in glob.glob(str(dataset_dir / "*.parquet"))]
    if not files:
        raise RuntimeError(f"No parquet files found in {dataset_dir}")
    random.Random(seed).shuffle(files)
    return files


def prepare_training_data(
    pq: Any,
    dataset_dir: Path,
    prepared_data_dir: Path,
    max_examples: int,
    valid_examples: int,
    seed: int,
    task_modes: list[str],
    target_size: int,
) -> tuple[Path, Path]:
    ensure_dir(prepared_data_dir)
    train_path = prepared_data_dir / "train.jsonl"
    valid_path = prepared_data_dir / "valid.jsonl"

    if valid_examples >= max_examples:
        raise RuntimeError("--valid-examples must be smaller than --max-examples")

    files = iter_parquet_files(dataset_dir, seed=seed)
    total_sources_written = 0
    skipped_sources = 0

    print(
        f"\nPreparing maze-generation SFT data from strategic_game_maze "
        f"(source_mazes={max_examples}, valid_source_mazes={valid_examples}, "
        f"tasks={','.join(task_modes)})..."
    )

    with train_path.open("w", encoding="utf-8") as train_file, valid_path.open(
        "w", encoding="utf-8"
    ) as valid_file:
        for parquet_path in files:
            parquet_file = pq.ParquetFile(parquet_path)
            schema_names = parquet_file.schema_arrow.names
            maze_col, path_col, length_col, width_col = detect_columns(schema_names)

            columns = [maze_col, path_col]
            if length_col:
                columns.append(length_col)
            if width_col:
                columns.append(width_col)

            print(f"  Reading {parquet_path.name}")
            for batch in parquet_file.iter_batches(batch_size=256, columns=columns):
                batch_dict = batch.to_pydict()
                row_count = len(batch_dict[maze_col])

                for index in range(row_count):
                    converted = try_dataset_maze_to_training_grid(
                        maze_value=batch_dict[maze_col][index],
                        path_value=batch_dict[path_col][index],
                    )
                    if converted is None:
                        skipped_sources += 1
                        if skipped_sources <= 5:
                            print(
                                "  Skipping row with unusable maze/path data "
                                f"in {parquet_path.name} (row {index})"
                            )
                        continue

                    maze_grid, path = converted
                    length_value = batch_dict[length_col][index] if length_col else None
                    width_value = batch_dict[width_col][index] if width_col else None

                    records: list[dict[str, Any]] = []
                    if "scratch" in task_modes:
                        records.append(
                            build_scratch_generation_example(
                                maze_grid=maze_grid,
                                length_value=length_value,
                                width_value=width_value,
                            )
                        )
                    if "expand" in task_modes:
                        expanded_grid = expand_training_grid(
                            base_grid=maze_grid,
                            path=path,
                            target_size=target_size,
                        )
                        records.append(
                            build_expand_generation_example(
                                source_maze_grid=maze_grid,
                                expanded_maze_grid=expanded_grid,
                                target_size=target_size,
                            )
                        )

                    destination = valid_file if total_sources_written < valid_examples else train_file
                    for record in records:
                        destination.write(json.dumps(record, ensure_ascii=True) + "\n")

                    total_sources_written += 1
                    if total_sources_written % 2500 == 0:
                        train_sources = max(total_sources_written - valid_examples, 0)
                        total_records = total_sources_written * len(task_modes)
                        print(
                            f"  Progress: {total_sources_written}/{max_examples} source mazes "
                            f"({total_sources_written / max_examples:.1%}), "
                            f"{train_sources} train sources, "
                            f"{min(total_sources_written, valid_examples)} valid sources, "
                            f"{total_records} records written.",
                            flush=True,
                        )
                    if total_sources_written >= max_examples:
                        train_sources = total_sources_written - valid_examples
                        total_records = total_sources_written * len(task_modes)
                        print(
                            f"Prepared {total_sources_written} source mazes "
                            f"({valid_examples} valid, {train_sources} train), "
                            f"producing {total_records} training records. "
                            f"Skipped {skipped_sources} unusable source rows."
                        )
                        return train_path, valid_path

    total_records = total_sources_written * len(task_modes)
    print(
        f"Reached end of parquet files after {total_sources_written} source mazes, "
        f"producing {total_records} training records. "
        f"Skipped {skipped_sources} unusable source rows."
    )
    return train_path, valid_path


def checkpoint_iteration(checkpoint_path: Path) -> int | None:
    match = re.fullmatch(r"(\d+)_adapters\.safetensors", checkpoint_path.name)
    if not match:
        return None

    local_iteration = int(match.group(1))
    resume_match = re.fullmatch(
        r"adapters_resume_from_(\d+)",
        checkpoint_path.parent.name,
    )
    if resume_match:
        return int(resume_match.group(1)) + local_iteration

    return local_iteration


def find_latest_adapter_checkpoint(output_dir: Path) -> tuple[Path, int] | None:
    checkpoints: list[tuple[int, Path]] = []
    for checkpoint_path in output_dir.glob("adapters*/[0-9]*_adapters.safetensors"):
        iteration = checkpoint_iteration(checkpoint_path)
        if iteration is not None:
            checkpoints.append((iteration, checkpoint_path))

    if not checkpoints:
        return None

    iteration, checkpoint_path = max(checkpoints, key=lambda item: item[0])
    return checkpoint_path, iteration


def run_mlx_lora_training(
    train_model_path: Path,
    prepared_data_dir: Path,
    output_dir: Path,
    token: str,
    args: argparse.Namespace,
) -> None:
    adapter_path = output_dir / "adapters"
    ensure_dir(output_dir)

    effective_iters = args.iters
    resume_adapter_file = args.resume_adapter_file

    if args.resume_latest:
        latest_checkpoint = find_latest_adapter_checkpoint(output_dir)
        if latest_checkpoint is None:
            print("\nNo numbered adapter checkpoint found; starting from scratch.")
        else:
            resume_adapter_file, completed_iters = latest_checkpoint
            effective_iters = max(args.iters - completed_iters, 0)
            adapter_path = output_dir / f"adapters_resume_from_{completed_iters:07d}"
            print(
                "\nResuming from latest adapter checkpoint: "
                f"{resume_adapter_file} ({completed_iters} completed iterations)"
            )
            print(f"Remaining iterations for target {args.iters}: {effective_iters}")
            print(f"New adapter output path: {adapter_path}")

    if effective_iters <= 0:
        print("\nNo remaining iterations to run.")
        return

    ensure_dir(adapter_path)

    command = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        str(train_model_path),
        "--train",
        "--data",
        str(prepared_data_dir),
        "--adapter-path",
        str(adapter_path),
        "--iters",
        str(effective_iters),
        "--batch-size",
        str(args.batch_size),
        "--grad-accumulation-steps",
        str(args.grad_accumulation_steps),
        "--num-layers",
        str(args.num_layers),
        "--save-every",
        str(args.save_every),
        "--steps-per-eval",
        str(args.steps_per_eval),
        "--val-batches",
        str(args.val_batches),
        "--max-seq-length",
        str(args.max_seq_length),
        "--mask-prompt",
        "--grad-checkpoint",
    ]
    if resume_adapter_file is not None:
        command.extend(["--resume-adapter-file", str(resume_adapter_file)])

    env = os.environ.copy()
    env["HF_TOKEN"] = token

    print("\nStarting MLX LoRA fine-tuning:")
    print(
        f"Training progress will be reported every {args.steps_per_eval} eval steps "
        f"and adapters will be saved every {args.save_every} iterations.",
        flush=True,
    )
    print(
        f"Training config: iters={effective_iters}, batch_size={args.batch_size}, "
        f"grad_accumulation_steps={args.grad_accumulation_steps}, "
        f"num_layers={args.num_layers}, max_seq_length={args.max_seq_length}",
        flush=True,
    )
    print(" ", " ".join(command))
    subprocess.run(command, check=True, env=env)


def main() -> None:
    args = parse_args()
    task_modes = parse_task_modes(args.task_modes)
    train_repo = choose_train_repo(args.train_model_repo)
    print_header(args, train_repo, task_modes)

    ensure_dir(args.download_dir)
    ensure_dir(args.output_dir)

    imported = require_modules(train_repo=train_repo, install_deps=args.install_deps)
    snapshot_download = imported["huggingface_hub"].snapshot_download
    pq = imported["pyarrow.parquet"]

    token = prompt_for_hf_token()
    os.environ["HF_TOKEN"] = token

    source_model_path = args.download_dir / args.source_model_repo.replace("/", "__")
    train_model_path = args.download_dir / train_repo.replace("/", "__")

    if not args.skip_source_download:
        source_model_path = download_repo(
            snapshot_download=snapshot_download,
            repo_id=args.source_model_repo,
            token=token,
            download_root=args.download_dir,
        )
    else:
        print("\nSkipping original source-model download.")

    if not args.skip_train_model_download:
        if train_repo == args.source_model_repo and source_model_path.exists():
            train_model_path = source_model_path
        else:
            train_model_path = download_repo(
                snapshot_download=snapshot_download,
                repo_id=train_repo,
                token=token,
                download_root=args.download_dir,
            )
    else:
        print("\nSkipping train-model download.")

    train_jsonl = args.prepared_data_dir / "train.jsonl"
    valid_jsonl = args.prepared_data_dir / "valid.jsonl"
    if args.skip_data_prep and train_jsonl.exists() and valid_jsonl.exists():
        print("\nReusing existing prepared jsonl data.")
    else:
        prepare_training_data(
            pq=pq,
            dataset_dir=args.dataset_dir,
            prepared_data_dir=args.prepared_data_dir,
            max_examples=args.max_examples,
            valid_examples=args.valid_examples,
            seed=args.seed,
            task_modes=task_modes,
            target_size=args.target_size,
        )

    if args.skip_training:
        print("\nSkipping training. Downloads and data prep are complete.")
        return

    if not is_apple_silicon() and "mlx" in train_repo.lower():
        raise RuntimeError(
            "The selected training repo is MLX-specific, but this machine does not "
            "look like Apple Silicon."
        )

    if is_apple_silicon():
        run_mlx_lora_training(
            train_model_path=train_model_path,
            prepared_data_dir=args.prepared_data_dir,
            output_dir=args.output_dir,
            token=token,
            args=args,
        )
        return

    raise RuntimeError(
        "This script currently automates training only for Apple Silicon with MLX. "
        "If you also want a CUDA/PyTorch path for your RTX 3090 thesis machine, "
        "that should be added as a second backend."
    )


if __name__ == "__main__":
    main()
