from __future__ import annotations

import argparse
import html as html_lib
import heapq
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = SCRIPT_DIR / "data" / "strategic_game_maze"
DEFAULT_MODEL_DIR = SCRIPT_DIR / "models" / "mlx-community__Ministral-8B-Instruct-2410-4bit"
DEFAULT_ADAPTER_ROOT = SCRIPT_DIR / "outputs" / "ministral_maze_lora_expand_8192_5m"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "generated_edge_rendered_mazes"

SYSTEM_PROMPT = (
    "/no_think\n"
    "Return exactly two lines: ACCESS=... and STYLE=... . "
    "No reasoning, explanations, markdown, or <think> tags."
)

PASSABLE_CHARS = {".", "S", "G"}
WALL_HEAVY_THRESHOLD = 0.6
MIN_EDGE_FLOOR_RATIO = 0.5
DEFAULT_STYLE_BITS = list("#..##...#.#..#...##..")
EDGE_PATTERN_BUDGET = 120
MAX_EDGE_PATTERN_BUDGET = 2000
EDGE_PATTERN_BLOCKS = 12
EDGE_PATTERN_BLOCK_LEN = 10
EDGE_PATTERN_DOTS_PER_BLOCK = 5
MAX_SAME_CHAR_RUN = 6

FAST_TASK_SIZES = list(range(31, 51)) + [60, 70, 80, 90, 100]
SLOW_TASK_SIZES = list(range(200, 1001, 100))
TASK_SIZES = FAST_TASK_SIZES + SLOW_TASK_SIZES
TASKS = [(f"edge_{size}x{size}", size) for size in TASK_SIZES]
SLOW_TASK_INTERVAL = 10
EXPERIMENT_1 = "experiment_1_first_attempt"
EXPERIMENT_2 = "experiment_2_astar_feedback"
DASHBOARD_TOTAL_UNITS: int | None = None
DASHBOARD_FAST_TARGET: int | None = None
DASHBOARD_SLOW_TARGET: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--adapter-root", type=Path, default=DEFAULT_ADAPTER_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--temp", type=float, default=0.35)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--api-base-url", default=None)
    parser.add_argument("--api-model", default=None)
    parser.add_argument("--api-key-env", default="WARA_API_KEY")
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--max-source-files", type=int, default=25)
    parser.add_argument("--fast-target", type=int, default=None)
    parser.add_argument("--slow-target", type=int, default=None)
    parser.add_argument(
        "--large-interval",
        type=int,
        default=SLOW_TASK_INTERVAL,
        help="Schedule large target sizes every N source indices unless --large-every-round is used.",
    )
    parser.add_argument(
        "--large-start-after",
        type=int,
        default=0,
        help="Do not schedule large target sizes until after this source index.",
    )
    parser.add_argument(
        "--large-every-round",
        action="store_true",
        help=(
            "Schedule large target sizes on every source index instead of every "
            "10th index. Existing outputs are still skipped with --resume."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Schemalägg och rapportera EXAKT vad som skulle genereras (per index och "
            "storlek) utan att anropa modellen eller skriva några filer. Använder samma "
            "skip-/target-logik som en riktig körning."
        ),
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def latest_adapter_path(adapter_root: Path) -> Path:
    candidates = [path.parent for path in adapter_root.glob("adapters*/adapters.safetensors")]
    if not candidates:
        raise RuntimeError(f"No adapters.safetensors found in {adapter_root}")
    return max(candidates, key=lambda path: (path / "adapters.safetensors").stat().st_mtime)


def to_char_grid(maze_value: Any) -> list[list[str]]:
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


def astar_path_exists(grid: list[list[str]]) -> bool:
    start = goal = None
    for row, line in enumerate(grid):
        for col, char in enumerate(line):
            if char == "S":
                start = (row, col)
            elif char == "G":
                goal = (row, col)

    if start is None or goal is None:
        return False

    def heuristic(pos: tuple[int, int]) -> int:
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    frontier: list[tuple[int, int, tuple[int, int]]] = [(heuristic(start), 0, start)]
    best_cost = {start: 0}

    while frontier:
        _, cost, current = heapq.heappop(frontier)
        if current == goal:
            return True
        if cost > best_cost[current]:
            continue

        row, col = current
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = row + dr, col + dc
            if nr < 0 or nr >= len(grid) or nc < 0 or nc >= len(grid[nr]):
                continue
            if grid[nr][nc] not in PASSABLE_CHARS:
                continue
            next_pos = (nr, nc)
            next_cost = cost + 1
            if next_cost >= best_cost.get(next_pos, 10**12):
                continue
            best_cost[next_pos] = next_cost
            heapq.heappush(frontier, (next_cost + heuristic(next_pos), next_cost, next_pos))

    return False


def find_topmost_passable(grid: list[list[str]]) -> tuple[int, int] | None:
    for row, line in enumerate(grid):
        for col, char in enumerate(line):
            if char in PASSABLE_CHARS:
                return row, col
    return None


def find_bottom_right_passable(
    grid: list[list[str]],
    forbidden: tuple[int, int] | None,
) -> tuple[int, int] | None:
    for row in range(len(grid) - 1, -1, -1):
        for col in range(len(grid[row]) - 1, -1, -1):
            if (row, col) != forbidden and grid[row][col] in PASSABLE_CHARS:
                return row, col
    return None


def relocate_source_start_goal(grid: list[list[str]]) -> list[list[str]] | None:
    relocated = [["#" if char == "#" else "." for char in row] for row in grid]
    start = find_topmost_passable(relocated)
    goal = find_bottom_right_passable(relocated, forbidden=start)
    if start is None or goal is None:
        return None

    relocated[start[0]][start[1]] = "S"
    relocated[goal[0]][goal[1]] = "G"
    if not astar_path_exists(relocated):
        return None
    return relocated


def dataset_maze_to_training_grid(maze_value: Any, path_value: Any) -> list[list[str]] | None:
    source_grid = to_char_grid(maze_value)
    path = normalize_path(path_value)
    if not source_grid or len(path) < 2:
        return None

    grid = [["#" if cell == "#" else "." for cell in row] for row in source_grid]
    start_r, start_c = path[0]
    goal_r, goal_c = path[-1]
    grid[start_r][start_c] = "S"
    grid[goal_r][goal_c] = "G"
    return relocate_source_start_goal(grid)


def grid_to_text(grid: list[list[str]]) -> str:
    return "\n".join("".join(row) for row in grid)


def iter_sources(dataset_dir: Path, count: int, seed: int, max_source_files: int) -> Any:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    parquet_files = sorted(dataset_dir.glob("*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"No parquet files found in {dataset_dir}")
    rng.shuffle(parquet_files)

    yielded = 0
    for parquet_path in parquet_files[:max_source_files]:
        parquet_file = pq.ParquetFile(parquet_path)
        row_offset = 0
        for batch in parquet_file.iter_batches(batch_size=256, columns=["Maze", "Path"]):
            data = batch.to_pydict()
            for batch_index, maze_value in enumerate(data["Maze"]):
                grid = dataset_maze_to_training_grid(maze_value, data["Path"][batch_index])
                if grid is None:
                    continue
                yield {"file": parquet_path.name, "row": row_offset + batch_index, "grid": grid}
                yielded += 1
                if yielded >= count:
                    return
            row_offset += len(data["Maze"])

    raise RuntimeError(f"Only found {yielded} usable source mazes.")


def expansion_offsets(target_size: int) -> tuple[int, int, int, int]:
    extra = target_size - 30
    top = extra // 2
    left = extra // 2
    bottom = extra - top
    right = extra - left
    return top, left, bottom, right


def endpoint_plan(source_grid: list[list[str]], target_size: int) -> dict[str, Any]:
    top, left, bottom, right = expansion_offsets(target_size)
    source_start = find_topmost_passable(source_grid)
    source_goal = find_bottom_right_passable(source_grid, forbidden=source_start)
    if source_start is None or source_goal is None:
        return {
            "top": top,
            "left": left,
            "bottom": bottom,
            "right": right,
            "source_start": None,
            "source_goal": None,
            "old_start": None,
            "old_goal": None,
            "new_start": None,
            "new_goal": None,
            "connector_cells": [],
            "source_access_cells": [],
            "endpoint_access_cells": [],
            "local_exit_cells": [],
        }

    old_start = (top + source_start[0], left + source_start[1])
    old_goal = (top + source_goal[0], left + source_goal[1])

    new_start = (0, 1)
    new_goal = (target_size - 1, target_size - 2)
    start_inner_neighbor = (1, 1)
    goal_inner_neighbor = (target_size - 2, target_size - 2)
    source_gate_cells = source_gate_access_cells(
        source_grid=source_grid,
        top=top,
        left=left,
        start_anchor=start_inner_neighbor,
        goal_anchor=goal_inner_neighbor,
    )
    return {
        "top": top,
        "left": left,
        "bottom": bottom,
        "right": right,
        "source_start": source_start,
        "source_goal": source_goal,
        "old_start": old_start,
        "old_goal": old_goal,
        "new_start": new_start,
        "new_goal": new_goal,
        "start_inner_neighbor": start_inner_neighbor,
        "goal_inner_neighbor": goal_inner_neighbor,
        "connector_cells": [],
        "source_access_cells": source_gate_cells,
        "endpoint_access_cells": [],
        "local_exit_cells": [],
    }


def source_gate_access_cells(
    source_grid: list[list[str]],
    top: int,
    left: int,
    start_anchor: tuple[int, int],
    goal_anchor: tuple[int, int],
) -> list[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    source_passables: list[tuple[int, int]] = []
    for row, line in enumerate(source_grid):
        for col, char in enumerate(line):
            if char in PASSABLE_CHARS:
                source_passables.append((top + row, left + col))

    def nearest_passable(anchor: tuple[int, int], prefer_bottom_right: bool) -> tuple[int, int] | None:
        if not source_passables:
            return None
        return min(
            source_passables,
            key=lambda cell: (
                abs(cell[0] - anchor[0]) + abs(cell[1] - anchor[1]),
                -cell[0] if prefer_bottom_right else cell[0],
                -cell[1] if prefer_bottom_right else cell[1],
            ),
        )

    def add_l_shape(anchor: tuple[int, int], target: tuple[int, int] | None) -> None:
        if target is None:
            return
        row_start, row_end = sorted((anchor[0], target[0]))
        for row in range(row_start, row_end + 1):
            cells.add((row, anchor[1]))
        col_start, col_end = sorted((anchor[1], target[1]))
        for col in range(col_start, col_end + 1):
            cells.add((target[0], col))

    add_l_shape(start_anchor, nearest_passable(start_anchor, prefer_bottom_right=False))
    add_l_shape(goal_anchor, nearest_passable(goal_anchor, prefer_bottom_right=True))
    return sorted(cells)


def local_boundary_connection_cells(
    old_goal: tuple[int, int],
    goal_inner_neighbor: tuple[int, int],
) -> list[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    row_start, row_end = sorted((old_goal[0], goal_inner_neighbor[0]))
    for row in range(row_start, row_end + 1):
        cells.add((row, old_goal[1]))

    col_start, col_end = sorted((old_goal[1], goal_inner_neighbor[1]))
    for col in range(col_start, col_end + 1):
        cells.add((goal_inner_neighbor[0], col))

    return sorted(cells)


def is_wall_heavy(line: list[str]) -> bool:
    return bool(line) and (line.count("#") / len(line)) >= WALL_HEAVY_THRESHOLD


def source_border_access_cells(
    source_grid: list[list[str]],
    source_start: tuple[int, int],
    source_goal: tuple[int, int],
    top: int,
    left: int,
) -> list[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    start_row, start_col = source_start
    goal_row, goal_col = source_goal

    top_wall_heavy_rows = [row for row in range(0, start_row + 1) if is_wall_heavy(source_grid[row])]
    if top_wall_heavy_rows:
        for row in range(0, start_row + 1):
            if source_grid[row][start_col] == "#":
                cells.add((top + row, left + start_col))

    bottom_wall_heavy_rows = [
        row for row in range(goal_row, len(source_grid)) if is_wall_heavy(source_grid[row])
    ]
    if bottom_wall_heavy_rows:
        for row in range(goal_row, len(source_grid)):
            if source_grid[row][goal_col] == "#":
                cells.add((top + row, left + goal_col))

    return sorted(cells)


def format_coord(coord: tuple[int, int] | None) -> str:
    if coord is None:
        return "none"
    return f"({coord[0]},{coord[1]})"


def format_connector_cells(cells: list[tuple[int, int]], limit: int = 80) -> str:
    if not cells:
        return "none"
    shown = ", ".join(format_coord(cell) for cell in cells[:limit])
    if len(cells) > limit:
        shown += f", ... ({len(cells)} total)"
    return shown


def edge_pattern_budget(target_size: int) -> dict[str, int]:
    if target_size <= 30:
        total = len(DEFAULT_STYLE_BITS)
    else:
        total = min(MAX_EDGE_PATTERN_BUDGET, max(EDGE_PATTERN_BUDGET, target_size * 4))
    min_floor = (total + 1) // 2
    max_wall = total - min_floor
    return {"total": total, "min_floor": min_floor, "max_wall": max_wall}


def max_same_char_run(chars: list[str]) -> int:
    if not chars:
        return 0
    longest = current = 1
    for previous, char in zip(chars, chars[1:]):
        if char == previous:
            current += 1
        else:
            longest = max(longest, current)
            current = 1
    return max(longest, current)


def edge_prompt(source_grid: list[list[str]], target_size: int) -> str:
    extra = target_size - 30
    plan = endpoint_plan(source_grid, target_size)
    budget = edge_pattern_budget(target_size)
    access_count = len(plan["source_access_cells"])
    return (
        "/no_think\n"
        "TASK: Expand a 30x30 maze by designing only the new edge area.\n"
        f"Target size: {target_size}x{target_size}. Extra border band per dimension: {extra}.\n"
        "Algorithm will add the outer top/bottom/left/right borders. DO NOT output borders.\n"
        "Algorithm preserves the 30x30 source maze except for ACCESS cells controlled by you.\n"
        f"Critical cells controlled by your pattern: below S {format_coord(plan['start_inner_neighbor'])}, "
        f"above G {format_coord(plan['goal_inner_neighbor'])}.\n"
        f"ACCESS has exactly {access_count} characters. Character i controls ACCESS coordinate i, in order: "
        f"{format_connector_cells(plan['source_access_cells'])}.\n"
        "ACCESS decides whether the new edge can connect to the preserved source maze. Use '.' to open, '#' to block.\n"
        "STYLE controls the remaining new edge band. STYLE must contain at least 50% '.' so walls do not dominate.\n"
        "Make a human-playable route from S into the source maze and from the source maze out to G.\n"
        f"Return STYLE with at least {budget['total']} characters using only '.' and '#'.\n"
        "Avoid solid wall rows, isolated pockets near S/G, and long runs of '#'.\n"
        "Output exactly two lines and nothing else:\n"
        f"ACCESS=<exactly {access_count} chars of only . and #>\n"
        f"STYLE=<at least {budget['total']} chars of only . and #>\n"
    )


def retry_prompt(
    source_grid: list[list[str]],
    target_size: int,
    failed_grid: list[list[str]],
) -> str:
    budget = edge_pattern_budget(target_size)
    plan = endpoint_plan(source_grid, target_size)
    feedback = astar_failure_feedback(failed_grid, plan)
    return (
        edge_prompt(source_grid, target_size)
        + "\nThe previous attempt failed A*: no path from S to G.\n"
        + f"Failure diagnosis: {feedback}\n"
        + "For ACCESS, use '.' for the cells needed to connect S/G with the preserved source maze.\n"
        + f"For STYLE, use at least {budget['total']} characters, at least 50% '.', and make it more connected near S/G.\n"
        + "Return exactly ACCESS=... and STYLE=... only.\n"
    )


def reachable_cells(grid: list[list[str]], start: tuple[int, int]) -> set[tuple[int, int]]:
    if grid[start[0]][start[1]] not in PASSABLE_CHARS:
        return set()
    frontier = [start]
    seen = {start}
    while frontier:
        row, col = frontier.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = row + dr, col + dc
            if nr < 0 or nr >= len(grid) or nc < 0 or nc >= len(grid[nr]):
                continue
            if (nr, nc) in seen or grid[nr][nc] not in PASSABLE_CHARS:
                continue
            seen.add((nr, nc))
            frontier.append((nr, nc))
    return seen


def astar_failure_feedback(grid: list[list[str]], plan: dict[str, Any]) -> str:
    start = plan["new_start"]
    goal = plan["new_goal"]
    if start is None or goal is None:
        return "Missing planned S/G endpoints."
    seen = reachable_cells(grid, start)
    access_cells = [tuple(cell) for cell in plan["source_access_cells"]]
    reached_access = [cell for cell in access_cells if cell in seen]
    open_access = [cell for cell in access_cells if grid[cell[0]][cell[1]] in PASSABLE_CHARS]
    if not seen or len(seen) <= 1:
        return "S is isolated. ACCESS or STYLE blocks the first move away from S."
    if not reached_access:
        return (
            "S cannot reach any ACCESS cell into the preserved source maze. "
            f"Open/connect ACCESS cells such as {format_connector_cells(access_cells[:12])}."
        )
    if goal not in seen:
        return (
            "S reaches at least one ACCESS cell, but cannot reach G. "
            "Keep ACCESS open near both entrance and exit, and make STYLE more connected."
        )
    return "Unknown A* failure despite reachable goal check."


def generate_edge_style_api_once(
    args: argparse.Namespace,
    target_size: int,
    prompt_text: str,
    seed: int,
) -> str:
    if not args.api_base_url or not args.api_model:
        raise RuntimeError("--api-base-url and --api-model are required for API generation.")
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set it first with: export {args.api_key_env}='YOUR_API_KEY'"
        )

    payload = {
        "model": args.api_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "temperature": args.temp,
        "top_p": args.top_p,
        "max_tokens": max(220, edge_pattern_budget(target_size)["total"] + 80),
        "seed": seed,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        args.api_base_url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    last_error: Exception | None = None
    for attempt in range(1, args.api_max_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=args.api_timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError) as error:
            last_error = error
            wait_seconds = min(30, 2**attempt)
            print(f"  API request failed attempt {attempt}/{args.api_max_retries}: {error}")
            if attempt < args.api_max_retries:
                time.sleep(wait_seconds)
    raise RuntimeError(f"API generation failed after {args.api_max_retries} attempts: {last_error}")


def generate_edge_style_once(
    args: argparse.Namespace,
    adapter_path: Path | None,
    source_grid: list[list[str]],
    target_size: int,
    seed: int,
    prompt_text: str | None = None,
) -> str:
    prompt = prompt_text or edge_prompt(source_grid, target_size)
    if args.api_base_url:
        return generate_edge_style_api_once(
            args=args,
            target_size=target_size,
            prompt_text=prompt,
            seed=seed,
        )
    if adapter_path is None:
        raise RuntimeError("Local MLX generation requires an adapter path.")
    command = [
        sys.executable,
        "-m",
        "mlx_lm",
        "generate",
        "--model",
        str(args.model),
        "--adapter-path",
        str(adapter_path),
        "--system-prompt",
        SYSTEM_PROMPT,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max(220, edge_pattern_budget(target_size)["total"] + 80)),
        "--temp",
        str(args.temp),
        "--top-p",
        str(args.top_p),
        "--seed",
        str(seed),
        "--verbose",
        "False",
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def generate_edge_style(
    args: argparse.Namespace,
    adapter_path: Path | None,
    source_grid: list[list[str]],
    target_size: int,
    seed: int,
    prompt_text: str | None = None,
) -> str:
    base_prompt = prompt_text or edge_prompt(source_grid, target_size)
    access_count = len(endpoint_plan(source_grid, target_size)["source_access_cells"])
    first_style_text = generate_edge_style_once(
        args=args,
        adapter_path=adapter_path,
        source_grid=source_grid,
        target_size=target_size,
        seed=seed,
        prompt_text=base_prompt,
    )
    repaired = repair_edge_style(first_style_text, target_size, access_count)
    if repaired is not None:
        if style_constraint_errors(first_style_text, target_size):
            print("  compiled LLM ACCESS/STYLE to requested contract")
        return repaired

    simple_prompt = (
        f"Output exactly two lines. ACCESS has {access_count} chars. "
        f"STYLE has at least {edge_pattern_budget(target_size)['total']} chars. "
        "Use only . and # after each equals sign.\n"
        "ACCESS=...\nSTYLE=..."
    )
    second_style_text = generate_edge_style_once(
        args=args,
        adapter_path=adapter_path,
        source_grid=source_grid,
        target_size=target_size,
        seed=seed + 1,
        prompt_text=simple_prompt,
    )
    repaired = repair_edge_style(second_style_text, target_size, access_count)
    if repaired is not None:
        print("  compiled simple LLM ACCESS/STYLE to requested contract")
        return repaired

    print("  warning: LLM produced no ./# style; using transparent deterministic fallback")
    return deterministic_balanced_style(seed, target_size, access_count)


def access_bits(style_text: str, access_count: int) -> list[str]:
    bits = field_bits(style_text, "ACCESS")
    if len(bits) >= access_count:
        return bits[:access_count]
    raw = raw_style_bits(style_text)
    if len(raw) >= access_count:
        return raw[:access_count]
    return bits + ["#"] * (access_count - len(bits))


def style_bits(style_text: str, target_size: int | None = None) -> list[str]:
    raw = style_field_bits(style_text)
    if not raw:
        return DEFAULT_STYLE_BITS.copy()
    if target_size is None:
        return raw
    budget = edge_pattern_budget(target_size)["total"]
    return raw[:budget]


def field_bits(text: str, label: str) -> list[str]:
    match = re.search(
        rf"^{label}\s*[:=]\s*([#.\s/]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        return []
    return [char for char in match.group(1) if char in "#."]


def style_field_bits(style_text: str) -> list[str]:
    bits = field_bits(style_text, "STYLE")
    if bits:
        return bits
    return raw_style_bits(style_text)


def raw_style_bits(style_text: str) -> list[str]:
    match = re.search(r"PATTERN\s*[:=]\s*([#./\s]+)", style_text, flags=re.IGNORECASE)
    if match:
        return [char for char in match.group(1) if char in "#."]
    return [char for char in style_text if char in "#."]


def format_pattern_blocks(bits: list[str]) -> str:
    blocks = [
        "".join(bits[index : index + EDGE_PATTERN_BLOCK_LEN])
        for index in range(0, len(bits), EDGE_PATTERN_BLOCK_LEN)
    ]
    return "/".join(blocks)


def repair_edge_style(style_text: str, target_size: int, access_count: int) -> str | None:
    if target_size == 30:
        return style_text
    raw = raw_style_bits(style_text)
    access = field_bits(style_text, "ACCESS")
    access_inferred = False
    access_fallback = False
    access_truncated = len(access) > access_count
    if len(access) < access_count:
        if len(raw) >= access_count:
            access = raw[:access_count]
            access_inferred = True
        else:
            access = access + ["#"] * (access_count - len(access))
            access_fallback = True
    access = access[:access_count]

    style = field_bits(style_text, "STYLE")
    if not style:
        style = raw[access_count:] if len(raw) > access_count else raw
    if not style:
        return None

    budget = edge_pattern_budget(target_size)
    style_repeated = len(style) < budget["total"]
    style_truncated = len(style) > budget["total"]
    bits = style[: budget["total"]]
    if len(bits) < budget["total"]:
        repeats = (budget["total"] + len(bits) - 1) // len(bits)
        bits = (bits * repeats)[: budget["total"]]

    dot_count = bits.count(".")
    style_floor_enforced = dot_count < budget["min_floor"]
    if dot_count < budget["min_floor"]:
        needed = budget["min_floor"] - dot_count
        wall_positions = [index for index, char in enumerate(bits) if char == "#"]
        for index in evenly_spaced_positions(wall_positions, needed):
            bits[index] = "."

    repaired_pattern = format_pattern_blocks(bits)
    markers = ["COMPILED_FROM_LLM_OUTPUT=1"]
    if access_inferred:
        markers.append("ACCESS_INFERRED_FROM_RAW_OUTPUT=1")
    if access_fallback:
        markers.append("NO_LLM_ACCESS_OUTPUT_FALLBACK=1")
    if access_truncated:
        markers.append("ACCESS_TRUNCATED_TO_BUDGET=1")
    if style_repeated:
        markers.append("STYLE_REPEATED_TO_BUDGET=1")
    if style_truncated:
        markers.append("STYLE_TRUNCATED_TO_BUDGET=1")
    if style_floor_enforced:
        markers.append("STYLE_MIN_FLOOR_ENFORCED=1")
    return (
        f"ACCESS={''.join(access)}\n"
        f"STYLE={repaired_pattern}\n"
        + "\n".join(markers)
        + "\n"
        "RAW_LLM_OUTPUT_BEGIN\n"
        f"{style_text}\n"
        "RAW_LLM_OUTPUT_END"
    )


def deterministic_balanced_style(seed: int, target_size: int, access_count: int) -> str:
    rng = random.Random(seed + target_size * 1000003)
    bits: list[str] = []
    for _ in range(EDGE_PATTERN_BLOCKS):
        block = ["."] * EDGE_PATTERN_DOTS_PER_BLOCK
        block += ["#"] * (EDGE_PATTERN_BLOCK_LEN - EDGE_PATTERN_DOTS_PER_BLOCK)
        rng.shuffle(block)
        bits.extend(block)
    return (
        f"ACCESS={'#' * access_count}\n"
        f"STYLE={format_pattern_blocks(bits)}\n"
        "NO_LLM_ACCESS_OUTPUT_FALLBACK=1\n"
        "NO_LLM_STYLE_OUTPUT_FALLBACK=1"
    )


def evenly_spaced_positions(positions: list[int], count: int) -> list[int]:
    if count <= 0 or not positions:
        return []
    if count >= len(positions):
        return positions
    chosen: list[int] = []
    for step in range(count):
        raw_index = round(step * (len(positions) - 1) / max(1, count - 1))
        chosen.append(positions[raw_index])
    return chosen


def pattern_blocks(style_text: str) -> list[str]:
    match = re.search(r"STYLE\s*[:=]\s*([#./\s]+)", style_text, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"PATTERN\s*[:=]\s*([#./\s]+)", style_text, flags=re.IGNORECASE)
    if not match:
        return []
    cleaned = "".join(char for char in match.group(1) if char in "#./")
    return [block for block in cleaned.split("/") if block]


def style_constraint_errors(style_text: str, target_size: int) -> list[str]:
    if target_size == 30:
        return []
    budget = edge_pattern_budget(target_size)
    blocks = pattern_blocks(style_text)
    raw = style_field_bits(style_text)
    errors: list[str] = []
    if not re.search(r"STYLE\s*[:=]", style_text, flags=re.IGNORECASE):
        errors.append("missing STYLE=")
    if len(blocks) != EDGE_PATTERN_BLOCKS:
        errors.append(f"expected {EDGE_PATTERN_BLOCKS} blocks, got {len(blocks)}")
    for block_index, block in enumerate(blocks, start=1):
        if len(block) != EDGE_PATTERN_BLOCK_LEN:
            errors.append(f"block {block_index} length {len(block)} != {EDGE_PATTERN_BLOCK_LEN}")
    if len(raw) != budget["total"]:
        errors.append(f"maze chars {len(raw)} != {budget['total']}")
    if raw.count(".") < budget["min_floor"]:
        errors.append(f"dots {raw.count('.')} < {budget['min_floor']}")
    if raw.count("#") > budget["max_wall"]:
        errors.append(f"walls {raw.count('#')} > {budget['max_wall']}")
    return errors


def style_metrics(style_text: str, target_size: int) -> dict[str, Any]:
    raw = style_field_bits(style_text)
    used = style_bits(style_text, target_size)
    blocks = pattern_blocks(style_text)
    constraint_errors = style_constraint_errors(style_text, target_size)
    budget = edge_pattern_budget(target_size)
    raw_total = len(raw)
    raw_floors = raw.count(".")
    used_total = len(used)
    used_floors = used.count(".")
    used_walls = used.count("#")
    return {
        "edge_style_budget_total": budget["total"],
        "edge_style_budget_min_floor": budget["min_floor"],
        "edge_style_budget_max_wall": budget["max_wall"],
        "edge_style_raw_chars": raw_total,
        "edge_style_raw_floor_ratio": (raw_floors / raw_total) if raw_total else None,
        "edge_style_used_chars": used_total,
        "edge_style_used_floor_ratio": (used_floors / used_total) if used_total else None,
        "edge_style_used_floor_count": used_floors,
        "edge_style_used_wall_count": used_walls,
        "edge_style_used_max_same_char_run": max_same_char_run(used),
        "edge_style_used_exact_budget": used_total == budget["total"],
        "edge_style_block_count": len(blocks),
        "edge_style_blocks_exact_shape": len(blocks) == EDGE_PATTERN_BLOCKS
        and all(len(block) == EDGE_PATTERN_BLOCK_LEN for block in blocks),
        "edge_style_blocks_meet_min_dot_quota": len(blocks) == EDGE_PATTERN_BLOCKS
        and used_floors >= budget["min_floor"],
        "edge_style_declared_pattern_format": bool(re.search(r"STYLE\s*[:=]", style_text, flags=re.IGNORECASE)),
        "edge_style_meets_min_50_percent_floor": used_floors >= budget["min_floor"],
        "edge_style_within_max_wall_budget": used_walls <= budget["max_wall"],
        "edge_style_meets_run_limit": max_same_char_run(used) <= MAX_SAME_CHAR_RUN,
        "edge_style_contract_valid": not constraint_errors,
        "edge_style_contract_errors": constraint_errors,
        "edge_style_compiled_from_llm_output": "COMPILED_FROM_LLM_OUTPUT=1" in style_text,
        "edge_style_repaired_from_llm_output": "STYLE_MIN_FLOOR_ENFORCED=1" in style_text,
        "edge_style_min_floor_enforced": "STYLE_MIN_FLOOR_ENFORCED=1" in style_text,
        "edge_style_truncated_to_budget": "STYLE_TRUNCATED_TO_BUDGET=1" in style_text,
        "edge_style_repeated_to_budget": "STYLE_REPEATED_TO_BUDGET=1" in style_text,
        "edge_access_inferred_from_raw_output": "ACCESS_INFERRED_FROM_RAW_OUTPUT=1" in style_text,
        "edge_access_no_llm_output_fallback": "NO_LLM_ACCESS_OUTPUT_FALLBACK=1" in style_text,
        "edge_access_truncated_to_budget": "ACCESS_TRUNCATED_TO_BUDGET=1" in style_text,
        "edge_style_no_llm_output_fallback": "NO_LLM_STYLE_OUTPUT_FALLBACK=1" in style_text,
        "edge_style_used_fallback_default": not raw,
    }


def access_metrics(style_text: str, access_count: int) -> dict[str, Any]:
    access = access_bits(style_text, access_count)
    return {
        "edge_access_budget_total": access_count,
        "edge_access_used_chars": len(access),
        "edge_access_open_count": access.count("."),
        "edge_access_wall_count": access.count("#"),
        "edge_access_open_ratio": (access.count(".") / len(access)) if access else None,
        "edge_access_declared_format": bool(re.search(r"ACCESS\s*[:=]", style_text, flags=re.IGNORECASE)),
        "edge_access_inferred_from_raw_output": "ACCESS_INFERRED_FROM_RAW_OUTPUT=1" in style_text,
        "edge_access_no_llm_output_fallback": "NO_LLM_ACCESS_OUTPUT_FALLBACK=1" in style_text,
        "edge_access_truncated_to_budget": "ACCESS_TRUNCATED_TO_BUDGET=1" in style_text,
    }


def render_edge_expansion(source_grid: list[list[str]], target_size: int, style_text: str) -> list[list[str]]:
    if target_size < 30:
        raise ValueError("target_size must be at least 30")

    plan = endpoint_plan(source_grid, target_size)
    top = plan["top"]
    left = plan["left"]

    rendered = [["#" for _ in range(target_size)] for _ in range(target_size)]

    for row in range(30):
        for col in range(30):
            rendered[top + row][left + col] = source_grid[row][col]

    bits = style_bits(style_text, target_size)
    access = access_bits(style_text, len(plan["source_access_cells"]))
    bit_index = 0
    source_access_cell_set = set(plan["source_access_cells"])

    def next_floor() -> bool:
        nonlocal bit_index
        char = bits[bit_index % len(bits)]
        bit_index += 1
        return char == "."


    for access_index, (row, col) in enumerate(plan["source_access_cells"]):
        if 0 <= row < target_size and 0 <= col < target_size:
            rendered[row][col] = "." if access[access_index] == "." else "#"


    for row in range(1, target_size - 1):
        for col in range(1, target_size - 1):
            if (row, col) in source_access_cell_set:
                continue
            inside_source = top <= row < top + 30 and left <= col < left + 30
            if inside_source:
                continue
            rendered[row][col] = "." if next_floor() else "#"


    for col in range(target_size):
        rendered[0][col] = "#"
        rendered[target_size - 1][col] = "#"
    for row in range(target_size):
        rendered[row][0] = "#"
        rendered[row][target_size - 1] = "#"

    apply_endpoint_plan(rendered, plan)
    return rendered


def apply_endpoint_plan(rendered: list[list[str]], plan: dict[str, Any]) -> None:
    if plan["new_start"] is None or plan["new_goal"] is None:
        return

    for row, line in enumerate(rendered):
        for col, char in enumerate(line):
            if char in {"S", "G"}:
                rendered[row][col] = "."

    start_r, start_c = plan["new_start"]
    goal_r, goal_c = plan["new_goal"]
    rendered[start_r][start_c] = "S"
    rendered[goal_r][goal_c] = "G"


def task_paths(task_dir: Path, index: int, size: int) -> dict[str, Path]:
    return {
        "generated": task_dir / f"{index:04d}_generated_{size}x{size}.txt",
        "source": task_dir / f"{index:04d}_source_30x30.txt",
        "edge_style": task_dir / f"{index:04d}_edge_style_raw.txt",
        "edge_style_used": task_dir / f"{index:04d}_edge_style_used_bits.txt",
        "edge_access_used": task_dir / f"{index:04d}_edge_access_used_bits.txt",
        "prompt": task_dir / f"{index:04d}_prompt.txt",
    }


def output_exists(task_dir: Path, index: int, size: int) -> bool:
    paths = task_paths(task_dir, index, size)
    return paths["generated"].exists() and paths["edge_style"].exists()


def evaluate_grid(grid: list[list[str]], target_size: int) -> dict[str, bool]:
    correct_shape = len(grid) == target_size and all(len(row) == target_size for row in grid)
    valid_chars = all(char in {"#", ".", "S", "G"} for row in grid for char in row)
    start_count = sum(row.count("S") for row in grid)
    goal_count = sum(row.count("G") for row in grid)
    start_goal_valid = start_count == 1 and goal_count == 1
    outer_wall_valid = False
    if correct_shape and start_goal_valid:
        start = goal = None
        for row, line in enumerate(grid):
            for col, char in enumerate(line):
                if char == "S":
                    start = (row, col)
                elif char == "G":
                    goal = (row, col)
        expected_start = (0, 1)
        expected_goal = (target_size - 1, target_size - 2)
        outer_wall_valid = start == expected_start and goal == expected_goal
        for col in range(target_size):
            if (0, col) not in {expected_start, expected_goal} and grid[0][col] != "#":
                outer_wall_valid = False
            if (target_size - 1, col) not in {expected_start, expected_goal} and grid[target_size - 1][col] != "#":
                outer_wall_valid = False
        for row in range(target_size):
            if (row, 0) not in {expected_start, expected_goal} and grid[row][0] != "#":
                outer_wall_valid = False
            if (row, target_size - 1) not in {expected_start, expected_goal} and grid[row][target_size - 1] != "#":
                outer_wall_valid = False
    playable = correct_shape and valid_chars and start_goal_valid and astar_path_exists(grid)
    return {
        "structural_valid": correct_shape and valid_chars and outer_wall_valid,
        "start_goal_valid": start_goal_valid,
        "playable": playable,
    }


def read_grid(path: Path) -> list[list[str]]:
    return [list(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]


def empty_stats() -> dict[str, dict[str, int]]:
    return {
        task_name: {"total": 0, "structural_valid": 0, "start_goal_valid": 0, "playable": 0}
        for task_name, _ in TASKS
    }


def add_eval_to_stats(stats: dict[str, dict[str, int]], task_name: str, result: dict[str, bool]) -> None:
    stats[task_name]["total"] += 1
    for key in ("structural_valid", "start_goal_valid", "playable"):
        stats[task_name][key] += int(result[key])


def scan_existing_stats(experiment_dir: Path) -> dict[str, dict[str, int]]:
    stats = empty_stats()
    for task_name, target_size in TASKS:
        task_dir = experiment_dir / task_name
        report_path = task_dir / "report.jsonl"
        if report_path.exists():
            for line in report_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                stats[task_name]["total"] += 1
                for key in ("structural_valid", "start_goal_valid", "playable"):
                    stats[task_name][key] += int(bool(row.get(key)))
            continue
        for path in sorted(task_dir.glob(f"*_generated_{target_size}x{target_size}.txt")):
            add_eval_to_stats(stats, task_name, evaluate_grid(read_grid(path), target_size))
    return stats


def summarize_experiment_reports(experiment_dir: Path) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for task_name, _ in TASKS:
        report_path = experiment_dir / task_name / "report.jsonl"
        if not report_path.exists():
            continue
        rows = [
            json.loads(line)
            for line in report_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if not rows:
            continue

        def avg(key: str) -> float | None:
            values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
            return (sum(values) / len(values)) if values else None

        def count(key: str) -> int:
            return sum(1 for row in rows if row.get(key))

        summary[task_name] = {
            "retry_used": count("retry_used"),
            "access_open_ratio": avg("edge_access_open_ratio"),
            "style_floor_ratio": avg("edge_style_used_floor_ratio"),
            "style_min_floor_enforced": count("edge_style_min_floor_enforced"),
            "access_fallback": count("edge_access_no_llm_output_fallback"),
            "style_fallback": count("edge_style_no_llm_output_fallback"),
            "access_inferred": count("edge_access_inferred_from_raw_output"),
            "avg_seconds": avg("generation_seconds"),
        }
    return summary


def format_pct(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value * 100:.1f}%"


def format_count(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "0"
    return str(int(value))


def format_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    if value < 60:
        return f"{value:.1f}s"
    return f"{value / 60:.1f}m"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "estimating..."
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60
    if hours < 48:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def metric_tile(name: str, value: str, note: str) -> str:
    return (
        '<div class="metric">'
        f'<div class="name">{html_lib.escape(name)}</div>'
        f'<div class="value">{html_lib.escape(value)}</div>'
        f'<div class="note">{html_lib.escape(note)}</div>'
        "</div>"
    )


def load_timing_samples(output_dir: Path) -> list[float]:
    samples: list[float] = []
    for experiment in (EXPERIMENT_1, EXPERIMENT_2):
        for report_path in (output_dir / experiment).glob("edge_*/report.jsonl"):
            for line in report_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seconds = row.get("generation_seconds")
                if isinstance(seconds, (int, float)) and seconds > 0:
                    samples.append(float(seconds))
    return samples


def tasks_for_iteration(index: int) -> list[tuple[str, int]]:
    tasks = [(f"edge_{size}x{size}", size) for size in FAST_TASK_SIZES]
    if index % SLOW_TASK_INTERVAL == 0:
        tasks.extend((f"edge_{size}x{size}", size) for size in SLOW_TASK_SIZES)
    return tasks


def scheduled_task_count(iterations: int) -> int:
    slow_rounds = iterations // SLOW_TASK_INTERVAL
    return len(FAST_TASK_SIZES) * iterations + len(SLOW_TASK_SIZES) * slow_rounds


def target_counts(args: argparse.Namespace) -> tuple[int, int]:
    fast_target = args.fast_target if args.fast_target is not None else args.iterations
    slow_target = args.slow_target if args.slow_target is not None else args.iterations // SLOW_TASK_INTERVAL
    if fast_target < 0 or slow_target < 0:
        raise ValueError("--fast-target and --slow-target must be non-negative")
    return fast_target, slow_target


def target_task_count(args: argparse.Namespace) -> int:
    fast_target, slow_target = target_counts(args)
    return len(FAST_TASK_SIZES) * fast_target + len(SLOW_TASK_SIZES) * slow_target


def source_count_for_run(args: argparse.Namespace) -> int:
    fast_target, slow_target = target_counts(args)
    if args.large_every_round:
        computed = max(fast_target, args.large_start_after + slow_target)
    else:
        interval = max(1, args.large_interval)
        computed = max(fast_target, args.large_start_after + slow_target * interval)
    return min(args.iterations, computed)


def print_eta(
    args: argparse.Namespace,
    completed_units: int,
    timing_samples: list[float],
) -> None:
    total_units = target_task_count(args) * 2
    remaining_units = max(0, total_units - completed_units)
    avg_seconds = (sum(timing_samples) / len(timing_samples)) if timing_samples else None
    eta_seconds = (avg_seconds * remaining_units) if avg_seconds is not None else None
    avg_text = f"{avg_seconds:.2f}s/unit" if avg_seconds is not None else "estimating"
    print(
        f"  ETA: {completed_units}/{total_units} units done, "
        f"avg {avg_text}, remaining ~{format_duration(eta_seconds)}"
    )


def write_live_stats(
    output_dir: Path,
    experiment_1_stats: dict[str, dict[str, int]],
    experiment_2_stats: dict[str, dict[str, int]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "live_stats.json").write_text(
        json.dumps(
            {EXPERIMENT_1: experiment_1_stats, EXPERIMENT_2: experiment_2_stats},
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    exp1_report = summarize_experiment_reports(output_dir / EXPERIMENT_1)
    exp2_report = summarize_experiment_reports(output_dir / EXPERIMENT_2)

    overview_rows = []
    rows = []
    for task_name, _ in TASKS:
        exp1 = experiment_1_stats[task_name]
        exp2 = experiment_2_stats[task_name]
        exp1_extra = exp1_report.get(task_name, {})
        exp2_extra = exp2_report.get(task_name, {})
        exp1_total = exp1["total"]
        exp2_total = exp2["total"]
        exp1_rate = (exp1["playable"] / exp1_total * 100) if exp1_total else 0
        exp2_rate = (exp2["playable"] / exp2_total * 100) if exp2_total else 0
        gain = exp2_rate - exp1_rate
        overview_rows.append(
            f"""
            <div class="overview-row">
              <div class="overview-name">{html_lib.escape(task_name)}</div>
              <div class="overview-bars">
                <div class="overview-track"><span class="overview-fill exp1" style="width:{exp1_rate:.2f}%"></span></div>
                <div class="overview-track"><span class="overview-fill exp2" style="width:{exp2_rate:.2f}%"></span></div>
              </div>
              <div class="overview-values">
                <span>{exp1_rate:.1f}%</span>
                <span>{exp2_rate:.1f}%</span>
              </div>
            </div>
            """
        )
        rows.append(
            f"""
            <article class="task-card">
              <div class="task-head">
                <h2>{html_lib.escape(task_name)}</h2>
                <div class="gain">Exp 2 gain {gain:+.1f} pp</div>
              </div>
              <div class="combo-chart" aria-label="Playability comparison">
                <div class="axis"><span>0%</span><span>50%</span><span>100%</span></div>
                <div class="barline">
                  <span class="bar exp1" style="width:{exp1_rate:.2f}%"></span>
                  <span class="bar exp2" style="width:{exp2_rate:.2f}%"></span>
                </div>
                <div class="legend">
                  <span><b class="dot exp1-dot"></b> Exp 1 first attempt: {exp1['playable']}/{exp1_total} ({exp1_rate:.1f}%)</span>
                  <span><b class="dot exp2-dot"></b> Exp 2 A* retry: {exp2['playable']}/{exp2_total} ({exp2_rate:.1f}%)</span>
                </div>
              </div>
              <div class="metrics">
                {metric_tile("Structural", f"{exp1['structural_valid']}/{exp1_total}", f"Exp 2 {exp2['structural_valid']}/{exp2_total}")}
                {metric_tile("Start/Goal", f"{exp1['start_goal_valid']}/{exp1_total}", f"Exp 2 {exp2['start_goal_valid']}/{exp2_total}")}
                {metric_tile("Retry Used", format_count(exp2_extra.get("retry_used")), "Experiment 2")}
                {metric_tile("Access Open", format_pct(exp1_extra.get("access_open_ratio")), f"Exp 2 {format_pct(exp2_extra.get('access_open_ratio'))}")}
                {metric_tile("STYLE Floor", format_pct(exp1_extra.get("style_floor_ratio")), f"Exp 2 {format_pct(exp2_extra.get('style_floor_ratio'))}")}
                {metric_tile("Min Floor Enforced", format_count(exp1_extra.get("style_min_floor_enforced")), f"Exp 2 {format_count(exp2_extra.get('style_min_floor_enforced'))}")}
                {metric_tile("Access Fallback", format_count(exp1_extra.get("access_fallback")), f"Exp 2 {format_count(exp2_extra.get('access_fallback'))}")}
                {metric_tile("Avg Time", format_seconds(exp1_extra.get("avg_seconds")), f"Exp 2 {format_seconds(exp2_extra.get('avg_seconds'))}")}
              </div>
            </article>
            """
        )

    total_exp1 = sum(stat["total"] for stat in experiment_1_stats.values())
    total_exp2 = sum(stat["total"] for stat in experiment_2_stats.values())
    play_exp1 = sum(stat["playable"] for stat in experiment_1_stats.values())
    play_exp2 = sum(stat["playable"] for stat in experiment_2_stats.values())
    exp1_total_rate = (play_exp1 / total_exp1 * 100) if total_exp1 else 0
    exp2_total_rate = (play_exp2 / total_exp2 * 100) if total_exp2 else 0
    completed_units = total_exp1 + total_exp2
    total_units = DASHBOARD_TOTAL_UNITS or scheduled_task_count(1000) * 2
    progress_pct = (completed_units / total_units * 100) if total_units else 0
    timing_samples = load_timing_samples(output_dir)
    avg_seconds = (sum(timing_samples) / len(timing_samples)) if timing_samples else None
    eta_seconds = (avg_seconds * max(0, total_units - completed_units)) if avg_seconds is not None else None
    avg_text = f"{avg_seconds:.2f}s/unit" if avg_seconds is not None else "estimating"
    last_updated = time.strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="5">
  <title>Live Maze Playability</title>
  <style>
    :root {{
      color-scheme: light;
      --exp1: #2563eb;
      --exp2: #16a34a;
      --ink: #172033;
      --muted: #667085;
      --line: #e5e7eb;
      --panel: #ffffff;
      --bg: #eef2f7;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 48px; }}
    h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: 0; }}
    .sub {{ margin: 0 0 22px; color: var(--muted); }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .summary-card, .task-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
    }}
    .summary-card {{ padding: 16px; }}
    .progress-panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      margin: 16px 0 20px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
    }}
    .progress-head {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: baseline;
      margin-bottom: 10px;
    }}
    .progress-title {{ font-size: 18px; font-weight: 750; }}
    .progress-eta {{ color: var(--muted); font-weight: 650; }}
    .progress-track {{
      height: 28px;
      background: #e8edf5;
      border: 1px solid #d5dce8;
      border-radius: 999px;
      overflow: hidden;
    }}
    .progress-fill {{
      height: 100%;
      min-width: 2px;
      background: linear-gradient(90deg, var(--exp1), var(--exp2));
    }}
    .progress-meta {{
      display: flex;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
      margin-top: 9px;
      color: var(--muted);
      font-size: 13px;
    }}
    .label {{ color: var(--muted); font-size: 13px; }}
    .big {{ font-size: 28px; font-weight: 700; margin-top: 4px; }}
    .overview {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
    }}
    .overview h2 {{ margin: 0 0 12px; font-size: 20px; }}
    .overview-legend {{ display: flex; gap: 18px; color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
    .overview-list {{ display: flex; flex-direction: column; gap: 8px; }}
    .overview-row {{
      display: grid;
      grid-template-columns: 120px minmax(180px, 1fr) 104px;
      gap: 12px;
      align-items: center;
    }}
    .overview-name {{ font-weight: 650; font-size: 13px; }}
    .overview-bars {{ display: flex; flex-direction: column; gap: 3px; }}
    .overview-track {{
      height: 10px;
      background: #edf0f5;
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid #d9dee8;
    }}
    .overview-fill {{ display: block; height: 100%; min-width: 2px; }}
    .overview-fill.exp1 {{ background: var(--exp1); }}
    .overview-fill.exp2 {{ background: var(--exp2); }}
    .overview-values {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; color: var(--muted); font-size: 12px; text-align: right; }}
    .tasks {{ display: flex; flex-direction: column; gap: 16px; }}
    .task-card {{ padding: 16px; }}
    .task-head {{ display: flex; justify-content: space-between; gap: 16px; align-items: center; margin-bottom: 12px; }}
    .task-head h2 {{ margin: 0; font-size: 20px; }}
    .gain {{ color: var(--muted); font-weight: 600; }}
    .combo-chart {{ margin: 10px 0 14px; }}
    .axis {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 12px; margin-bottom: 5px; }}
    .barline {{
      position: relative;
      height: 34px;
      background: #edf0f5;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid #d9dee8;
    }}
    .bar {{ position: absolute; left: 0; height: 50%; min-width: 2px; }}
    .bar.exp1 {{ top: 0; background: var(--exp1); }}
    .bar.exp2 {{ bottom: 0; background: var(--exp2); }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px 22px; margin-top: 8px; color: var(--muted); font-size: 13px; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
    .exp1-dot {{ background: var(--exp1); }}
    .exp2-dot {{ background: var(--exp2); }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfe;
      min-height: 72px;
    }}
    .metric .name {{ color: var(--muted); font-size: 12px; }}
    .metric .value {{ margin-top: 4px; font-weight: 700; }}
    .metric .note {{ margin-top: 2px; color: var(--muted); font-size: 12px; }}
  </style>
</head>
<body>
  <main>
    <h1>Live Maze Reliability Dashboard</h1>
    <p class="sub">Auto-refreshes every 5 seconds. Blue is direct first attempt; green is one A* feedback retry.</p>
    <section class="progress-panel">
      <div class="progress-head">
        <div class="progress-title">Run Progress</div>
        <div class="progress-eta">ETA {format_duration(eta_seconds)}</div>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:{progress_pct:.2f}%"></div>
      </div>
      <div class="progress-meta">
        <span>{completed_units}/{total_units} experiment units ({progress_pct:.2f}%)</span>
        <span>Average {avg_text}</span>
        <span>Last updated {last_updated}</span>
      </div>
    </section>
    <section class="summary">
      <div class="summary-card"><div class="label">Experiment 1 Playability</div><div class="big">{play_exp1}/{total_exp1} ({exp1_total_rate:.1f}%)</div></div>
      <div class="summary-card"><div class="label">Experiment 2 Playability</div><div class="big">{play_exp2}/{total_exp2} ({exp2_total_rate:.1f}%)</div></div>
      <div class="summary-card"><div class="label">Absolute Gain</div><div class="big">{exp2_total_rate - exp1_total_rate:+.1f} pp</div></div>
      <div class="summary-card"><div class="label">Tasks</div><div class="big">{len(TASKS)}</div></div>
    </section>
    <p class="sub">{len(FAST_TASK_SIZES)} smaller sizes target {DASHBOARD_FAST_TARGET or 300} each. {len(SLOW_TASK_SIZES)} large sizes ({SLOW_TASK_SIZES[0]}-{SLOW_TASK_SIZES[-1]}) target {DASHBOARD_SLOW_TARGET or 100} each.</p>
    <section class="overview">
      <h2>Playability Overview</h2>
      <div class="overview-legend">
        <span><b class="dot exp1-dot"></b> Exp 1 first attempt</span>
        <span><b class="dot exp2-dot"></b> Exp 2 A* feedback retry</span>
      </div>
      <div class="overview-list">
        {''.join(overview_rows)}
      </div>
    </section>
    <section class="tasks">
      {''.join(rows)}
    </section>
  </main>
</body>
</html>
"""
    (output_dir / "live_playability.html").write_text(html, encoding="utf-8")


DRY_RUN_PLAN: list[tuple[int, str, bool, bool]] = []


def run_task_index(
    args: argparse.Namespace,
    adapter_path: Path | None,
    task_name: str,
    target_size: int,
    index: int,
    source: dict[str, Any],
    experiment_1_stats: dict[str, dict[str, int]],
    experiment_2_stats: dict[str, dict[str, int]],
    timing_samples: list[float],
) -> None:
    exp1_task_dir = args.output_dir / EXPERIMENT_1 / task_name
    exp2_task_dir = args.output_dir / EXPERIMENT_2 / task_name
    ensure_dir(exp1_task_dir)
    ensure_dir(exp2_task_dir)
    exp1_paths = task_paths(exp1_task_dir, index, target_size)
    exp2_paths = task_paths(exp2_task_dir, index, target_size)
    exp1_report_path = exp1_task_dir / "report.jsonl"
    exp2_report_path = exp2_task_dir / "report.jsonl"

    exp1_exists = output_exists(exp1_task_dir, index, target_size)
    exp2_exists = output_exists(exp2_task_dir, index, target_size)

    if args.dry_run:


        gen_exp1 = not exp1_exists
        gen_exp2 = not exp2_exists
        if gen_exp1:
            experiment_1_stats[task_name]["total"] += 1
        if gen_exp2:
            experiment_2_stats[task_name]["total"] += 1
        if gen_exp1 or gen_exp2:
            DRY_RUN_PLAN.append((index, task_name, gen_exp1, gen_exp2))
            parts = []
            if gen_exp1:
                parts.append("exp1")
            if gen_exp2:
                parts.append("exp2")
            print(f"[DRY-RUN idx {index} | {task_name}] skulle generera: {', '.join(parts)}")
        return

    if args.resume and exp1_exists and exp2_exists:
        print(f"[set {index}/{args.iterations} | {task_name}] skipping existing")
        completed_units = sum(stat["total"] for stat in experiment_1_stats.values()) + sum(
            stat["total"] for stat in experiment_2_stats.values()
        )
        print_eta(args, completed_units, timing_samples)
        return

    if args.resume and exp1_exists:
        print(f"[set {index}/{args.iterations} | {task_name}] loading existing experiment 1")
        style_text = exp1_paths["edge_style"].read_text(encoding="utf-8", errors="replace").rstrip("\n")
        rendered = read_grid(exp1_paths["generated"])
        exp1_eval = evaluate_grid(rendered, target_size)
    else:
        exp1_started_at = time.perf_counter()
        if target_size == 30:
            print(f"[set {index}/{args.iterations} | {task_name}] rendering 30x30 baseline")
            style_text = "baseline_30x30_no_edge_expansion"
        else:
            print(f"[set {index}/{args.iterations} | {task_name}] generating edge style + rendering")
            style_text = generate_edge_style(
                args=args,
                adapter_path=adapter_path,
                source_grid=source["grid"],
                target_size=target_size,
                seed=args.seed + index + target_size * 10000,
            )
        rendered = render_edge_expansion(source["grid"], target_size, style_text)
        exp1_eval = evaluate_grid(rendered, target_size)
        plan = endpoint_plan(source["grid"], target_size)
        exp1_seconds = time.perf_counter() - exp1_started_at

        exp1_paths["generated"].write_text(grid_to_text(rendered) + "\n", encoding="utf-8")
        exp1_paths["source"].write_text(grid_to_text(source["grid"]) + "\n", encoding="utf-8")
        exp1_paths["edge_style"].write_text(style_text + "\n", encoding="utf-8")
        exp1_paths["edge_style_used"].write_text("".join(style_bits(style_text, target_size)) + "\n", encoding="utf-8")
        exp1_paths["edge_access_used"].write_text(
            "".join(access_bits(style_text, len(plan["source_access_cells"]))) + "\n",
            encoding="utf-8",
        )
        exp1_paths["prompt"].write_text(edge_prompt(source["grid"], target_size) + "\n", encoding="utf-8")
        add_eval_to_stats(experiment_1_stats, task_name, exp1_eval)

        exp1_record = {
            "task": task_name,
            "experiment": EXPERIMENT_1,
            "kind": "first_attempt",
            "index": index,
            "target_size": target_size,
            "source_file": source["file"],
            "source_row": source["row"],
            "source_path": str(exp1_paths["source"]),
            "edge_style_path": str(exp1_paths["edge_style"]),
            "edge_style_used_path": str(exp1_paths["edge_style_used"]),
            "edge_access_used_path": str(exp1_paths["edge_access_used"]),
            "prompt_path": str(exp1_paths["prompt"]),
            "generated_path": str(exp1_paths["generated"]),
            "retry_used": False,
            "generation_seconds": exp1_seconds,
            "source_access_cells": plan["source_access_cells"],
            "endpoint_access_cells": plan["endpoint_access_cells"],
            "local_exit_cells": plan["local_exit_cells"],
            **access_metrics(style_text, len(plan["source_access_cells"])),
            **style_metrics(style_text, target_size),
            **exp1_eval,
        }
        with exp1_report_path.open("a", encoding="utf-8") as report_file:
            report_file.write(json.dumps(exp1_record, ensure_ascii=True) + "\n")
            report_file.flush()
        if exp1_seconds > 0:
            timing_samples.append(exp1_seconds)
        write_live_stats(args.output_dir, experiment_1_stats, experiment_2_stats)

    if args.resume and exp2_exists:
        write_live_stats(args.output_dir, experiment_1_stats, experiment_2_stats)
        return

    if exp1_eval["playable"] or target_size == 30:
        exp2_style_text = style_text
        exp2_prompt_text = edge_prompt(source["grid"], target_size)
        exp2_rendered = rendered
        exp2_retry_used = False
        exp2_seconds = 0.0
    else:
        print(f"[set {index}/{args.iterations} | {task_name}] A* failed; running experiment 2 retry")
        exp2_started_at = time.perf_counter()
        exp2_prompt_text = retry_prompt(source["grid"], target_size, rendered)
        exp2_style_text = generate_edge_style(
            args=args,
            adapter_path=adapter_path,
            source_grid=source["grid"],
            target_size=target_size,
            seed=args.seed + index + target_size * 10000 + 777,
            prompt_text=exp2_prompt_text,
        )
        exp2_rendered = render_edge_expansion(source["grid"], target_size, exp2_style_text)
        exp2_retry_used = True
        exp2_seconds = time.perf_counter() - exp2_started_at

    exp2_eval = evaluate_grid(exp2_rendered, target_size)
    exp2_paths["generated"].write_text(grid_to_text(exp2_rendered) + "\n", encoding="utf-8")
    exp2_paths["source"].write_text(grid_to_text(source["grid"]) + "\n", encoding="utf-8")
    exp2_paths["edge_style"].write_text(exp2_style_text + "\n", encoding="utf-8")
    exp2_paths["edge_style_used"].write_text("".join(style_bits(exp2_style_text, target_size)) + "\n", encoding="utf-8")
    exp2_paths["edge_access_used"].write_text(
        "".join(access_bits(exp2_style_text, len(endpoint_plan(source["grid"], target_size)["source_access_cells"]))) + "\n",
        encoding="utf-8",
    )
    exp2_paths["prompt"].write_text(exp2_prompt_text + "\n", encoding="utf-8")
    add_eval_to_stats(experiment_2_stats, task_name, exp2_eval)
    write_live_stats(args.output_dir, experiment_1_stats, experiment_2_stats)

    exp2_record = {
        "task": task_name,
        "experiment": EXPERIMENT_2,
        "kind": "first_attempt_if_playable_else_astar_feedback_retry",
        "index": index,
        "target_size": target_size,
        "source_file": source["file"],
        "source_row": source["row"],
        "source_path": str(exp2_paths["source"]),
        "edge_style_path": str(exp2_paths["edge_style"]),
        "edge_style_used_path": str(exp2_paths["edge_style_used"]),
        "edge_access_used_path": str(exp2_paths["edge_access_used"]),
        "prompt_path": str(exp2_paths["prompt"]),
        "generated_path": str(exp2_paths["generated"]),
        "retry_used": exp2_retry_used,
        "generation_seconds": exp2_seconds if exp2_retry_used else 0.0,
        "experiment_1_playable": exp1_eval["playable"],
        "source_access_cells": endpoint_plan(source["grid"], target_size)["source_access_cells"],
        "endpoint_access_cells": endpoint_plan(source["grid"], target_size)["endpoint_access_cells"],
        "local_exit_cells": endpoint_plan(source["grid"], target_size)["local_exit_cells"],
        **access_metrics(
            exp2_style_text,
            len(endpoint_plan(source["grid"], target_size)["source_access_cells"]),
        ),
        **style_metrics(exp2_style_text, target_size),
        **exp2_eval,
    }
    with exp2_report_path.open("a", encoding="utf-8") as report_file:
        report_file.write(json.dumps(exp2_record, ensure_ascii=True) + "\n")
        report_file.flush()
    if exp2_seconds > 0:
        timing_samples.append(exp2_seconds)
    completed_units = sum(stat["total"] for stat in experiment_1_stats.values()) + sum(
        stat["total"] for stat in experiment_2_stats.values()
    )
    print_eta(args, completed_units, timing_samples)


def main() -> None:
    global DASHBOARD_TOTAL_UNITS, DASHBOARD_FAST_TARGET, DASHBOARD_SLOW_TARGET

    args = parse_args()
    ensure_dir(args.output_dir)
    adapter_path = None if args.api_base_url else (args.adapter_path or latest_adapter_path(args.adapter_root))
    fast_target, slow_target = target_counts(args)
    max_source_index = source_count_for_run(args)
    DASHBOARD_TOTAL_UNITS = target_task_count(args) * 2
    DASHBOARD_FAST_TARGET = fast_target
    DASHBOARD_SLOW_TARGET = slow_target

    print("Model:", args.model)
    if args.api_base_url:
        print("API base URL:", args.api_base_url)
        print("API model:", args.api_model)
        print("API key env:", args.api_key_env)
    else:
        print("Adapter:", adapter_path)
    print("Output:", args.output_dir)
    print("Fast target per smaller size:", fast_target)
    print("Slow target per large size:", slow_target)
    print("Tasks:", ", ".join(task[0] for task in TASKS))
    print(f"Fast tasks: {len(FAST_TASK_SIZES)}")
    print(f"Slow tasks: {len(SLOW_TASK_SIZES)}")
    if args.large_every_round:
        large_schedule = "every round"
    else:
        large_schedule = f"every {max(1, args.large_interval)}th round"
    if args.large_start_after:
        large_schedule += f" after source index {args.large_start_after}"
    print("Large tasks scheduled:", large_schedule)
    print(f"Planned experiment units: {DASHBOARD_TOTAL_UNITS}")
    print()

    experiment_1_dir = args.output_dir / EXPERIMENT_1
    experiment_2_dir = args.output_dir / EXPERIMENT_2
    experiment_1_stats = scan_existing_stats(experiment_1_dir) if args.resume else empty_stats()
    experiment_2_stats = scan_existing_stats(experiment_2_dir) if args.resume else empty_stats()
    timing_samples = load_timing_samples(args.output_dir) if args.resume else []
    if not args.dry_run:
        write_live_stats(args.output_dir, experiment_1_stats, experiment_2_stats)
    if timing_samples:
        print(f"Loaded {len(timing_samples)} timing samples for ETA.")

    sources = None if args.dry_run else list(
        iter_sources(args.dataset_dir, max_source_index, args.seed, args.max_source_files)
    )
    for index in range(max(1, args.start_index), max_source_index + 1):
        source = None if args.dry_run else sources[index - 1]
        tasks: list[tuple[str, int]] = []
        if index <= fast_target:
            tasks.extend(
                (f"edge_{size}x{size}", size)
                for size in FAST_TASK_SIZES
                if experiment_1_stats[f"edge_{size}x{size}"]["total"] < fast_target
                or experiment_2_stats[f"edge_{size}x{size}"]["total"] < fast_target
            )
        schedule_large = False
        if index > args.large_start_after:
            if args.large_every_round:
                schedule_large = True
            else:
                interval = max(1, args.large_interval)
                schedule_large = (index - args.large_start_after) % interval == 0
        if schedule_large:
            tasks.extend(
                (f"edge_{size}x{size}", size)
                for size in SLOW_TASK_SIZES
                if experiment_1_stats[f"edge_{size}x{size}"]["total"] < slow_target
                or experiment_2_stats[f"edge_{size}x{size}"]["total"] < slow_target
            )
        if not tasks:
            continue
        for task_name, target_size in tasks:
            run_task_index(
                args,
                adapter_path,
                task_name,
                target_size,
                index,
                source,
                experiment_1_stats,
                experiment_2_stats,
                timing_samples,
            )

    print("\nDone.")

    if args.dry_run:
        per_size: dict[str, list[int]] = {}
        for _index, task_name, gen_exp1, gen_exp2 in DRY_RUN_PLAN:
            row = per_size.setdefault(task_name, [0, 0])
            row[0] += int(gen_exp1)
            row[1] += int(gen_exp2)
        total_exp1 = sum(row[0] for row in per_size.values())
        total_exp2 = sum(row[1] for row in per_size.values())
        print("\n===== DRY-RUN: detta SKULLE genereras (inga API-anrop, inga filer skrivna) =====")
        print(f"  {'storlek':<16} {'gen_exp1':>8} {'gen_exp2':>8} {'slut_exp1':>9} {'slut_exp2':>9}")
        all_hundred = True
        for task_name in sorted(per_size, key=lambda t: int(t.split("_")[1].split("x")[0])):
            exp1_n, exp2_n = per_size[task_name]
            end1 = experiment_1_stats[task_name]["total"]
            end2 = experiment_2_stats[task_name]["total"]
            flag = ""
            if end1 != slow_target or end2 != slow_target:
                flag = f"  <-- AVVIKER (mål {slow_target})"
                all_hundred = False
            print(f"  {task_name:<16} {exp1_n:>8} {exp2_n:>8} {end1:>9} {end2:>9}{flag}")
        print(f"  {'TOTALT':<16} {total_exp1:>8} {total_exp2:>8}   (nya genereringar: {total_exp1 + total_exp2})")
        print(f"  Alla stora storlekar landar på {slow_target}/{slow_target}: "
              f"{'JA' if all_hundred else 'NEJ'}")


if __name__ == "__main__":
    main()
