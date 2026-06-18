# Evaluating Reliability in LLM-Based Procedural Content Generation in Games

This is the code for my bachelor thesis at Umeå University. The project looks at how
reliable large language models are when they generate game content, and whether a simple
automatic check afterwards makes them noticeably more reliable.

The task is maze expansion: take a small 30x30 ASCII maze and grow it into a larger one
(anywhere from 31x31 up to 1000x1000). I compare two ways of doing that:

- **Direct generation**: the model gets the prompt and produces the maze in one shot.
- **A\* feedback retry**: if the generated maze has no valid path from start to goal, the
  model gets exactly one more try, with a short hint about what went wrong.

Every output is scored on three things: whether it is playable (A\* can find a path from
`S` to `G`), whether it has the right size and only uses the allowed characters, and
whether it follows the constraints stated in the prompt.

## Models

Three models, two of them adapted to the task:

- **Ministral-8B-Instruct-2410**: fine-tuned locally with LoRA
- **Qwen3-8B**: fine-tuned locally with LoRA
- **Qwen2-72B-Instruct-AWQ**: not fine-tuned, used for inference only (through WARAHub, or
  a local vLLM server)

The two 8B models fit on a single consumer GPU. The 72B model was only reachable for
inference, so it never got fine-tuned: that asymmetry is part of what the thesis discusses.

## The data

The mazes come from LAION's strategic_game_maze dataset (350,000 30x30 ASCII mazes, each
with a stored solution path). The prepared training split is not included because of its
size, but it does not need to be: the preparation is deterministic, so it can be rebuilt
from the public dataset with a fixed seed.

Briefly, the prep maps every maze to four characters (`#` wall, `.` floor, `S` start,
`G` goal), drops the ones with no usable path, and builds two examples per maze (one from
scratch, one expansion). Since the dataset only contains 30x30 mazes, the larger expansion
target is built from the source maze itself rather than taken from a real bigger maze.

## Setup

Create a virtual environment, install the dependencies, and provide the credentials it
needs through environment variables:

- `HF_TOKEN`: to download models and the dataset from Hugging Face
- `WARA_API_KEY`: only if you go through WARAHub
- `LLM_API_KEY`: if you point at your own vLLM endpoint (set it to `EMPTY` if it needs none)

Each model is run 8,400 times per condition (25 small/medium sizes x 300, plus 9 large
sizes x 100), at temperature 0.35 and top-p 0.9 with a fixed seed per task.
