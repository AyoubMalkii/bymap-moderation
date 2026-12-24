"""Train the model used by the API.

    python scripts/train.py          # train split only (same model as the evaluation)
    python scripts/train.py --all    # all 240 texts, for serving after evaluation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moderation import model as model_lib  # noqa: E402
from moderation.data import SEED, load_dataset, split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="train on the whole dataset")
    args = parser.parse_args()
    df = load_dataset()
    data = df if args.all else split(df)[0]
    cfg_path = ROOT / "artifacts" / "config.json"
    alpha = json.loads(cfg_path.read_text())["alpha"] if cfg_path.exists() else 0.1
    pipe = model_lib.build_pipeline(SEED, alpha).fit(data["text"], data["label"])
    model_lib.save(pipe)
    print(f"alpha={alpha}, trained on {len(data)} texts -> {model_lib.DEFAULT_MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
