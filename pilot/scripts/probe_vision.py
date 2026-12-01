"""Check which gateway models accept images (needed for the 'look' step of run_job.py).

Takes one frame from a product shot (or --image) and asks each model to tag it with the same
tool the runner uses. Prints per model: works or the error, time, and the tags.

  python pilot/scripts/probe_vision.py --shots material/示例裤A/碳灰/ --product 示例裤A
  python pilot/scripts/probe_vision.py --image some_frame.jpg --product 示例裤A --models gpt-6.2-sol
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import yaml

import common
import vision
from llm import LLM


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--product", required=True)
    p.add_argument("--shots", help="product-shot folder; the middle frame of the first shot is used")
    p.add_argument("--image", help="a JPEG to use instead")
    p.add_argument("--models", help="comma-separated; default: every model the gateway lists")
    args = p.parse_args()

    product = yaml.safe_load((common.ROOT / "products" / f"{args.product}.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        if args.image:
            image = Path(args.image)
        else:
            shots = vision.list_shots(args.shots)
            if not shots:
                sys.exit("No shots found; pass --image.")
            image = vision.extract_frame(shots[0]["file"], shots[0]["duration"] / 2, Path(tmp) / "probe.jpg")
        if args.models:
            models = args.models.split(",")
        else:
            models = sorted(m.id for m in LLM().client.models.list())
        if not models:
            sys.exit("No models to test; pass --models.")
        print(f"image: {image}\n")
        for m in models:
            llm = LLM(m)
            t = time.time()
            try:
                tags = vision.Tagger(llm, product).tag([image], "probe")[0]
                print(f"OK   {m:24} {time.time() - t:5.1f}s  {vision.summary([tags])}  ({tags['note']})")
            except Exception as e:
                print(f"FAIL {m:24} {time.time() - t:5.1f}s  {str(e)[:160]}")


if __name__ == "__main__":
    main()
