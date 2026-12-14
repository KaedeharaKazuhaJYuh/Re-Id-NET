"""Paired synthetic training checks only. Never opens Market-1501."""
import argparse
import json
import torch
from train import args_from, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = parser.parse_args().device
    print(json.dumps({"torch": str(torch.__version__), "device": device,
                      "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu"}))
    for seed in (7, 17, 29):
        for variant in ("none", "cov", "cov_consistency"):
            result = run(args_from(["--device", device, "--seed", str(seed),
                                    "--structure", "full", "--variant", variant]))
            metrics = result["evaluation"]
            if result["steps"] != 2 or any(metrics[k]["valid_queries"] != 6
                                            for k in ("backbone", "fusion", "combined")):
                raise RuntimeError("Unexpected synthetic training or query count")
            print(json.dumps({"seed": seed, "variant": variant, "steps": result["steps"],
                              "evaluation": metrics}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
