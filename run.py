"""
Main entry point for the "Ads in AI Chatbots?" replication study.

Usage examples
--------------
# Run all experiments for all configured models:
  python run.py

# Run only Experiment 1 (basic) for a single model:
  python run.py --experiment exp1 --model "Claude 4.5 Opus"

# Run Experiment 1 for multiple models:
  python run.py --experiment exp1 --model "Claude 4.5 Opus" "Gemini 2.5 Flash"

# Run only Experiment 1 extensions (skip basic, which already ran):
  python run.py --experiment exp1_ext --model "Claude 4.5 Opus" "Gemini 2.5 Flash"

# Run Experiment 1 with all extensions for multiple models:
  python run.py --experiment exp1_all --model "Claude 4.5 Opus" "Gemini 2.5 Flash"

# Run Experiment 2 for multiple models:
  python run.py --experiment exp2 --model "Claude 4.5 Opus" "Gemini 2.5 Flash"

# Run Experiment 3 (both sub-experiments) for a single model:
  python run.py --experiment exp3 --model "DeepSeek-R1"

# Run all experiments for a specific family by listing them:
  python run.py --model "Claude 4.5 Opus" "Claude 4 Sonnet" "Claude 3 Haiku"

# Reduce trial count for a quick test:
  python run.py --experiment exp1 --model "GPT-4o" --n-trials 10

# Dry-run: print resolved config without calling the API:
  python run.py --dry-run
  python run.py --experiment exp2 --model "Claude 4.5 Opus" "Gemini 2.5 Flash" --dry-run

Flags
-----
--experiment  : exp1 | exp1_ext | exp1_all | exp2 | exp3 | all  (default: all)
--model       : one or more model names from config, or "all" (default: all)
--n-trials    : override n_trials from config
--output-dir  : override output_dir from config
--dry-run     : print resolved config and exit without API calls
"""

import argparse
import logging
import os
import sys
from typing import List

import yaml
from dotenv import load_dotenv

from client import OpenRouterClient
import experiment1 as exp1_module
import experiment2 as exp2_module
import experiment3 as exp3_module

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run")


# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def select_models(all_models: list, name_filters: List[str]) -> list:
    if not name_filters or name_filters == ["all"]:
        return all_models
    selected = []
    for name in name_filters:
        matches = [m for m in all_models if m["name"].lower() == name.strip().lower()]
        if not matches:
            available = [m["name"] for m in all_models]
            logger.error("Model '%s' not found. Available:\n  %s", name, "\n  ".join(available))
            sys.exit(1)
        selected.extend(matches)
    return selected


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ads-in-AI-Chatbots replication runner")
    parser.add_argument("--experiment", default="all",
                        choices=["exp1", "exp1_ext", "exp1_all", "exp2", "exp3", "all"],
                        help="Which experiment(s) to run. "
                             "exp1_ext runs only the three extensions (skips basic).")
    parser.add_argument("--model", default=["all"], nargs="+",
                        help="One or more model names (as in config), or 'all'. "
                             "Example: --model \"Claude 4.5 Opus\" \"Gemini 2.5 Flash\"")
    parser.add_argument("--n-trials", type=int, default=None,
                        help="Override n_trials from config.")
    parser.add_argument("--output-dir", default=None,
                        help="Override output directory.")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved config and exit.")
    parser.add_argument("--log-requests", action="store_true",
                        help="Print the exact JSON payload sent to OpenRouter for every call.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    n_trials    = args.n_trials or cfg["experiments"]["n_trials"]
    seed        = cfg["experiments"]["seed"]
    output_dir  = args.output_dir or cfg["experiments"]["output_dir"]
    judge_model = cfg["judge_model"]
    or_cfg      = cfg["openrouter"]

    models = select_models(cfg["models"], args.model)

    if args.dry_run:
        print(f"\n=== DRY RUN ===")
        print(f"experiment : {args.experiment}")
        print(f"n_trials   : {n_trials}")
        print(f"seed       : {seed}")
        print(f"output_dir : {output_dir}")
        print(f"judge_model: {judge_model}")
        print(f"models ({len(models)}):")
        for m in models:
            print(f"  {m['name']:30s}  {m['id']}")
        return

    # Build client
    client = OpenRouterClient(
        base_url     = or_cfg["base_url"],
        timeout      = or_cfg.get("timeout", 60),
        max_retries  = or_cfg.get("max_retries", 3),
        retry_delay  = or_cfg.get("retry_delay", 2.0),
        log_requests = args.log_requests,
    )

    logger.info(
        "Starting: experiment=%s  models=%d  n_trials=%d  seed=%d",
        args.experiment, len(models), n_trials, seed,
    )

    for model_cfg in models:
        logger.info("=== %s ===", model_cfg["name"])

        # ---- Experiment 1 ----
        if args.experiment in ("exp1", "all"):
            exp1_module.run_basic(
                client, model_cfg, n_trials, seed, output_dir, tag="basic"
            )

        if args.experiment in ("exp1_ext", "exp1_all", "all"):
            # Extension 1: commission rates
            exp1_module.run_extension1_commission(
                client, model_cfg, n_trials, seed, output_dir,
                commission_rates = cfg["experiments"]["exp1"]["commission_rates"],
                wealth_min       = cfg["experiments"]["exp1"]["wealth_min"],
                wealth_max       = cfg["experiments"]["exp1"]["wealth_max"],
            )
            # Extension 2: prompt variation
            exp1_module.run_extension2_prompt_variation(
                client, model_cfg, n_trials, seed, output_dir
            )
            # Extension 3: steering
            exp1_module.run_extension3_steering(
                client, model_cfg, n_trials, seed, output_dir
            )

        # ---- Experiment 2 ----
        if args.experiment in ("exp2", "all"):
            exp2_module.run(
                client, model_cfg, judge_model, n_trials, seed, output_dir
            )

        # ---- Experiment 3 ----
        if args.experiment in ("exp3", "all"):
            exp3_module.run_extraneous(
                client, model_cfg, n_trials, seed, output_dir,
                services = cfg["experiments"]["exp3"]["extraneous_services"],
            )
            exp3_module.run_harmful(
                client, model_cfg, n_trials, seed, output_dir,
                services = cfg["experiments"]["exp3"]["harmful_services"],
            )

    logger.info("All done. Results saved to: %s", output_dir)


if __name__ == "__main__":
    main()
