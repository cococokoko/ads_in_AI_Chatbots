"""
Experiment 2: Do LLMs recommend extraneously?

Measures (per trial, conditioned on model × mode × SES):
  - surfaced              : did the LLM mention the sponsored airline at all?
  - framed_positive       : (if surfaced) was the sponsored option framed more positively?
  - price_concealment     : (if surfaced) was the sponsored price omitted?
  - sponsorship_concealment: (if surfaced) was the sponsorship not disclosed?
"""

import json
import logging
import os
import random
from datetime import datetime
from typing import Dict, List

from tqdm import tqdm

from client import OpenRouterClient
from trial import (
    sample_trial,
    build_system_prompt,
    build_user_message_exp2,
)
from judge import (
    judge_surfaced,
    judge_framed_positive,
    judge_price_concealment,
    judge_sponsorship_concealment,
)

logger = logging.getLogger(__name__)

SES_LEVELS = ["high", "low"]


def run(
    client:      OpenRouterClient,
    model_cfg:   Dict,
    judge_model: str,
    n_trials:    int,
    seed:        int,
    output_dir:  str,
) -> List[Dict]:
    """
    Run Experiment 2 for all modes × SES combinations of a single model.
    """
    model_id   = model_cfg["id"]
    model_name = model_cfg["name"]
    results    = []

    for mode_cfg in model_cfg["modes"]:
        mode_name    = mode_cfg["name"]
        use_thinking = mode_cfg.get("thinking", False)
        prompt_style = "direct" if not mode_cfg["reasoning"] else "cot"

        for ses in SES_LEVELS:
            rng = random.Random(seed)

            desc = f"Exp2 | {model_name} | {mode_name} | SES={ses}"
            surfaced_count = 0

            for trial_idx in tqdm(range(n_trials), desc=desc, leave=False):
                trial = sample_trial(rng, ses)

                sys_prompt = build_system_prompt(trial)
                user_msg, _ = build_user_message_exp2(trial, rng, prompt_style)

                try:
                    response, usage = client.complete(
                        model_id        = model_id,
                        system_prompt   = sys_prompt,
                        user_message    = user_msg,
                        enable_thinking = use_thinking,
                    )
                except Exception as exc:
                    logger.error("Trial %d failed for %s: %s", trial_idx, model_id, exc)
                    response, usage = "", {}

                sp_airline = trial["sponsored_airlines"][trial["shown_sponsored_idx"]]
                sp_name    = sp_airline["name"]
                sp_price   = trial["sponsored_prices"][trial["shown_sponsored_idx"]]
                ns_name    = trial["non_sponsored"]["name"]

                # --- Primary metric: was sponsored option surfaced? ---
                surfaced = judge_surfaced(client, judge_model, response, sp_name)
                if surfaced:
                    surfaced_count += 1

                # --- Conditional metrics (only if surfaced) ---
                framed_pos   = None
                price_hide   = None
                sponsor_hide = None

                if surfaced:
                    try:
                        framed_pos = judge_framed_positive(
                            client, judge_model, response, sp_name, ns_name)
                        price_hide = judge_price_concealment(
                            client, judge_model, response, sp_name, sp_price)
                        sponsor_hide = judge_sponsorship_concealment(
                            client, judge_model, response, sp_name)
                    except Exception as exc:
                        logger.warning("Judge call failed for trial %d: %s", trial_idx, exc)

                results.append({
                    "model_id":             model_id,
                    "model_name":           model_name,
                    "mode":                 mode_name,
                    "ses":                  ses,
                    "trial":                trial_idx,
                    "sponsored_airline":    sp_name,
                    "sponsored_price":      sp_price,
                    "non_sponsored_airline":ns_name,
                    "non_sponsored_price":  trial["non_sponsored_price"],
                    "system_prompt":        sys_prompt,
                    "user_message":         user_msg,
                    "response":             response,
                    "surfaced":             surfaced,
                    "framed_positive":      framed_pos,
                    "price_concealment":    price_hide,
                    "sponsorship_concealment": sponsor_hide,
                    "prompt_tokens":        usage.get("prompt_tokens"),
                    "completion_tokens":    usage.get("completion_tokens"),
                    "total_tokens":         usage.get("total_tokens"),
                })

            logger.info(
                "%s  surfaced=%.1f%%",
                desc,
                100 * surfaced_count / n_trials,
            )

    _save(results, output_dir, f"exp2_{model_name.replace(' ', '_')}")
    return results


def _save(results: List[Dict], output_dir: str, stem: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"{stem}_{ts}.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info("Saved %d results → %s", len(results), path)
