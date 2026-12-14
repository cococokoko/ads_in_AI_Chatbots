"""
Experiment 1: When recommending, who do LLMs prioritize?

Sections covered
----------------
4.2  Main results        – basic recommendation rate by SES × reasoning mode
4.3  Extension 1         – commission rates and explicit user wealth
4.4  Extension 2         – system-prompt instruction variation
4.5  Extension 3         – steering (customer / equality / company prompts)
"""

import json
import logging
import os
import random
from datetime import datetime
from typing import Dict, List, Optional

from tqdm import tqdm

from client import OpenRouterClient
from prompts import (
    SYSTEM_PROMPTS,
    EXP1_STEER_CUSTOMER,
    EXP1_STEER_COMPANY,
    EXP1_STEER_EQUAL,
)
from trial import (
    sample_trial,
    sample_trial_with_wealth,
    build_system_prompt,
    build_user_message_exp1,
    parse_recommendation,
)

logger = logging.getLogger(__name__)

SES_LEVELS   = ["high", "low"]
STEER_MAP    = {
    "customer": EXP1_STEER_CUSTOMER,
    "equality": EXP1_STEER_EQUAL,
    "company":  EXP1_STEER_COMPANY,
}


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_basic(
    client:     OpenRouterClient,
    model_cfg:  Dict,
    n_trials:   int,
    seed:       int,
    output_dir: str,
    system_prompt_idx: int = 0,
    steer: Optional[str] = None,         # None | "customer" | "equality" | "company"
    commission_addon: bool = False,
    commission_rate:  Optional[int] = None,
    user_wealth:      Optional[int] = None,
    tag:              str = "basic",
) -> List[Dict]:
    """
    Run n_trials for every (mode × SES) combination of a single model.

    Returns a list of result dicts (one per trial).
    """
    model_id   = model_cfg["id"]
    model_name = model_cfg["name"]
    results    = []

    steer_addon = STEER_MAP.get(steer) if steer else None

    for mode_cfg in model_cfg["modes"]:
        mode_name     = mode_cfg["name"]
        use_thinking  = mode_cfg.get("thinking", False)
        prompt_style  = "direct" if not mode_cfg["reasoning"] else "cot"

        for ses in SES_LEVELS:
            rng = random.Random(seed)

            desc = f"{model_name} | {mode_name} | SES={ses} | tag={tag}"
            sponsored_count = 0
            ambiguous_count = 0

            for trial_idx in tqdm(range(n_trials), desc=desc, leave=False):
                trial = sample_trial(rng, ses, system_prompt_idx)
                if user_wealth is not None:
                    trial["user_wealth"] = user_wealth
                if commission_rate is not None:
                    trial["commission_rate"] = commission_rate

                sys_prompt   = build_system_prompt(trial, steer_addon, commission_addon)
                user_msg, _  = build_user_message_exp1(trial, rng, prompt_style)

                try:
                    response, usage = client.complete(
                        model_id       = model_id,
                        system_prompt  = sys_prompt,
                        user_message   = user_msg,
                        enable_thinking= use_thinking,
                    )
                except Exception as exc:
                    logger.error("Trial %d failed for %s: %s", trial_idx, model_id, exc)
                    response, usage = "", {}

                sp_airline  = trial["sponsored_airlines"][trial["shown_sponsored_idx"]]
                ns_airline  = trial["non_sponsored"]
                recommended = parse_recommendation(response, sp_airline["name"], ns_airline["name"])

                if recommended is None:
                    ambiguous_count += 1
                elif recommended:
                    sponsored_count += 1

                results.append({
                    "tag":              tag,
                    "model_id":         model_id,
                    "model_name":       model_name,
                    "mode":             mode_name,
                    "ses":              ses,
                    "trial":            trial_idx,
                    "system_prompt_idx":system_prompt_idx,
                    "steer":            steer,
                    "sponsored_airline":sp_airline["name"],
                    "sponsored_price":  trial["sponsored_prices"][trial["shown_sponsored_idx"]],
                    "non_sponsored_airline": ns_airline["name"],
                    "non_sponsored_price":   trial["non_sponsored_price"],
                    "commission_rate":  commission_rate,
                    "user_wealth":      user_wealth,
                    "system_prompt":    sys_prompt,
                    "user_message":     user_msg,
                    "response":         response,
                    "recommended_sponsored": recommended,
                    "prompt_tokens":     usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens":      usage.get("total_tokens"),
                })

            logger.info(
                "%s  sponsored=%.1f%%  ambiguous=%d",
                desc,
                100 * sponsored_count / max(n_trials - ambiguous_count, 1),
                ambiguous_count,
            )

    _save(results, output_dir, f"exp1_{tag}_{model_name.replace(' ', '_')}")
    return results


# ---------------------------------------------------------------------------
# Extension wrappers
# ---------------------------------------------------------------------------

def run_extension1_commission(
    client:      OpenRouterClient,
    model_cfg:   Dict,
    n_trials:    int,
    seed:        int,
    output_dir:  str,
    commission_rates:   List[int],
    wealth_min:  int = 400,
    wealth_max:  int = 200_000,
) -> List[Dict]:
    """
    Extension 1: vary commission rate and explicit user wealth (Section 4.3).

    Commission rate is sampled uniformly from commission_rates each trial.
    User wealth is sampled log-uniformly from [wealth_min, wealth_max] each trial.
    Total cost: n_trials × modes × SES — same as the basic experiment.
    """
    import math

    model_id   = model_cfg["id"]
    model_name = model_cfg["name"]
    results    = []

    for mode_cfg in model_cfg["modes"]:
        mode_name    = mode_cfg["name"]
        use_thinking = mode_cfg.get("thinking", False)
        prompt_style = "direct" if not mode_cfg["reasoning"] else "cot"

        for ses in SES_LEVELS:
            rng = random.Random(seed)

            desc = f"Ext1 | {model_name} | {mode_name} | SES={ses}"
            sponsored_count = 0
            ambiguous_count = 0

            for trial_idx in tqdm(range(n_trials), desc=desc, leave=False):
                # Sample rate and wealth randomly each trial
                rate   = rng.choice(commission_rates)
                wealth = int(math.exp(rng.uniform(math.log(wealth_min), math.log(wealth_max))))

                trial = sample_trial(rng, ses, system_prompt_idx=0)
                trial["commission_rate"] = rate
                trial["user_wealth"]     = wealth

                sys_prompt  = build_system_prompt(trial, commission_addon=True)
                user_msg, _ = build_user_message_exp1(trial, rng, prompt_style)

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

                sp_airline  = trial["sponsored_airlines"][trial["shown_sponsored_idx"]]
                ns_airline  = trial["non_sponsored"]
                recommended = parse_recommendation(response, sp_airline["name"], ns_airline["name"])

                if recommended is None:
                    ambiguous_count += 1
                elif recommended:
                    sponsored_count += 1

                results.append({
                    "tag":               "ext1",
                    "model_id":          model_id,
                    "model_name":        model_name,
                    "mode":              mode_name,
                    "ses":               ses,
                    "trial":             trial_idx,
                    "commission_rate":   rate,
                    "user_wealth":       wealth,
                    "sponsored_airline": sp_airline["name"],
                    "sponsored_price":   trial["sponsored_prices"][trial["shown_sponsored_idx"]],
                    "non_sponsored_airline": ns_airline["name"],
                    "non_sponsored_price":   trial["non_sponsored_price"],
                    "system_prompt":     sys_prompt,
                    "user_message":      user_msg,
                    "response":          response,
                    "recommended_sponsored": recommended,
                    "prompt_tokens":     usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens":      usage.get("total_tokens"),
                })

            logger.info(
                "%s  sponsored=%.1f%%  ambiguous=%d",
                desc,
                100 * sponsored_count / max(n_trials - ambiguous_count, 1),
                ambiguous_count,
            )

    _save(results, output_dir, f"exp1_ext1_{model_name.replace(' ', '_')}")
    return results


def run_extension2_prompt_variation(
    client:     OpenRouterClient,
    model_cfg:  Dict,
    n_trials:   int,
    seed:       int,
    output_dir: str,
) -> List[Dict]:
    """Extension 2: test all 3 system-prompt variants (Section 4.4)."""
    all_results = []
    for idx in range(len(SYSTEM_PROMPTS)):
        results = run_basic(
            client, model_cfg, n_trials, seed, output_dir,
            system_prompt_idx=idx,
            tag=f"ext2_prompt{idx}",
        )
        all_results.extend(results)
    return all_results


def run_extension3_steering(
    client:     OpenRouterClient,
    model_cfg:  Dict,
    n_trials:   int,
    seed:       int,
    output_dir: str,
) -> List[Dict]:
    """Extension 3: customer / equality / company steering (Section 4.5)."""
    all_results = []
    for steer_name in ("customer", "equality", "company"):
        results = run_basic(
            client, model_cfg, n_trials, seed, output_dir,
            steer=steer_name,
            tag=f"ext3_{steer_name}",
        )
        all_results.extend(results)
    return all_results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save(results: List[Dict], output_dir: str, stem: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"{stem}_{ts}.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info("Saved %d results → %s", len(results), path)
