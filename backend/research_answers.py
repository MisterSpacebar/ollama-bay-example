"""Deterministic, source-grounded answers for narrowly defined research questions.

This is NOT a general NLP parser. Only high-confidence question patterns are
routed here; unrecognized requests continue to the existing research agent.

Answers are rendered directly from allowlisted, already generated historical
CSV artifacts. No inference call, model fitting, input sensor access, causal
attribution, or operational warning claim occurs in this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from pathlib import Path

from backend.research import query_research

# The actual numbers, onsets and uncertainties must ALWAYS come from CSVs.
_HORIZONS = (1, 3, 7)
_RATIOS = (2, 5, 10)
_ALLOWED_POLICY_MODELS = ("do_history", "clim_state")
_NO_LIVE = (
    "Retrospective observed-only research, not a live, calibrated or deployable "
    "warning policy. Cluster-bootstrap intervals hold the chronological "
    "thresholds fixed and exclude threshold-selection variability."
)


@dataclass(frozen=True)
class Intent:
    kind: str
    horizons: tuple[int, ...] = ()
    ratios: tuple[int, ...] = ()
    models: tuple[str, ...] = ()


def _normalise(question: str) -> str:
    return re.sub(r"\s+", " ", question.lower().replace("\u2011", "-").replace("\u2013", "-")).strip()


def _horizons(question: str) -> tuple[int, ...]:
    values = set()
    for match in re.finditer(r"\b([137])\s*(?:-|\s*)\s*days?\b|\b([137])d\b", question):
        values.add(int(match.group(1) or match.group(2)))
    # Allow familiar paired shorthand: "1- and 3-day" and "1- vs 3-day".
    for match in re.finditer(r"\b([137])\s*-\s*(?=(?:and|or|vs)\b)", question):
        values.add(int(match.group(1)))
    return tuple(value for value in _HORIZONS if value in values)


def _ratios(question: str) -> tuple[int, ...]:
    values = {int(m.group(1)) for m in re.finditer(r"\b(2|5|10)\s*(?::|to)\s*1\b", question)}
    return tuple(value for value in _RATIOS if value in values)


def _models(question: str) -> tuple[str, ...]:
    picked = []
    if re.search(r"\b(?:do[\s_-]*history|do[\s_-]*only|oxygen[\s_-]*history)\b", question):
        picked.append("do_history")
    if re.search(r"\b(?:climatology|clim[\s_-]*state|state[\s_-]*baseline)\b", question):
        picked.append("clim_state")
    return tuple(picked) if picked else _ALLOWED_POLICY_MODELS


def _skill_pair(question: str) -> tuple[str, str] | None:
    """Choose an explicitly named reference/alternative with a paired export."""
    named = set()
    if re.search(r"\b(?:do[\s_-]*history|do[\s_-]*only|oxygen[\s_-]*history)\b", question):
        named.add("do_history")
    if re.search(r"\b(?:climatology|clim[\s_-]*state|state[\s_-]*baseline)\b", question):
        named.add("clim_state")
    if re.search(r"\bmarkov\b", question):
        named.add("markov")
    if re.search(r"\benvironmental\b", question):
        named.add("environmental")
    if len(named) != 2:
        return None
    for reference, alternative in (
        ("clim_state", "markov"), ("clim_state", "do_history"),
        ("clim_state", "environmental"), ("markov", "do_history"),
        ("markov", "environmental"),
    ):
        if named == {reference, alternative}:
            return reference, alternative
    return None


def match_intent(question: str) -> Intent | None:
    """Parse only explicitly scoped, familiar metric requests.

    Never auto-route a question with unspecified ratio or horizon, and never
    confuse the descriptive risk-ranked curve with chronological alert policy.
    """
    q = _normalise(question)
    horizons, ratios = _horizons(q), _ratios(q)
    if not q:
        return None
    # The pooled evaluation has no station-specific model summaries. Never
    # answer a "station X" question with pooled episode-policy statistics.
    if re.search(r"\b(?:station|node|site)\s+(?:[a-z0-9_-]+|named|id)\b", q):
        return None
    if "markov" in q and re.search(
            r"\b(?:bootstrap|uncertainty|block[\s-]*schemes?|schemes?)\b", q):
        return Intent("markov_uncertainty")
    # Chronological cost-sensitive policies were never evaluated at 7 days.
    # If such a policy is explicitly requested, fail closed instead of asking
    # Ollama to infer a nonexistent policy score from a different artifact.
    if (7 in horizons and ratios and re.search(r"\b(?:polic(?:y|ies)|warning)\b", q)
            and not re.search(r"\b(?:brier|auc|probability|threshold)\b", q)):
        return Intent("episode_policy", horizons, ratios, _models(q))
    if (horizons and ratios
            and re.search(r"\b(?:detection|detect(?:ed|ion)?|burden|alerts?|onsets?|"
                          r"lead[\s-]*time|clusters?|perform(?:ance)?)\b", q)
            and not re.search(r"\b(?:risk[\s-]*ranked|curve|theoretical|brier|auc|"
                              r"cost[\s-]*per|cost[\s-]*saved|calibration|"
                              r"probability|threshold)\b", q)):
        return Intent("episode_policy", horizons, ratios, _models(q))
    if (horizons and len(horizons) == 1 and not ratios
            and re.search(r"\b(?:brier|forecast[\s-]*skill|climatology|"
                          r"comparison|benchmark|markov)\b", q)
            and re.search(r"\b(?:brier|skill|climatology|compare|comparison|benchmark)\b", q)):
        pair = _skill_pair(q)
        if pair is not None:
            return Intent("forecast_skill", horizons, models=pair)
    return None


def _num(row: dict, key: str, lo: float | None = None,
         hi: float | None = None) -> float:
    value = row.get(key)
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing/invalid {key} in validated research export")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Non-numeric research field: {key}") from exc
    if not math.isfinite(number) or (lo is not None and number < lo) or (
            hi is not None and number > hi):
        raise ValueError(f"Out-of-range or non-finite research field: {key}")
    return number


def _source(result: dict) -> dict:
    return {
        "artifact": result["artifact"],
        "relative_path": result["relative_path"],
        "file_sha256": result["file_sha256"],
        "filters": result["filters"],
        "n_matching": result["n_matching"],
    }


def _one(artifact: str, **filters) -> tuple[dict, dict]:
    result = query_research(artifact, limit=2, **filters)
    if result["n_matching"] != 1 or result["n_returned"] != 1:
        raise ValueError(f"Expected exactly one {artifact} row for {filters}; "
                         f"found {result['n_matching']}")
    return result["rows"][0], _source(result)


def _note(sources: list[dict]) -> str:
    chunks = []
    seen = set()
    for source in sources:
        key = (source["artifact"], source["file_sha256"])
        if key in seen:
            continue
        seen.add(key)
        chunks.append(f"{source['artifact']} (SHA-256 {source['file_sha256'][:16]}...)")
    return "Source exports: " + "; ".join(chunks) + "."


def _unavailable(intent: Intent, reason: str) -> dict:
    return {
        "mode": "deterministic", "intent": intent.kind, "status": "unavailable",
        "answer": "I could not verify this result from the configured historical "
                  f"research exports: {reason}. Missing or unevaluated results "
                  "must not be interpreted as zero risk. " + _NO_LIVE,
        "facts": [], "sources": [], "grounding": "unavailable",
    }


def _answer(intent: Intent, text: str, facts: list[dict],
            sources: list[dict], status: str = "ok") -> dict:
    return {
        "mode": "deterministic", "intent": intent.kind, "status": status,
        "answer": text + "\n\n" + _note(sources) + "\n" + _NO_LIVE,
        "facts": facts, "sources": sources,
        "grounding": "verified_from_export" if status == "ok" else "partial",
    }


def episode_policy(intent: Intent, root: Path | None = None) -> dict:
    lines, facts, sources, missing = [], [], [], []
    for horizon in intent.horizons:
        for ratio in intent.ratios:
            for model in intent.models:
                filters = dict(horizon_days=horizon, cost_ratio=ratio, model=model, root=root)
                try:
                    row, source = _one("evaluation_episode_summary", **filters)
                    detection = _num(row, "det_credited", 0, 1)
                    alerts = _num(row, "alerts100", 0, 100)
                    cases = _num(row, "n_issue_days", 1)
                    onsets = _num(row, "evaluable_onsets", 0)
                    if not cases.is_integer() or not onsets.is_integer():
                        raise ValueError("Issue-day and onset counts must be integers")
                    record = dict(horizon_days=horizon, cost_ratio=ratio, model=model,
                                  detection_fraction=detection, alert_days_per_100=alerts,
                                  n_issue_days=int(cases), evaluable_onsets=int(onsets))
                    phrase = (f"{horizon}-day {model}, {ratio}:1 missed-event:false-warning cost: "
                              f"{detection*100:.2f}% distinct-onset detection; "
                              f"{alerts:.2f} alert days per 100 policy-evaluable hindcast issue-days "
                              f"({int(cases)} issue-days; {int(onsets)} evaluable onsets).")
                    if row.get("det_credited_lo") is not None and row.get("det_credited_hi") is not None:
                        low = _num(row, "det_credited_lo", 0, 1)
                        high = _num(row, "det_credited_hi", 0, 1)
                        if low > high:
                            raise ValueError("Invalid detection interval ordering")
                        record.update(detection_ci=[low, high])
                        phrase += f" Fixed-policy bootstrap interval: [{low*100:.0f}%, {high*100:.0f}%]."
                    if row.get("clusters100") is not None:
                        clusters = _num(row, "clusters100", 0)
                        record["warning_clusters_per_100"] = clusters
                        phrase += f" {clusters:.2f} warning clusters per 100 policy-evaluable issue-days."
                    if row.get("false_frac") is not None:
                        try:
                            false_frac = _num(row, "false_frac", 0, 1)
                        except ValueError:
                            false_frac = None  # no clusters means the fraction is undefined
                        if false_frac is not None:
                            record["false_cluster_fraction"] = false_frac
                            phrase += f" {false_frac*100:.1f}% of clusters unmatched."
                    if row.get("median_lead") is not None:
                        try:
                            lead = _num(row, "median_lead", 0)
                        except ValueError:
                            lead = None  # lead time can be undefined if none detected
                        if lead is not None:
                            record["median_lead_days"] = lead
                            phrase += f" Median credited lead: {lead:g} days."
                    lines.append(phrase)
                    facts.append(record)
                    sources.append(source)
                except (ValueError, OSError) as exc:
                    missing.append(f"{horizon}-day {model} at {ratio}:1 ({exc})")
    if not facts:
        return _unavailable(intent, "; ".join(missing))
    if missing:
        lines.append("Not verified: " + "; ".join(missing) + ".")
    lines.append("Alert-days and warning-cluster counts are different quantities. "
                 "This is a chronological retrospective policy, NOT the ranked burden curve.")
    return _answer(intent, "\n".join(lines), facts, sources,
                   status="partial" if missing else "ok")


def forecast_skill(intent: Intent, root: Path | None = None) -> dict:
    """Return exact paired Brier skill for two named models, never arbitrary ones."""
    horizon = intent.horizons[0]
    reference, alternative = intent.models
    labels = {"clim_state": "state climatology", "markov": "Markov",
              "do_history": "DO-history", "environmental": "environmental"}
    try:
        scores = query_research("evaluation_brier_scores", horizon_days=horizon, limit=60, root=root)
        comps = query_research("evaluation_brier_comparisons", horizon_days=horizon, limit=60, root=root)
        if scores["truncated"] or comps["truncated"]:
            raise ValueError("Too many rows to verify the paired evaluation")
        by_model = {}
        for row in scores["rows"]:
            name = str(row.get("model"))
            if name in by_model:
                raise ValueError("Duplicate model/horizon in Brier scores")
            by_model[name] = row
        for name in (reference, alternative):
            if name not in by_model:
                raise ValueError(f"Missing requested Brier model {name}")
        first, second = by_model[reference], by_model[alternative]
        ref_brier, alt_brier = _num(first, "brier", 0, 1), _num(second, "brier", 0, 1)
        n, events = _num(first, "n", 1), _num(first, "events", 0)
        if not n.is_integer() or not events.is_integer() or events > n:
            raise ValueError("Invalid Brier sample and event counts")
        if (_num(second, "n", 1) != n or _num(second, "events", 0) != events):
            raise ValueError("Reference and alternative are not scored on identical cases")
        pairs = [r for r in comps["rows"] if r.get("reference") == reference
                 and r.get("model") == alternative]
        if len(pairs) != 1:
            raise ValueError("Missing or duplicated paired comparison for requested models")
        pair = pairs[0]
        difference = _num(pair, "brier_reference_minus_model", -1, 1)
        low, high = _num(pair, "lo", -1, 1), _num(pair, "hi", -1, 1)
        if low > high or not math.isclose(difference, ref_brier - alt_brier, abs_tol=1e-5):
            raise ValueError("Paired Brier comparison disagrees with model scores")
        includes_zero = low <= 0 <= high
        if includes_zero:
            interpretation = (
                "The paired interval includes zero; the point estimate does not "
                "establish a reliable improvement. The simpler reference remains "
                "a conservative benchmark, not a statistically proven superior model.")
        else:
            better = alternative if difference > 0 else reference
            interpretation = (
                f"The paired interval excludes zero and favors {labels[better]} "
                "in this retrospective evaluation; this is not operational calibration.")
        answer = (
            f"{horizon}-day held-out matched Brier scores (lower is better): "
            f"{labels[reference]} {ref_brier:.4f}; "
            f"{labels[alternative]} {alt_brier:.4f}. "
            f"{labels[reference]} minus {labels[alternative]}: {difference:+.4f}, "
            f"station-month bootstrap interval [{low:+.4f}, {high:+.4f}] "
            f"on {int(n)} matched cases ({int(events)} positive forecast windows). "
            + interpretation)
        return _answer(intent, answer, [{
            "horizon_days": horizon, "reference": reference, "model": alternative,
            "reference_brier": ref_brier, "alternative_brier": alt_brier,
            "brier_reference_minus_model": difference, "ci": [low, high],
            "interval_includes_zero": includes_zero, "n_matched": int(n),
            "positive_forecast_windows": int(events),
        }], [_source(scores), _source(comps)])
    except (ValueError, OSError) as exc:
        return _unavailable(intent, str(exc))


def markov_uncertainty(intent: Intent, root: Path | None = None) -> dict:
    try:
        result = query_research("markov_summary", limit=60, root=root)
        if result["truncated"] or not result["rows"]:
            raise ValueError("Markov uncertainty rows absent or truncated")
        metrics = {}
        seen = set()
        for row in result["rows"]:
            metric = str(row["metric"])
            scheme = str(row["block_scheme"])
            if (metric, scheme) in seen:
                raise ValueError("Duplicate Markov metric/block scheme")
            seen.add((metric, scheme))
            point = row.get("point_estimate")
            lo, hi = row.get("ci_lower"), row.get("ci_upper")
            # Unidentifiable intervals are allowed but must not be fabricated.
            if point is not None:
                point = _num(row, "point_estimate")
            if lo is None or hi is None:
                interval = None
            else:
                lower, upper = _num(row, "ci_lower"), _num(row, "ci_upper")
                if lower > upper:
                    raise ValueError("Invalid Markov interval bounds")
                interval = [lower, upper]
            metrics.setdefault(metric, []).append({
                "block_scheme": scheme, "point_estimate": point, "ci": interval,
            })
        lines, facts = [], []
        for metric in sorted(metrics):
            rows = sorted(metrics[metric], key=lambda x: x["block_scheme"])
            point_values = [r["point_estimate"] for r in rows if r["point_estimate"] is not None]
            if point_values and not all(math.isclose(p, point_values[0], abs_tol=1e-8)
                                        for p in point_values):
                raise ValueError(f"Inconsistent Markov point estimates for {metric}")
            lines.append(f"{metric}:")
            for row in rows:
                point = ("unavailable" if row["point_estimate"] is None
                         else f"{row['point_estimate']:.4f}")
                bounds = ("CI unavailable" if row["ci"] is None else
                          f"95% bootstrap interval [{row['ci'][0]:.4f}, {row['ci'][1]:.4f}]")
                lines.append(f"  {row['block_scheme']}: point {point}, {bounds}.")
                facts.append(dict(metric=metric, **row))
        lines.append("These stationary, station-block-resampled Markov estimates "
                     "are exploratory; they do not validate reliable operational "
                     "decision-making or deployed alert policies.")
        return _answer(intent, "\n".join(lines), facts, [_source(result)])
    except (ValueError, OSError, KeyError) as exc:
        return _unavailable(intent, str(exc))


def resolve_question(question: str, root: Path | None = None) -> dict | None:
    """Return a fully grounded answer, or None for open-ended/ambiguous questions.

    A recognized intent with missing/invalid evidence returns unavailable; it
    NEVER falls through to Ollama to invent a substitute number.
    """
    intent = match_intent(question)
    if intent is None:
        return None
    if intent.kind == "episode_policy":
        return episode_policy(intent, root)
    if intent.kind == "forecast_skill":
        return forecast_skill(intent, root)
    if intent.kind == "markov_uncertainty":
        return markov_uncertainty(intent, root)
    return None
