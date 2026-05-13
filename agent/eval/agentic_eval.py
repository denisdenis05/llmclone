"""Agentic evaluation using DeepEval.

Runs the actual smolagents CodeAgent and evaluates three agentic dimensions:

    1. Task Completion  (programmatic) — did the agent set a verdict
                                         (APPROVE / REQUEST_CHANGES / COMMENT)
                                         before exhausting its step budget?
                                         Score: 1.0 yes, 0.0 no.

    2. Task Correctness (LLM judge)    — do the agent's inline comments identify
                                         the same real issues as the ground-truth
                                         review? Judged by Gemma via GEval.

    3. Step Efficiency  (programmatic) — how efficiently did the agent use its
                                         tool-call budget to reach a verdict?
                                         Score decays linearly above the cap.

Usage:
    python -m agent.eval.agentic_eval \\
        --test-data data/processed/test.jsonl \\
        --max-examples 10 \\
        --max-steps 20

Environment:
    API_BASE       = http://192.168.1.54:1234/v1
    MODEL_ID       = code-reviewer-4-bit        (agent model)
    JUDGE_MODEL_ID = gemma-4-e4b-it             (correctness judge)
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator

from deepeval.metrics import BaseMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall

from agent.eval.local_llm import LocalCodeReviewerLLM

# ── env defaults ───────────────────────────────────────────────────────────────

os.environ.setdefault("API_BASE", "http://192.168.1.54:1234/v1")
os.environ.setdefault("MODEL_ID", "code-reviewer-4-bit")
os.environ.setdefault("JUDGE_MODEL_ID", "gemma-4-e4b-it")
os.environ.setdefault("DEEPEVAL_DISABLE_TIMEOUTS", "true")
os.environ.setdefault("OPENAI_API_KEY", "not-needed")

# Task prompt passed to agent.run().
# Written to:
#   1. Use SFT-training language the model knows ("expert code reviewer", same
#      focus areas as sft/data/preprocess.py SYSTEM_PROMPT).
#   2. Give the CodeAgent concrete Python calls to make, not prose instructions.
#   3. Stay short — a long task bloats the context and makes the model write
#      prose instead of code.
_AGENT_TASK = """\
You are an expert code reviewer. Review the diff below for bugs, security \
vulnerabilities, and logic errors. Focus on the same things as always:
- Bugs and logic errors
- Security vulnerabilities
- Performance issues

For every real issue you find, call:
    post_comment(file="<path>", line=<line_number>,
                 severity="critical|high|medium|low",
                 category="bug|security|logic|performance|style",
                 suggestion="explain why it is a problem and how to fix it")

Use semantic_search or get_file if you need more context from the codebase.

After you have posted all comments:
- call request_changes() if there are real problems
- call approve() if the code looks correct

Then call final_answer("done").

Diff:
```diff
{diff}
```
"""

# Checkpoint version — bump when saved format changes.
_CHECKPOINT_VERSION = 4

# Step cap for efficiency scoring: completing within this many tool calls = full score.
_STEP_CAP = 10

# Max chars per field sent to the judge to stay within context window.
_MAX_FIELD_CHARS = 600


# ── metric 1: task completion (programmatic) ───────────────────────────────────

class TaskCompletionMetric(BaseMetric):
    """Did the agent set a verdict before exhausting the step budget?

    Reads ``test_case._verdict`` set by the test-case builder.
    Score: 1.0 if a valid verdict was set, 0.0 otherwise.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.name = "Task Completion"
        self.score = 0.0
        self.reason = ""
        self.success = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        verdict = getattr(test_case, "_verdict", None)
        if verdict in {"APPROVE", "REQUEST_CHANGES", "COMMENT"}:
            self.score = 1.0
            self.reason = f"Agent set verdict: {verdict}."
        else:
            self.score = 0.0
            self.reason = "Agent exhausted step budget without setting a verdict."
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success


# ── metric 3: step efficiency (programmatic) ───────────────────────────────────

class StepEfficiencyMetric(BaseMetric):
    """How efficiently did the agent use its tool-call budget?

    Scoring
    -------
    - No verdict → 0.0
    - 0 tool calls + verdict → 0.3  (approved without any investigation)
    - 1..cap calls + verdict → linear 1.0 → 0.5
    - >cap calls + verdict   → 0.5 * cap / actual
    """

    def __init__(self, threshold: float = 0.5, step_cap: int = _STEP_CAP):
        self.threshold = threshold
        self.step_cap = step_cap
        self.name = "Step Efficiency"
        self.score = 0.0
        self.reason = ""
        self.success = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        verdict = getattr(test_case, "_verdict", None)
        n = len(test_case.tools_called) if test_case.tools_called else 0

        if not verdict:
            self.score = 0.0
            self.reason = f"No verdict after {n} tool call(s) — budget exhausted."
        elif n == 0:
            self.score = 0.3
            self.reason = "Verdict with no tool calls — skipped all investigation."
        elif n <= self.step_cap:
            self.score = round(1.0 - 0.5 * (n - 1) / max(self.step_cap - 1, 1), 4)
            self.reason = f"Verdict in {n} call(s) (within cap of {self.step_cap})."
        else:
            self.score = round(0.5 * self.step_cap / n, 4)
            self.reason = f"Verdict in {n} call(s) — over cap of {self.step_cap}."

        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success


# ── agent runner ───────────────────────────────────────────────────────────────

@dataclass
class AgentTrace:
    tool_calls: list[ToolCall] = field(default_factory=list)
    verdict: str | None = None
    comments: list[dict] = field(default_factory=list)
    comments_text: str = ""   # formatted for the judge


@contextmanager
def _trace_tools(tools: dict) -> Generator[AgentTrace, None, None]:
    """Patch each tool's forward() to record calls; restore on exit."""
    trace = AgentTrace()
    originals: dict = {}

    for name, tool in tools.items():
        originals[name] = tool.forward

        def _wrap(t):
            orig = originals[t.name]
            def wrapper(*args, **kwargs):
                result = orig(*args, **kwargs)
                sig_keys = list(t.inputs.keys())
                params = {
                    sig_keys[i] if i < len(sig_keys) else f"arg{i}": str(v)[:200]
                    for i, v in enumerate(args)
                }
                params.update({k: str(v)[:200] for k, v in kwargs.items()})
                trace.tool_calls.append(ToolCall(
                    name=t.name,
                    description=t.description[:120],
                    input_parameters=params,
                    output=str(result)[:400],
                ))
                return result
            return wrapper

        tool.forward = _wrap(tool)

    try:
        yield trace
    finally:
        for name, tool in tools.items():
            tool.forward = originals[name]


def _format_comments(state) -> str:
    """Format the agent's inline comments for the correctness judge."""
    if not state.comments:
        return "No issues identified."
    lines = []
    for c in state.comments:
        body = c.get("body", "")
        # strip the **[sev/cat]** prefix added by post_comment
        if body.startswith("**["):
            end = body.find("]**")
            if end != -1:
                body = body[end + 3:].strip()
        lines.append(f"{c['path']}:{c['line']} — {body[:300]}")
    return "\n".join(lines)


def run_agent(diff: str, pr_number: int = 1, max_steps: int | None = None) -> AgentTrace:
    """Run the CodeAgent on one diff and return the captured trace."""
    from agentic.agent import build_agent
    from agentic.config import COMMENT_BUDGET, MAX_AGENT_STEPS
    from agentic.review_state import REVIEW_STATE
    from agentic.tools import TOOLS

    n_steps = max_steps if max_steps is not None else MAX_AGENT_STEPS

    REVIEW_STATE.configure(
        client=None,
        repo=os.environ.get("REPO_ID", "eval-repo"),
        pr_number=pr_number,
        commit_id="eval",
        comment_budget=COMMENT_BUDGET,
    )

    task = _AGENT_TASK.format(diff=diff)
    tool_map = {t.name: t for t in TOOLS}
    agent = build_agent()

    with _trace_tools(tool_map) as trace:
        try:
            agent.run(task, max_steps=n_steps)
        except Exception as exc:
            print(f"  [warn] agent raised: {exc}")
            if not REVIEW_STATE.verdict:
                REVIEW_STATE.set_verdict("COMMENT")

    trace.verdict = REVIEW_STATE.verdict
    trace.comments = list(REVIEW_STATE.comments)
    trace.comments_text = _format_comments(REVIEW_STATE)
    return trace


# ── agent-run checkpoint helpers ───────────────────────────────────────────────

def _load_checkpoint(path: Path) -> dict[int, dict]:
    """Load completed agent runs. Deletes the file on version mismatch so the
    next _save_checkpoint starts a clean file instead of appending to stale data."""
    if not path.exists():
        return {}
    records: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("version") != _CHECKPOINT_VERSION:
                print(f"  [checkpoint] stale version in {path.name} — clearing it.")
                path.unlink()   # delete so next save starts fresh
                return {}
            records[rec["idx"]] = rec
    return records


def _save_checkpoint(path: Path, idx: int, trace: AgentTrace) -> None:
    # diff and reference are NOT stored here — they're always re-read from the
    # test data, so storing them would just bloat the checkpoint file.
    record = {
        "version": _CHECKPOINT_VERSION,
        "idx": idx,
        "comments_text": trace.comments_text,
        "verdict": trace.verdict,
        "tool_calls": [tc.model_dump() for tc in trace.tool_calls],
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _trace_from_checkpoint(rec: dict) -> AgentTrace:
    return AgentTrace(
        tool_calls=[ToolCall(**tc) for tc in rec["tool_calls"]],
        verdict=rec["verdict"],
        comments_text=rec["comments_text"],
    )


# ── evaluation-score checkpoint helpers ────────────────────────────────────────

def _load_eval_checkpoint(path: Path) -> dict[int, dict]:
    """Load already-judged scores keyed by test-case index."""
    if not path.exists():
        return {}
    scores: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            scores[rec["idx"]] = rec
    return scores


def _save_eval_checkpoint(path: Path, idx: int, metric_scores: dict[str, float | None]) -> None:
    record = {"idx": idx, "scores": metric_scores}
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ── test-case builder ──────────────────────────────────────────────────────────

def _trunc(s: str, n: int = _MAX_FIELD_CHARS) -> str:
    return s if len(s) <= n else s[:n] + f"\n... [{len(s)} chars total]"


def build_test_cases(
    examples: list[dict],
    max_steps: int | None = None,
    checkpoint_path: Path | None = None,
) -> list[LLMTestCase]:
    completed = _load_checkpoint(checkpoint_path) if checkpoint_path else {}
    if completed:
        print(f"  Resuming: {len(completed)} example(s) already done.")

    test_cases: list[LLMTestCase] = []

    for i, ex in enumerate(examples):
        messages = ex["messages"]
        diff: str = messages[1]["content"]
        reference: str = messages[2]["content"]

        if i in completed:
            print(f"  [{i + 1}/{len(examples)}] loaded from checkpoint")
            trace = _trace_from_checkpoint(completed[i])
        else:
            print(f"  [{i + 1}/{len(examples)}] running agent...", flush=True)
            trace = run_agent(diff, pr_number=i + 1, max_steps=max_steps)
            if checkpoint_path:
                _save_checkpoint(checkpoint_path, i, trace)

        tc = LLMTestCase(
            # input = the diff (what the agent saw)
            input=_trunc(diff),
            # actual_output = the agent's inline comments (what it produced)
            actual_output=_trunc(trace.comments_text),
            # expected_output = ground-truth review for correctness judging
            expected_output=_trunc(reference),
            tools_called=trace.tool_calls,
        )
        tc._verdict = trace.verdict
        test_cases.append(tc)

    return test_cases


# ── metrics ────────────────────────────────────────────────────────────────────

def build_metrics(judge: LocalCodeReviewerLLM) -> list:
    task_completion = TaskCompletionMetric(threshold=0.5)

    task_correctness = GEval(
        name="Task Correctness",
        # Steps mirror the RLHF reward rubric from rlhf/training/grpo.py.
        evaluation_steps=[
            "Check whether the identified issue actually exists in the diff (not hallucinated). "
            "If the comment refers to code not present in the diff, this is a critical failure.",
            "Check whether the comment pinpoints the exact location of the problem "
            "(specific file, line, or code snippet) rather than making a vague reference.",
            "Check whether the comment explains WHY the code is problematic, "
            "not just that it is problematic.",
            "Check whether the comment proposes a concrete, actionable fix rather than "
            "a generic suggestion that could apply to any diff.",
            "Penalise generic observations that add no value specific to this diff "
            "and could have been written without reading the code.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.5,
        model=judge,
        async_mode=False,
    )

    step_efficiency = StepEfficiencyMetric(threshold=0.5)

    return [task_completion, task_correctness, step_efficiency]


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic evaluation with DeepEval")
    parser.add_argument("--test-data", default="data/processed/test.jsonl")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Cap agent steps per example (default: MAX_AGENT_STEPS from config)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/agentic_eval"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.test_data).exists():
        print(f"ERROR: test data not found at '{args.test_data}'")
        print("Run:  python -m sft.data.filter && python -m sft.data.preprocess && python -m sft.data.split")
        raise SystemExit(1)

    examples: list[dict] = []
    with open(args.test_data) as f:
        for line in f:
            examples.append(json.loads(line))
    if args.max_examples:
        examples = examples[: args.max_examples]
    print(f"Loaded {len(examples)} examples from {args.test_data}")

    agent_ckpt = args.output_dir / "checkpoint.jsonl"
    eval_ckpt  = args.output_dir / "eval_checkpoint.jsonl"

    print("Running agent pipeline...")
    test_cases = build_test_cases(examples, max_steps=args.max_steps, checkpoint_path=agent_ckpt)

    judge = LocalCodeReviewerLLM(
        base_url=os.environ.get("API_BASE", "http://192.168.1.54:1234/v1"),
        model=os.environ.get("JUDGE_MODEL_ID", "gemma-4-e4b-it"),
    )
    metrics = build_metrics(judge)

    # Load already-judged scores so a crash mid-evaluation doesn't force a
    # full re-run of the (slow) judge model.
    judged = _load_eval_checkpoint(eval_ckpt)
    if judged:
        print(f"  Resuming evaluation: {len(judged)} test case(s) already judged.")

    print(f"\nEvaluating {len(test_cases)} test cases across 3 agentic metrics...")
    summary: dict[str, dict] = {}

    for i, tc in enumerate(test_cases):
        if i in judged:
            print(f"  [{i + 1}/{len(test_cases)}] scores loaded from eval checkpoint")
            metric_scores = judged[i]["scores"]
        else:
            print(f"  [{i + 1}/{len(test_cases)}] judging...", flush=True)
            metric_scores = {}
            for metric in metrics:
                metric.measure(tc)
                metric_scores[metric.name] = metric.score
            _save_eval_checkpoint(eval_ckpt, i, metric_scores)

        for name, score in metric_scores.items():
            thr = next((m.threshold for m in metrics if m.name == name), 0.5)
            bucket = summary.setdefault(name, {"scores": [], "threshold": thr})
            if score is not None:
                bucket["scores"].append(score)

    print(f"\n{'=' * 52}")
    print("Agentic Evaluation Results")
    print(f"{'=' * 52}")
    for name, data in summary.items():
        scores = data["scores"]
        if not scores:
            print(f"  {name}: no scores collected")
            continue
        mean = sum(scores) / len(scores)
        thr = data.get("threshold") or 0.5
        passed = sum(1 for s in scores if s >= thr)
        print(f"  {name}:")
        print(f"    mean  : {mean:.3f}")
        print(f"    passed: {passed}/{len(scores)}  ({passed / len(scores) * 100:.1f}%)")

    out_path = args.output_dir / "agentic_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {name: {**data, "mean": sum(data["scores"]) / len(data["scores"]) if data["scores"] else 0.0}
             for name, data in summary.items()},
            f, indent=2,
        )
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
