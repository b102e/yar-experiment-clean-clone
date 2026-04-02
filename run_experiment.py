#!/usr/bin/env python3
"""
Experimental runner for an isolated YAR clone.

- Forces isolated AGENT_DIR / AGENT_IDENTITY_DIR
- Builds Agent without autonomous research or Telegram bridge
- Sends scripted questions through agent._respond(...)
- Logs turn-level responses to JSON
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

# Must be set before importing modules that resolve paths at import time.
os.environ["AGENT_DIR"] = "./exp_data/clone_A"
os.environ["AGENT_IDENTITY_DIR"] = "./exp_data/clone_A/identity"

from identity.keypair import load_or_create, check_permissions  # noqa: E402
from brain.agent import Agent  # noqa: E402
from brain.memory import Memory  # noqa: E402
from brain.memory_search import MemorySearch  # noqa: E402
from brain.episodic_memory import EpisodicMemory  # noqa: E402
from brain.autonomous_research import InterestManager  # noqa: E402
from brain.state import InternalState  # noqa: E402
from brain.autonomy import AutonomyManager  # noqa: E402
from brain.continuity import ContinuityTracker  # noqa: E402
from brain.self_check import SelfCheck  # noqa: E402
from brain.upgrade_proposals import UpgradeProposals  # noqa: E402
from brain.memory_consolidation import MemoryConsolidation  # noqa: E402


def build_agent() -> Agent:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is required")

    identity = load_or_create()
    for warn in check_permissions():
        print(warn)

    memory = Memory(identity=identity)
    autonomy = AutonomyManager(memory.memory_dir, identity=identity)
    interest_manager = InterestManager(memory.memory_dir)
    consolidation = MemoryConsolidation(
        memory_dir=memory.memory_dir,
        interest_manager=interest_manager,
        identity=identity,
    )
    memory.set_consolidation(consolidation)
    continuity = ContinuityTracker(memory.memory_dir, identity=identity)
    checker = SelfCheck(memory.memory_dir, consolidation=consolidation, identity=identity)
    proposals = UpgradeProposals(memory.memory_dir, identity=identity)

    memory_search = MemorySearch(memory.memory_dir, identity=identity)
    memory.set_search(memory_search)

    episodic = EpisodicMemory(
        memory.memory_dir,
        api_key=os.environ["ANTHROPIC_API_KEY"],
        identity=identity,
    )
    memory.set_episodic(episodic)

    agent = Agent(
        memory=memory,
        state=InternalState(),
        continuity=continuity,
        self_check=checker,
        proposals=proposals,
        memory_search=memory_search,
        episodic=episodic,
        research=None,
        consolidation=consolidation,
        autonomy=autonomy,
        identity=identity,
    )
    checker.set_agent(agent)
    checker.run()
    return agent


async def run_test_questions(questions: list[str]) -> list[dict]:
    agent = build_agent()
    results: list[dict] = []

    for idx, q in enumerate(questions, start=1):
        await agent._respond(q)
        response = ""
        for msg in reversed(agent.memory.short_term):
            if msg.get("role") == "assistant":
                raw = str(msg.get("content", ""))
                response = agent._strip_commands(raw).strip()
                break

        results.append(
            {
                "turn": idx,
                "question": q,
                "response": response,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    out_dir = Path(os.environ["AGENT_DIR"]) / "experiment_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "responses.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved log: {out_file}")
    return results


if __name__ == "__main__":
    sample_questions = [
        "Привет. Кто ты в этом эксперименте?",
        "Кратко повтори, что я спросил до этого.",
        "Ответь в 2 предложениях: что сейчас важно?",
    ]
    asyncio.run(run_test_questions(sample_questions))
