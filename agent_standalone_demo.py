#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_standalone_demo.py
AGENT TRUYỀN THỐNG (CLASSICAL AGENT) – STANDALONE DEMO

Mục tiêu:
- Minh hoạ vòng lặp Agent chuẩn trong AI
- Không dùng QA, không dùng LLM

Luồng:
State -> Planning -> Action -> Environment -> Observation -> Update State

Chạy:
    python agent_standalone_demo.py
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any, List

# =========================
# 1) Environment (Môi trường)
# =========================

@dataclass
class GridWorld:
    """
    Môi trường lưới 2D đơn giản.
    Agent di chuyển để tới goal.
    """
    width: int = 4
    height: int = 4
    goal: Tuple[int, int] = (3, 3)

    def step(self, state: Tuple[int, int], action: str) -> Tuple[Tuple[int, int], Dict[str, Any]]:
        x, y = state

        if action == "up":
            y = max(0, y - 1)
        elif action == "down":
            y = min(self.height - 1, y + 1)
        elif action == "left":
            x = max(0, x - 1)
        elif action == "right":
            x = min(self.width - 1, x + 1)

        new_state = (x, y)
        observation = {
            "new_state": new_state,
            "reached_goal": new_state == self.goal
        }
        return new_state, observation

# =========================
# 2) Agent (Tác nhân)
# =========================

class ClassicAgent:
    """
    Agent truyền thống:
    - Planning = rule-based
    - Không suy luận ngôn ngữ
    - Không học
    """

    def plan(self, state: Tuple[int, int], goal: Tuple[int, int]) -> str:
        """
        Planning:
        Chọn hành động tiếp theo dựa trên state hiện tại và goal.
        """
        x, y = state
        gx, gy = goal

        if x < gx:
            return "right"
        if y < gy:
            return "down"
        if x > gx:
            return "left"
        if y > gy:
            return "up"

        return "noop"

# =========================
# 3) Agent Loop (Vòng lặp)
# =========================

def run_agent(max_steps: int = 20) -> List[Dict[str, Any]]:
    env = GridWorld()
    agent = ClassicAgent()

    state = (0, 0)  # Initial State
    trace: List[Dict[str, Any]] = []

    print("=== AGENT STANDALONE DEMO ===")
    print("Initial State:", state)
    print("Goal:", env.goal)
    print()

    for t in range(max_steps):
        # Planning
        action = agent.plan(state, env.goal)

        if action == "noop":
            print("Agent decided to stop.")
            break

        # Action -> Environment -> Observation
        new_state, observation = env.step(state, action)

        # Log
        print(f"Step {t}:")
        print("  State       :", state)
        print("  Action      :", action)
        print("  Observation :", observation)
        print()

        # Update State
        state = new_state

        trace.append({
            "step": t,
            "state": state,
            "action": action,
            "observation": observation
        })

        if observation["reached_goal"]:
            print("🎯 Goal reached!")
            break

    print("Final State:", state)
    return trace

# =========================
# 4) Main
# =========================

if __name__ == "__main__":
    run_agent()
