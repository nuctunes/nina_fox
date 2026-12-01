"""
Nina Fox — Blocked Movement Diagnostics

Identifies whether PPO attempts to move into lakes
or outside the environment boundaries.
"""

import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from envs.cube_hunt_env import CubeHuntEnv
from nina_brain.evaluate import shortest_path_distances


# ============================================================
# === Configuration
# ============================================================

VERSION = "v0.4.1"
GRID_SIZE = 10
SEEDS = range(42, 52)
MAX_STEPS = 100

ACTIONS = {
    0: (0, -1),  # UP
    1: (1, 0),   # RIGHT
    2: (0, 1),   # DOWN
    3: (-1, 0),  # LEFT
}


def main():

    # === Load Model ===
    model_path = (
        f"nina_logs/models/nina_ppo_model_{VERSION}.zip"
    )

    model = PPO.load(model_path, device="cpu")

    # === Create Environment ===
    env = CubeHuntEnv(
        grid_size=GRID_SIZE,
        render_mode=None,
        random_start=False,
        random_rabbit_start=True,
        random_lake=True,
    )

    results = []

    try:
        for seed in SEEDS:

            env.reset(seed=seed)

            lake_cells = set(env.lake_cells)

            # === Optimal Distances ===
            distances = shortest_path_distances(
                GRID_SIZE,
                lake_cells,
            )

            for target, optimal_steps in distances.items():

                if target == (0, 0):
                    continue

                # === Recreate Scenario ===
                env.reset(seed=seed)

                env.rabbit_pos = np.array(
                    target,
                    dtype=np.int32,
                )

                obs = env._get_obs()

                lake_blocks = 0
                boundary_blocks = 0
                success = False

                # === Run Agent ===
                for _ in range(MAX_STEPS):

                    action, _ = model.predict(
                        obs,
                        deterministic=True,
                    )

                    action = int(action)

                    old_x, old_y = map(
                        int, env.fox_pos
                    )

                    dx, dy = ACTIONS[action]

                    attempted = (
                        old_x + dx,
                        old_y + dy,
                    )

                    # === Execute Movement ===
                    obs, _, terminated, truncated, _ = (
                        env.step(action)
                    )

                    blocked = (
                        tuple(env.fox_pos) == (old_x, old_y)
                    )

                    if blocked:

                        x, y = attempted

                        outside = not (
                            0 <= x < GRID_SIZE
                            and 0 <= y < GRID_SIZE
                        )

                        if outside:
                            boundary_blocks += 1

                        elif attempted in lake_cells:
                            lake_blocks += 1

                        else:
                            raise AssertionError(
                                "Unexpected blocked movement"
                            )

                    if terminated:
                        success = True

                    if terminated or truncated:
                        break

                # === Scenario Metrics ===
                manhattan = sum(map(abs, target))

                results.append({
                    "seed": seed,
                    "rabbit_x": target[0],
                    "rabbit_y": target[1],
                    "requires_detour": (
                        optimal_steps > manhattan
                    ),
                    "success": success,
                    "lake_blocks": lake_blocks,
                    "boundary_blocks": boundary_blocks,
                })

    finally:
        env.close()

    # === Save Diagnostics ===
    output = Path(
        f"nina_logs/reports/nina_blocks_{VERSION}.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    # === Print Summary ===
    for detour in (False, True):

        for success in (True, False):

            group = [
                r for r in results
                if r["requires_detour"] == detour
                and r["success"] == success
            ]

            lake = sum(
                r["lake_blocks"] for r in group
            )

            boundary = sum(
                r["boundary_blocks"] for r in group
            )

            print("\n" + "=" * 44)
            print(f"Detour required: {detour}")
            print(f"Successful: {success}")
            print(f"Scenarios: {len(group)}")
            print(f"Lake blocks: {lake}")
            print(f"Boundary blocks: {boundary}")
            print(f"Total blocked moves: {lake + boundary}")

    print(f"\n✅ Diagnostics saved: {output}")


if __name__ == "__main__":
    main()