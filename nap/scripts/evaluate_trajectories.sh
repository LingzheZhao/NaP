#!/usr/bin/env bash
# Evaluate a trajectory .pkl collected during NaP test (collect_joint_positions=True).
#
# Usage (from NaP_prerelease root):
#   ./nap/scripts/evaluate_trajectories.sh output/joint_positions/reach_terrain/reach_terrain_1234567890.pkl
#
# Or pass any path printed by the simulator after [SUCCESS] Saved ...

set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <path-to-trajectories.pkl> [--animate]" >&2
  exit 1
fi

python nap/evaluation/run_evaluate.py --data-path "$@"
