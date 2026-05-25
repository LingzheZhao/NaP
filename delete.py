from huggingface_hub import HfApi

api = HfApi()
for name in [
    "agile_goal", "agile_goal_terrain", "far_goal", "far_goal_terrain",
    "multi_goal", "sit", "traj", "velocity", "velocity_terrain",
]:
    api.delete_folder(
        path_in_repo=name,
        repo_id="chiawenchen23/nap-control-checkpoints",
        repo_type="model",
    )