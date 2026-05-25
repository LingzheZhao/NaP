from huggingface_hub import HfApi

api = HfApi()
repo_id = "chiawenchen23/nap-control-checkpoints"

api.upload_folder(
    folder_path="output/HumanoidIm",
    repo_id=repo_id,
    repo_type="model",
    path_in_repo="output/HumanoidIm",
)

api.upload_folder(
    folder_path="UniPhys/output/root_with_dof",
    repo_id=repo_id,
    repo_type="model",
    path_in_repo="UniPhys/output/root_with_dof",
)
