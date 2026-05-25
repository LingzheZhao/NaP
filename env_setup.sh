export PYTHONUSERBASE=/home/isaac_pulse_env
# Create the site-packages directory if it doesn't exist
mkdir -p $PYTHONUSERBASE/lib/python3.8/site-packages
# Get the directory where this script is located (PULSE directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Python's site-packages mechanism should automatically process .egg-link files
# when PYTHONUSERBASE is set. We just need to ensure the user site-packages
# directory exists and is accessible. Python will automatically add it to sys.path
# and process .egg-link files in it.

# Don't manually add paths from .egg-link files - let Python's site-packages
# mechanism handle it. This ensures packages are found correctly.

# Only add the PULSE directory as a fallback for packages that aren't installed
export PYTHONPATH=${PYTHONPATH:+$PYTHONPATH:}$SCRIPT_DIR
export PATH=/home/isaac_pulse_env/bin:$PATH
export TORCH_EXTENSIONS_DIR=/scratch/torch_extensions
export HOME=/home
export TMPDIR=/scratch/tmp
export WANDB_API_KEY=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
