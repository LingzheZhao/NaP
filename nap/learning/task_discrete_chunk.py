"""Distribution-neutral chunk-execution helper for the F4 categorical navigator.

The categorical (quantized-eta) navigator emits ONE discrete index ``m`` per env
(a single ``Discrete(M)`` head, so ``actions.shape == [N, 1]``). That index is
tiled over the diffusion chunk exactly the way the continuous arm tiles its
x-noise seed (``task_agent.play_steps``: ``chunk_noise =
actions.unsqueeze(0).repeat(K, 1, 1)``) and handed to
``humanoid_env.sample_diffusion_chunk`` -> ``predict_chunk``. For the categorical
arm the installed prior is :class:`physnav_imf.serving.zcat.PhysNavCategoricalPrior`,
whose ``_validate_chunk_noise`` maps the ``[K, N, 1]`` index tensor to the frozen
centroid ``eta_bar_m`` and runs the SAME standing iMF meanflow rollout the
continuous arm uses (only the noise SOURCE differs).

This one helper is used by BOTH the discrete training rollout
(``TaskDiscreteAgent.play_steps``) and the chunk-aware discrete player
(``TaskPlayerDiscreteChunk.run``) so the index -> chunk seam is defined and
tested in exactly one place. It is distribution-neutral: it performs no
categorical/Gaussian-specific logic, only the tile + delegate that the donor's
continuous path already performs on ``res_dict['actions']``.

Python-3.8 compatible; torch-only (no isaacgym import), so it is importable and
unit-testable on CPU without the Isaac Gym env.
"""


def build_discrete_chunk_actions(humanoid_env, action_index, chunk_size):
    """Map an emitted ``[N, 1]`` categorical index to the frozen iMF chunk.

    Parameters
    ----------
    humanoid_env : the donor humanoid task (``vec_env.env.task``); its
        ``sample_diffusion_chunk`` runs the installed serving prior.
    action_index : ``LongTensor`` of shape ``[N, 1]`` -- one ``Discrete(M)``
        index per env (the multi-discrete head stacks a single index).
    chunk_size : int -- the diffusion chunk length ``K``
        (``humanoid_env.get_diffusion_chunk_size()``).

    Returns
    -------
    ``chunk_actions`` : ``[T, N, action_dim]`` de-normalized action chunk from
        the standing iMF serving contract (identical downstream to the
        continuous arm).
    """
    if action_index.dim() != 2 or action_index.shape[-1] != 1:
        raise ValueError(
            "categorical action must be [N, 1] (a single Discrete(M) head "
            "stacks exactly one index per env); got shape {}".format(
                tuple(action_index.shape)))
    # tile the per-env index over the chunk, exactly like the continuous
    # x-noise seed (task_agent.play_steps:284-286). The categorical serving
    # wrapper reduces the trailing head dim + chunk tiling back to a per-env
    # index vector before the codebook lookup.
    chunk_noise = action_index.unsqueeze(0).repeat(chunk_size, 1, 1)  # [K, N, 1]
    chunk_actions = humanoid_env.sample_diffusion_chunk(chunk_noise)
    return chunk_actions
