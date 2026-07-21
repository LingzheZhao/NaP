"""F4 categorical navigator network: a non-RNN z-reader DISCRETE adapter.

The base ``TaskBuilder`` non-RNN trunk already emits multi-discrete logits and
still consumes the full observation, so NO new trunk is introduced. The only
breaks are around the z-reader wrapper:

* ``TaskZReaderBuilder.Network.eval_actor`` blindly unpacks TWO continuous
  outputs (``mu_proj, sigma = super().eval_actor(...)``) and has an intrinsically
  Gaussian ``vae_prior_policy`` branch. For one ``Discrete(M)`` head the base
  ``eval_actor`` returns a ONE-tuple ``(logits_list,)`` -- unpacking into two
  names fails. This adapter overrides ``eval_actor`` to return the base
  multi-discrete logits list directly (non-RNN only), bypassing both the
  two-output unpack and the Gaussian branch.
* ``TaskBuilder.Network.get_actor_paramters`` references ``self.mu`` (no ``mu``
  head exists for a discrete policy); overridden to enumerate the logits heads.

Startup assertions (frozen F4 recipe): non-RNN only, exactly one
``Discrete(M)`` head (``len(actions_num) == 1``), the logits ``ModuleList`` has
one member of width ``M``, and ``vae_prior_policy`` is False. RNN /
``vae_prior_policy`` are REFUSED, not silently handled.

Python-3.8 compatible; torch + rl_games only (no isaacgym import), so the model
can be built and exercised on CPU without the Isaac Gym env.
"""

import torch.nn as nn

from learning.task_network_builder import TaskBuilder
from learning.task_network_z_reader_builder import TaskZReaderBuilder


class TaskZReaderDiscreteBuilder(TaskZReaderBuilder):

    def build(self, name, **kwargs):
        net = TaskZReaderDiscreteBuilder.Network(self.params, **kwargs)
        return net

    class Network(TaskZReaderBuilder.Network):

        def __init__(self, params, **kwargs):
            # actions_num is popped inside the A2CBuilder base __init__; capture
            # it here (super receives a fresh **kwargs expansion, so our local
            # copy keeps the key) for the startup assertions below.
            actions_num = kwargs.get('actions_num')
            super().__init__(params, **kwargs)

            # --- frozen F4 recipe: refuse everything outside the tested path ---
            if self.has_rnn:
                raise AssertionError(
                    "F4 discrete adapter is non-RNN only; the RNN eval_actor "
                    "path unpacks (logits, states) and the RNN forward unpacks "
                    "(mu, sigma, state) -- neither is validated for F4")
            if not (self.is_multi_discrete and not self.is_continuous
                    and not self.is_discrete):
                raise AssertionError(
                    "F4 discrete adapter requires a MULTI-discrete space "
                    "(space.multi_discrete); got is_multi_discrete={} "
                    "is_discrete={} is_continuous={}".format(
                        self.is_multi_discrete, self.is_discrete,
                        self.is_continuous))
            if not (isinstance(actions_num, (list, tuple))
                    and len(actions_num) == 1):
                raise AssertionError(
                    "F4 discrete adapter requires exactly ONE Discrete(M) head "
                    "(a one-element Tuple(Discrete(M))); got actions_num={!r}"
                    .format(actions_num))
            if getattr(self, 'vae_prior_policy', False):
                raise AssertionError(
                    "F4 discrete adapter forbids vae_prior_policy (its prior "
                    "branch is intrinsically Gaussian)")
            if not (isinstance(self.logits, nn.ModuleList)
                    and len(self.logits) == 1):
                raise AssertionError(
                    "expected a one-element logits ModuleList (multi-discrete "
                    "single head); got {!r}".format(self.logits))
            m = int(actions_num[0])
            if int(self.logits[0].out_features) != m:
                raise AssertionError(
                    "logits head width {} != codebook M {}".format(
                        int(self.logits[0].out_features), m))
            self.codebook_M = m
            print("[task_discrete] z-reader discrete adapter built | one "
                  "Discrete(M={}) head | logits ModuleList len=1 width={} | "
                  "non-RNN | vae_prior_policy={}".format(
                      m, m, self.vae_prior_policy))

        def eval_actor(self, obs_dict):
            # Bypass TaskZReaderBuilder.eval_actor's two-continuous-output unpack
            # and its Gaussian vae_prior_policy branch: return the base
            # multi-discrete logits list directly. TaskBuilder.eval_actor
            # (non-RNN, is_multi_discrete) returns ``(logits_list,)``; the base
            # TaskBuilder.forward then appends ``(value, states)`` so the stock
            # rl_games ModelA2CMultiDiscrete sees ``logits_list, value, states``.
            return TaskBuilder.Network.eval_actor(self, obs_dict)

        def get_actor_paramters(self):
            # Avoid TaskBuilder.get_actor_paramters's ``self.mu`` (a discrete
            # policy has no mu head); enumerate the logits heads instead.
            params = list(self.actor_mlp.parameters()) \
                + list(self.actor_cnn.parameters())
            for head in self.logits:
                params += list(head.parameters())
            return params
