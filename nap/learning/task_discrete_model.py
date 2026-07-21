"""F4 categorical navigator model: a thin alias to rl_games 1.1.4 stock
MULTI-discrete A2C model semantics.

The env's ``embedding_size: [M]`` builds a one-element ``Tuple(Discrete(M))``,
which rl_games treats as MULTI-discrete (``actions_num == [M]``,
``is_multi_discrete == True``). The correct model is therefore
``ModelA2CMultiDiscrete`` -- a one-element ``ModuleList`` of logits heads feeding
a one-element list of ``Categorical`` distributions -- NOT a single
``Categorical`` wrapper. No hand-rolled distribution logic: this reuses the
pinned rl_games multi-discrete forward (log-prob / entropy / sampling) verbatim.

Mirrors ``task_models.ModelTaskContinuous``: the only difference from the stock
model is that ``build`` dispatches the network builder under the ``task_discrete``
name (the name is a label; the registered ``TaskZReaderDiscreteBuilder`` ignores
it and builds its own Network from ``self.params``).
"""

from rl_games.algos_torch.models import ModelA2CMultiDiscrete


class ModelTaskDiscrete(ModelA2CMultiDiscrete):

    def __init__(self, network):
        super().__init__(network)
        return

    def build(self, config):
        net = self.network_builder.build('task_discrete', **config)
        for name, _ in net.named_parameters():
            print(name)
        return ModelA2CMultiDiscrete.Network(net)
