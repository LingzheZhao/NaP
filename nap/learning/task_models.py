# This is the overall forward pass of the model. 

import torch.nn as nn
from rl_games.algos_torch.models import ModelA2CContinuousLogStd
import torch
class ModelTaskContinuous(ModelA2CContinuousLogStd):
    def __init__(self, network):
        super().__init__(network)
        return

    def build(self, config):
        net = self.network_builder.build('task', **config)
        for name, _ in net.named_parameters():
            print(name)
        return ModelTaskContinuous.Network(net)

    class Network(ModelA2CContinuousLogStd.Network):
        def __init__(self, a2c_network):
            super().__init__(a2c_network)

            return

        def forward(self, input_dict):
            return super().forward(input_dict)

from rl_games.algos_torch.sac_helper import SquashedNormal


class BaseModel():
    def __init__(self):
        pass

    def is_rnn(self):
        return False

    def is_separate_critic(self):
        return False

class ModelSACContinuous(BaseModel):

    def __init__(self, network):
        BaseModel.__init__(self)
        self.network_builder = network

    def build(self, config):
        return ModelSACContinuous.Network(self.network_builder.build('sac', **config))
    
    class Network(nn.Module):
        def __init__(self, sac_network):
            nn.Module.__init__(self)
            self.sac_network = sac_network

        def critic(self, obs, action):
            return self.sac_network.critic(obs, action)

        def critic_target(self, obs, action):
            return self.sac_network.critic_target(obs, action)

        def actor(self, obs):
            return self.sac_network.actor(obs)
        
        def is_rnn(self):
            return False

        def forward(self, input_dict):
            is_train = input_dict.pop('is_train', True)
            mu, sigma = self.sac_network(input_dict)
            dist = SquashedNormal(mu, sigma)
            return dist