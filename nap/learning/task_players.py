import learning.common_player as common_player


class TaskPlayerContinuous(common_player.CommonPlayer):
    def _build_net_config(self):
        config = super()._build_net_config()
        if hasattr(self, 'env'):
            config['task_obs_size_detail'] = self.env.task.get_task_obs_size_detail()
            if self.env.task.has_task:
                config['self_obs_size'] = self.env.task.get_self_obs_size()
                config['task_obs_size'] = self.env.task.get_task_obs_size()
        return config


class TaskPlayerDiscrete(common_player.CommonPlayerDiscrete):
    def _build_net_config(self):
        config = super()._build_net_config()
        if hasattr(self, 'env'):
            config['task_obs_size_detail'] = self.env.task.get_task_obs_size_detail()
            if self.env.task.has_task:
                config['self_obs_size'] = self.env.task.get_self_obs_size()
                config['task_obs_size'] = self.env.task.get_task_obs_size()
        return config
