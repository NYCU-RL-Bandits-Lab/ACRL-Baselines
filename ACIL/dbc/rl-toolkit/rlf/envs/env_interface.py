import numpy as np
import os.path as osp
import re
from collections import OrderedDict


class EnvInterface(object):
    def __init__(self, args):
        self.args = args

    def setup(self, args, task_id):
        self.task_id = task_id

    def requires_tensor_wrap(self):
        return True

    def env_trans_fn(self, env, set_eval):
        return env

    def final_trans_fn(self, env):
        return env

    def get_special_stat_names(self):
        return []

    def get_render_args(self):
        return { 'mode': 'rgb_array' }

    def mod_render_frames(self, cur_frame, **kwargs):
        return cur_frame

    def create_from_id(self, env_id):
        """
        Return the environment object. By default, the standard gym.make is
        used. This will work with any environments that are registered.
        """
        if env_id=='Wipe':
            import robosuite as suite
            from robosuite.wrappers import GymWrapper
            import gymnasium as gym
            from robosuite.controllers import load_controller_config
            controller_config = load_controller_config(default_controller="OSC_POSE")
            
            env = suite.make(
                env_name="Wipe",               # 選擇任務，例如 "Lift"
                robots="Panda",                # 選擇機器人，例如 Panda
                controller_configs=controller_config,
                has_renderer=False,            # 是否顯示模擬畫面
                has_offscreen_renderer=True,  # 是否啟用離屏渲染
                use_camera_obs=False,          # 是否使用相機觀察
                reward_shaping=True,
                horizon=500,  # 啟用螢幕外渲染
                render_camera="agentview"
            )
            env = GymWrapper(env)
            return env
        if env_id=='Lift':
            import robosuite as suite
            from robosuite.wrappers import GymWrapper
            import gymnasium as gym
            from robosuite.controllers import load_controller_config
            controller_config = load_controller_config(default_controller="OSC_POSE")
            
            env = suite.make(
                env_name="Lift",               # 選擇任務，例如 "Lift"
                robots="Panda",                # 選擇機器人，例如 Panda
                controller_configs=controller_config,
                has_renderer=False,            # 是否顯示模擬畫面
                has_offscreen_renderer=True,  # 是否啟用離屏渲染
                use_camera_obs=False,          # 是否使用相機觀察
                reward_shaping=True,
                horizon=500,  # 啟用螢幕外渲染
                render_camera="agentview"
            )
            env = GymWrapper(env)
            return env
        elif env_id=='Door':
            import robosuite as suite
            from robosuite.wrappers import GymWrapper
            import gymnasium as gym
            from robosuite.controllers import load_controller_config
            controller_config = load_controller_config(default_controller="OSC_POSE")
            
            env = suite.make(
                env_name="Door",               # 選擇任務，例如 "Lift"
                robots="Panda",                # 選擇機器人，例如 Panda
                controller_configs=controller_config,
                has_renderer=False,            # 是否顯示模擬畫面
                has_offscreen_renderer=True,  # 是否啟用離屏渲染
                use_camera_obs=False,          # 是否使用相機觀察
                reward_shaping=True,
                horizon=500,  # 啟用螢幕外渲染
                render_camera="agentview"
            )
            env = GymWrapper(env)
            return env
        else:
            import gym
            return_env = gym.make(env_id)
            # return_env.reset()
            # return_env.render(mode="human")
            # return_env.viewer.vopt.flags[2] = True  # 打開清除顏色選項
            # return_env.viewer._get_viewer().vopt.clearcolor[:] = [1.0, 1.0, 1.0]  # 設置背景為白色

            return return_env

    def get_setup_multiproc_fn(self, make_env, env_id, seed,
            allow_early_resets, env_interface, set_eval, alg_env_settings,
            args):
        """
        - make_env: ((seed_rank) -> gym.Env)
        """
        return None


    def get_add_args(self, parser):
        """
        Add additional command line arguments which will be available in
        `env_trans_fn`
        """
        pass

class EnvInterfaceWrapper(EnvInterface):
    def __init__(self, args, wrapped_env_cls):
        self.args = args
        self.env_int = wrapped_env_cls(args)

    def setup(self, args, task_id):
        super().setup(args, task_id)
        self.env_int.setup(args, task_id)

    def env_trans_fn(self, env, set_eval):
        return self.env_int.env_trans_fn(env, set_eval)

    def final_trans_fn(self, env):
        return self.env_int.final_trans_fn(env)

    def get_special_stat_names(self):
        return self.env_int.get_special_stat_names()

    def get_render_args(self):
        return self.env_int.get_render_args()

    def mod_render_frames(self, cur_frame, **kwargs):
        return self.env_int.mod_render_frames(cur_frame, **kwargs)

    def create_from_id(self, env_id):
        return self.env_int.create_from_id(env_id)

    def get_setup_multiproc_fn(self, make_env, env_id, seed,
            allow_early_resets, env_interface, set_eval, alg_env_settings,
            args):
        return self.env_int.get_setup_multiproc_fn(make_env, env_id,
                seed, allow_early_resets, env_interface, set_eval,
                alg_env_settings, args)


    def get_add_args(self, parser):
        self.env_int.get_add_args(parser)



g_env_interface = OrderedDict()

def get_module(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def register_env_interface(name, env_interface):
    global g_env_interface
    g_env_interface[name] = env_interface

def get_env_interface(name, verbose=True):
    global g_env_interface
    for k, class_ in reversed(list(g_env_interface.items())):
        if re.match(re.compile(k), name):
            if verbose:
                print('Found env interface %s for %s' % (class_, name))
            return class_

    return EnvInterface


