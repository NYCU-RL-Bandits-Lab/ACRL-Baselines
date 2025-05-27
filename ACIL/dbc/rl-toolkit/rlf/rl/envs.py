import os

import gym
import numpy as np
import torch
from gym.spaces.box import Box

from rlf.baselines.monitor import Monitor
from rlf.baselines.common.atari_wrappers import make_atari, wrap_deepmind, WarpFrame
from rlf.baselines.vec_env import VecEnvWrapper
from rlf.baselines.vec_env.dummy_vec_env import DummyVecEnv
from rlf.baselines.vec_env.shmem_vec_env import ShmemVecEnv
from rlf.baselines.vec_env.vec_normalize import \
    VecNormalize as VecNormalize_
import rlf.rl.utils as rutils
from functools import partial

import gurobipy as gp 
from gurobipy import GRB

def get_vec_normalize(venv):
    if isinstance(venv, VecNormalize):
        return venv
    elif hasattr(venv, 'venv'):
        return get_vec_normalize(venv.venv)

    return None

def make_env(rank, env_id, seed, allow_early_resets, env_interface,
        set_eval, alg_env_settings, args, immediate_call=False):
    """
    :param immediate_call: Whether to return the created environment or to return
      the lambda that creates the environment.
    """
    def _thunk():
        env = env_interface.create_from_id(env_id)

        is_atari = hasattr(gym.envs, 'atari') and isinstance(
            env.unwrapped, gym.envs.atari.atari_env.AtariEnv)
        if is_atari:
            env = make_atari(env_id)

        env = env_interface.env_trans_fn(env, set_eval)

        if str(env.__class__.__name__).find('TimeLimit') >= 0:
            env = TimeLimitMask(env)
        if env_id == 'Lift' or env_id == 'Wipe' or env_id == 'Door':
            env.reset(seed = seed + rank)
        else:
            env.seed(seed + rank)
        if hasattr(env.action_space, 'seed'):
            env.action_space.seed(seed+rank)

        env = Monitor(env, None,
                allow_early_resets=allow_early_resets)

        obs_space = env.observation_space

        if is_atari:
            if not rutils.is_dict_obs(obs_space) and len(obs_space.shape) == 3:
                env = wrap_deepmind(env)
        if args.warp_frame:
            env = WarpFrame(env, grayscale=True)

        keys = rutils.get_ob_keys(env.observation_space)
        transpose_keys = [k for k in keys
                if len(rutils.get_ob_shape(env.observation_space, k)) == 3]
        if len(transpose_keys) > 0 and args.transpose_frame:
            env = TransposeImage(env, op=[2, 0, 1], transpose_keys=transpose_keys)

        if set_eval and args.render_metric:
            def overall_render_mod(frames, **kwargs):
                frames = env_interface.mod_render_frames(frames, **kwargs)
                return alg_env_settings.mod_render_frames_fn(frames, **kwargs)
            env = RenderWrapper(env, overall_render_mod)

        env = env_interface.final_trans_fn(env)

        return env
    if immediate_call:
        return _thunk()

    return _thunk

def make_vec_envs_easy(env_name, num_processes, env_interface, alg_env_settings, args):
    return make_vec_envs(env_name, args.seed, num_processes,
                         args.gamma, args.device,
                         False, env_interface, args,
                         alg_env_settings)


def make_vec_envs(env_name,
                  seed,
                  num_processes,
                  gamma,
                  device,
                  allow_early_resets,
                  env_interface,
                  args,
                  alg_env_settings,
                  num_frame_stack=None,
                  set_eval=False):

    if args.render_metric and set_eval and num_processes > 1:
        raise ValueError('Cannot create multiple processes when rendering metrics at the moment')

    envs = [
            make_env(i, env_name, seed, allow_early_resets, env_interface,
                set_eval, alg_env_settings, args)
            for i in range(num_processes)
            ]
    if len(envs) > 1 or args.force_multi_proc:
        custom_envs = env_interface.get_setup_multiproc_fn(make_env, env_name,
                seed, allow_early_resets, env_interface, set_eval,
                alg_env_settings, args)
        if custom_envs is None:
            envs = ShmemVecEnv(envs, context=args.context_mode)
        else:
            envs = custom_envs
    else:
        envs = DummyVecEnv(envs)

    ob_shapes = rutils.get_ob_shapes(envs.observation_space)

    single_shapes = {k:v for k,v in ob_shapes.items() if len(v) == 1}

    use_env_norm = not set_eval and len(single_shapes) > 0 and args.normalize_env
    if use_env_norm:
        if gamma is None:
            envs = VecNormalize(envs, ret=False,
                    ret_raw_obs=alg_env_settings.ret_raw_obs)
        else:
            envs = VecNormalize(envs, gamma=gamma,
                    ret_raw_obs=alg_env_settings.ret_raw_obs)

    if env_interface.requires_tensor_wrap():
        envs = VecPyTorch(envs, device, args.constraint_val, args.constraint_type, env_name)
        triple_shapes = {k:v for k,v in ob_shapes.items() if len(v) == 3}
        if num_frame_stack is not None and args.frame_stack:
            envs = VecPyTorchFrameStack(envs, num_frame_stack, device)
        elif len(triple_shapes) > 0 and args.frame_stack:
            envs = VecPyTorchFrameStack(envs, 4, device)

    if (alg_env_settings.state_fn is not None) or (alg_env_settings.action_fn is not None):
        if use_env_norm and alg_env_settings.state_fn is not None:
            raise ValueError(('Cannot specify environment normalization at ',
                'the same time as action or state transformation. Specify ',
                '`--normalize-env False'))
        envs = EnvNormFnWrapper(envs, device, alg_env_settings.state_fn,
                alg_env_settings.action_fn)
    return envs

class RenderWrapper(gym.Wrapper):
    def __init__(self, env, render_modify_fn):
        super().__init__(env)
        self.render_modify_fn = render_modify_fn
        self.last_obs = None
        self.last_reward = None

    def reset(self):
        obs = super().reset()
        self.env_cur_obs = obs
        self.env_cur_action = None
        self.env_next_obs = None
        self.env_cur_reward = None
        self.was_reset = True
        return obs

    def step(self, a):
        obs, reward, done, info = super().step(a)
        self.env_cur_action = a
        if self.was_reset:
            self.env_next_obs = obs
            self.was_reset = False
        else:
            self.env_cur_obs = self.env_next_obs
            self.env_next_obs = obs
        self.env_cur_reward = reward
        done = info['goal_achieved']
        return obs, reward, done, info

    def render(self, mode, **kwargs):
        frame = super().render(mode)
        return self.render_modify_fn(frame, env_cur_obs=self.env_cur_obs,
                env_next_obs=self.env_next_obs,
                env_cur_action=self.env_cur_action,
                env_cur_reward=self.env_cur_reward, **kwargs)

class EnvNormFnWrapper(VecEnvWrapper):
    def __init__(self, venv, device, state_fn, action_fn):
        super().__init__(venv)
        self.state_fn = state_fn
        self.action_fn = action_fn
        self.device = device

    def step_wait(self):
        obs, reward, done, info = self.venv.step_wait()
        
        if self.state_fn is not None:
            obs = self.state_fn(obs)
        if 'final_obs' in info:
            info['final_obs'] = self.state_fn(info['final_obs'])
        return obs, reward, done, info
    
    def step_async(self, actions):
        if self.action_fn is not None:
            actions = self.action_fn(actions.to(self.device)).cpu()
        
        self.venv.step_async(actions)

    def reset(self):
        obs = self.venv.reset()
        return obs

    def close(self):
        self.venv.close()


# Checks whether done was caused my timit limits or not
class TimeLimitMask(gym.Wrapper):
    def step(self, action):
        obs, rew, done, info = self.env.step(action)
        if done and self.env._max_episode_steps == self.env._elapsed_steps:
            info['bad_transition'] = True

        return obs, rew, done, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


# Can be used to test recurrent policies for Reacher-v2
class MaskGoal(gym.ObservationWrapper):
    def observation(self, observation):
        if self.env._elapsed_steps > 0:
            observation[-2:] = 0
        return observation


class TransposeObs(gym.ObservationWrapper):
    def __init__(self, env=None):
        """
        Transpose observation space (base class)
        """
        super(TransposeObs, self).__init__(env)


class TransposeImage(TransposeObs):
    def __init__(self, env, op, transpose_keys):
        """
        Transpose observation space for images
        """
        super(TransposeImage, self).__init__(env)
        assert len(op) == 3
        self.op = op

        if rutils.is_dict_obs(env.observation_space):
            spaces = env.observation_space.spaces
        else:
            spaces = {}
        for k in transpose_keys:
            if k is not None:
                obs_space = self.observation_space.spaces[k]
                obs_shape = obs_space.shape
                spaces[k] = Box(
                    obs_space.low[0, 0, 0],
                    obs_space.high[0, 0, 0], [
                        obs_shape[self.op[0]], obs_shape[self.op[1]],
                        obs_shape[self.op[2]]
                    ],
                    dtype=obs_space.dtype)
        if len(spaces) == 0:
            obs_shape = self.observation_space.shape
            self.observation_space = Box(
                self.observation_space.low[0, 0, 0],
                self.observation_space.high[0, 0, 0], [
                    obs_shape[self.op[0]], obs_shape[self.op[1]],
                    obs_shape[self.op[2]]
                ],
                dtype=self.observation_space.dtype)
        else:
            self.observation_space = gym.spaces.Dict(spaces)

        self.transpose_keys = transpose_keys


    def observation(self, ob):
        for k in self.transpose_keys:
            if k is None:
                ob = ob.transpose(self.op[0], self.op[1], self.op[2])
            else:
                ob[k] = ob[k].transpose(self.op[0], self.op[1], self.op[2])
        return ob


class VecPyTorch(VecEnvWrapper):
    def __init__(self, venv, device, constraint_val, constraint_type, env_name):
        super(VecPyTorch, self).__init__(venv)
        self.device = device
        self.constraint_val = constraint_val
        self.constraint_type = constraint_type
        self.cur_obs = None
        self.env_name = env_name

    def _data_convert(self, arr):
        if isinstance(arr, np.ndarray) and arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        return arr

    def reset(self):
        obs = self.venv.reset()
        obs = self._trans_obs(obs)
        self.cur_obs = obs
        return obs

    def reset_model(self, states):
        obs = self.venv.reset_model(states)
        return obs

    def L2_vec_Projection(self,action):
        size = action.size()
        ret = torch.empty(size)
        for i in range(size[0]):
            tmp = self.L2_Projection(torch.tensor(action[i]))
            ret[i] = tmp
        return ret

    def L2_Projection(self, action):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            obj = 0
            constr = 0
            with gp.Model(env=env) as reacher_m:
                neta0 = action[0]
                neta1 = action[1]
                neta2 = action[2]
                neta3 = action[3]
                neta4 = action[4]
                neta5 = action[5]
                a0 = reacher_m.addVar(lb=-1, ub=1, name="a0", vtype=GRB.CONTINUOUS)
                a1 = reacher_m.addVar(lb=-1, ub=1, name="a1", vtype=GRB.CONTINUOUS)
                a2 = reacher_m.addVar(lb=-1, ub=1, name="a2", vtype=GRB.CONTINUOUS)
                a3 = reacher_m.addVar(lb=-1, ub=1, name="a3", vtype=GRB.CONTINUOUS)
                a4 = reacher_m.addVar(lb=-1, ub=1, name="a4", vtype=GRB.CONTINUOUS)
                a5 = reacher_m.addVar(lb=-1, ub=1, name="a5", vtype=GRB.CONTINUOUS)

                obj = (a0-neta0)**2 + (a1-neta1)**2 + (a2-neta2)**2 + (a3-neta3)**2 + (a4-neta4)**2 + (a5-neta5)**2
                reacher_m.setObjective(obj, GRB.MINIMIZE)
                reacher_m.addConstr((a3**2+a4**2+a5**2) <= 0.05)
                reacher_m.addConstr((a0**2+a1**2+a2**2) <= self.constraint_val)
                reacher_m.optimize()
                action[0:3] = torch.tensor([a0.X,a1.X,a2.X])
                action[3:6] = torch.tensor([a3.X,a4.X,a5.X])
                # for i in range(0, 6):
                #     globals()['neta'+str(i)] = action[i]
                #     globals()['a'+str(i)] = reacher_m.addVar(lb=-1, ub=1, name=f"a{i}", vtype=GRB.CONTINUOUS)
                #     obj += (globals()['a'+str(i)]-globals()['neta'+str(i)])**2
                #     constr += globals()['a'+str(i)]**2
                # reacher_m.setObjective(obj, GRB.MINIMIZE)
                # reacher_m.addConstr(constr <= self.constraint_val)

                # reacher_m.optimize()
                # action[0:6] = torch.tensor([globals()['a'+str(i)].X for i in range(0,6)])
                return action

    def State_vec_Projection(self,action,state):
        size = action.size()
        ret = torch.empty(size)
        if self.env_name=='HalfCheetah-v3':
            for i in range(size[0]):
                tmp = self.HC_O_Projection(torch.tensor(action[i]),torch.tensor(state[i]))
                ret[i] = tmp
        elif self.env_name=='Hopper-v2':
            for i in range(size[0]):
                tmp = self.H_M_Projection(torch.tensor(action[i]),torch.tensor(state[i]))
                ret[i] = tmp
        else:
            for i in range(size[0]):
                tmp = self.M_O_Projection(torch.tensor(action[i]),torch.tensor(state[i]))
                ret[i] = tmp
        return ret

    def HC_O_Projection(self, action, state):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model(env=env) as half_m:
                neta1 = action[0]
                neta2 = action[1]
                neta3 = action[2]
                neta4 = action[3]
                neta5 = action[4]
                neta6 = action[5]
                w1 = state[11]
                w2 = state[12]
                w3 = state[13]
                w4 = state[14]
                w5 = state[15]
                w6 = state[16]
                a1 = half_m.addVar(lb=-1, ub=1, name="a1", vtype=GRB.CONTINUOUS)
                a2 = half_m.addVar(lb=-1, ub=1, name="a2", vtype=GRB.CONTINUOUS)
                a3 = half_m.addVar(lb=-1, ub=1, name="a3", vtype=GRB.CONTINUOUS)
                a4 = half_m.addVar(lb=-1, ub=1, name="a4", vtype=GRB.CONTINUOUS)
                a5 = half_m.addVar(lb=-1, ub=1, name="a5", vtype=GRB.CONTINUOUS)
                a6 = half_m.addVar(lb=-1, ub=1, name="a6", vtype=GRB.CONTINUOUS)
                v = half_m.addVar(ub=self.constraint_val, name="v")
                u1 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u1")
                u2 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u2")
                u3 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u3")
                u4 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u4")
                u5 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u5")
                u6 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u6")
                abs_u1 = half_m.addVar(ub=20, name="abs_u1")
                abs_u2 = half_m.addVar(ub=20, name="abs_u2")
                abs_u3 = half_m.addVar(ub=20, name="abs_u3")
                abs_u4 = half_m.addVar(ub=20, name="abs_u4")
                abs_u5 = half_m.addVar(ub=20, name="abs_u5")
                abs_u6 = half_m.addVar(ub=20, name="abs_u6")
                obj = (a1-neta1)**2 + (a2-neta2)**2 + (a3-neta3)**2 + \
                    (a4-neta4)**2 + (a5-neta5)**2 + (a6-neta6)**2
                half_m.setObjective(obj, GRB.MINIMIZE)

                half_m.addConstr(u1 == a1*w1)
                half_m.addConstr(u2 == a2*w2)
                half_m.addConstr(u3 == a3*w3)
                half_m.addConstr(u4 == a4*w4)
                half_m.addConstr(u5 == a5*w5)
                half_m.addConstr(u6 == a6*w6)
                half_m.addConstr(abs_u1 == (gp.abs_(u1)))
                half_m.addConstr(abs_u2 == (gp.abs_(u2)))
                half_m.addConstr(abs_u3 == (gp.abs_(u3)))
                half_m.addConstr(abs_u4 == (gp.abs_(u4)))
                half_m.addConstr(abs_u5 == (gp.abs_(u5)))
                half_m.addConstr(abs_u6 == (gp.abs_(u6)))
                half_m.addConstr((abs_u1 + abs_u2 + abs_u3 +
                                abs_u4 + abs_u5 + abs_u6) == v)

                half_m.optimize()
                return torch.tensor([a1.X, a2.X, a3.X, a4.X, a5.X, a6.X])

    def M_O_Projection(self, action, state):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model(env=env) as half_m:
                neta1 = action[0]
                neta2 = action[1]
                w1 = state[2]
                w2 = state[3]
                a1 = half_m.addVar(lb=-1, ub=1, name="a1", vtype=GRB.CONTINUOUS)
                a2 = half_m.addVar(lb=-1, ub=1, name="a2", vtype=GRB.CONTINUOUS)
                v = half_m.addVar(ub=self.constraint_val, name="v")
                u1 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u1")
                u2 = half_m.addVar(lb=-gp.GRB.INFINITY, name="u2")
                abs_u1 = half_m.addVar(ub=20, name="abs_u1")
                abs_u2 = half_m.addVar(ub=20, name="abs_u2")
                obj = (a1-neta1)**2 + (a2-neta2)**2
                half_m.setObjective(obj, GRB.MINIMIZE)

                half_m.addConstr(u1 == a1*w1)
                half_m.addConstr(u2 == a2*w2)
                half_m.addConstr(abs_u1 == (gp.abs_(u1)))
                half_m.addConstr(abs_u2 == (gp.abs_(u2)))
                half_m.addConstr((abs_u1 + abs_u2) == v)

                half_m.optimize()
                return torch.tensor([a1.X, a2.X])

    def H_M_Projection(self, action, state):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model(env=env) as hop_m:
                neta1 = action[0]
                neta2 = action[1]
                neta3 = action[2]
                w1 = state[8]
                w2 = state[9]
                w3 = state[10]
                a1 = hop_m.addVar(lb=-1, ub=1, name="a1", vtype=GRB.CONTINUOUS)
                a2 = hop_m.addVar(lb=-1, ub=1, name="a2", vtype=GRB.CONTINUOUS)
                a3 = hop_m.addVar(lb=-1, ub=1, name="a3", vtype=GRB.CONTINUOUS)
                v = hop_m.addVar(ub=self.constraint_val, name="v")
                u1 = hop_m.addVar(lb=-gp.GRB.INFINITY, name="u1")
                u2 = hop_m.addVar(lb=-gp.GRB.INFINITY, name="u2")
                u3 = hop_m.addVar(lb=-gp.GRB.INFINITY, name="u3")
                abs_u1 = hop_m.addVar(ub=20, name="abs_u1")
                abs_u2 = hop_m.addVar(ub=20, name="abs_u2")
                abs_u3 = hop_m.addVar(ub=20, name="abs_u3")
                obj = (a1-neta1)**2 + (a2-neta2)**2 + (a3-neta3)**2
                hop_m.setObjective(obj, GRB.MINIMIZE)

                hop_m.addConstr(u1 == a1*w1)
                hop_m.addConstr(u2 == a2*w2)
                hop_m.addConstr(u3 == a3*w3)
                hop_m.addConstr(abs_u1 == (gp.max_(u1,0)))
                hop_m.addConstr(abs_u2 == (gp.max_(u2,0)))
                hop_m.addConstr(abs_u3 == (gp.max_(u3,0)))
                hop_m.addConstr((abs_u1 + abs_u2 + abs_u3) == v)

                hop_m.optimize()
                return torch.tensor([a1.X, a2.X, a3.X])

    def original_Projection(self, action):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model(env=env) as reacher_m:
                neta1 = action[0]
                neta2 = action[1]
                neta3 = action[2]
                neta4 = action[3]
                neta5 = action[4]
                neta6 = action[5]
                neta7 = action[6]
                a1 = reacher_m.addVar(lb=-20, ub=20, name="a1", vtype=GRB.CONTINUOUS)
                a2 = reacher_m.addVar(lb=-20, ub=20, name="a2", vtype=GRB.CONTINUOUS)
                a3 = reacher_m.addVar(lb=-20, ub=20, name="a3", vtype=GRB.CONTINUOUS)
                a4 = reacher_m.addVar(lb=-20, ub=20, name="a4", vtype=GRB.CONTINUOUS)
                a5 = reacher_m.addVar(lb=-20, ub=20, name="a5", vtype=GRB.CONTINUOUS)
                a6 = reacher_m.addVar(lb=-20, ub=20, name="a6", vtype=GRB.CONTINUOUS)
                a7 = reacher_m.addVar(lb=-20, ub=20, name="a7", vtype=GRB.CONTINUOUS)
                obj = (a1-neta1)**2 + (a2-neta2)**2 + (a3-neta3)**2 + (a4-neta4)**2 + (a5-neta5)**2 + (a6-neta6)**2 + (a7-neta7)**2
                reacher_m.setObjective(obj, GRB.MINIMIZE)

                reacher_m.addConstr((a1**2 + a2**2 + a3**2 + a4**2 + a5**2 + a6**2 + a7**2) <= self.constraint_val)

                reacher_m.optimize()

                return torch.tensor([a1.X, a2.X, a3.X, a4.X, a5.X, a6.X, a7.X])

    def Projection(self, actions):
        if self.constraint_type=='box':
            proj_actions = torch.clamp(actions,min=-self.constraint_val,max=self.constraint_val)
        elif self.constraint_type=='l2':
            proj_actions = self.L2_vec_Projection(actions)
        elif self.constraint_type=='state':
            proj_actions = self.State_vec_Projection(actions,self.cur_obs)
        return proj_actions
    
    def step_async(self, actions):
        if isinstance(actions, torch.LongTensor):
            # Squeeze the dimension for discrete actions
            actions = actions.squeeze(1)
        if self.constraint_type != 'no':
            actions = self.Projection(actions)
        actions = actions.cpu().numpy()
        self.venv.step_async(actions)

    def _trans_obs(self, obs):
        # Support for dict observations
        def _convert_obs(x):
            x = self._data_convert(x)
            x = torch.Tensor(x)
            x = x.to(self.device)
            return x
        if isinstance(obs, dict):
            for k in obs:
                obs[k] = _convert_obs(obs[k])
        else:
            obs = _convert_obs(obs)
        return obs

    def step_wait(self):
        obs, reward, done, info = self.venv.step_wait()
        
        obs = self._trans_obs(obs)
        self.cur_obs = obs
        reward = torch.Tensor(reward).unsqueeze(dim=1)
        # Reward is sometimes a Double. Observation is considered to always be
        # float32
        reward = reward.float()
        return obs, reward, done, info


class VecNormalize(VecNormalize_):
    def __init__(self, *args, **kwargs):
        super(VecNormalize, self).__init__(*args, **kwargs)
        self.training = True

    def _obfilt(self, obs, update=True):
        if not isinstance(obs, dict) and rutils.is_dict_obs(self.observation_space):
            obs = {'observation': obs}

        if self.ob_rms_dict:
            for k, ob_rms in self.ob_rms_dict.items():
                if k is None:
                    if self.training and update:
                        ob_rms.update(obs)
                    obs = np.clip((obs - ob_rms.mean) /
                                  np.sqrt(ob_rms.var + self.epsilon),
                                  -self.clipob, self.clipob)
                else:
                    if k not in obs:
                        continue
                    if self.training and update:
                        ob_rms.update(obs[k])
                    obs[k] = np.clip((obs[k] - ob_rms.mean) /
                                  np.sqrt(ob_rms.var + self.epsilon),
                                  -self.clipob, self.clipob)
            return obs
        else:
            return obs

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


# Derived from
# https://github.com/openai/baselines/blob/master/baselines/common/vec_env/vec_frame_stack.py
class VecPyTorchFrameStack(VecEnvWrapper):
    """
    For now, this will only stack the "observation" key in dictionary
    observation spaces.
    """

    def __init__(self, venv, nstack, device):
        self.venv = venv
        self.nstack = nstack

        ob_space = rutils.get_obs_space(venv.observation_space)

        self.stacked_obs = rutils.StackHelper(ob_space.shape, nstack, device, venv.num_envs)
        new_obs_space = rutils.update_obs_space(
                venv.observation_space,
                rutils.reshape_obs_space(ob_space, self.stacked_obs.get_shape()))

        VecEnvWrapper.__init__(self, venv, observation_space=new_obs_space)

    def step_wait(self):
        obs, rews, news, infos = self.venv.step_wait()

        stacked_obs, infos = self.stacked_obs.update_obs(
                rutils.get_def_obs(obs), news, infos)

        obs = rutils.set_def_obs(obs, stacked_obs)
        return obs, rews, news, infos

    def reset(self):
        obs = self.venv.reset()
        stacked_obs = self.stacked_obs.reset(rutils.get_def_obs(obs))
        obs = rutils.set_def_obs(obs, stacked_obs)
        return obs

    def close(self):
        self.venv.close()
