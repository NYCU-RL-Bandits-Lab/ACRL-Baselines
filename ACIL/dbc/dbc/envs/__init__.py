from gym.envs.registration import register

register(
    id='AntGoal-v0',
    entry_point='dbc.envs.ant:AntGoalEnv',
    max_episode_steps=50,
    )
register(
    id='MBRLReacher3D-v0',
    entry_point='dbc.envs.reacher3d:Reacher3DEnv',
    max_episode_steps=150,
    )

register(
    id='MBRLPusher-v0',
    entry_point='dbc.envs.pusher:PusherEnv',
    max_episode_steps=100,
    )
