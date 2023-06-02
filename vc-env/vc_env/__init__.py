from gymnasium.envs.registration import register

register(
     id="VideoConf-v0",
     entry_point="vc_env.envs:VideoConfEnv",
)