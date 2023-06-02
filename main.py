
import argparse
from tqdm import tqdm
from datetime import datetime

import vc_env
import torch
import gymnasium as gym

from ppo.PPOAgent import PPO
from ppo.storage import Storage

from traffic_generator.model import LSTMGenerator, LSTMPredictor

parser = argparse.ArgumentParser(description='Video Conf Simulation')
parser.add_argument('--num_participant', default=4)
parser.add_argument('--rl_model_path', default='')
parser.add_argument('--traffic_model_path', default='./traffic_generator/checkpoints')
parser.add_argument('--max_iteration', default=337500)
parser.add_argument('--update_interval', default=1000)
parser.add_argument('--use_gan_start', default=False, action=argparse.BooleanOptionalAction)
args = parser.parse_args()

if __name__ == "__main__":
    device = torch.device("cpu")
    env = gym.make('VideoConf-v0')
    env.set_device(device)
    env.reset()

    state_dim = len(gym.spaces.utils.flatten(env.observation_space, env.observation_space.sample()))
    action_dim = env.action_space.n
    
    # Set RL Agent
    agent = PPO(state_dim, action_dim, args.rl_model_path)

    current_timestep = env.reset_timestep()
    storages = {}
    
    for i in range(args.num_participant):
        env.add_new_participant(i)
        storages[i] = Storage()

    # Set Initial Traffic Generator for VideoConf
    if args.use_gan_start:
        generator_nz = 100
        generator_data_dim = env.num_observation_type
        generator_condition_dim = 1 + action_dim
        generator_input_dim = generator_nz + generator_data_dim + generator_condition_dim
        generator_hidden_dim = 256
        generator_n_layers = 2
        traffic_generator = LSTMGenerator(device, in_dim=generator_input_dim, out_dim=generator_data_dim, 
                                    hidden_dim=generator_hidden_dim, n_layers=generator_n_layers).to(device)
        traffic_generator.load_state_dict(torch.load(f'{args.traffic_model_path}/generator.pt', map_location=device))
        env.set_generate_model(traffic_generator, generator_nz)

    # Set Traffic Predictor for VideoConf
    predictor_data_dim = env.num_observation_type
    predictor_condition_dim = 1 + action_dim
    predictor_input_dim = predictor_data_dim + predictor_data_dim + predictor_condition_dim
    predictor_n_layers = 5
    traffic_predictor = LSTMPredictor(device, in_dim=predictor_input_dim, condition_dim=predictor_condition_dim, 
                                                out_dim=predictor_data_dim, n_layers=predictor_n_layers).to(device)
    traffic_predictor.load_state_dict(torch.load(f'{args.traffic_model_path}/predictor.pt', map_location=device))
    env.set_predict_model(traffic_predictor)

    for num_iter in tqdm(range(args.max_iteration)):
        for i in range(args.num_participant):
            env.set_participant(i)
            state = env.construct_obs()
            action = agent.select_action(state, storages[i], True)
            
            obs, reward, _, _, _ = env.step(action)
            storages[i].rewards.append(reward)

            if current_timestep >= args.update_interval:
                agent.update(storages[i], state)   

        if current_timestep < args.update_interval:
            current_timestep = env.increase_timestep()
        else:
            current_timestep = env.reset_timestep()

    print("Training Completed!")
    agent.save_model("./model/")

    print("End!")
