
import argparse
from tqdm import tqdm

import time
import vc_env
import torch
import gymnasium as gym
import numpy as np

from ppo.PPOAgent import PPO
from ppo.storage import Storage

from traffic_generator.model import LSTMGenerator, LSTMPredictor

import scienceplots
import matplotlib.pyplot as plt
plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 12})

parser = argparse.ArgumentParser(description='Video Conf Simulation')
parser.add_argument('--num_participant', default=4)
parser.add_argument('--rl_model_path', default='')
parser.add_argument('--traffic_model_path', default='./traffic_generator/checkpoints')
parser.add_argument('--max_iteration', default=337500)
parser.add_argument('--update_interval', default=500)
parser.add_argument('--use_gan_start', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--run_demo', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--live_training_curve', default=False, action=argparse.BooleanOptionalAction)
args = parser.parse_args()

TRAIN_DIR_PATH = "./traces/train_cut/"
DEMO_DIR_PATH = "./traces/test_one/"

if __name__ == "__main__":
    device = torch.device("cpu")
    timestr = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
    max_iteration = int(args.max_iteration)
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
        trace_path = TRAIN_DIR_PATH
        if args.run_demo:
            trace_path = DEMO_DIR_PATH
        env.add_new_participant(i, trace_path)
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

    count_arr = []
    reward_arr = []

    if args.run_demo:
        bw_arr = []
        throughput_arr = []

        plt.ion()
        figure, ax = plt.subplots(figsize=(10, 8))
        line1, = ax.plot(count_arr, bw_arr, label='Available BW')
        line2, = ax.plot(count_arr, throughput_arr, label='Throughput')
        ax.set_xlim(0, 500)
        ax.set_ylim(0, 1.5)
        plt.legend()

    if args.live_training_curve:
        plt.ion()
        figure, ax = plt.subplots(figsize=(10, 8))
        line, = ax.plot(count_arr, reward_arr, label='Average Reward')
        ax.set_xlim(0, max_iteration / args.update_interval + 10)
        # plt.legend()

    max_reward = float("-inf")
    inter_rewards = []
    for num_iter in tqdm(range(max_iteration)):
        for i in range(args.num_participant):
            env.set_participant(i)
            state = env.construct_obs()
            action = agent.select_action(state, storages[i], True)
            
            obs, reward, _, _, _ = env.step(action)
            storages[i].rewards.append(reward)

            if i == 0 and args.run_demo:
                count_arr.append(current_timestep)
                bw_arr.append(env.get_observation(i)['bandwidth'][0])
                throughput_arr.append(env.get_observation(i)['throughput'][0])
                line1.set_xdata(count_arr)
                line1.set_ydata(bw_arr)
                line2.set_xdata(count_arr)
                line2.set_ydata(throughput_arr)
                figure.canvas.draw()
                figure.canvas.flush_events()

            if current_timestep >= args.update_interval:
                avg_reward = agent.update(storages[i], state)
                inter_rewards.append(avg_reward)

        if current_timestep < args.update_interval:
            current_timestep = env.increase_timestep()
        else:
            current_timestep = env.reset_timestep()
            avg_reward = np.mean(inter_rewards)
            reward_arr.append(avg_reward)
            if avg_reward > max_reward:
                agent.save_model("./model/", timestr, 'best')
                max_reward = avg_reward
            inter_rewards = []
            if args.run_demo:
                break
            if args.live_training_curve:
                count_arr.append(int(num_iter / args.update_interval))
                line.set_xdata(count_arr)
                line.set_ydata(reward_arr)

                # ax.set_xlim(0, num_iter + 100)
                ax.set_ylim(min(reward_arr) - 50, max(reward_arr) + 50)
                figure.canvas.draw()
                figure.canvas.flush_events()

    if args.run_demo:
        figure.canvas.draw()
        plt.show(block=False)
        plt.pause(5)
    else:
        print("Training Completed!")
        agent.save_model("./model/", timestr)
                
        count_arr = range(len(reward_arr))
        figure, ax = plt.subplots(figsize=(10, 8))
        line, = ax.plot(count_arr, reward_arr, label='Average Reward')
        ax.set_xlim(0, len(count_arr) + 10)
        ax.set_ylim(min(reward_arr) - 50, max(reward_arr) + 50)
        plt.xlabel("Number of Updates")
        plt.ylabel("Average Reward")
        plt.savefig(f'./result/reward_{timestr}.png', dpi=300, format='png')
        plt.clf()

    print("End!")
