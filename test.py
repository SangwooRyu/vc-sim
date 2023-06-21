
import argparse
from tqdm import tqdm

import time
import json
import vc_env
import torch
import gymnasium as gym

from ppo.PPOAgent import PPO
from ppo.storage import Storage

parser = argparse.ArgumentParser(description='Video Conf Simulation Test')
parser.add_argument('--rl_model_path', default='')
args = parser.parse_args()

TEST_DATA_PATH = "./data/"

if __name__ == "__main__":
    device = torch.device("cpu")
    timestr = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())

    env = gym.make('VideoConf-v0')
    env.set_device(device)
    env.reset()

    state_dim = len(gym.spaces.utils.flatten(env.observation_space, env.observation_space.sample()))
    action_dim = env.action_space.n
    
    # Set RL Agent
    agent = PPO(state_dim, action_dim, args.rl_model_path)
    storage = Storage()

    with torch.no_grad():
        # Stable test data
        print("Evaluating model with stable test data..\n")
        with open(f"{TEST_DATA_PATH}/test_data-stable.json", "r") as fp:
            data = json.load(fp)
            data_len = len(data)

            score_cnt = 0
            correct_cnt = 0
            loose_cnt = 0

            for idx in tqdm(range(data_len)):
                state_ = data[idx][0]
                gt_action = data[idx][1]
                state = torch.Tensor(state_)
                action = agent.select_action(state, storage, False)

                diff = 1 if action > gt_action else (gt_action - action) / action_dim
                score = 1 - diff
                score_cnt += score
                if gt_action == action:
                    correct_cnt += 1
                if action >= gt_action - 1 and action <= gt_action + 1:
                    loose_cnt += 1

            acc = 100 * (score_cnt / data_len)
            c_acc = 100 * (correct_cnt / data_len)
            l_acc = 100 * (loose_cnt / data_len)
            print(f"\nAccuracy (Distance score) : {acc}%")
            print(f"Accuracy (Exact match) : {c_acc}%")
            print(f"Accuracy (Loose match) : {l_acc}%\n")

        # Mixed test data
        print("Evaluating model with mixed test data..\n")
        with open(f"{TEST_DATA_PATH}/test_data-mixed.json", "r") as fp:
            data = json.load(fp)
            data_len = len(data)

            score_cnt = 0
            correct_cnt = 0
            loose_cnt = 0

            for idx in tqdm(range(data_len)):
                state_ = data[idx][0]
                gt_action = data[idx][1]
                state = torch.Tensor(state_)
                action = agent.select_action(state, storage, False)

                diff = 1 if action > gt_action else (gt_action - action) / action_dim
                score = 1 - diff
                score_cnt += score
                if gt_action == action:
                    correct_cnt += 1
                if action >= gt_action - 1 and action <= gt_action + 1:
                    loose_cnt += 1

            acc = 100 * (score_cnt / data_len)
            c_acc = 100 * (correct_cnt / data_len)
            l_acc = 100 * (loose_cnt / data_len)
            print(f"\nAccuracy (Distance score) : {acc}%")
            print(f"Accuracy (Exact match) : {c_acc}%")
            print(f"Accuracy (Loose match) : {l_acc}%\n")

    print("End!")
