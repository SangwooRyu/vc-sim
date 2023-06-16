
import numpy as np
import copy
import gymnasium as gym
from gymnasium import spaces
import torch

from .NetworkEmulator import NetworkEmulator

MIN_RTT_MS = 0
MAX_RTT_MS = 1000

MIN_LOSS = 0.0
MAX_LOSS = 1.0

MIN_JITTER_MS = 1
MAX_JITTER_MS = 20

# This is from data statistics
NORM_PARAM = {
    'max': [3.1368,  0.7699,  1.0000, 20.0000],
    'min': [0., 0., 0., 1.],
    'c_max': 5.0,
    'c_min': 0.01,
    'delta_mean': [-7.4444e-05,  8.0010e-06,  4.7787e-05,  2.5061e-04],
    'delta_std': [0.0558, 0.0074, 0.2658, 0.1487]
}

NORM_PARAM_OLD = {
    'max': [3.1368,  0.6864,  1.0000, 20.0000],
    'min': [0.0000e+00, -1.5627e-04,  0.0000e+00,  1.0000e+00],
    'c_max': 5.0,
    'c_min': 0.01,
    'delta_mean': [-6.0975e-05,  5.0973e-05,  4.8246e-04,  5.1406e-04],
    'delta_std': [0.0697, 0.0173, 0.2859, 0.1630]
}

OBSERVATIONS = [
    'delay',
    'bandwidth',
    'throughput',
    'jitter',
    'packetLoss',
    'action'
]

def normalize(x, max_label, min_label):
    np_x = np.array(x)
    max_param = np.array(NORM_PARAM[max_label])
    min_param = np.array(NORM_PARAM[min_label])

    return ((2 * (np_x - min_param)) / (max_param - min_param) - 1).tolist()

def denormalize(x, max_label, min_label):
    np_x = np.array(x)
    max_param = np.array(NORM_PARAM[max_label])
    min_param = np.array(NORM_PARAM[min_label])
    return (0.5 * (np_x * max_param - np_x * min_param + max_param + min_param)).tolist()

def clip(value, min_val, max_val):
    return max(min(max_val, value), min_val)

def calculate_norm_delay(value):
    value = clip(value, MIN_RTT_MS, MAX_RTT_MS)
    return (value - MIN_RTT_MS) / (MAX_RTT_MS - MIN_RTT_MS)


class VideoConfEnv(gym.Env):
    def __init__(self):
        # 0 is (180p, 7.5fps) and 18 is (720p, 30fps)
        self.layer_type = [0, 1, 2, 8, 9, 10, 16, 17, 18]
        self.num_observation_type = 4
        self.history_size = 5

        self.action_space = spaces.Discrete(len(self.layer_type))
        self.observation_space = spaces.utils.flatten_space(
                                    spaces.Tuple((
                                        # spaces.Box(low = 0, high = 1, shape=(self.history_size, )), # packet loss
                                        spaces.Box(low = MIN_RTT_MS, high = MAX_RTT_MS, shape=(self.history_size, )), # delay
                                        spaces.Box(low = MIN_JITTER_MS, high = MAX_JITTER_MS, shape=(self.history_size, )), # jitter
                                        spaces.Box(low = 0, high = np.inf, shape=(self.history_size, ))  # bandwidth
                                    ))
                                )
                                
        self.num_participant = 0
        self.participants = {}
        self.observations = {}
        
        self.reward_weight = [50, 50, 10, 30, 150]
        self.timestep = 0

        self.target_participant = 0
        self.predict_model = None
        self.generate_model = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        observation = self.observation_space.sample()
        info = {}

        return observation, info
    
    def set_device(self, device):
        self.device = device

    def set_predict_model(self, model):
        self.predict_model = model

    def set_generate_model(self, model, nz):
        self.generate_model = model

        # Here make initial observations using self.generate_model
        for i in range(self.num_participant):
            self.set_participant(i)
            seq_len = self.history_size
            noise = torch.randn(1, seq_len, nz).to(self.device)
            delta = (torch.randn(1, self.num_observation_type) + torch.Tensor(NORM_PARAM['delta_mean'])) * torch.Tensor(NORM_PARAM['delta_std'])
            delta = delta.view(1, 1, self.num_observation_type).repeat(1, seq_len, 1).to(self.device)
            condition = []
            actions = []
            bws = []
            for j in range(seq_len):
                bw = self.participants[self.target_participant]['trace'].get_bw() / (self.num_participant - 1)
                norm_bw = normalize(bw, 'c_max', 'c_min')
                c_row = [norm_bw] + [0.0] * self.action_space.n
                random_action = np.random.randint(self.action_space.n)
                c_row[random_action + 1] = 1.0
                bws.append(bw)
                actions.append(random_action)
                condition.append(c_row)
            condition = torch.Tensor([condition])
            noise = torch.cat((noise, condition, delta), dim=2).to(self.device).to(torch.float32)
            initial_traffic = self.generate_model(noise)
            initial_traffic = denormalize(initial_traffic[0].tolist(), 'max', 'min')

            for j in range(seq_len):
                self.update_observation(self.target_participant, 'delay', initial_traffic[j][2])
                self.update_observation(self.target_participant, 'packetLoss', clip(initial_traffic[j][1], MIN_LOSS, MAX_LOSS))
                self.update_observation(self.target_participant, 'jitter', initial_traffic[j][3])
                self.update_observation(self.target_participant, 'bandwidth', bws[j])
                self.update_observation(self.target_participant, 'prev_throughput', 0)
                self.update_observation(self.target_participant, 'throughput', initial_traffic[j][0])
                self.update_observation(self.target_participant, 'action', actions[j])
            

    def add_new_participant(self, pid, trace_dir):
        self.num_participant += 1
        self.participants[pid] = {
            'trace': NetworkEmulator(trace_dir)
        }
        self.observations[pid] = {}
        for typ in OBSERVATIONS:
            self.observations[pid][typ] = [0.0 for _ in range(self.history_size)]
    
    def update_observation(self, pid, obs_type, obs_val):
        if obs_type == "prev_throughput":
            self.observations[pid][obs_type] = copy.deepcopy(self.observations[pid]['throughput'])
        else:
            self.observations[pid][obs_type].insert(0, obs_val)
            self.observations[pid][obs_type].pop()

    def get_observation(self, pid):
        return self.observations[pid]
    
    def calculate_reward(self, pid):
        data = self.get_observation(pid)
        fluctuationPenalty = np.sum(np.abs(np.array(data['throughput']) - np.array(data['prev_throughput'])))
        overuse_arr = np.array(data['bandwidth']) - np.array(data['throughput'])
        overuse = np.abs(overuse_arr[overuse_arr < 0].sum())
        reward = self.reward_weight[0] * sum(data['throughput']) - \
                self.reward_weight[2] * sum(data['delay']) - \
                self.reward_weight[3] * fluctuationPenalty - \
                self.reward_weight[4] * overuse
        # print(data['bandwidth'], data['throughput'])
        # print(reward, overuse)
        return reward
    
    def increase_timestep(self):
        self.timestep += 1
        return self.timestep
    
    def reset_timestep(self):
        self.timestep = 0
        return self.timestep
    
    def get_network_state(self, bandwidth, action):
        norm_bandwidth = normalize(bandwidth, 'c_max', 'c_min')
        
        # Contruct model input
        data = self.get_observation(self.target_participant)
        seq_len = self.history_size - 1
        prev_seq = []
        prev_condition = []
        for i in reversed(range(seq_len)):
            row = [data['throughput'][i], data['packetLoss'][i], data['delay'][i], data['jitter'][i]]
            prev_seq.append(normalize(row, 'max', 'min'))

            c_row = [normalize(data['bandwidth'][i], 'c_max', 'c_min')] + [0.0] * self.action_space.n
            c_row[int(data['action'][i] + 1)] = 1.0
            prev_condition.append(c_row)
        prev_seq = torch.Tensor([prev_seq])
        delta = (prev_seq[:, -1] - prev_seq[:, 0]).view(1, 1, self.num_observation_type).repeat(1, seq_len, 1)
        prev_condition = torch.Tensor([prev_condition])

        model_input = torch.concat([prev_seq, delta, prev_condition], dim=2).to(self.device).to(torch.float32)
        next_condition = [norm_bandwidth] + [0.0] * self.action_space.n
        next_condition[action + 1] = 1.0
        next_condition = torch.Tensor([next_condition]).to(self.device).to(torch.float32)

        output = []
        with torch.no_grad():
            output = self.predict_model(model_input, next_condition)
            output = denormalize(output[0].tolist(), 'max', 'min')

        # Returning values
        throughput = output[0]
        packet_loss = clip(output[1], MIN_LOSS, MAX_LOSS)
        delay = output[2]
        jitter = output[3]

        return packet_loss, delay, jitter, bandwidth, throughput
    
    def construct_obs(self):
        # state_ = self.get_observation(self.target_participant)['packetLoss'] + \
        state_ =    self.get_observation(self.target_participant)['delay'] + \
                    self.get_observation(self.target_participant)['jitter'] + \
                    self.get_observation(self.target_participant)['bandwidth']
        state = torch.Tensor(state_)
        return state
    
    def set_participant(self, pid):
        self.target_participant = pid
    
    def step(self, action):
        current_bw = self.participants[self.target_participant]['trace'].get_bw() / (self.num_participant - 1)
        packet_loss, delay, jitter, bw, throughput = self.get_network_state(current_bw, action)
        # print(f"Participant {self.target_participant}: Avabile BW: {bw : 0.3f} and selected action {action} with throughput {throughput: 0.3f}, loss {packet_loss: 0.3f}, delay {delay: 0.3f}")
        
        # update observations
        self.update_observation(self.target_participant, 'delay', delay)
        self.update_observation(self.target_participant, 'packetLoss', packet_loss)
        self.update_observation(self.target_participant, 'jitter', jitter)
        self.update_observation(self.target_participant, 'bandwidth', bw)
        self.update_observation(self.target_participant, 'prev_throughput', 0)
        self.update_observation(self.target_participant, 'throughput', throughput)
        self.update_observation(self.target_participant, 'action', action)

        # construct state
        state = self.construct_obs()
        reward = self.calculate_reward(self.target_participant)
        terminated = False
        info = {}

        return state, reward, terminated, False, info