import os
import sys
import time
import random
random.seed(time.time())

##### Funtion to read a file #####
def fileRead(file_name):
    # print(f"Reading file: {file_name}")
    f = open(file_name, mode='rt')

    temp_arr = list()
    timestamp_list = list()
    throughput_list = list()

    while True:
        line = f.readline()
        if not line:
            break
        else:
            line = line.strip('\n')
            temp_arr = line.split()
            if len(temp_arr) != 2:
                # print(f"data format error in line: {line}")
                continue
            timestamp_list.append(float(temp_arr[0]))
            throughput_list.append(float(temp_arr[1]))

    return (timestamp_list, throughput_list)


class NetworkEmulator:
    def __init__(self, trace_dir):
        self.traces = sorted(os.listdir(trace_dir), key=lambda x: x[::-1])
        random.shuffle(self.traces)

        self.trace_dir = trace_dir
        self.load_new_trace = True
        self.current_trace = None
        self.current_file_idx = 0
        self.current_timestamp_idx = 0

    def get_bw(self):
        current_file = self.traces[self.current_file_idx % len(self.traces)]
        file_path = self.trace_dir + current_file

        if self.load_new_trace:
            self.current_trace = fileRead(file_path)
            self.load_new_trace = False

        trace_len = len(self.current_trace[1])
        return_bw = self.current_trace[1][self.current_timestamp_idx]
        self.current_timestamp_idx += 1
        if self.current_timestamp_idx >= trace_len:
            self.current_timestamp_idx = 0
            self.current_file_idx += 1
            self.load_new_trace = True

        return return_bw