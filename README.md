# Video Conferencing Simulator

## How to set up Anaconda environment
- Using environment.yml file

```shell
conda env create -f environment.yml
conda activate vc-sim
pip install -e vc-env
```

- Manual install

```shell
conda create -n vc-sim python=3.9
conda activate vc-sim
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cpuonly -c pytorch
conda install -c conda-forge matplotlib
conda install -c conda-forge tqdm
pip install -e vc-env
```

## How to run
```shell
# Training
python main.py --use_gan_start --max_iteration=337500

# Demo
python main.py --run_demo
```