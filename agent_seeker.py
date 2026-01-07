import torch
import random
import numpy as np
from collections import deque
from model_seeker import Linear_QNet, QTrainer
from settings import *

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class SeekerTrainer:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 
        self.gamma = 0.9 
        self.memory = deque(maxlen=MAX_MEMORY) 
        self.model = Linear_QNet(7, 256, 3) 
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.eps_start = EPS_START
        self.eps_min = EPS_MIN
        target = EPS_TARGET_EPISODES if EPS_TARGET_EPISODES > 0 else 1
        self.decay = (self.eps_min / self.eps_start) ** (1.0 / target)
        # try loading existing model weights
        candidates = ['model_seeker.pth', 'seeker_model.pth']
        for fn in candidates:
            try:
                if self.model.load(fn):
                    print(f'Loaded seeker model from ./model/{fn}')
                    break
            except Exception:
                pass

    def get_state(self, game, i):
        return game.get_seeker_state(i)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            sample = random.sample(self.memory, BATCH_SIZE)
        else:
            sample = self.memory
        states, actions, rewards, next_states, dones = zip(*sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        final_move = [0, 0, 0]
        eps = max(self.eps_min, self.eps_start * (self.decay ** self.n_games))
        if random.random() < eps:
            move = random.randint(0, 2)
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
        final_move[move] = 1
        return final_move