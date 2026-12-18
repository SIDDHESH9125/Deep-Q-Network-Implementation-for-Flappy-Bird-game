from collections import deque
import random

class Replaymemory():
    def __init__(self,maxLen,seed=None):
        self.memory=deque([],maxlen=maxLen)

    def append(self,new_exp): # add new exp
        self.memory.append(new_exp)

    def sample(self,sample_size):  # sample random exp
        return random.sample(self.memory , sample_size)

    #Curr buffer size
    def __len__(self):
        return len(self.memory)    