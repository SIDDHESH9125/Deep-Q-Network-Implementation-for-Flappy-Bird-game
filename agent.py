import flappy_bird_gymnasium
import gymnasium
from dqn import DQN
from experience_replay import Replaymemory
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import yaml 
import random
import os
import argparse

#device recognition

if torch.backends.mps.is_available():
    device="mps"
elif torch.cuda.is_available():
    device="cuda"
else:
    device="cpu"

RUNS_DIR="runs"
os.makedirs(RUNS_DIR , exist_ok = True)

class Agent():
    def __init__(self, param_set):
       self.param_set=param_set

       with open("params.yaml","r") as f :
           all_params_set = yaml.safe_load(f)
           params = all_params_set[param_set]

       self.alpha = params["alpha"]
       self.gamma = params["gamma"]

       self.epsilon_init = params["epsilon_init"]
       self.epsilon_min = params["epsilon_min"]
       self.epsilon_decay = params["epsilon_decay"]

       self.replay_memory_size = params["replay_memory_size"]
       self.mini_batch_size = params["mini_batch_size"]

       self.network_sync_rate = params["network_sync_rate"]
       self.reward_threshold = params["reward_threshold"]
       
       self.loss_fn= nn.MSELoss()
       self.optimizer = None

       self.LOG_FILE = os.path.join(RUNS_DIR ,f"{self.param_set}.log")
       self.MODEL_FILE = os.path.join(RUNS_DIR ,f"{self.param_set}.pt")

    def run(self, is_training=True, render=False):
        env = gymnasium.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states=env.observation_space.shape[0]  #input dimensiuons
        action_states=env.action_space.n #output dimensions

        policy_dqn=DQN(num_states , action_states).to(device)

        if is_training:
            memory=Replaymemory(self.replay_memory_size)
            epsilon=self.epsilon_init

            target_dqn=DQN(num_states,action_states).to(device)

            # add wt & bias vals from poilicy => target
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps=0
            self.optimizer=optim.Adam(policy_dqn.parameters() , lr=self.alpha)
            best_reward = float("-inf")

        else :
            # Load best POlicy model for testing
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()


        # RL TRAINING
        for episode in itertools.count():

            state, _ = env.reset()
            state = torch.tensor(state , dtype=torch.float , device=device)
            episode_rewards =0
            terminated = False

            while not terminated:

                #epsilon - greedy policy
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()  #explore
                    action = torch.tensor(action , dtype=torch.long , device=device)
                else:
                    with torch.no_grad():
                        action=policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()  #expolit  

               #take action
                next_state, reward, terminated, _, _ = env.step(action.item())
                episode_rewards += reward

                # Tensor create
                reward = torch.tensor(reward , dtype=torch.float , device=device)
                next_state = torch.tensor(next_state , dtype=torch.float , device=device)

                if is_training:
                    memory.append([state, action , next_state , reward , terminated])
                    steps += 1

                state = next_state
                
            print(f" episode: {episode +1} & total reward = {episode_rewards}")

            #epsilon decay
            if is_training:
                epsilon = max(epsilon * self.epsilon_decay , self.epsilon_min)

                # Save best model and add logs 
                if episode_rewards > best_reward :
                    log_msg = f"best reward={episode_rewards} for episode :{episode+1}"

                    with open(self.LOG_FILE,"a") as f:
                        f.write(log_msg)
                    torch.save(policy_dqn.state_dict() ,self.MODEL_FILE)   
                    best_reward = episode_rewards

            if is_training and len(memory) > self.mini_batch_size :
                # sample 
                mini_batch = memory.sample(self.mini_batch_size)

                self.optimize(mini_batch, policy_dqn, target_dqn)

                #sync the network
                if steps > self.network_sync_rate :
                    target_dqn.load_state_dict(policy_dqn.state_dict())    
                    steps= 0

    # Training of NN
    def optimize(self, mini_batch ,policy_dqn , target_dqn):

        #get batch of experiences
        states , actions ,next_states, rewards , terminations = zip(*mini_batch) 

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calc target Q values - if terminations = true => zero
        with torch.no_grad():
            target_q = rewards + (1- terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]


        # calc y pred i.e curr Q val
        curr_q = policy_dqn(states).gather(dim=1 , index = actions.long().unsqueeze(1)).squeeze(1)

        #compute loss
        loss = self.loss_fn(curr_q , target_q)

        #optimize model

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description= 'Train or test model')
    parser.add_argument('hyperparameters' , help='')
    parser.add_argument('--train' , help= 'Training Mode' ,action= 'store_true')
    args = parser.parse_args()

    dql=Agent(param_set = args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False , render=True)
