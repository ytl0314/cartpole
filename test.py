import os
import gym
import torch
import torch.nn.functional as F

# =========================
class PolicyNet(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.softmax(self.fc2(x), dim=1)
        return x

# =========================
class PPO:
    def __init__(self, state_dim, hidden_dim, action_range, device):
        self.actor = PolicyNet(state_dim, hidden_dim, action_range).to(device)

    def take_action(self, state, device):
        state = torch.tensor(state, dtype=torch.float).to(device).unsqueeze(0)
        with torch.no_grad():
            probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

# =========================
if __name__ == "__main__":
   
    state_dim = 4
    hidden_dim = 128
    action_range = 2
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    env_name = 'CartPole-v0'
    env = gym.make(env_name, render_mode='human')

    agent = PPO(state_dim, hidden_dim, action_range, device)

    checkpoint = torch.load('./model/catepole_model.pt', map_location=device)
    if 'actor' in checkpoint:  # PPO保存的是actor和critic
        agent.actor.load_state_dict(checkpoint['actor'])
    else:  
       
        actor_state_dict = {k.replace("actor.", ""): v for k, v in checkpoint.items() if k.startswith("actor.")}
        agent.actor.load_state_dict(actor_state_dict)

    agent.actor.eval()

    for ep in range(5):
        state, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = agent.take_action(state, device)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        print(f"Test Episode {ep+1}: Reward = {total_reward}")

    env.close()
