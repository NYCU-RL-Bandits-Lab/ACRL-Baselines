import d4rl
from rlf.envs.env_interface import get_env_interface
import torch
import matplotlib.pyplot as plt
import cv2
import tqdm

expert_path = "./expert_datasets/maze2d_100.pt"
expert_data = torch.load(expert_path)

env_name = "maze2d-medium-img-v2"
env_interface = get_env_interface(env_name, 1)
env = env_interface.create_from_id(env_interface, env_name)
env.reset_target = True


data_size = expert_data["obs"].shape[0]
new_expert = {"done": expert_data["done"],
              "obs": torch.zeros((data_size, 500, 500, 3), dtype=torch.int8),
              "next_obs": torch.zeros((data_size, 500, 500, 3), dtype=torch.int8),
              "actions": expert_data["actions"]
              }

# This is extremely important! Don't delete these three lines
env.reset_model_(expert_data["obs"][0])
env.set_marker()
img = env.render('rgb_array')

init_traj = True
for i, state in tqdm.tqdm(enumerate(expert_data["obs"]), total=len(expert_data["done"])):
    env.reset_model_(state)
    env.set_marker()
    img = env.render('rgb_array')
    new_expert["obs"][i] = torch.from_numpy(img.copy())
    if not init_traj:
        new_expert["next_obs"][i-1] = new_expert["obs"][i]
    if new_expert["done"][i] == 1:
        new_expert["next_obs"][i] = new_expert["obs"][i]
        init_traj = True
    else:
        init_traj = False
    
    # video.write(img)
    # if i > 90:
    #     break
# video.release()

torch.save(new_expert, "maze2d_image_100.pt")

