from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
import torch
import seaborn as sns
expert = torch.load('expert_datasets/v2_maze2d-umaze-blackroom-v0.pt')
accase = torch.load('hihib.pth')
dtw_case = torch.load('maze2d_blackroom_05l2.pth')
vgg = loadmat('align_data.mat')

expert_obs1 = expert['obs'][0:120,:2].cpu().numpy()[14::15]
expert_obs2 = expert['obs'][377:499,:2].cpu().numpy()[14::15]
expert_obs3 = expert['obs'][245:377,:2].cpu().numpy()[10::15]

accase_obs1 = accase['obs'].squeeze(1)[:250,:2].cpu().numpy()[::15]
accase_obs2 = accase['obs'].squeeze(1)[750:1000,:2].cpu().numpy()[::15]
accase_obs3 = accase['obs'].squeeze(1)[500:750,:2].cpu().numpy()[::15]

dtw_obs_ = vgg['observations'][0]
dtw_obs1 = dtw_obs_[80][::15,:2]
dtw_obs2 = dtw_obs_[83][::15,:2]
dtw_obs3 = dtw_obs_[82][::15,:2]

colors = sns.color_palette("tab10")

plt.figure(figsize=(8, 8))
plt.xlim(0, 5) 
plt.ylim(0, 5) 
x = expert_obs1[:,0]
y = expert_obs1[:,1]
plt.scatter(x,y,color=colors[0],s=100,alpha=0.6)
plt.plot(x, y, color=colors[0], linestyle='-', label='Line',lw=3,alpha=0.6)
x = expert_obs2[:,0]
y = expert_obs2[:,1]
plt.scatter(x,y,color=colors[1],s=100,alpha=0.6)
plt.plot(x, y, color=colors[1], linestyle='-', label='Line',lw=3,alpha=0.6)
x = expert_obs3[:,0]
y = expert_obs3[:,1]
plt.scatter(x,y,color=colors[2],s=100,alpha=0.6)
plt.plot(x, y, color=colors[2], linestyle='-', label='Line',lw=3,alpha=0.6)
plt.savefig('maze2d-blackroom-expert2.jpg')
plt.clf()

plt.figure(figsize=(8, 8))
plt.xlim(0, 5) 
plt.ylim(0, 5) 
x = accase_obs1[:,0]
y = accase_obs1[:,1]
plt.scatter(x,y,color=colors[0],s=100,alpha=0.6)
plt.plot(x, y, color=colors[0], linestyle='-', label='Line',lw=3,alpha=0.6)
x = accase_obs2[:,0]
y = accase_obs2[:,1]
plt.scatter(x,y,color=colors[1],s=100,alpha=0.6)
plt.plot(x, y, color=colors[1], linestyle='-', label='Line',lw=3,alpha=0.6)
x = accase_obs3[:,0]
y = accase_obs3[:,1]
plt.scatter(x,y,color=colors[2],s=100,alpha=0.6)
plt.plot(x, y, color=colors[2], linestyle='-', label='Line',lw=3,alpha=0.6)
plt.savefig('maze2d-blackroom-accase2.jpg')
plt.clf()

plt.figure(figsize=(8, 8))
plt.xlim(0, 5) 
plt.ylim(0, 5) 
x = dtw_obs1[:,0]
y = dtw_obs1[:,1]
plt.plot(x, y, color=colors[0], linestyle='-', label='Line',lw=3,alpha=0.6)
plt.scatter(x,y,color=colors[0],s=100,alpha=0.6)
x = dtw_obs2[:,0]
y = dtw_obs2[:,1]
plt.plot(x, y, color=colors[1], linestyle='-', label='Line',lw=3,alpha=0.6)
plt.scatter(x,y,color=colors[1],s=100,alpha=0.6)
x = dtw_obs3[:,0]
y = dtw_obs3[:,1]
plt.plot(x, y, color=colors[2], linestyle='-', label='Line',lw=3,alpha=0.6)
plt.scatter(x,y,color=colors[2],s=100,alpha=0.6)
plt.savefig('maze2d-blackroom-dtwil2.jpg')