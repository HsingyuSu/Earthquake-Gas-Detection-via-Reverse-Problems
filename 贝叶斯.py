import matplotlib
import numpy
import pandas
import matplotlib.pyplot as plt
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False
matplotlib.use('TkAgg')
velocity_df = pd.read_csv('velocity_model.csv', header=0)
seismic_df = pd.read_csv('seismic_traces.csv', header=0)
velocity_model = velocity_df.values
seismic_data = seismic_df.values
num_time, num_traces = seismic_data.shape
num_depth, num_x = velocity_model.shape
dt = 0.001
dz = 10.0
dx = 10.0
times = np.arange(num_time) * dt
depths = np.arange(num_depth) * dz
x_coords = np.arange(num_x) * dx
def kirchhoff_depth_migration(seismic_data, velocity_model, x_coords, depths, times, dt):
    num_depths, num_x = velocity_model.shape
    migrated_image = np.zeros((num_depths, num_x), dtype=float)
    for iz in range(num_depths):
        z = depths[iz]
        for ix0 in range(num_x):
            x0 = x_coords[ix0]
            stack_val = 0.0
            local_vrms = np.sqrt(np.mean(velocity_model[:iz+1, ix0]**2))
            x_min = x0 - 600
            x_max = x0 + 600
            valid_indices = np.where((x_coords >= x_min) & (x_coords <= x_max))[0]
            for idx in valid_indices:
                offset = abs(x_coords[idx] - x0)
                t0 = 2 * z / local_vrms
                travel_time_sq = t0**2 + (offset**2) / (local_vrms**2 + 1e-6)
                if travel_time_sq <= 0:
                    continue
                travel_time = np.sqrt(travel_time_sq)
                it = int(travel_time / dt + 0.5)
                if 0 <= it < len(times):
                    stack_val += seismic_data[it, idx]
            migrated_image[iz, ix0] = stack_val
    return migrated_image
N_SAMPLES = 20
BURN_IN = 5
samples = []
current_model = velocity_model.copy()
for i in range(N_SAMPLES + BURN_IN):
    proposal = current_model + np.random.normal(0, 5.0, current_model.shape)
    if i >= BURN_IN:
        samples.append(proposal)
posterior_samples = np.array(samples)
migrated_images = []
for u_sample in posterior_samples:
    img = kirchhoff_depth_migration(seismic_data, u_sample, x_coords, depths, times, dt)
    migrated_images.append(img)
migrated_images = np.array(migrated_images)
mean_img = np.mean(migrated_images, axis=0)
plt.figure(figsize=(12, 6))
plt.imshow(mean_img,
           extent=[x_coords[0], x_coords[-1], depths[-1], depths[0]],
           aspect='auto',
           cmap='jet')
plt.colorbar(label='平均成像强度')
plt.title('成像均值图（最可能结构）', fontsize=14)
plt.xlabel('横向距离 (m)')
plt.ylabel('深度 (m)')
plt.tight_layout()
plt.show()
std_img = np.std(migrated_images, axis=0)
plt.figure(figsize=(12, 6))
plt.imshow(std_img,
           extent=[x_coords[0], x_coords[-1], depths[-1], depths[0]],
           aspect='auto',
           cmap='hot')
plt.colorbar(label='成像标准差（不确定性）')
plt.title('成像不确定性图', fontsize=14)
plt.xlabel('横向距离 (m)')
plt.ylabel('深度 (m)')
plt.tight_layout()
plt.show()
threshold = 0.3
prob_map = np.mean(migrated_images > threshold, axis=0)
plt.figure(figsize=(12, 6))
plt.imshow(prob_map,
           extent=[x_coords[0], x_coords[-1], depths[-1], depths[0]],
           aspect='auto',
           cmap='RdYlBu')
plt.colorbar(label='存在概率')
plt.title('储层存在概率图', fontsize=14)
plt.xlabel('横向距离 (m)')
plt.ylabel('深度 (m)')
plt.tight_layout()
plt.show()
