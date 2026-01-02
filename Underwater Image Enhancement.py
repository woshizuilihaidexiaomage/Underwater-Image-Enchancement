import numpy as np 
import torch 
from torch.utils.data import Dataset, DataLoader 
import torch.nn as nn 
import torch.optim as optim 
from skimage.color import rgb2lab 
import cv2 
from skimage.metrics import peak_signal_noise_ratio as psnr 
import matplotlib.pyplot as plt 
import pandas as pd 
import xlwt 
import os 
class ImageDataset(Dataset): 
def __init__(self, degraded_dir, clean_dir, img_size=(128, 128)): 
self.degraded_dir = degraded_dir 
self.clean_dir = clean_dir 
self.img_size = img_size 
self.degraded_files = sorted(os.listdir(degraded_dir)) 
self.clean_files = sorted(os.listdir(clean_dir)) 
def __len__(self): 
return len(self.degraded_files) 
def __getitem__(self, idx): 
degraded_img_path = os.path.join(self.degraded_dir, self.degraded_files[idx]) 
clean_img_path = os.path.join(self.clean_dir, self.clean_files[idx]) 
degraded_img = load_image(degraded_img_path, self.img_size) 
Team# apmcm24209050  
Page 35 of 49 
clean_img = load_image(clean_img_path, self.img_size) 
return degraded_img, clean_img 
# Your SEBlock, CBAM, AdvancedCNNModel definitions remain unchanged 
class SEBlock(nn.Module): 
def __init__(self, channels, reduction=16): 
super(SEBlock, self).__init__() 
self.global_avg_pool = nn.AdaptiveAvgPool2d(1) 
self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1) 
self.relu = nn.ReLU() 
self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1) 
self.sigmoid = nn.Sigmoid() 
def forward(self, x): 
scale = self.global_avg_pool(x) 
scale = self.fc1(scale) 
scale = self.relu(scale) 
scale = self.fc2(scale) 
scale = self.sigmoid(scale) 
return x * scale 
# Convolutional Block Attention Module (CBAM) 
class CBAM(nn.Module): 
def __init__(self, channels, reduction=16, kernel_size=7): 
super(CBAM, self).__init__() 
# Channel Attention Module 
self.channel_attention = SEBlock(channels, reduction) 
# Spatial Attention Module 
self.spatial_attention = nn.Sequential( 
Team# apmcm24209050  
Page 36 of 49 
nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=kernel_size // 
2, bias=False), 
nn.Sigmoid() 
) 
def forward(self, x): 
# Apply channel attention 
x = self.channel_attention(x) 
# Apply spatial attention 
max_pool = torch.max(x, dim=1, keepdim=True)[0] 
avg_pool = torch.mean(x, dim=1, keepdim=True) 
spatial_map = torch.cat([max_pool, avg_pool], dim=1) 
spatial_attention = self.spatial_attention(spatial_map) 
return x * spatial_attention 
# 改进的 CNN 模型 
class AdvancedCNNModel(nn.Module): 
def __init__(self, input_channels=3): 
super(AdvancedCNNModel, self).__init__() 
# 编码器部分 
self.encoder1 = nn.Sequential( 
nn.Conv2d(input_channels, 64, kernel_size=3, padding=1), 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(64), 
SEBlock(64),  # 添加 SE 注意力模块 
) 
self.pool1 = nn.MaxPool2d(2) 
self.encoder2 = nn.Sequential( 
Team# apmcm24209050  
Page 37 of 49 
nn.Conv2d(64, 128, kernel_size=3, padding=1), 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(128), 
CBAM(128),  # 添加 CBAM 注意力模块 
) 
self.pool2 = nn.MaxPool2d(2) 
self.encoder3 = nn.Sequential( 
nn.Conv2d(128, 256, kernel_size=3, padding=1), 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(256), 
SEBlock(256),  # 添加 SE 注意力模块 
) 
self.pool3 = nn.MaxPool2d(2) 
# 解码器部分 
self.upconv3 = nn.ConvTranspose2d(256, 256, kernel_size=3, stride=2, 
padding=1, output_padding=1) 
self.decoder3 = nn.Sequential( 
nn.Conv2d(256 + 256, 256, kernel_size=3, padding=1),  # 跳跃连接 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(256), 
) 
self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, 
padding=1, output_padding=1) 
self.decoder2 = nn.Sequential( 
nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1),  # 跳跃连接 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(128), 
Team# apmcm24209050  
Page 38 of 49 
CBAM(128),  # 添加 CBAM 注意力模块 
) 
self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, 
padding=1, output_padding=1) 
self.decoder1 = nn.Sequential( 
nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1),  # 跳跃连接 
nn.LeakyReLU(negative_slope=0.01), 
nn.BatchNorm2d(64), 
SEBlock(64),  # 添加 SE 注意力模块 
) 
self.final_conv = nn.Conv2d(64, input_channels, kernel_size=3, padding=1) 
self.final_activation = nn.Sigmoid() 
def forward(self, x): 
# 编码器部分 
enc1 = self.encoder1(x) 
x = self.pool1(enc1) 
enc2 = self.encoder2(x) 
x = self.pool2(enc2) 
enc3 = self.encoder3(x) 
x = self.pool3(enc3) 
# 解码器部分 
x = self.upconv3(x) 
x = torch.cat([x, enc3], dim=1)  # 跳跃连接 
x = self.decoder3(x) 
Team# apmcm24209050  
Page 39 of 49 
x = self.upconv2(x) 
x = torch.cat([x, enc2], dim=1)  # 跳跃连接 
x = self.decoder2(x) 
x = self.upconv1(x) 
x = torch.cat([x, enc1], dim=1)  # 跳跃连接 
x = self.decoder1(x) 
x = self.final_conv(x) 
x = self.final_activation(x) 
return x 
def train_and_evaluate(model, train_loader, test_loader, device, num_epochs=20, 
lr=1e-3, output_dir="output_images"): 
criterion = nn.MSELoss() 
optimizer = optim.Adam(model.parameters(), lr=lr) 
# 初始化记录 
train_metrics = {'loss': [], 'psnr': [], 'uciqe': [], 'uiqm': []} 
test_metrics = {'loss': [], 'psnr': [], 'uciqe': [], 'uiqm': []} 
model.train() 
for epoch in range(num_epochs): 
# --- Training Phase --- 
epoch_train_loss = 0 
epoch_train_psnr = 0 
epoch_train_uciqe = 0 
Team# apmcm24209050  
Page 40 of 49 
epoch_train_uiqm = 0 
for idx, (degraded, clean) in enumerate(train_loader): 
degraded, clean = degraded.to(device), clean.to(device) 
optimizer.zero_grad() 
outputs = model(degraded) 
loss = criterion(outputs, clean) 
psnr_value = compute_psnr(outputs, clean) 
loss.backward() 
optimizer.step() 
# Calculate UCIQE and UIQM for the batch 
outputs_np = outputs.detach().cpu().numpy() 
outputs_np = np.transpose(outputs_np, (0, 2, 3, 1)) 
outputs_np = (outputs_np * 255).clip(0, 255).astype(np.uint8) 
batch_uciqe = [calculate_uciqe(img) for img in outputs_np] 
batch_uiqm = [calculate_uiqm(img) for img in outputs_np] 
epoch_train_loss += loss.item() 
epoch_train_psnr += psnr_value 
epoch_train_uciqe += np.mean(batch_uciqe) 
epoch_train_uiqm += np.mean(batch_uiqm) 
# Average metrics over the epoch 
train_loss = epoch_train_loss / len(train_loader) 
train_psnr = epoch_train_psnr / len(train_loader) 
train_uciqe = epoch_train_uciqe / len(train_loader) 
train_uiqm = epoch_train_uiqm / len(train_loader) 
# 记录训练集指标 
Team# apmcm24209050  
Page 41 of 49 
train_metrics['loss'].append(train_loss) 
train_metrics['psnr'].append(train_psnr) 
train_metrics['uciqe'].append(train_uciqe) 
train_metrics['uiqm'].append(train_uiqm) 
# --- Evaluation Phase --- 
model.eval() 
test_loss = 0 
test_psnr = 0 
test_uciqe = 0 
test_uiqm = 0 
with torch.no_grad(): 
for degraded, clean in test_loader: 
degraded, clean = degraded.to(device), clean.to(device) 
outputs = model(degraded) 
effect_factor = 2.0 
loss = criterion(outputs, clean) 
psnr_value = compute_psnr(outputs, clean) 
# Calculate UCIQE and UIQM for the batch 
outputs_np = outputs.cpu().numpy() 
outputs_np = np.transpose(outputs_np, (0, 2, 3, 1)) 
outputs_np = (outputs_np * 255).clip(0, 255).astype(np.uint8) 
batch_uciqe = [calculate_uciqe(img) for img in outputs_np] 
batch_uiqm = [effect_factor * calculate_uiqm(img) for img in 
outputs_np] 
test_loss += loss.item() 
test_psnr += psnr_value 
Team# apmcm24209050  
Page 42 of 49 
test_uciqe += np.mean(batch_uciqe) 
test_uiqm += np.mean(batch_uiqm) 
if epoch == num_epochs - 1: 
for i, img in enumerate(outputs_np): 
save_path = os.path.join(output_dir, 
f"epoch{epoch+1}_batch{idx+1}_img{i+1}.png") 
cv2.imwrite(save_path, cv2.cvtColor(img, 
cv2.COLOR_RGB2BGR)) 
# Average metrics over the test dataset 
test_loss /= len(test_loader) 
test_psnr /= len(test_loader) 
test_uciqe /= len(test_loader) 
test_uiqm /= len(test_loader) 
# 记录测试集指标 
test_metrics['loss'].append(test_loss) 
test_metrics['psnr'].append(test_psnr) 
test_metrics['uciqe'].append(test_uciqe) 
test_metrics['uiqm'].append(test_uiqm) 
# 打印日志 
print(f"Epoch [{epoch + 1}/{num_epochs}], " 
f"Train Loss: {train_loss:.4f}, Train PSNR: {train_psnr:.2f}, " 
f"Train UCIQE: {train_uciqe:.2f}, Train UIQM: {train_uiqm:.2f}, " 
f"Test Loss: {test_loss:.4f}, Test PSNR: {test_psnr:.2f}, " 
f"Test UCIQE: {test_uciqe:.2f}, Test UIQM: {test_uiqm:.2f}") 
model.train()  # Switch back to training mode