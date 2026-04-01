import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import VGG16_Weights

class VGGPerceptualLoss(nn.Module):
    def __init__(self, feature_layers=[3, 8, 15, 22]):
        super().__init__()
        # 使用最新的权重加载方式
        weights = VGG16_Weights.DEFAULT
        vgg = models.vgg16(weights=weights).features
        
        # 修复 Inplace Error
        for module in vgg.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
        
        self.blocks = nn.ModuleList()
        start_idx = 0
        for end_idx in feature_layers:
            self.blocks.append(vgg[start_idx:end_idx])
            start_idx = end_idx
        
        for param in self.parameters():
            param.requires_grad = False
            
        # ImageNet 归一化参数
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, input, target):
        # 内置归一化，防止外部输入尺度问题
        input = (input - self.mean) / self.std
        target = (target - self.mean) / self.std
        
        loss = 0.0
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += torch.nn.functional.mse_loss(x, y)
        return loss