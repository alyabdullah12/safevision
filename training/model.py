import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, double_conv=True, dropout_rate=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.double_conv = double_conv
        if double_conv:
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout2d(dropout_rate)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.double_conv:
            x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        x = self.pool(x)
        x = self.dropout(x)
        return x

class FERNet(nn.Module):
    """
    High-Efficiency Compact Convolutional Neural Network for Facial Expression Recognition.
    Carefully engineered for maximum accuracy and speed on dual-core CPU with low memory.
    """
    def __init__(self, in_channels=1, num_classes=7):
        super().__init__()
        self.block1 = ConvBlock(in_channels, 32, double_conv=True, dropout_rate=0.15)  # 24x24
        self.block2 = ConvBlock(32, 64, double_conv=True, dropout_rate=0.20)          # 12x12
        self.block3 = ConvBlock(64, 128, double_conv=True, dropout_rate=0.25)         # 6x6
        self.block4 = ConvBlock(128, 128, double_conv=False, dropout_rate=0.30)       # 3x3
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits

def get_model(num_classes=7, in_channels=1):
    return FERNet(in_channels=in_channels, num_classes=num_classes)

if __name__ == "__main__":
    model = get_model()
    x = torch.randn(2, 1, 48, 48)
    out = model(x)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Compact FERNet initialized. Total parameters: {total_params:,}")
    print(f"Output shape for input {x.shape}: {out.shape}")
