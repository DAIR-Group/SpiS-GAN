import torch
import torch.nn as nn
import torch.nn.functional as F

class Sobel(nn.Module):
    def __init__(self, device='cuda'):
        super(Sobel, self).__init__()
        
        Gx = torch.tensor([[1.0, 0.0, -1.0], 
                           [2.0, 0.0, -2.0], 
                           [1.0, 0.0, -1.0]], dtype=torch.float32)
        Gy = torch.tensor([[1.0, 2.0, 1.0], 
                           [0.0, 0.0, 0.0], 
                           [-1.0, -2.0, -1.0]], dtype=torch.float32)
        
        G = torch.cat([Gx.unsqueeze(0), Gy.unsqueeze(0)], dim=0).unsqueeze(1)
        
        self.filter = nn.Conv2d(in_channels=1, out_channels=2, kernel_size=3, stride=1, padding=1, bias=False)
        self.filter.weight = nn.Parameter(G, requires_grad=False)
        self.filter.to(device)

    def forward(self, img):
        if img.shape[1] == 3:
            img = torch.mean(img, dim=1, keepdim=True)
            
        x = self.filter(img)
        
        x = torch.mul(x, x)
        
        x = torch.sum(x, dim=1, keepdim=True)
        
        
        x = torch.sqrt(x + 1e-6)
        
        return x


class EdgeSobelLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(EdgeSobelLoss, self).__init__()
        self.sobel = Sobel(device=device)
        self.sobel.eval() 

    def forward(self, fake_img, real_img):
        if fake_img.min() < 0:
            fake_img = (fake_img + 1.0) / 2.0
            real_img = (real_img + 1.0) / 2.0

        fake_edge = self.sobel(fake_img)
        real_edge = self.sobel(real_img)
        
        loss = F.l1_loss(fake_edge, real_edge)
        
        return loss