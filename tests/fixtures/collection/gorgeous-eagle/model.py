import torch


class Model(torch.nn.Module):
    def forward(self, raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        foreground = torch.sigmoid(raw + mask)
        return torch.cat((foreground, 1 - foreground), dim=1)
