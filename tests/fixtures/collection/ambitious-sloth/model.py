import torch


class Model(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        plane = image[..., ::2, ::2]
        return torch.stack((plane, 1 - plane), dim=2)
