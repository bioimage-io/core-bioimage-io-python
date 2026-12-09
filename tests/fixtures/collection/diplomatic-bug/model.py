import torch


class Model(torch.nn.Module):
    def forward(
        self, image: torch.Tensor, box_prompts: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = 1 if box_prompts is None else box_prompts.shape[1]
        plane = image[:, :1]
        masks = (plane > 20).to(torch.uint8).unsqueeze(1).repeat(1, count, 1, 1, 1)
        scores = torch.arange(count, device=image.device, dtype=torch.float32)
        scores = scores.reshape(1, count, 1).expand(image.shape[0], count, 1)
        embeddings = plane[..., :2, :2].to(torch.float32)
        return masks, scores, embeddings
