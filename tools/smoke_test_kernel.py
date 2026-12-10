"""Compile the BIGUS CUDA kernel and run one forward + backward pass on random Gaussians."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bigus"))
import torch
from cuda.gaussian_splatting_wrapper import bigr_evaluate

dev = "cuda"
print("GPU:", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
N = 20000
torch.manual_seed(0)
means = (torch.rand(N, 3, device=dev) * torch.tensor([640., 480., 4.], device=dev) - torch.tensor([0, 0, 2.], device=dev)).requires_grad_()
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=1).requires_grad_()
scales = torch.full((N, 3), 1.0, device=dev).requires_grad_()   # log-scales
refl = torch.rand(N, device=dev).requires_grad_()
W2P = torch.eye(4, device=dev)

t = time.time()
S = bigr_evaluate(means, quats, scales, refl, W2P, img_W=640, img_H=480)
torch.cuda.synchronize()
print("forward ok:", tuple(S.shape), "nonzero px:", int((S != 0).sum()), f"{time.time()-t:.2f}s (incl. compile)")
S.square().mean().backward()
torch.cuda.synchronize()
print("backward ok: grad norms",
      {k: float(v.grad.norm()) for k, v in dict(means=means, quats=quats, scales=scales, refl=refl).items()})
