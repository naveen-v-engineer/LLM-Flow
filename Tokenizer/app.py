import torch
import torch.nn.functional as F

x = torch.tensor(0.362757)

result = F.gelu(x)

print(result)