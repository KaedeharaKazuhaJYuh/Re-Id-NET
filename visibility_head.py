"""Query-only visibility head. Training uses only the pinned training role."""
import torch
from torch import nn
import torch.nn.functional as F

def head():
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.SiLU(),
        nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
        nn.Conv2d(24,32,3,stride=2,padding=1),nn.SiLU(),
        nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,1,1))

def predict(net,x):
    return net(F.avg_pool2d(x,4)).sigmoid()

def pool(z,shape=(8,4)):
    return F.adaptive_avg_pool2d(z,shape).flatten(1)

def placebo(z,phase):
    if phase=='vertical':
        if z.shape[-1]<4:raise ValueError('use at least four columns')
        moved=z.roll(z.shape[-1]//2,-1)
    else:moved=z.roll(z.shape[-2]//2,-2)
    if phase!='clean' and (moved==z).flatten(1).all(1).any():raise ValueError('degenerate mask')
    return moved

def train(x,seed):
    if x.ndim!=4 or x.shape[1:]!=(3,64,32) or len(x)<2:raise ValueError("expected NCHW training images")
    torch.manual_seed(seed)
    net=head().to(x.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    h=torch.arange(64,device=x.device)[None,None,:,None]
    w=torch.arange(32,device=x.device)[None,None,None,:]
    def draw(n):return torch.randint(n,(48,1,1,1),device=x.device)
    for step in range(400):
        i=draw(len(x)).flatten();j=(i+1+draw(len(x)-1).flatten())%len(x)
        mode=draw(5);top=draw(33);left=draw(9);v=draw(21)
        box=(h>=top)&(h<top+32)&(w>=left)&(w<left+24)
        hidden=torch.where(mode>=3,(w>=v)&(w<v+12),box)&(mode!=0)
        obs=torch.where(hidden,torch.where(mode%2==0,x[j],0.),x[i])
        target=F.avg_pool2d((~hidden).float(),4)
        loss=F.binary_cross_entropy_with_logits(net(obs),target)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if not torch.isfinite(loss):raise ValueError('loss')
    return net.eval()

