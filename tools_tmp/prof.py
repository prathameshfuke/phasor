import time, torch
from backend.ml.model import AMCNet, features
from backend.ml.train import augment
def t(f, n=6):
    f(); s=time.time()
    for _ in range(n): f()
    return (time.time()-s)/n*1e3
for th in (2,4):
    torch.set_num_threads(th); torch.set_flush_denormal(True)
    x=torch.randn(128,1024,dtype=torch.complex64); net=AMCNet(); f=features(x)
    h=net.stem(f).detach(); g=net.blocks(h).detach().transpose(1,2)
    print(th,'aug+feat %.0f'%t(lambda: features(augment(x))),'stem %.0f'%t(lambda: net.stem(f).sum().backward()),
      'blocks',['%.0f'%v for v in [t(lambda b=b,i=i: b(i).sum().backward()) for b,i in zip(net.blocks,[h,net.blocks[0](h).detach(),net.blocks[:2](h).detach()])]],
      'gru %.0f'%t(lambda: net.gru(g)[0].sum().backward()),'all %.0f ms/batch'%t(lambda: net(features(augment(x))).sum().backward()), flush=True)
