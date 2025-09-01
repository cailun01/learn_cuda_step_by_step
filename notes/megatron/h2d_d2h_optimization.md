https://zhuanlan.zhihu.com/p/1941908605034041861

# 结论1

尽量使用pinned memory
尽可能使用 copy_()接口
尽可能采用异步cp，和计算overlap

## 结论1：使用锁页内存加速

pageable和pinned内存
pageable内存操作系统可以在需要时将其页面移出物理内存。gpu不能直接访问pageable内存。

pinned内存是页面锁定内存，不会从物理内存中换出。gpu可以直接对页面锁定内存读写数据。

pageable内存和gpu 显存间的copy过程(h2d)
分配pinned锁页内存： CUDA 驱动程序会为数据传输分配一个临时的页面锁定（pinned）内存。
数据复制：CUDA 驱动程序将数据从原始的 pageable 内存复制到这个临时的 pinned 内存。
DMA传输：一旦数据被复制到 pinned 内存，CUDA 驱动程序会启动一个直接内存访问（DMA）传输，将数据从 pinned 内存传输到GPU内存
释放临时内存：数据传输完成后，临时的 pinned 内存区域会被释放。


## 结论2： 使用copy_ 而不是to(),cpu(),cuda()。
在cpu内存都为pinned memory的情况下， 根据测试结果，.cuda()和.copy_()性能一致，但是.cpu()会慢很多，应该是先执行了一次pageable的copy导致的。 所以尽可能用copy()，不用管是h2d还是d2h。

测试结果：



d2h	耗时	
cpu_tensors_pinned[i] = gpu_tensors[i].cpu()	0.57s	推测.cpu()的实现没有用到pin memory的特性，会先执行一次pageable的copy。
cpu_tensors_pinned[i].copy_(gpu_tensors[i])	0.02s	
h2d		
gpu_tensors[i] = cpu_tensors_pinned[i].cuda()	0.02s	
gpu_tensors[i].copy_(cpu_tensors_pinned[i])	0.02s	.cuda() 和 .copy_()没有区别


## 结论3：使用非阻塞cp，和stream结合实现overlap
简略代码实现：



self.d2h_stream = torch.cuda.Stream()

gpu_tensor = forward(x)

self.d2h_stream.wait_stream(torch.cuda.default_stream("cuda"))
with torch.cuda.stream(self.d2h_stream):
  if self.cpu_tensor is None:
    self.cpu_tensor = torch.empty_like(gpu_tensor, device='cpu', pin_memory=True)
  self.cpu_tensor.copy_(gpu_tensor, non_blocking=True)
gpu_tensor.record_stream(self.d2h_stream)


参考pytorchCUDA streams https://pytorch.org/docs/stable/notes/cuda.html









评估代码


import torch
import nvtx
import time

cnts = 50

# 数据准备
gpu_tensors = []
cpu_tensors_pinned = []
cpu_tensors_pageable = []

for i in range(cnts):
    gpu_tensors.append(torch.rand((2, 20, 2330, 2880), device="cuda"))
    cpu_tensors_pinned.append(torch.rand((2, 20, 2330, 2880), device="cpu", pin_memory=True))
    cpu_tensors_pageable.append(torch.rand((2, 20, 2330, 2880), device="cpu"))

# warmup
for i in range(cnts):
    gpu_tensors[i].copy_(cpu_tensors_pageable[i])
for i in range(cnts):
    cpu_tensors_pageable[i].copy_(gpu_tensors[i])

# d2h
t0 = time.time()
for i in range(cnts):
    cpu_tensors_pageable[i].copy_(gpu_tensors[i])
print(f"d2h pageable cost: {(time.time() - t0)/cnts}s")

t0 = time.time()
for i in range(cnts):
    cpu_tensors_pinned[i].copy_(gpu_tensors[i])
print(f"d2h pinned cost: {(time.time() - t0)/cnts}s")

# h2d
t0 = time.time()
for i in range(cnts):
    gpu_tensors[i].copy_(cpu_tensors_pageable[i])
print(f"h2d pageable cost: {(time.time() - t0)/cnts}s")

t0 = time.time()
for i in range(cnts):
    gpu_tensors[i].copy_(cpu_tensors_pinned[i])
print(f"h2d pinned cost: {(time.time() - t0)/cnts}s")

# eval .cpu and .copy
t0 = time.time()
for i in range(cnts):
    cpu_tensors_pinned[i].copy_(gpu_tensors[i])
print(f"h2d pinned copy cost: {(time.time() - t0)/cnts}s")

t0 = time.time()
for i in range(cnts):
    cpu_tensors_pinned[i] = gpu_tensors[i].cpu()
print(f"h2d pinned cpu() cost: {(time.time() - t0)/cnts}s")


.cpu() 和 .copy_() 这两个api都有参数non_blocking，默认是false，自带cuda sync，所以这里不需要再sync。(已验证加不加cuda sync，执行时间一致)



nsys profile
Q: CUDA层面上，pageable 和 不带pageable 有什么区别？

A: pageable是普通内存和显存之间的cp， 不带pageable是pinned mem到显存间的cp

Q: copy() 在cuda api层面上，主要都是在sync等待， 而cpu(), cuda()，则是持续在cudamemcpyasync， 为什么？

A: pageable内存的cp需要有分配和释放临时内存的过程，所以时间久。

t.cpu()
调用memcpy d2h (pageable) , cuda api中绿色的一点，是stream sync






.copy_()
会调用 memcpy d2h, cuda api上，简单一个异步cp然后就是等待。






cpu_tensor_no_pin.cuda()
会先用cudamalloc分一块buffer，然后调用 memcpy h2d (pageable)。






.copy_()
会调用 memcpy h2d, cuda api上，简单一个异步cp然后就是等待




所属专栏 · 2025-08-21 17:08 更新