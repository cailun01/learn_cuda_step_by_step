# 2. Acquire-Release semantics

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Acquire-Release semantics](../../../../markdowns/blog/tcgen05_for_dummies.md#acquire-release-semantics)

这一节没有新的拷贝或计算指令。它解释的是已经在用的两个修饰符：`arrive.expect_tx` 上的 `.release`，`try_wait` 上的 `.acquire`。这两个修饰符可以不写，PTX 默认就是这对语义。作者把它们写出来，是为了说明 `wait` 返回之后，后面的读取能不能看见这次拷贝。

作者原话是：*anything BEFORE Release (on producer thread) is visible to everything AFTER Acquire (on consumer thread)*。对普通内存，这是「先写完，再 Release；先 Acquire 成功，再读」。对 TMA，按程序顺序排在 Release 之前的是**发出** `cp.async.bulk`，不是「数据已经在 shared memory 里」。`wait` 成功时，这次拷贝已经完成，并且对后面的 `ld.shared` 可见。

## 2.1 用普通变量理解

两个线程共用 `x` 和 `flag`。`x` 的初始值是 0，`flag` 的初始值是 0。Release 和 Acquire 必须作用在**同一份** `flag` 上。Acquire 成功，表示它看见的是 P 对这份 `flag` 的那一次 Release。任意一次 Acquire 看不见任意一次 Release。

```
线程 P                              线程 C
x = 42;                             // 这次写入在 Release 之前已经完成
flag.store(1, release);             // Release

                                    while (flag.load(acquire) == 0) {}
                                    // Acquire 成功
                                    print(x);    // 一定是 42
```

没有这次同步时，`print(x)` 可能是 42，也可能是 0。C 的 Acquire 成功之后，`print(x)` 一定是 42。

三句话分别是：

- 「P 做的事」= 在 Release 之前写了 `x = 42`
- 「看得见」= C 读到 42
- 「之前 / 之后」= 按程序顺序，写在 Release 之前，读在 Acquire 成功之后

这个例子里，`x = 42` 在 Release **之前**就已经写完。TMA 不是这个时间顺序。`arrive.expect_tx` 执行时，tile 还不在 shared memory 里。真正写入发生在 Release 和 Acquire **之间**。

## 2.2 对应到 TMA

| 角色 | 指令 | 语义 |
|---|---|---|
| 生产者（`tid == 0`） | `mbarrier.arrive.expect_tx{.release}` | Release。作用在这一份 `mbarrier` 上 |
| 消费者（CTA 内全部线程，包括 `tid == 0`） | `mbarrier.try_wait.parity{.acquire}` | Acquire。等到的是同一份 `mbarrier` 上的那一次 Release |

文章仍写 `tid == 0`。仓库里的 `matmul_v1.cu` 用 `warp_id == 0 && elect_sync()` 选出 1 个线程。arrive 的次数仍然是 1。

`.acquire` / `.release` 可以不写，PTX 默认就是这对语义。

![Acquire-Release semantics](https://gau-nernst.github.io/tcgen05/acquire_release.svg)

*Acquire-Release semantics for TMA producer and tcgen05 consumer.*

```
tid==0:     发 TMA                         // 只是发出请求，数据还没到
            arrive.expect_tx()             // Release，并登记还要等多少字节
            … 硬件拷贝，complete_tx …

全体线程:   mbarrier_wait()                // Acquire。返回时这一 phase 已经完成
            ld.shared                      // 可以读到这次拷贝
```

`arrive` 发布的是「用同一份 `mbarrier` 发出的那几次 `cp.async.bulk`」，不是「已经躺在 shared memory 里的新 tile」。

`mbarrier_wait()` 返回之后，可以认定两件事，它们发生在同一次 `try_wait` 里：

1. 这一 phase 已经完成，这次 TMA 拷完了。pending arrival 和 tx-count 都到了 0。
2. `.acquire` 也完成了。这条 `wait` 后面的 `ld.shared` 能看见这次拷贝。不必再加一道栅栏才敢读 shared memory。

`tcgen05.mma` 走异步指令那一侧（async proxy），`try_wait` 的 acquire 作用在普通线程这一侧（generic proxy）。`matmul_v1.cu` 在 `mbarrier_wait` 和 `tcgen05.mma` 之间还有 `tcgen05.fence::after_thread_sync`，作者在代码里标了 `(why)`。这一节不展开这条 fence。对 `ld.shared`，`wait` 返回就可以读。对 MMA，不能写成只靠这一次 `wait`。

## 2.3 只保护夹在中间的那一段

不是整个 kernel 里所有访问都互相保证。只保证：

- 按程序顺序排在 Release **之前** 的操作。这里是发出的那几次 TMA
- 按程序顺序排在 Acquire **成功之后** 的读取。这里对 `ld.shared` 成立

这两条线以外，没有这次同步的保证：

- 生产者在 `arrive` 之后发出的访问，不算这次发布的内容
- 消费者在 `wait` 返回之前发出的读取，不保证看见新数据

作者引用的 [PTX 文档](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait)把保证范围写明确了。文档里的指令名是 `mbarrier.test_wait`。它和 `try_wait` 在同一小节，可见性规则共用。代码里用的是会自旋的 `try_wait`，包成 `mbarrier_wait`。保证的前提是这次等待**返回真**，也就是 phase 已经完成。

1. **有保证：** 同一份 `mbarrier` 上，在 `arrive`（Release）之前按程序顺序发出的 `cp.async.bulk`，在当前 phase 完成时，对执行 `try_wait` 的线程可见。
2. **没保证：** 某个线程在 `arrive` 之后、`try_wait` 返回之前发出的内存访问，既不保证顺序，也不保证可见。文档把这个时刻写成 `test_wait`。

因此：`tid == 0` 如果在 `arrive` 之后、`wait` 返回之前去访问 shared memory，结果未定义。

## 2.4 和上一节的关系

上一节的 pending arrival、tx-count、phase 回答的是：**什么时候算完。**  
这一节回答的是：**算完之后，从哪一条指令开始，读到的是这次拷贝。**

一句话：**先发出 TMA，再 Release；`wait` 成功之后，`ld.shared` 可以读这次拷贝。`tcgen05.mma` 在源码里还隔着一条 fence。**
