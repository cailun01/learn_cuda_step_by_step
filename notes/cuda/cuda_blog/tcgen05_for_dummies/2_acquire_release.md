# 2. Acquire-Release semantics

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Acquire-Release semantics](../../../../markdowns/blog/tcgen05_for_dummies.md#acquire-release-semantics)

这一节没有新指令。`.acquire` 和 `.release` 你已经在用了：`arrive.expect_tx` 是 Release，`try_wait` 是 Acquire。作者把它们显式写出来，是为了说明 **`wait` 返回之后，才能安全地读 shared memory。**

作者原话是：*anything BEFORE Release (on producer thread) is visible to everything AFTER Acquire (on consumer thread)*。直译就是「P 在 Release 之前做的事，C 在 Acquire 之后一定看得见」。意思对，但「之前 / 之后 / 看得见」太抽象。换成操作顺序更好记：

**生产者先写数据，再 Release；消费者先 Acquire，再读数据。Acquire 一旦成功，读到的一定是生产者写好的新值，不会是旧值。**

## 2.1 用普通变量理解

两个线程共用 `x`，初始值是 0。

```
线程 P                         线程 C
x = 42;
Release();                     Acquire();
                               print(x);
```

没有同步时，`print(x)` 可能是 42，也可能是 0。  
C 的 Acquire 成功之后，`print(x)` **一定是 42**。

所以：

- 「P 做的事」= 写了 `x = 42`
- 「看得见」= C 读到 42，不是 0
- 「之前 / 之后」= 看代码写在 Release、Acquire **上面还是下面**

Release：把我上面那些写入发布出去。  
Acquire：等到发布完成，我下面的读取必须读到那些新值。

## 2.2 对应到 TMA

| 角色 | 指令 | 语义 |
|---|---|---|
| 生产者（`tid == 0`） | `mbarrier.arrive.expect_tx{.release}` | Release |
| 消费者（CTA 内全部线程） | `mbarrier.try_wait.parity{.acquire}` | Acquire |

`.acquire` / `.release` 可以不写，PTX 默认就是这对语义。

```
tid==0:     发 TMA（把新 tile 拷进 smem）
            arrive.expect_tx()          // Release：上面的 TMA 算这次要发布的内容

全体线程:   mbarrier_wait()             // Acquire：等到发布完成
            用 smem 做 MMA / ld.shared  // 这里读到的必须是新 tile
```

`mbarrier_wait()` 返回之后，可以认定两件事：

1. 这次 TMA 已经拷完
2. 后面的 `tcgen05.mma`、`ld.shared` 读到的是新数据，不是上一轮留下的旧数据

没有这层语义，`mbarrier` 只表示两个计数到了 0，并不保证 CUDA core 随后读 shared memory 时一定读到新拷贝。

## 2.3 只保护夹在中间的那一段

不是整个 kernel 里所有访问都互相保证。只保证：

- 写在 Release **上面** 的操作（这里是发出的 TMA）
- 写在 Acquire **下面** 的读取（这里是 MMA / `ld.shared`）

越界就不管了：

- 生产者写在 Release **下面** 的操作，不算这次发布的内容
- 消费者写在 Acquire **上面** 的读取，不保证读到新数据

作者引用的 PTX 文档把边界写死了：

1. **有保证：** 同一份 `mbarrier` 上，在 `arrive`（Release）之前按程序顺序发出的 `cp.async.bulk`，在当前 phase 完成时，对执行 `try_wait` 的线程可见。
2. **没保证：** 某个线程在 `arrive` 之后、`test_wait` 之前发出的内存访问，既不保证顺序，也不保证可见。

因此：`tid == 0` 如果在 `arrive` 之后、`wait` 返回之前去访问 shared memory，结果未定义。中间那段是空档。

## 2.4 和上一节的关系

上一节的 arrival count、tx-count、phase 回答的是：**什么时候算完。**  
这一节回答的是：**算完之后，从哪一条指令开始，读到的一定是新数据。**

一句话：**先写后 Release，先 Acquire 后读；`wait` 返回，才能读 shared memory。**
