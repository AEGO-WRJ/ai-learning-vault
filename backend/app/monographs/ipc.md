## 直觉示例

相机交付一帧图像时，可以把图像作为队列消息发送，也可以先写入双方都映射的槽，只发“槽 2、有效长度 4096”。
消费者按描述符创建视图。
此时两个虚拟地址可以不同，却指向同一段物理页。

给六帧流水准备六个大小 4 MiB 的槽。
生产者已填好第三个槽，队列仅需告知名称、槽号、有效长度与序号。
若它在消费者完成预处理前直接绕回第三槽，消费者看到的前半帧可能来自旧图、后半帧来自新图。
这类故障并不需要进程崩溃才出现。
可靠的零拷贝以共享内存所有权为条件；队列满时要明确是等待、拒收还是丢弃尚未被领取的旧帧。

## 原理

### 问题根源与演进脉络

普通进程有独立虚拟地址空间。
把大字节串放进进程队列常需序列化、跨进程运输和重新建对象，载荷与控制信息沿同一路径移动。
共享内存把两者分开：系统提供共同的物理后备，每个进程按名称或句柄映射到自己的虚拟地址，再用描述符找到有效区。
memoryview 表达对这段内存的借用；它本身不提供发布屏障、互斥或生命周期管理。

采集端是否原生写共享页、图像格式转换是否分配新缓冲、模型输入是否又复制到设备，三项要分别核对。
如果相机交出的帧只能在回调期间借用，把它拷到有明确所有者的槽是必要边界。
称“消费者读共享槽零拷贝”更容易对应到实际测量，也能说明没有消除其它环节的搬运。

### 核心机制逐层剖析

一帧可描述为 [H,W,C] 元素和逐行 stride，实际有效长度未必等于 HWC，含填充的每行跨度须随描述符传递。
写完再发布就绪消息，消费端先验证槽号、长度、格式和代际，视图释放与最后一次异步读取结束后才发布空闲。
跨进程只传名称、偏移与长度；GPU 使用外部内存句柄时还要同步设备流。
取消请求或进程重启后，通过代际区分旧消息，避免一条迟到的归还错误释放一个已经重用的槽。

发布就绪消息后才可读取；最后一个设备读完成后才可归还。

### 工程对比与选型权衡

| 阶段 | 谁持有槽 | 可核对的行为 | 选型时的核对项 |
|---|---|---| --- |
| 领取与写入 | 生产者 | 检查长度，把有效字节写到目标偏移 | 多生产者要保证领取独占 |
| 发布与读取 | 消费者 | 队列交接描述符；视图直接引用槽内字节 | 发布需先于任何读描述符的消费者 |
| 归还与清理 | 消费者、最后由所有者清理映射 | 先释放导出视图，再归还槽；约定异常退出后的回收 | 尾端若有 DMA，等对应完成事件 |
|过载|调度方|空闲槽为零时阻塞或按约定丢帧|报告等待与丢弃率，避免无界排队|
|设备交接|GPU 或 DMA 所有者|保持缓冲有效直至设备完成|核对映射、缓存一致性与事件|

## 公式

容量为 $C$ 的槽，槽号 $s$ 的起点为 $sC$。
有效长度 $n$ 必须满足 $0\le n\le C$；读取区间取半开区间 $[sC,sC+n)$。
总数据区大小为槽数乘以 $C$，另计控制消息与对齐。
在持续过载时，增加槽数只扩大缓冲，仍需背压或明确的丢帧策略。

设帧存储步幅为 $r$ 字节、高 $H$，则按整行搬运至少要为 $Hr$ 预留空间。
只读有效宽时也应跨过每行尾部的 padding。
6 个 4 MiB 槽合计 24 MiB，槽 2 从 8 MiB 开始；若有效数据为 3 MiB，结束位置是 11 MiB 而非 12 MiB。
每秒 30 帧各 4 MiB，仅一次完整复制就涉及约 120 MiB/s 的有效载荷，源读与目的写合计约 240 MiB/s 的逻辑访存。
缓存命中与总线类型会改变实际控制器流量。

## 实现

```python
from multiprocessing.shared_memory import SharedMemory
from contextlib import contextmanager


@contextmanager
def read_slot(mapping, slot, count, capacity):
    slots = len(mapping.buf) // capacity
    if not (0 <= slot < slots and 0 <= count <= capacity):
        raise ValueError("descriptor outside slot")
    start = capacity * slot
    view = mapping.buf[start:start + count]  # memoryview，无载荷复制
    try:
        yield view
    finally:
        view.release()


def consumer(name, descriptor, capacity):
    peer = SharedMemory(name=name)
    try:
        with read_slot(peer, *descriptor, capacity) as data:
            assert isinstance(data, memoryview)
            return sum(data)
    finally:
        peer.close()


if __name__ == "__main__":
    capacity = 4096
    owner = SharedMemory(create=True, size=6 * capacity)
    try:
        slot = 2
        payload = b"frame42"
        start = slot * capacity
        owner.buf[start:start + len(payload)] = payload
        checksum = consumer(owner.name, (slot, len(payload)), capacity)
        assert checksum == sum(payload)
        print(checksum)
    finally:
        owner.close()
        owner.unlink()
```

- 示例用两次独立映射验证描述符和 memoryview；真实进程把就绪和空闲描述符经队列交接。
- 按 stride、容量和格式校验范围；视图与基于它的数组必须在归还槽前结束使用。
- 分开测生产者写入、排队、消费者处理与设备完成；在慢消费者与取消场景下检查代际。

## 近期模型

ROS 2 loaned message 依赖 RMW 借用支持；CUDA IPC 传设备分配句柄，GPUDirect RDMA 要求注册和链路支持。
Jetson 即使共享物理内存也需要同步。
[[thor|Thor 六帧推理项目]] 记录的端到端日志缺少独立拷贝计时。

Jetson AGX Orin 和 Thor 的 CPU/GPU 共享系统内存资源，可映射并不等同于所有运行库自动借用同一页。
TensorRT 绑定静态输入时，先问消费者手中的指针是否是该执行上下文支持的设备地址；必要的色彩转换和布局整理也应计时。
沿 [[tensorrt-graph-compile|图回放的静态缓冲]]、[[gpu-memory-roofline|共享带宽]] 与 [[thor|Thor 六帧推理项目]] 分别核对所有权、同步与原始实验范围。

## 常见误解

- **误区：用了共享页整条链路就必然零拷贝。**　**回答要点：**消费者零拷贝读取不能证明采集端无拷贝。若相机先写私有缓冲，再写共享槽，写端仍搬运一次。把采集、格式转换和模型输入分别画出，注明谁分配、谁写、何时可释放。
- **误区：进程间可以直接传 Python 指针。**　**回答要点：**指针数值只在所属地址空间有意义。跨进程传共享区名称、偏移和长度，由接收方重建视图。从名称或句柄重建映射并验证边界；虚拟地址可不同。
- **误区：槽号循环使用即可保证帧顺序。**　**回答要点：**环形取模只决定地址，无法阻止覆盖。槽复用依赖所有权交接或等价同步。加入序号、代际和就绪协议，用延迟消费者检查读到的完整帧。
- **误区：端到端提速都能归给去掉一次内存拷贝。**　**回答要点：**端到端差值包含排队、序列化、唤醒和预处理等因素。归因到一次拷贝，需要对该步骤单独布点。对齐相同负载，分开计时关键路径，缺失的单项归因明确留空。
- **误区：memoryview.release 就证明 GPU 读完。**　**回答要点：**它只结束该 Python 视图的借用，还要检查其他导出视图与异步 DMA 事件。
