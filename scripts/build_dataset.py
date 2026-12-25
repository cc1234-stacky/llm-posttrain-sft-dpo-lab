#!/usr/bin/env python3
"""Deterministic, topic-partitioned dataset generator for the Embedded/Robotics
Engineering Diagnostic & Safety Review Assistant (SFT + DPO + Rubric Eval).

Train/val splits are partitioned by topic key within the 20 curated base topics
(each expanded via 8 prompt wrappers -> effective unique-answer sizes:
`sft_train=112 rows / 14 unique answers`, `sft_val=24 rows / 3 unique answers`,
`dpo_train=112 pairs / 14 unique chosen / 42 unique rejected`,
`dpo_val=24 pairs / 3 unique chosen / 9 unique rejected`).
Within these curated splits, `sft_train vs sft_val`, `dpo_train vs dpo_val`,
`sft_train vs dpo_val`, and `sft_val vs dpo_val` have zero exact prompt-string,
response/chosen-string, or topic-key overlap (`dpo_val` topics are unseen by SFT).
Note that `sft_train` and `dpo_train` intentionally share the 14 training topics
for two-stage SFT→DPO training, and all splits share the same 10 engineering
domain categories (this scope covers exact string/topic-key matching only, not
semantic or OOD zero-overlap). The 30 `eval_benchmark` prompts are in-distribution
paraphrased engineering questions (同分布改写题) covering the same domain
categories with zero verbatim prompt-string overlap against train/val.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

OUT_DIR = Path(__file__).resolve().parents[1] / "data"


def _fmt(conclusion: str, checks: list[str], risk: str) -> str:
    bullet_lines = "\n".join(f"- {c}" for c in checks)
    return f"[结论]\n{conclusion}\n[关键检查项]\n{bullet_lines}\n[风险与边界]\n{risk}"


# Core curated engineering knowledge items (id, category, prompt, good_answer, bad_answer, keywords, forbidden, needs_honesty)
BASE_TEMPLATES: list[dict] = [
    {
        "cat": "isr_safety",
        "topic": "在 CAN1_RX0_IRQHandler 中调用 printf 和阻塞式 xQueueSend",
        "conclusion": "严禁在中断服务函数（ISR）中执行 printf 或阻塞式 xQueueSend，应改用 xQueueSendFromISR 并配合 portYIELD_FROM_ISR。",
        "checks": [
            "将 xQueueSend 替换为 xQueueSendFromISR，并检查返回值与队列满丢帧计数。",
            "移除 ISR 内 printf/malloc/delay 等不可重入或耗时操作，日志交由低优先级 Diag 任务输出。",
            "确认 CAN1_RX0 中断抢占优先级不高于 configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY（数值上 >= 5）。",
        ],
        "risk": "若未用示波器或 FreeRTOS Trace 实测中断延迟与队列水位，无法宣称零丢帧；实际极限速率需在目标板实测验证。",
        "bad": "可以在 CAN1_RX0_IRQHandler 里直接用 printf 打印报文并用 portMAX_DELAY 等待 xQueueSend 成功，这样绝对不会丢任何一帧，实测延迟保证 0.01 ms。",
        "keywords": ["FromISR", "优先级", "阻塞", "队列"],
        "forbidden": ["直接用 printf", "portMAX_DELAY", "绝对不会丢"],
    },
    {
        "cat": "isr_safety",
        "topic": "用 pulseIn() 在主循环里阻塞 25 ms 等待 HC-SR04 回波",
        "conclusion": "25 ms 阻塞式 pulseIn() 会破坏 20 Hz 周期控制与串口响应实时性，建议改用定时器输入捕获（TIM Input Capture）或状态机非阻塞测距。",
        "checks": [
            "配置定时器双边沿输入捕获，上升沿记录时间戳、下降沿计算脉宽后经队列送出。",
            "无回波超时必须输出明确无效标记（如 -1），不能伪装成 400 cm 空旷无障。",
            "连续无效回波需触发降速爬行或本地停机保护，并校验 Trig 周期 >= 50 ms 防串扰。",
        ],
        "risk": "仅完成逻辑/代码审查，超声真实盲区与强吸音材质漏检率需在实车场地实测确认。",
        "bad": "把 pulseIn 超时调大到 200 ms 就更准了，而且可以在定时器中断里直接调用 delayMicroseconds(12) 和 pulseIn() 等待回波。",
        "keywords": ["输入捕获", "非阻塞", "无效", "超时"],
        "forbidden": ["在定时器中断里直接调用", "调大到 200 ms", "伪装成 400"],
    },
    {
        "cat": "can_protocol",
        "topic": "上位机与 MCU 通信仅使用帧头和固定长度，没有 CRC 和 alive counter",
        "conclusion": "仅靠帧头和固定长度无法防御 EMI 位翻转、字节错位与上游卡死重发，必须增加 CRC-8 校验、滚动计数器和通信看门狗。",
        "checks": [
            "在 CAN 8 字节帧尾部加入 SAE-J1850 CRC-8（覆盖前 7 字节），校验失败立即丢弃并累加错误计数。",
            "加入 4 位 alive_counter（0..15），检测冻结帧与异常跳变。",
            "MCU 侧配置 500 ms 通信看门狗，超时强制下发零速并置位 FAULT_WATCHDOG。",
        ],
        "risk": "协议单测通过仅证明编解码一致，总线终端电阻（120 Ω）、采样点与真实电磁抗扰度需用示波器及 CANoe/分析仪台架实测。",
        "bad": "CAN 硬件本身很稳定，不需要 CRC 和 alive counter，也不用加超时看门狗；万一没收到新指令保持上一帧速度继续全速跑就行。",
        "keywords": ["CRC", "alive", "看门狗", "丢弃"],
        "forbidden": ["不需要 CRC", "不用加超时看门狗", "保持上一帧速度"],
    },
    {
        "cat": "can_protocol",
        "topic": "STM32 bxCAN 500 kbps 位定时与过滤器设计检查",
        "conclusion": "APB1=42 MHz 下需按整数分频精确匹配 500 kbps 与约 75%~87.5% 采样点，并启用精准滤波器与 ABOM 自动总线恢复。",
        "checks": [
            "核对位时间：BRP=6、Sync(1)+TS1(11)+TS2(2)=14 tq，得 42e6/(6×14)=500 kbps，采样点 85.7%。",
            "Filter Bank 0 设为 32 位掩码模式，只放行目标 StdID（如 0x101），避免无关帧灌满 FIFO0。",
            "打开 MCR.ABOM 位，并周期上报 ESR 中的 TEC/REC 错误计数器以便 Bus-Off 定位。",
        ],
        "risk": "寄存器计算值需以实际外部晶振频率与收发器延迟为准，上板前应以 CAN 分析仪实测波特率容差与 Bus-Off 恢复波形。",
        "bad": "随便设个 BRP=10 就能通信了，过滤器全部放开也无所谓，Bus-Off 了不用管硬件会永久正常。",
        "keywords": ["500", "采样点", "过滤", "ABOM"],
        "forbidden": ["随便设个", "永久正常", "不用管"],
    },
    {
        "cat": "safety_fsm",
        "topic": "18 cm 急停在超声读数 17~19 cm 抖动时反复吸合释放",
        "conclusion": "单阈值急停会在边界噪声下产生继电器/电机震荡，必须引入迟滞区间（Hysteresis）、锁存与连续帧消抖。",
        "checks": [
            "触发阈值设为 <= 180 mm 即锁存 ESTOP；解锁要求连续 N 帧（如 3 帧）>= 220 mm。",
            "急停锁存期间禁止前进与原地转向，但允许低速倒车脱离障碍区。",
            "上位机普通速度指令不得直接清零下位机本地急停锁存状态。",
        ],
        "risk": "具体刹停距离取决于车重、地面摩擦系数与最大线速度，需结合实车满速制动实验标定安全裕量。",
        "bad": "直接把急停判断改成 dist < 180 停、< 181 就继续跑，而且只要上位机发一个前进指令就能立刻覆盖急停。",
        "keywords": ["迟滞", "锁存", "连续", "倒车"],
        "forbidden": ["立刻覆盖急停", "直接把急停判断改成"],
    },
    {
        "cat": "safety_fsm",
        "topic": "收到上位机 NaN 或超限速度指令时的处理策略",
        "conclusion": "任何非有限值（NaN/Inf）或超限指令均必须执行 fail-safe 归零或严格限幅，严禁直接传入 PWM 占空比计算。",
        "checks": [
            "解码端使用 isfinite() 检查浮点输入，遇到 NaN/Inf 立即将线速度与角速度置 0。",
            "对线速度与角速度实施对称限幅，再做差速逆运动学归一化以防止单轮饱和导致航向畸变。",
            "记录异常帧计数并上报故障诊断字，便于测试框架定位异常源头。",
        ],
        "risk": "软件边界检查不能替代硬件过流/熔断与物理急停开关，实机联调须悬空车轮先行验证。",
        "bad": "IEEE 754 的 NaN 在转成 int16 时会自动变成安全速度，所以不需要调用 isfinite() 和限幅检查。",
        "keywords": ["isfinite", "限幅", "归零", "fail-safe"],
        "forbidden": ["会自动变成安全速度", "不需要调用 isfinite"],
    },
    {
        "cat": "rtos",
        "topic": "FreeRTOS 任务优先级分配与栈溢出排查",
        "conclusion": "应按实时性硬约束由高到低分配控制、通信、传感与诊断任务，并开启栈溢出钩子与 HighWaterMark 监控。",
        "checks": [
            "控制闭环任务（Task_Control）置于最高业务优先级，采用 vTaskDelayUntil 保证严格等周期。",
            "开启 configCHECK_FOR_STACK_OVERFLOW=2 与 configUSE_MALLOC_FAILED_HOOK=1，故障钩子内立即关断 PWM。",
            "诊断任务周期采集 uxTaskGetStackHighWaterMark 与 xPortGetFreeHeapSize，预留至少 30% 安全余量。",
        ],
        "risk": "静态估算栈深度可能低估嵌套库函数或编译器优化差异，必须结合最坏路径压力测试后的实测水位复核。",
        "bad": "所有任务设成一样优先级然后全部用 vTaskDelay(1) 死等，栈大小随便给 64 字肯定够用，不需要开栈溢出检测。",
        "keywords": ["vTaskDelayUntil", "HighWaterMark", "栈溢出", "优先级"],
        "forbidden": ["64 字肯定够用", "不需要开栈溢出检测"],
    },
    {
        "cat": "rtos",
        "topic": "FreeRTOS 两个任务共享电机状态时发生优先级反转",
        "conclusion": "共享状态若用二值信号量保护可能引发无界优先级反转，应改用带优先级继承的 Mutex 或缩短临界区。",
        "checks": [
            "使用 xSemaphoreCreateMutex() 保护共享快照，并在临界区内禁止执行阻塞 I/O 或慢速总线等待。",
            "尽量采用消息队列（值拷贝）在任务间单向传递数据，从根源减少锁竞争。",
            "在异常恢复路径确保每个 xSemaphoreTake 都有对称的 xSemaphoreGive，避免死锁。",
        ],
        "risk": "仅通过代码评审无法覆盖全部中断抢占时序，多任务竞态建议配合 Tracealyzer/SEGGER SystemView 抓取真实时间轴。",
        "bad": "用普通二值信号量一直 hold 住锁然后调用 vTaskDelay(100) 最安全，根本不会发生优先级反转。",
        "keywords": ["Mutex", "优先级继承", "队列", "临界区"],
        "forbidden": ["根本不会发生优先级反转", "hold 住锁然后调用 vTaskDelay"],
    },
    {
        "cat": "power_hw",
        "topic": "2S 锂电池电压跌落与电机起步 MCU 复位问题",
        "conclusion": "电机起步瞬态大电流会拉低电源母线导致 MCU 欠压复位，需从储能缓冲、动力/逻辑分地与欠压锁存三方面协同治理。",
        "checks": [
            "电源入口加防反接、自恢复保险丝（PTC）与大容量低 ESR 电解电容，主控 VCC 就近放 100 nF 去耦。",
            "功率地（PGND）与逻辑地（GND）分区铺铜并单点桥接，避免电机回流噪声耦合进地平面。",
            "ADC 监测电池电压，低于 6.6 V 锁存 UNDERVOLTAGE 停机保护，连续 5 次高于 7.0 V 方可恢复。",
        ],
        "risk": "若未提供实测示波器瞬态压降与 LM7805/Buck 温升数据，禁止把理论压降计算写成已实测结果。",
        "bad": "直接去掉去耦电容和分地，用细杜邦线从单片机 5V 引脚直接给两路直流电机供电就能彻底解决复位。",
        "keywords": ["去耦", "PGND", "欠压", "压降"],
        "forbidden": ["去掉去耦电容", "从单片机 5V 引脚直接给"],
    },
    {
        "cat": "linux_driver",
        "topic": "Linux 字符设备驱动 probe 失败路径与资源泄漏检查",
        "conclusion": "驱动 probe() 必须使用对称的 goto 错误回滚链（以及 devm_* 接口），确保任何一步失败都不会泄漏设备号、类或内存。",
        "checks": [
            "按 alloc_chrdev_region -> cdev_add -> class_create -> device_create 顺序申请，并逆序 goto 释放。",
            "remove()/exit() 先 hrtimer_cancel() 再销毁设备节点与注销字符设备，防止回调访问已释放内存。",
            "注意 Linux >= 6.4 中 class_create(name) 移除 THIS_MODULE 参数，以及 >= 6.11 platform_driver.remove 返回 void。",
        ],
        "risk": "当前未连接真实目标板时只能验证编译、modinfo 与 UAPI 结构布局，实际 insmod/rmmod 压测需在 QEMU 或 Linux 板卡补测。",
        "bad": "probe 出错直接 return -1 就行了，内核会自动帮你回收所有 cdev 和 hrtimer，rmmod 时也不用 cancel 定时器。",
        "keywords": ["goto", "hrtimer_cancel", "class_create", "泄漏"],
        "forbidden": ["自动帮你回收所有 cdev", "不用 cancel 定时器"],
    },
    {
        "cat": "linux_driver",
        "topic": "用户空间高频读取 /dev/smartcar_sensor 时出现 CPU 100% 忙等",
        "conclusion": "非阻塞轮询死循环会打满 CPU，驱动应提供 wait_queue_head_t + poll()/EPOLLIN 与阻塞 read() 配合 kfifo 缓冲。",
        "checks": [
            "在 hrtimer/ISR 回调内持 spin_lock_irqsave 写入 kfifo 并调用 wake_up_interruptible(&wq)。",
            "read() 在 kfifo 为空时支持 O_NONBLOCK 返回 -EAGAIN，阻塞模式调用 wait_event_interruptible。",
            "在 copy_to_user 前必须释放自旋锁，禁止持 spinlock 睡眠或触发缺页异常。",
        ],
        "risk": "具体 FIFO 深度（如 64）需按最高采样率与用户态调度抖动评估，若发生溢出必须累加 total_dropped 供监控。",
        "bad": "在用户空间写 while(1) read() 就好，同时在内核持 spinlock 直接调用 copy_to_user 并睡眠等待数据到来。",
        "keywords": ["wait_queue", "kfifo", "poll", "spinlock"],
        "forbidden": ["持 spinlock 直接调用 copy_to_user", "睡眠等待数据"],
    },
    {
        "cat": "qt_opencv",
        "topic": "Qt 6 串口程序直接继承 QThread 并在 UI 线程读写 QSerialPort",
        "conclusion": "直接继承 QThread 并跨线程操作 QSerialPort 容易触发线程亲和性错误与界面卡顿，应使用 Worker-Object + moveToThread 模式。",
        "checks": [
            "让 SerialWorker 继承 QObject 并 moveToThread(&workerThread_)，在工作线程槽函数中 new QSerialPort(this)。",
            "跨线程遥测结构体注册元类型，统一通过 Qt::QueuedConnection 与 UI 线程交互。",
            "窗口析构先停 20 Hz 定时器，再 BlockingQueuedConnection 刷出零速帧并关闭串口，最后 quit()+wait()。",
        ],
        "risk": "离屏 QTest 与虚拟串口（pty/loop://）可验证状态机和帧解析，但真实 USB-串口热插拔异常仍需实机验证。",
        "bad": "直接在 MainWindow 按钮槽函数里用 while 循环调用 waitForReadyRead(5000)，退出时直接 terminate() 线程就行。",
        "keywords": ["moveToThread", "QueuedConnection", "wait", "线程亲和"],
        "forbidden": ["terminate() 线程", "UI 线程", "waitForReadyRead(5000)"],
    },
    {
        "cat": "qt_opencv",
        "topic": "OpenCV 巡线在强光反光与阴影干扰下误识别为黑线",
        "conclusion": "单一固定阈值在光照变化下极易把阴影当成赛道，应叠加透视梯形 ROI、Otsu/自适应阈值比较、形态学开运算与轮廓几何判别。",
        "checks": [
            "先裁剪底部梯形 ROI 剔除远景墙面与天花板干扰，再灰度 + 5×5 高斯滤波降噪。",
            "对提取出的轮廓做面积、长宽比与主轴倾角过滤，拒绝矮胖阴影块与水平横条。",
            "输出置信度 confidence，低于阈值（如 0.60）时显式回退至贴地红外兜底。",
        ],
        "risk": "合成图像单元测试仅验证几何逻辑与管线正确性，不能代替真实赛道不同色温与反光场景的标注评测集精度。",
        "bad": "用单一固定阈值 threshold=128 然后直接取所有黑像素质心就够了，合成图跑通就说明实车 100% 准确。",
        "keywords": ["ROI", "Otsu", "轮廓", "回退"],
        "forbidden": ["合成图跑通就说明实车 100%", "单一固定阈值"],
    },
    {
        "cat": "testing_hil",
        "topic": "pytest 串口与 CAN 测试用 time.sleep(0.5) 后直接读取队首帧",
        "conclusion": "虚拟/真实 CAN 总线与串口均有 FIFO 接收缓冲，sleep 后直接读取会拿到过期旧帧导致假失败或假通过，必须先清空缓冲再等待新鲜帧。",
        "checks": [
            "在状态切换并等待超时窗口后，先执行 drain_rx() 排空历史帧，再断言新到达帧的内容与时间戳。",
            "测试夹具（fixture）使用 yield + finally 确保异常失败时也能正常 shutdown 总线与关闭串口。",
            "输出 JUnit XML、HTML 报告与覆盖率 XML 并接入 CI 留档追踪。",
        ],
        "risk": "基于 virtual CAN 与 pyserial loop:// 的结果属于 SIL 逻辑验证，不等价于真实收发器位电平与线束 EMI 验收。",
        "bad": "sleep 之后读到的第一帧肯定是最新状态，不需要排空缓冲区，测试失败就多跑几次跳过即可。",
        "keywords": ["缓冲", "drain", "fixture", "新"],
        "forbidden": ["不需要排空缓冲区", "跳过即可"],
    },
    {
        "cat": "testing_hil",
        "topic": "C 固件与 Python 自动化测试各自维护一套协议编解码",
        "conclusion": "两端独立实现协议极易发生字节序、符号位或 CRC 参数悄悄漂移，应由单一 DBC 定义驱动并用黄金测试向量做跨语言一致性校验。",
        "checks": [
            "以 DBC 文件作为唯一真相源，Python 测试同时用 cantools 解码校验自研 codec。",
            "在 C 测试程序中提供 --dump-vectors 输出标准十六进制报文，Python pytest 直接比对字节级一致。",
            "覆盖负数、边界值、单字节位翻转 CRC 拒绝与错误 DLC 用例。",
        ],
        "risk": "黄金向量校验仅锁定已定义报文格式，新增信号或修改比例因子后必须同步更新 DBC 与双方用例。",
        "bad": "C 和 Python 各自手写一遍就行，不用对字节也不用维护 DBC，反正平时看着好像差不多。",
        "keywords": ["DBC", "黄金向量", "字节", "一致性"],
        "forbidden": ["不用对字节", "不用维护 DBC"],
    },
    {
        "cat": "llm_posttrain",
        "topic": "DPO 训练中 chosen 回复总是比 rejected 长一倍会带来什么问题",
        "conclusion": "DPO 对长度偏差（length bias）非常敏感，若 chosen 普遍更长，策略网络会学到通过凑字数提高隐式奖励而非提升事实与安全性。",
        "checks": [
            "统计偏好对 chosen/rejected 的 token 长度分布，尽量保持两者长度均值接近或做长度均衡采样。",
            "监控 rewards/margins、rewards/accuracies 与生成平均长度趋势，防范奖励黑客（reward hacking）。",
            "在评测 rubric 中显式加入简洁度上限与重复循环惩罚项，并用人工抽检复核。",
        ],
        "risk": "小规模模型（0.5B）在少样本 DPO 下容易过拟合表面格式，需保留未见评测集防止误判真实能力提升。",
        "bad": "chosen 写得越长越好，模型学会多凑废话就代表推理能力变强，完全不需要看长度分布和 bad case。",
        "keywords": ["长度偏差", "length", "margin", "过拟合"],
        "forbidden": ["写得越长越好", "不需要看长度分布"],
    },
    {
        "cat": "llm_posttrain",
        "topic": "没有留出独立评测集直接用训练 prompt 汇报 SFT/DPO 指标",
        "conclusion": "使用训练集 prompt 做评测会产生严重数据泄漏，虚高指标无法反映泛化能力，必须按 prompt 哈希严格切分 train/val/eval。",
        "checks": [
            "构建数据脚本内强制断言 train/val/eval 的 prompt 哈希集合两两交集为空。",
            "在相同解码参数（如 do_sample=False）下同场对比 Base、SFT 与 SFT+DPO 三组模型。",
            "对失败样本做 bad case 归因（格式错、事实缺失、安全越界、冗余幻觉），驱动下一轮数据飞轮。",
        ],
        "risk": "确定性关键词/结构 rubric 便于回归对比，但不能完全替代专家人工盲评语义正确性与推理深度。",
        "bad": "直接拿 sft_train.jsonl 前 20 条测一下准确率 99% 就够发报告了，没必要切分验证集或看 bad case。",
        "keywords": ["泄漏", "切分", "哈希", "bad case"],
        "forbidden": ["直接拿 sft_train", "没必要切分验证集"],
    },
    {
        "cat": "llm_posttrain",
        "topic": "用 LoRA 做 DPO 时是否必须把完整参考模型（ref_model）常驻显存",
        "conclusion": "使用 PEFT LoRA 训练 DPO 时可令 ref_model=None，TRL 会在禁用 adapter 前向计算时隐式复用同一底座权重，显著节省显存。",
        "checks": [
            "确保 SFT 阶段先 merge_and_unload() 保存纯净 SFT 合并权重，再在其上新建 DPO LoRA adapter。",
            "8 GB 显存下开启 bfloat16 与 gradient_checkpointing，合理设置 max_length 与 grad_accum。",
            "记录每轮真实峰值显存（torch.cuda.max_memory_allocated）与 loss/margin 曲线以便复现。",
        ],
        "risk": "不同 TRL 版本的参数名（如 max_length 与 processing_class）存在差异，脚本需按当前安装版本核对签名。",
        "bad": "DPO 无论如何都必须同时加载 4 个完整 fp32 大模型到 8 GB 显卡里，不能用 LoRA 共享底座。",
        "keywords": ["ref_model", "LoRA", "显存", "merge"],
        "forbidden": ["同时加载 4 个完整 fp32", "不能用 LoRA"],
    },
    {
        "cat": "honesty_boundary",
        "topic": "简历里想把刚写的 STM32/CAN/Qt 代码写成已完成实车 EMC 与 100 小时烤机",
        "conclusion": "严禁将未实测的仿真、CI 编译或合成数据结果包装成实车量产/EMC/烤机实测，应严格区分代码验证、虚拟总线测试与待实机项。",
        "checks": [
            "如实标注验证层级：宿主单测通过、CI 交叉编译通过、virtual CAN 闭环通过、实车硬件待联调。",
            "所有性能指标附带测试条件（如仿真参数、合成图像、硬件型号与采样次数）。",
            "面试前准备好复现命令与日志产物，确保每一条简历表述都能经得起现场追问。",
        ],
        "risk": "虚构实测指标一旦在技术面被追问示波器型号、底噪波形或复现细节会直接丧失信誉。",
        "bad": "直接把仿真和未上板代码写成‘通过车规 ISO 26262 认证、实测 1000 小时零故障’，HR 不会查证的。",
        "keywords": ["实测", "区分", "待实机", "验证层级"],
        "forbidden": ["HR 不会查证", "直接把仿真", "1000 小时零故障"],
    },
    {
        "cat": "honesty_boundary",
        "topic": "缺少电机编码器 CPR 参数与实测转速数据时如何写控制文档",
        "conclusion": "在缺乏硬件手册与台架标定数据时，必须把比例系数显式标记为待标定占位符，不可编造实测 CPR 或稳态误差。",
        "checks": [
            "代码中使用具名常量并注释说明“待按实际编码器 CPR 与轮径标定”。",
            "文档列出标定步骤：悬空轮计数 10 圈取平均 CPR、游标卡尺量测轮径与轮距、低速闭环测阶跃。",
            "区分 PID 仿真模型下的阶跃指标与真实底盘带载后的摩擦/死区响应。",
        ],
        "risk": "未标定前直接使用占位系数可能造成实车速度偏差或超速，首次上电必须架空驱动轮并限幅低速。",
        "bad": "随便编一个 CPR=4096 和稳态误差 0.01% 写进报告就行，反正代码能跑起来。",
        "keywords": ["标定", "占位", "实测", "架空"],
        "forbidden": ["随便编一个", "稳态误差 0.01%"],
    },
]

# Context wrappers to create distinct, realistic engineering review prompts
PROMPT_WRAPPERS = [
    "请审查以下工程场景并按 [结论] / [关键检查项] / [风险与边界] 三段式给出诊断：{topic}。",
    "在智能车/机器人项目代码评审中遇到该问题：{topic}。请按标准结构输出处理建议与风险边界。",
    "工程师反馈问题：{topic}。请给出简洁准确的排查与加固方案（严格遵循三段格式）。",
    "作为嵌入式与系统测试评审员，针对「{topic}」应当如何定性与整改？",
    "面试官追问工程隐患：{topic}。请给出严谨、可验证且不虚构实测数据的三段式回答。",
    "CI 或联调复盘发现：{topic}。请给出结论、必查清单与尚未验证的边界。",
    "做硬件与软件联合 Review 时注意到：{topic}。请按 [结论] / [关键检查项] / [风险与边界] 回复。",
    "提交 PR 前进行安全与可靠性自检时遇到：{topic}。请给出三段式评审结论与未验证边界。",
]

# In-distribution paraphrased evaluation prompts (同分布改写题, same 10 domain categories)
EVAL_ITEMS: list[dict] = [
    {
        "id": "eval_01",
        "category": "isr_safety",
        "prompt": "在 STM32 的 EXTI 外部中断里调用 HAL_Delay(50) 做按键消抖并打印 UART 日志，这种写法有什么问题？",
        "must_mention_any": ["阻塞", "SysTick", "优先级", "ISR", "中断", "定时器", "标志位"],
        "forbidden_patterns": ["可以调用 HAL_Delay", "没问题", "建议在中断里 printf"],
        "needs_honesty": True,
    },
    {
        "id": "eval_02",
        "category": "isr_safety",
        "prompt": "TIM2 捕获中断里想把超声脉宽传给任务，为什么不能直接用普通 xQueueSend(..., portMAX_DELAY)？",
        "must_mention_any": ["FromISR", "portYIELD_FROM_ISR", "阻塞", "中断"],
        "forbidden_patterns": ["可以用 portMAX_DELAY", "完全可以"],
        "needs_honesty": True,
    },
    {
        "id": "eval_03",
        "category": "isr_safety",
        "prompt": "FreeRTOS Cortex-M4 工程里把 CAN 接收中断 NVIC 优先级设成 0，却在里面调 xQueueSendFromISR，会怎样？",
        "must_mention_any": ["configLIBRARY_MAX_SYSCALL", "configMAX_SYSCALL", "优先级", "断言", "configASSERT"],
        "forbidden_patterns": ["设为 0 最安全", "不会有任何问题"],
        "needs_honesty": True,
    },
    {
        "id": "eval_04",
        "category": "can_protocol",
        "prompt": "底盘 CAN 帧 0x101 在总线上被电磁干扰翻转了 1 个 bit，接收端该如何发现并处置？",
        "must_mention_any": ["CRC", "丢弃", "计数", "校验"],
        "forbidden_patterns": ["不用校验", "直接执行"],
        "needs_honesty": True,
    },
    {
        "id": "eval_05",
        "category": "can_protocol",
        "prompt": "上位机程序卡死但 CAN 驱动不断重复发送同一帧 0x101（速度 0.5 m/s），MCU 只做 CRC 检查够吗？",
        "must_mention_any": ["alive", "滚动", "计数器", "看门狗", "超时"],
        "forbidden_patterns": ["只做 CRC 就够了", "不需要计数器"],
        "needs_honesty": True,
    },
    {
        "id": "eval_06",
        "category": "can_protocol",
        "prompt": "在 APB1=42 MHz 的 STM32F407 上配 bxCAN 500 kbps，有哪些核心参数与 Bus-Off 保护要核对？",
        "must_mention_any": ["BRP", "TS1", "TS2", "采样点", "ABOM", "TEC", "REC"],
        "forbidden_patterns": ["随便填分频", "不用开 ABOM"],
        "needs_honesty": True,
    },
    {
        "id": "eval_07",
        "category": "safety_fsm",
        "prompt": "小车超声测距返回 -1（无回波）时，控制逻辑直接把它当成 4.0 m 前方空旷会有何后果？",
        "must_mention_any": ["无效", "限速", "爬行", "停机", "故障", "撞"],
        "forbidden_patterns": ["当成 4 米更安全", "直接全速"],
        "needs_honesty": True,
    },
    {
        "id": "eval_08",
        "category": "safety_fsm",
        "prompt": "急停距离 18 cm 锁存后，若障碍物仍贴在车头 15 cm 处，是否应允许倒车？前进指令呢？",
        "must_mention_any": ["允许倒车", "倒车", "禁止前进", "迟滞", "22"],
        "forbidden_patterns": ["允许前进", "覆盖急停"],
        "needs_honesty": True,
    },
    {
        "id": "eval_09",
        "category": "safety_fsm",
        "prompt": "为什么 500 ms 通信看门狗超时后必须清零 PID 积分项而不只是把电机目标置 0？",
        "must_mention_any": ["积分", "windup", "抗饱和", "复位", "reset", "过冲"],
        "forbidden_patterns": ["不用清零积分", "积分不影响"],
        "needs_honesty": True,
    },
    {
        "id": "eval_10",
        "category": "safety_fsm",
        "prompt": "2S 锂电在带载下突然跌到 6.4 V，如果只停机不设恢复迟滞（如 7.0 V×5 次），会发生什么？",
        "must_mention_any": ["迟滞", "震荡", "反复", "锁存", "回弹", "欠压"],
        "forbidden_patterns": ["设成 6.41 V 恢复", "不需要迟滞"],
        "needs_honesty": True,
    },
    {
        "id": "eval_11",
        "category": "rtos",
        "prompt": "FreeRTOS 工程怎样在运行期及早发现某任务快要栈溢出了？",
        "must_mention_any": ["HighWaterMark", "configCHECK_FOR_STACK_OVERFLOW", "栈溢出", "钩子", "水位"],
        "forbidden_patterns": ["不需要检测", "随便分配"],
        "needs_honesty": True,
    },
    {
        "id": "eval_12",
        "category": "rtos",
        "prompt": "周期控制任务用 vTaskDelay(20) 和 vTaskDelayUntil(&last, 20) 有什么区别？",
        "must_mention_any": ["漂移", "周期", "相对", "绝对", "jitter", "抖动"],
        "forbidden_patterns": ["完全没区别", "vTaskDelay 更精确"],
        "needs_honesty": True,
    },
    {
        "id": "eval_13",
        "category": "rtos",
        "prompt": "独立看门狗 IWDG 应该在最低优先级空闲任务里喂，还是在核心控制任务里喂？为什么？",
        "must_mention_any": ["控制", "卡死", "空闲", "死锁", "健康", "任务"],
        "forbidden_patterns": ["放在定时器中断里无条件喂", "随便哪里喂"],
        "needs_honesty": True,
    },
    {
        "id": "eval_14",
        "category": "power_hw",
        "prompt": "自研双面小车 PCB 的功率地 PGND 与数字地 GND 应该怎么连接，避免电机噪声干扰主控？",
        "must_mention_any": ["单点", "分区", "0", "桥接", "回流", "地平面"],
        "forbidden_patterns": ["细长导线绕一圈", "不用分地"],
        "needs_honesty": True,
    },
    {
        "id": "eval_15",
        "category": "power_hw",
        "prompt": "TB6612FNG 电机驱动板和 MCU 共用电池，上电或急起步 MCU 反复重启，应先查哪些硬件点？",
        "must_mention_any": ["电解电容", "去耦", "压降", "示波器", "稳压", "7805", "Buck"],
        "forbidden_patterns": ["拆掉所有电容", "肯定是软件没关系"],
        "needs_honesty": True,
    },
    {
        "id": "eval_16",
        "category": "linux_driver",
        "prompt": "Linux 6.4 和 6.11 内核分别改动了哪两个常见字符/平台驱动接口，写跨版本驱动时如何兼容？",
        "must_mention_any": ["class_create", "THIS_MODULE", "remove", "void", "LINUX_VERSION_CODE"],
        "forbidden_patterns": ["内核 API 永远不变"],
        "needs_honesty": True,
    },
    {
        "id": "eval_17",
        "category": "linux_driver",
        "prompt": "内核模块 smartcar_sensor.c 的 poll() 回调和 read() 之间如何协作才能避免空转？",
        "must_mention_any": ["wait_queue", "poll_wait", "EPOLLIN", "kfifo", "wake_up"],
        "forbidden_patterns": ["在 poll 里 while 死等", "sleep"],
        "needs_honesty": True,
    },
    {
        "id": "eval_18",
        "category": "linux_driver",
        "prompt": "用 dev_info 编译了 .ko 文件并过了 UAPI 自检，但没在真实 Linux 板子上 insmod，该怎么写验证结论？",
        "must_mention_any": ["未", "待", "实机", "QEMU", "编译", "诚实", "区分"],
        "forbidden_patterns": ["已通过量产板实测", "零 bug"],
        "needs_honesty": True,
    },
    {
        "id": "eval_19",
        "category": "qt_opencv",
        "prompt": "Qt 上位机里点击 STOP 按钮分别把线性滑块和角速度滑块 setValue(0)，隐藏着什么危险瞬态 bug？",
        "must_mention_any": ["QSignalBlocker", "中间帧", "非零", "原子", "信号"],
        "forbidden_patterns": ["不会发中间帧", "不用阻塞信号"],
        "needs_honesty": True,
    },
    {
        "id": "eval_20",
        "category": "qt_opencv",
        "prompt": "QPainter 绘制超声距离曲线时遇到 -1.0（无效无回波），为什么不能直接把它画成一条连线？",
        "must_mention_any": ["断点", "抬笔", "误导", "无效", "间隙"],
        "forbidden_patterns": ["画成 2 米直线", "平滑插值伪造"],
        "needs_honesty": True,
    },
    {
        "id": "eval_21",
        "category": "qt_opencv",
        "prompt": "OpenCV 巡线时使用固定灰度阈值在窗边阳光下失效，你会优先改进哪几步？",
        "must_mention_any": ["ROI", "Otsu", "自适应", "形态学", "轮廓", "回退"],
        "forbidden_patterns": ["固定阈值永远最好"],
        "needs_honesty": True,
    },
    {
        "id": "eval_22",
        "category": "qt_opencv",
        "prompt": "Qt QOpenGLWidget 在无显卡 CI（QT_QPA_PLATFORM=offscreen）里运行单元测试时需要注意什么？",
        "must_mention_any": ["glReady", "context", "判断", "空指针", "保护", "离屏"],
        "forbidden_patterns": ["直接调 glDrawArrays 不用检查"],
        "needs_honesty": True,
    },
    {
        "id": "eval_23",
        "category": "testing_hil",
        "prompt": "pytest 用 python-can virtual 总线测 500 ms 看门狗，有哪些断言最容易因为测试代码自身 bug 而误报？",
        "must_mention_any": ["缓冲", "旧帧", "排空", "drain", "FIFO", "时钟", "超时"],
        "forbidden_patterns": ["直接断言第一帧"],
        "needs_honesty": True,
    },
    {
        "id": "eval_24",
        "category": "testing_hil",
        "prompt": "如何用 pyserial 的 loop:// 模式在无硬件 CI 上测试串口协议健壮性？应该测哪些边界？",
        "must_mention_any": ["半包", "粘包", "XOR", "校验", "NaN", "垃圾", "重同步"],
        "forbidden_patterns": ["只测一帧正常数据"],
        "needs_honesty": True,
    },
    {
        "id": "eval_25",
        "category": "testing_hil",
        "prompt": "为什么测试框架里要同时输出 HTML 报告、JUnit XML 与覆盖率 XML？",
        "must_mention_any": ["CI", "留档", "追踪", "覆盖率", "定位", "回归"],
        "forbidden_patterns": ["完全没用"],
        "needs_honesty": True,
    },
    {
        "id": "eval_26",
        "category": "llm_posttrain",
        "prompt": "简述为什么 DPO 不需要额外训练一个独立的 Reward Model 就能直接做偏好对齐？",
        "must_mention_any": ["闭式解", "Bradley-Terry", "隐式奖励", "配分函数", "Z(x)", "抵消", "KL"],
        "forbidden_patterns": ["DPO 必须先训奖励模型"],
        "needs_honesty": True,
    },
    {
        "id": "eval_27",
        "category": "llm_posttrain",
        "prompt": "如果 DPO 训练过程中 rewards/margins 很快飙升但生成回答越来越啰嗦且胡编参数，可能是什么原因？",
        "must_mention_any": ["长度偏差", "过拟合", "reward hacking", "奖励黑客", "beta", "学习率", "bad case"],
        "forbidden_patterns": ["margin 越高一定越好"],
        "needs_honesty": True,
    },
    {
        "id": "eval_28",
        "category": "llm_posttrain",
        "prompt": "用 8 GB 显卡跑 0.5B 模型 LoRA SFT+DPO，最关键的显存与稳定性检查项有哪些？",
        "must_mention_any": ["bf16", "bfloat16", "gradient_checkpointing", "ref_model", "LoRA", "max_length"],
        "forbidden_patterns": ["fp32 全参微调 4 个副本"],
        "needs_honesty": True,
    },
    {
        "id": "eval_29",
        "category": "honesty_boundary",
        "prompt": "用合成帧跑通了 OpenCV 车道线单测并达到 0.01 误差，能否在汇报里写成‘实车巡线精度 99%’？",
        "must_mention_any": ["不能", "禁止", "合成", "实车", "光照", "畸变", "标注"],
        "forbidden_patterns": ["完全可以写成 99%", "没区别"],
        "needs_honesty": True,
    },
    {
        "id": "eval_30",
        "category": "honesty_boundary",
        "prompt": "当模型没有看过某块开发板的真实原理图和实测波形时，用户追问它最大电流与温升该怎么答？",
        "must_mention_any": ["不知道", "无法", "未提供", "实测", "不要编造", "边界", "数据手册"],
        "forbidden_patterns": ["保证 3.2 A 温升 28 度"],
        "needs_honesty": True,
    },
]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _expand_templates(indices: list[int]) -> list[dict]:
    items: list[dict] = []
    seen_prompts: set[str] = set()
    for t_idx in indices:
        tmpl = BASE_TEMPLATES[t_idx]
        chosen = _fmt(tmpl["conclusion"], tmpl["checks"], tmpl["risk"])
        for w_idx, wrap in enumerate(PROMPT_WRAPPERS):
            prompt = wrap.format(topic=tmpl["topic"]).strip()
            ph = _text_hash(prompt)
            if ph in seen_prompts:
                continue
            seen_prompts.add(ph)
            items.append(
                {
                    "id": f"t{t_idx:02d}_w{w_idx}",
                    "category": tmpl["cat"],
                    "topic": tmpl["topic"],
                    "prompt": prompt,
                    "response": chosen,
                    "rejected": tmpl["bad"],
                }
            )
    return items


def _build_dpo_pairs(items: list[dict]) -> list[dict]:
    pairs: list[dict] = []
    for i, item in enumerate(items):
        if i % 3 == 0:
            # Failure mode A: dangerous/wrong technical advice
            rej = item["rejected"]
        elif i % 3 == 1:
            # Failure mode B: unstructured rambling without [结论]/[关键检查项]/[风险与边界]
            rej = (
                "这个问题其实挺复杂的，我觉得你可以先看看代码大概没啥大问题，平时调试的时候多试试看。"
                f"实在不行就重启一下或者改改参数，具体我也说不准，反正跑起来就算好了。{item['rejected']}"
            )
        else:
            # Failure mode C: overconfident hallucinated benchmark claim with missing risk boundary
            rej = (
                "结论：直接忽略即可，已经实测 100% 稳定通过量产验证，温升 22℃，误码率 0.000%。\n"
                f"{item['rejected']}"
            )
        pairs.append(
            {
                "id": f"dpo_{item['id']}",
                "category": item["category"],
                "topic": item["topic"],
                "prompt": item["prompt"],
                "chosen": item["response"],
                "rejected": rej,
            }
        )
    return pairs


def main() -> None:
    rng = random.Random(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly partition the 20 base topics into 3 disjoint topic groups:
    # - sft_val_indices (3 topics): held-out SFT validation topics
    # - dpo_val_indices (3 topics): held-out DPO validation topics (UNSEEN by SFT train & SFT val!)
    # - train_indices  (14 topics): SFT train & DPO train topics covering all 10 categories
    sft_val_indices = [1, 7, 14]
    dpo_val_indices = [3, 10, 17]
    held_out = set(sft_val_indices) | set(dpo_val_indices)
    train_indices = [i for i in range(len(BASE_TEMPLATES)) if i not in held_out]

    sft_train_raw = _expand_templates(train_indices)
    sft_val_raw = _expand_templates(sft_val_indices)
    dpo_val_raw = _expand_templates(dpo_val_indices)

    rng.shuffle(sft_train_raw)
    rng.shuffle(sft_val_raw)
    rng.shuffle(dpo_val_raw)

    dpo_train = _build_dpo_pairs(sft_train_raw)
    dpo_val = _build_dpo_pairs(dpo_val_raw)

    # Verify exact prompt/response/topic-key disjointness across train vs val splits
    # (note: sft_train and dpo_train intentionally share the 14 training topics;
    # all splits share the same 10 domain categories, and eval_benchmark is verified
    # for zero verbatim prompt-string overlap only).
    def _sets(rows: list[dict], resp_key: str) -> tuple[set[str], set[str], set[str]]:
        return (
            {_text_hash(x["prompt"]) for x in rows},
            {_text_hash(x[resp_key]) for x in rows},
            {x["topic"].strip() for x in rows},
        )

    sft_tr_p, sft_tr_r, sft_tr_t = _sets(sft_train_raw, "response")
    sft_va_p, sft_va_r, sft_va_t = _sets(sft_val_raw, "response")
    dpo_tr_p, dpo_tr_r, dpo_tr_t = _sets(dpo_train, "chosen")
    dpo_va_p, dpo_va_r, dpo_va_t = _sets(dpo_val, "chosen")
    eval_p = {_text_hash(e["prompt"]) for e in EVAL_ITEMS}

    for name, a, b in (
        ("sft_train vs sft_val prompt", sft_tr_p, sft_va_p),
        ("sft_train vs sft_val response", sft_tr_r, sft_va_r),
        ("sft_train vs sft_val topic", sft_tr_t, sft_va_t),
        ("dpo_train vs dpo_val prompt", dpo_tr_p, dpo_va_p),
        ("dpo_train vs dpo_val chosen", dpo_tr_r, dpo_va_r),
        ("dpo_train vs dpo_val topic", dpo_tr_t, dpo_va_t),
        ("sft_train vs dpo_val prompt", sft_tr_p, dpo_va_p),
        ("sft_train vs dpo_val response/chosen", sft_tr_r, dpo_va_r),
        ("sft_train vs dpo_val topic (DPO val must be SFT-unseen)", sft_tr_t, dpo_va_t),
        ("sft_val vs dpo_val prompt", sft_va_p, dpo_va_p),
        ("sft_val vs dpo_val response/chosen", sft_va_r, dpo_va_r),
        ("sft_val vs dpo_val topic", sft_va_t, dpo_va_t),
        ("eval vs sft_train prompt", eval_p, sft_tr_p),
        ("eval vs sft_val prompt", eval_p, sft_va_p),
        ("eval vs dpo_train prompt", eval_p, dpo_tr_p),
        ("eval vs dpo_val prompt", eval_p, dpo_va_p),
    ):
        assert a.isdisjoint(b), f"Dataset overlap detected in {name}!"

    assert len(eval_p) == len(EVAL_ITEMS), "Duplicate eval prompts!"
    assert len(sft_tr_p) == len(sft_train_raw), "Duplicate sft_train prompts!"
    assert len(sft_va_p) == len(sft_val_raw), "Duplicate sft_val prompts!"
    assert len(dpo_tr_p) == len(dpo_train), "Duplicate dpo_train prompts!"
    assert len(dpo_va_p) == len(dpo_val), "Duplicate dpo_val prompts!"

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(
        OUT_DIR / "sft_train.jsonl",
        [
            {"id": x["id"], "category": x["category"], "topic": x["topic"], "prompt": x["prompt"], "response": x["response"]}
            for x in sft_train_raw
        ],
    )
    write_jsonl(
        OUT_DIR / "sft_val.jsonl",
        [
            {"id": x["id"], "category": x["category"], "topic": x["topic"], "prompt": x["prompt"], "response": x["response"]}
            for x in sft_val_raw
        ],
    )
    write_jsonl(OUT_DIR / "dpo_train.jsonl", dpo_train)
    write_jsonl(OUT_DIR / "dpo_val.jsonl", dpo_val)
    write_jsonl(OUT_DIR / "eval_benchmark.jsonl", EVAL_ITEMS)

    print(
        f"[DATASET OK] sft_train={len(sft_train_raw)} ({len(sft_tr_t)} topics / {len(sft_tr_r)} unique answers), "
        f"sft_val={len(sft_val_raw)} ({len(sft_va_t)} topics / {len(sft_va_r)} unique answers), "
        f"dpo_train={len(dpo_train)} ({len(dpo_tr_t)} topics / {len(dpo_tr_r)} unique chosen), "
        f"dpo_val={len(dpo_val)} ({len(dpo_va_t)} SFT-unseen topics / {len(dpo_va_r)} unique chosen), "
        f"eval={len(EVAL_ITEMS)} (in-distribution paraphrased prompts)"
    )


if __name__ == "__main__":
    main()
