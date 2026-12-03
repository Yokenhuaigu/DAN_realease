# 课堂盲测：5.74 个百分点来自哪里？

你正在审核两次 RAF-DB 表情识别实验。材料来自实际运行记录，模型和权重文件用 A、B 编号。可依据下面的摘录和仓库源码完成练习。

## 第一轮：只看结果

两次训练各运行 40 轮。下表是两份入选检查点在 3,068 张官方测试图上的指标。

| 运行 | 入选轮次 | 准确率 | 平衡准确率 |
| --- | ---: | ---: | ---: |
| A | 29 | 88.69% | 82.41% |
| B | 26 | 82.95% | 74.66% |

**待审核结论**：A 比 B 高 5.74 个百分点，这个差距来自模型结构。

先记录你是否接受这句话。列出两条你需要核实的信息，再看下一轮的证据。

## 第二轮：核对线索

### 初始化文件校验记录

| 运行 | 匿名文件名 | 本地初始化文件的 SHA-256 |
| --- | --- | --- |
| A | init-A.pth | 734341508e3ddbcd181e40da0173cf2c77cd0de3bc2455715cc1b7f42a63a6f6 |
| B | init-B.pth | f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec |

### 运行 A 的日志摘录

~~~text
Whole train set size: 12271
Validation set size: 3068
[Epoch 13] Validation accuracy:0.8866. bacc:0.8107. Loss:0.559
[Epoch 29] Validation accuracy:0.8869. bacc:0.8241. Loss:0.562
~~~

### 运行 B 的日志摘录

~~~text
Training size: 9816. Validation size: 2455. Seed: 42.
[Epoch 26] Training accuracy 0.8852, loss 0.3266, LR 0.000125. Validation accuracy 0.8354, balanced accuracy 0.7573, loss 0.5461. Best epoch 26.
[Test, epoch 26] 3068 samples. Accuracy 0.8295, balanced accuracy 0.7466, loss 0.5432.
~~~

## 提交你的审查意见

1. 对照[初始化权重说明](../../model/README.md)，追溯 A 和 B 的初始化来源。写出你依据的 SHA-256 或源码位置。
2. 在[训练与评估指南](../experiments.md)及其对应源码中确认，两次运行各用哪批样本选模，按什么指标选择检查点。解释这些差异会怎样影响结果解读。
3. 改写待审核结论，并给出一套更公平的复跑设置，写明初始化、数据划分、选模规则和最终测试安排。
