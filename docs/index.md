# 神经网络与深度学习

**面向成人教育人工智能技术应用专业（专科）的《神经网络与深度学习》教材**

<!-- 书名、课程信息框和“目录与实验”表由 python tools/course.py sync 根据 course.yml 生成；全书概览表由 python tools/book_stats.py 生成 -->

<!-- course:start -->
!!! abstract "课程信息"
    3 学分 · 54 学时（理论 36 学时 + 实验 18 学时） · 第 3 学期 · 10 章 · 27 个实验 · 期末开卷

    对应证书：人工智能训练师（三级）、人工智能数据处理工程师（高级）、Python 技术应用工程师（高级）、人工智能应用工程师（高级）
<!-- course:end -->

<!-- showcase:start -->
## 先玩一玩

<p class="sc-tagline">从一个神经元到 Transformer，把深度学习拆开看</p>

<div class="showcase" aria-label="精选交互动画">
<ol class="sc-list">
<li data-sim="sims/nn-playground/main.html" data-video="assets/showcase/nn-playground" data-title="网络游乐场" data-play="点“连续训练”，边界一轮轮变弯。"><img src="assets/showcase/nn-playground.jpg" alt="网络游乐场截图" loading="lazy"><p class="sc-hook">加几个神经元，看网络把两圈点分开</p><p><b>网络游乐场</b>　点“连续训练”，边界一轮轮变弯。</p><p><a href="sims/nn-playground/main.html">打开动画</a>　<a class="sc-chap" href="chapters/01-neuron/" title="第 1 章 初识神经网络：从一个神经元说起">去读第1章 →</a></p></li>
<li data-sim="sims/gradient-descent/main.html" data-video="assets/showcase/gradient-descent" data-title="梯度下降下山" data-play="在等高线上看每一步走向哪里。"><img src="assets/showcase/gradient-descent.jpg" alt="梯度下降下山截图" loading="lazy"><p class="sc-hook">蒙着眼睛下山：学习率大了会怎样？</p><p><b>梯度下降下山</b>　在等高线上看每一步走向哪里。</p><p><a href="sims/gradient-descent/main.html">打开动画</a>　<a class="sc-chap" href="chapters/02-training/" title="第 2 章 训练的本质：损失函数与梯度下降">去读第2章 →</a></p></li>
<li data-sim="sims/backprop-flow/main.html" data-video="assets/showcase/backprop-flow" data-title="误差往回传" data-play="前向、反向、更新，三个按钮走完一轮。"><img src="assets/showcase/backprop-flow.jpg" alt="误差往回传截图" loading="lazy"><p class="sc-hook">看误差怎样从输出一步步传回每个参数</p><p><b>误差往回传</b>　前向、反向、更新，三个按钮走完一轮。</p><p><a href="sims/backprop-flow/main.html">打开动画</a>　<a class="sc-chap" href="chapters/03-backprop/" title="第 3 章 反向传播：误差怎么往回传">去读第3章 →</a></p></li>
<li data-sim="sims/conv-calculator/main.html" data-video="assets/showcase/conv-calculator" data-title="卷积计算器" data-play="每一步的算式都写出来。"><img src="assets/showcase/conv-calculator.jpg" alt="卷积计算器截图" loading="lazy"><p class="sc-hook">一格一格滑动，卷积就是乘一乘、加一加</p><p><b>卷积计算器</b>　每一步的算式都写出来。</p><p><a href="sims/conv-calculator/main.html">打开动画</a>　<a class="sc-chap" href="chapters/05-cnn/" title="第 5 章 卷积神经网络：为图像而生">去读第5章 →</a></p></li>
<li data-sim="sims/rnn-lstm/main.html" data-video="assets/showcase/rnn-lstm" data-title="RNN 与 LSTM 逐步展开" data-play="简单 RNN 和 LSTM 的记忆对比。"><img src="assets/showcase/rnn-lstm.jpg" alt="RNN 与 LSTM 逐步展开截图" loading="lazy"><p class="sc-hook">读到句尾，网络还记得开头的“中奖”吗？</p><p><b>RNN 与 LSTM 逐步展开</b>　简单 RNN 和 LSTM 的记忆对比。</p><p><a href="sims/rnn-lstm/main.html">打开动画</a>　<a class="sc-chap" href="chapters/06-sequence/" title="第 6 章 序列模型：从 RNN 到 Transformer">去读第6章 →</a></p></li>
</ol>
</div>
<!-- showcase:end -->

## 这本书讲什么

手机相册自动认出家人，外卖平台把差评挑出来，AI 一句话画出一幅图，扫地机器人自己学会绕开桌腿……这些产品背后，几乎都是多层神经网络，也就是“深度学习”。这门课带你弄明白：一个神经网络是怎样搭起来的，它为什么能“越训练越好”，以及怎样用它做出一个能用的小项目。

全书 10 章，分三段。第 1～4 章打基础：从一个神经元讲起，讲清损失函数、梯度下降、反向传播和“把模型训练好”的各种办法，并用 PyTorch 的“训练五步”识别手写数字。第 5～6 章讲两类最重要的网络结构：处理图像的卷积神经网络（CNN），处理序列的 RNN、LSTM 和 Transformer。第 7～10 章是应用：图像分类与迁移学习、文本分类与预训练模型、生成模型（自编码器、GAN、扩散模型），最后是深度强化学习入门、人工智能伦理，以及一个小组综合项目。

本书坚持“会用为主、原理够用”。公式只保留最必要的几个，每个都配一个用计算器就能算的小例子；求导交给 PyTorch 自动完成。全书只用 PyTorch 一套代码，所有实验都能在普通笔记本电脑的 CPU 上跑完。

## 本书的特点

- **通俗易懂**：用生活中的例子和“算一算”小计算讲清原理，公式只保留最必要的部分；
- **每章动手实验**：★ 为基础实验，☆ 为拓展实验，教师可按课时选做，其余作为课后练习；
- **结果真实**：书中的运行结果都是编者实际运行得到的；编写环境无法运行的部分标为“待实测”，并提供记录表；
- **在线练习**：每章课后的单选、多选和判断题可以在网页上直接作答，并查看解析；
- **贴近岗位与证书**：覆盖人工智能训练师（三级）、人工智能数据处理工程师（高级）等四个证书中与深度学习有关的考点，见[证书考点对照](certificate.md)；
- **不用显卡**：除实验 8-3 外，所有编程实验都在 4 核 CPU、无显卡的电脑上实测过，大多数几分钟内就能跑完；需要下载的数据和模型都写明了地址和国内的替代办法，见[附录 B](appendix/b-environment.md)。

## 全书概览

<!-- stats:start -->

| 章 | 正文字数 | 实验 | 课后练习<br>（可在线作答） | 术语 | 参考文献 | 交互动画 |
|---|---|---|---|---|---|---|
| [第 1 章](chapters/01-neuron/index.md) | 0.7 万 | 2 | 20（16） | 13 | 10 | 2 |
| [第 2 章](chapters/02-training/index.md) | 0.7 万 | 3 | 20（16） | 13 | 9 | 1 |
| [第 3 章](chapters/03-backprop/index.md) | 0.6 万 | 2 | 20（16） | 12 | 11 | 1 |
| [第 4 章](chapters/04-generalization/index.md) | 0.7 万 | 3 | 20（16） | 12 | 10 | 1 |
| [第 5 章](chapters/05-cnn/index.md) | 0.7 万 | 3 | 20（16） | 12 | 10 | 2 |
| [第 6 章](chapters/06-sequence/index.md) | 0.7 万 | 3 | 20（16） | 13 | 10 | 2 |
| [第 7 章](chapters/07-image-transfer/index.md) | 0.7 万 | 3 | 20（16） | 12 | 9 | 1 |
| [第 8 章](chapters/08-text/index.md) | 0.6 万 | 3 | 20（16） | 11 | 9 | 1 |
| [第 9 章](chapters/09-generative/index.md) | 0.7 万 | 3 | 20（16） | 13 | 13 | 0 |
| [第 10 章](chapters/10-drl-project/index.md) | 0.7 万 | 2 | 20（16） | 14 | 11 | 0 |
| **合计** | **6.8 万** | **27** | **200（160）** | **125** | **102** | **11** |

正文字数只统计汉字，不含代码和课后练习；单选、多选和判断题可以在网页上直接作答。配套学习资源：[交互动画](sims/index.md) 11 个 · [学习图谱](learning-graph/index.md) 125 个概念 · [常见问题](faq/index.md) 24 问 · [术语表](appendix/glossary.md) 125 条。

<!-- stats:end -->

## 目录与实验

<!-- toc:start -->
| 章节 | 实验 |
|---|---|
| [第 1 章 初识神经网络：从一个神经元说起](chapters/01-neuron/index.md) | 实验 1-1 ★ 在网页动画里搭一个网络<br>实验 1-2 ★ 准备 PyTorch 环境，运行现成程序识别手写数字 |
| [第 2 章 训练的本质：损失函数与梯度下降](chapters/02-training/index.md) | 实验 2-1 ★ 用梯度下降拟合一条直线<br>实验 2-2 ★ 训练五步：多层感知机识别手写数字<br>实验 2-3 ☆ 改学习率和批大小 |
| [第 3 章 反向传播：误差怎么往回传](chapters/03-backprop/index.md) | 实验 3-1 ★ 用自动求导求梯度，并和手算结果对照<br>实验 3-2 ☆ 深层网络里看梯度消失，再比一比三种优化器 |
| [第 4 章 把模型训练好：过拟合与调优](chapters/04-generalization/index.md) | 实验 4-1 ★ 故意制造过拟合：读懂损失曲线<br>实验 4-2 ★ 加 Dropout、权重衰减、数据增强和早停，比一比<br>实验 4-3 ☆ 小网格调参，写一份调参记录 |
| [第 5 章 卷积神经网络：为图像而生](chapters/05-cnn/index.md) | 实验 5-1 ★ 用 Conv2d 给图片做边缘检测，看特征图<br>实验 5-2 ★ CIFAR-10 小图分类：全连接网络与 CNN 比一比<br>实验 5-3 ☆ 把 CNN 加深一层、加批归一化，看准确率变化 |
| [第 6 章 序列模型：从 RNN 到 Transformer](chapters/06-sequence/index.md) | 实验 6-1 ★ 用 LSTM 预测下一天的气温<br>实验 6-2 ★ 用现成的多头注意力层，画一句话的注意力热力图<br>实验 6-3 ☆ 同一任务换成 Transformer 编码器，对比效果和速度 |
| [第 7 章 图像分类实战与迁移学习](chapters/07-image-transfer/index.md) | 实验 7-1 ★ 10 类图片分类完整项目<br>实验 7-2 ★ 迁移学习：用预训练 ResNet18 微调，和从零训练比<br>实验 7-3 ☆ 分析认错的图片，写错误案例报告 |
| [第 8 章 文本分类实战与预训练模型](chapters/08-text/index.md) | 实验 8-1 ★ 训练一个小词向量，看哪些词挨得近<br>实验 8-2 ★ 外卖评论情感分类<br>实验 8-3 ☆ 用中文预训练模型微调同一任务（待实测） |
| [第 9 章 生成模型：让网络学会“创作”](chapters/09-generative/index.md) | 实验 9-1 ★ 自编码器压缩与还原手写数字，并给图片去噪<br>实验 9-2 ★ 训练一个小 GAN 生成手写数字<br>实验 9-3 ☆ 扩散模型体验：二维点的“加噪与去噪” |
| [第 10 章 深度强化学习、伦理与综合项目](chapters/10-drl-project/index.md) | 实验 10-1 ★ 看 DQN 学会平衡小车<br>实验 10-2 ★ 小组综合项目：写方案、做原型、互评 |

附录：[A PyTorch 速查](appendix/a-pytorch.md) · [B 实验环境、数据与算力说明](appendix/b-environment.md) · [C 术语表](appendix/glossary.md)
<!-- toc:end -->

## 配套资源

- [交互动画](sims/index.md)、[学习图谱](learning-graph/index.md)、[常见问题](faq/index.md)
- 实验代码与数据：仓库中的 `labs/` 目录
- 课件、教案和 Word/PDF 版教材：见仓库的 Releases 页面
