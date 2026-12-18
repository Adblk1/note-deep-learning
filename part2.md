# 深度学习第一次提交part2


# 2.1 PyTorch中的自动微分：从前向计算到反向传播（完整笔记总结）

> 来源：jshn9515 

## 核心总览

PyTorch自动微分**不是符号求导（不会生成完整数学求导公式）**。工作模式：**前向计算时记账（动态构建运行时计算图）；调用`backward()`时沿着账本回溯，依靠每个算子内置的局部求导规则链式回传梯度**。计算图是运行时动态生成，每一轮前向都会新建一张图。

## 2.1.1 计算图是运行时生成的

1. `requires_grad=True`：标记张量“需要计算梯度（需要被追责）”。只要计算依赖带该标记的张量，输出张量自动开启可导。
2. `grad_fn`属性：记录该张量是通过哪一个算子运算得到；叶子节点（手动创建的原始张量，如`x,y`）没有运算来源，`grad_fn = None`。
    - 叶子节点：自己创建；`grad_fn=None`；反向传播结束梯度存放在`.grad`。
    - 中间节点：运算生成；有`grad_fn`；**没有调用backward时，`.grad`为`None`，梯度不会提前生成**。
3. 关键点：**开启可导 ≠ 已经算出梯度**；梯度只有执行反向传播之后才会填充到`.grad`。

示例函数 $z=\sin(x\cdot y)$：

- 前向：$q=x\cdot y$，再 $z=\sin(q)$；前向只算数值，同时记录依赖关系；
- 此时`x.grad`、`y.grad`依旧是`None`，梯度尚未计算。

## 2.1.2 backward()：从输出往回传梯度

调用`z.backward()`，从输出根节点出发，顺着`grad_fn.next_functions`链条反向回溯：

1. 拿当前算子内置反向函数（如`SinBackward0`、`DotBackward0`）；
2. 使用链式法则把梯度传给上游输入；
3. 一路传递到叶子张量，把梯度累积写入叶子节点的`.grad`属性（由`AccumulateGrad`节点负责）。

> 流程：输出z → SinBackward0 → q → DotBackward0 → x、y（叶子，保存`.grad`） PyTorch只需要每个算子**局部求导规则**，不需要推导全局完整导数公式。

手算链式对照： $$ \frac{\partial z}{\partial x}=\frac{\partial z}{\partial q}\cdot\frac{\partial q}{\partial x}=\cos(q)\cdot y $$ $$ \frac{\partial z}{\partial y}=\frac{\partial z}{\partial q}\cdot\frac{\partial q}{\partial y}=\cos(q)\cdot x $$

## 2.1.3 非标量为什么不能直接backward()

- **标量输出（单个数字loss）**：默认上游梯度 $\frac{\partial z}{\partial z}=1$，直接`z.backward()`无歧义，这就是训练中loss为标量的原因。
- **向量/矩阵（非标量）输出**：不知道你希望从输出回传怎样的权重梯度，直接`backward()`会抛异常`grad can be implicitly created only for scalar outputs`。 解决两种方式：

1. `Z.backward(gradient=torch.ones_like(Z))`：手动传入上游梯度张量；
2. 规约为标量：`loss = Z.sum(); loss.backward()`，等价于传入全1上游梯度。

> 训练时损失设计为标量，就是为了直接写`loss.backward()`不用手动提供上游梯度。

## 2.1.4 高阶导数：求导过程本身也要可计算

1. `backward()`适合模型训练：梯度写入叶子节点`.grad`，**默认释放计算图节省内存，不保留求导的计算过程，无法继续再求导**。
2. 如果需要拿到梯度张量，并且**对梯度继续求导（高阶导数、Hessian矩阵）**，优先使用`torch.autograd.grad()`。
    - 参数`create_graph=True`：计算一阶梯度同时，把求导的过程也记录进新计算图，让梯度张量自身也带`grad_fn`，支持继续求导。
    - 参数`retain_graph=True`：同一张前向计算图上多次执行反向传播，不释放中间缓存；注意会增加显存占用，普通训练不用。

> 区别记忆：
> 
> - `loss.backward()`：梯度写进叶子`.grad`，训练用；默认释放图；不方便高阶求导。
> - `autograd.grad()`：直接返回梯度张量，不写入叶子；搭配`create_graph=True`做高阶求导。

## 2.1.5 VJP 和 JVP：PyTorch不构造完整雅可比矩阵

函数映射 $f:\mathbb R^n \to \mathbb R^m$，雅可比矩阵 $J=\frac{\partial f}{\partial x} \in \mathbb R^{m\times n}$； 深度学习输入、参数维度巨大，显式存储完整雅可比矩阵开销极大，**实际计算向量‑雅可比乘积，不构造完整矩阵**。

1. **VJP 向量‑雅可比积（反向模式自动微分，神经网络训练用）** $$v^\top J$$ $v$ 代表从输出传回的上游梯度；损失是标量，反向传播本质就是VJP运算。 特点：**输入维度很大、输出维度很小（标量loss）时效率极高，深度学习场景**。
2. **JVP 雅可比‑向量积（正向模式自动微分）** $$Ju$$ $u$ 是输入侧微小扰动方向；回答：输入沿u方向微小变化，输出怎么变。 特点：适合**输入维度小、输出维度很大**；多用于科学计算、微分方程，神经网络训练很少用。

> 选择口诀：输出小输入大 → VJP反向模式（训练）；输入小输出大 → JVP正向模式。

## 2.1.6 反向传播4个高频踩坑

### 1）同一张图多次调用backward()会报错

`backward()`执行完成，默认释放反向传播需要的中间缓存。同一输出连续两次backward会报错。

- 需要多次反向：`z.backward(retain_graph=True)`；代价占用更多显存。

### 2）`.grad`梯度是**累加（累积），不是覆盖**

多次backward，梯度会不断叠加到原有`.grad`上面。

> 训练循环必须执行`optimizer.zero_grad()`把梯度清零，否则不同batch梯度混杂，参数更新出错。

### 3）中间节点默认不保存`.grad`

只有叶子节点会保存梯度；中间张量`.grad`默认`None`，访问会告警。

- 调试想看中间节点梯度：`q.retain_grad()`；会增加显存消耗，正式训练不要随便使用。

### 4）原地操作（带下划线如`add_()`、`relu_()`）容易破坏autograd

原地修改张量会覆盖前向传播保存的中间数据，反向传播需要的历史信息丢失，直接报错。

> 尽量避免对需要梯度的张量使用原地操作。

## 2.1.7 本章小结

1. Autograd动态构建运行时计算图：前向算数值+记账，`backward()`从输出回溯计算梯度，梯度存放在叶子张量`.grad`。
2. 标量输出直接`backward()`；非标量输出需要传入上游梯度或者规约求和为标量。
3. 普通训练用`loss.backward()`；高阶导数需要`torch.autograd.grad(create_graph=True)`；多次反向传播使用`retain_graph=True`。
4. 深度学习训练使用反向模式VJP，不需要显式构造庞大雅可比矩阵。
5. 注意坑：梯度会累加需要zero_grad；中间节点默认无梯度；慎用原地操作；backward后默认释放计算图。

> 下一节预告：控制梯度记录开关：`torch.no_grad()`、`inference_mode()`、`enable_grad()`和`requires_grad`的区别。

---


> PyTorch自动微分
> 
> - 动态运行时计算图：前向记账，反向回溯，算子局部求导链式法则，不是符号推导。
> - `requires_grad=True`标记跟踪；`grad_fn`记录运算来源；叶子节点存`.grad`。
> - `backward()`：标量loss直接调用；非标量需要上游梯度。
> - 梯度会**累加**，训练循环必须zero_grad。
> - 中间节点无grad；慎用原地操作；backward默认释放图。
> - 训练本质VJP向量‑雅可比积，不显式生成完整雅可比矩阵。

