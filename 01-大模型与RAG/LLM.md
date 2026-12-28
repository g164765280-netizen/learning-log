# LLM 学习笔记 · MiniMind

> **持续更新中**
>
> **学习与整理时间**：2026-05-26 留有 MiniMind 笔记配图；2026-10-20 的修订笔记记录了模型与训练；2026-12-03 整理成稿。
>
> **GitHub**：[g164765280-netizen](https://github.com/g164765280-netizen)

1. [RMSNorm 怎么计算，归一化放在残差的哪个位置？](#rmsnorm)
2. [RoPE 怎样计算频率并应用到 Attention？](#rope)
3. [MoE 怎样选择专家，LoRA 怎样更新权重？](#moe-lora)
4. [预训练怎样准备数据并运行训练循环？](#pretraining)
5. [SFT 和 DPO 分别用什么数据，损失怎样计算？](#sft-dpo)
6. [PPO 和 GRPO 怎样采样、估计优势并更新策略？](#ppo-grpo)
7. [怎样做知识蒸馏，教师和学生的分布如何对齐？](#distillation)

<a id="rmsnorm"></a>

## 1. RMSNorm 怎么计算，归一化放在残差的哪个位置？

---

**第一章：归一化 RMSNorm**

### 1.1 为什么需要归一化？

深层网络中数据不稳定，会出现**梯度消失**和**梯度爆炸**的情况。

![image-20260526152516043](../配图/image-20260526152516043_1779780316108.png)

![image-20260526152459799](../配图/image-20260526152459799_1779780299872.png)

**简单理解**：层数越多，每层的输出值可能越来越大或越来越小，导致训练不稳定。归一化就是把数据"拉回"到一个合理的范围。

**1.2 RMSNorm 代码**

```python
class RMSNorm(torch.nn.Module):  # ← 修正：Module 大写 M
    def __init__(self, dim: int, eps: float = 1e-5):  # ← 修正：__init__ 两侧各两个下划线，逗号分隔参数
        super().__init__()  # ← 修正：__init__() 两侧各两个下划线，无分号
        self.eps = eps  # ← 修正：去掉分号
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        # 核心公式：x / sqrt(mean(x²) + eps)
        # ← 修正：原来写的 "*核心 x/sqart(mea(x2 + eps))" 不是合法代码
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # ← 修正：True 首字母大写（Python 的布尔值）

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)  # ← 修正：去掉分号
```

**逐行解释**

```python
class RMSNorm(torch.nn.Module):
```
1. `torch.nn.Module` 是 PyTorch 所有神经网络模块的**基类**
2. 继承它才能使用 `nn.Parameter`、`.to(device)` 等功能

```python
def __init__(self, dim: int, eps: float = 1e-5):
```
1. `__init__` 是构造函数，创建对象时自动调用
2. `dim`：输入向量的维度（如 512）
3. `eps`：极小值（1e-5 = 0.00001），防止除以零
4. `eps: float = 1e-5` 表示参数类型是 float，默认值 1e-5

```python
self.weight = nn.Parameter(torch.ones(dim))
```
1. `nn.Parameter` 把普通张量标记为**可学习参数**，会随训练更新
2. `torch.ones(dim)` 创建全 1 的向量，作为初始缩放因子

```python
def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

拆解数学公式：

```
RMSNorm(x) = x / sqrt(mean(x²) + eps)

代码对应：
x.pow(2)           → x²           # 每个元素平方
.mean(-1)          → mean(x²)     # 最后一维求均值
.rsqrt(...)        → 1/sqrt(...)  # 平方根的倒数
+ self.eps         → + eps        # 防止除零
x * ...            → x / RMS      # 最终结果
```

**`keepdim=True` 的作用**：

```python
# 假设 x.shape = [batch, seq, 512]
x.pow(2).mean(-1)                # → [batch, seq]       （维度被压缩了）
x.pow(2).mean(-1, keepdim=True)  # → [batch, seq, 1]    （保持维度，方便广播）
```

**`torch.rsqrt` vs `torch.sqrt`**：
1. `sqrt(x)` = √x
2. `rsqrt(x)` = 1/√x（更快，一步到位）

```python
def forward(self, x):
    return self.weight * self._norm(x.float()).type_as(x)
```

1. `x.float()` → 转成 float32 计算（防止半精度下溢出）
2. `self._norm(x.float())` → 归一化
3. `.type_as(x)` → 转回原来的类型（如 float16）
4. `self.weight *` → 可学习的缩放（模型自己决定每个维度的重要性）

**1.3 PostLN vs PreLN**

两种归一化的放置位置不同：

**PostLN（后归一化）—— 原始 Transformer**

```
1. x = x + attention(x)    # 先计算
2. x = norm(x)             # 再归一化
3. x = x + FFN(x)          # 先计算
4. x = norm(x)             # 再归一化
```

**PreLN（前归一化）—— MiniMind 使用**

```
1. x = x + attention(norm(x))   # 先归一化，再计算
2. x = x + FFN(norm(x))         # 先归一化，再计算
```

**PreLN 的优势**：

1. 残差路径更"干净"（梯度可以直接传播，不经过归一化的干扰）
2. 每个子层的输入分布稳定（归一化在前，确保输入范围一致）
3. 深层网络更容易训练
4. 学习率容忍度更高（不容易因为学习率太大而训练崩溃）

![](../配图/image-20260526152508457_1779780308542_1779783744338.png)

---

<a id="rope"></a>

## 2. RoPE 怎样计算频率并应用到 Attention？

**第二章：RoPE（旋转位置编码）**

### 什么是 RoPE？

RoPE（Rotary Position Embedding）是一种**相对位置编码**方法。它不给每个位置一个固定的编码，而是通过**旋转向量**来编码位置信息。

核心思想：
1. 把向量的每两个维度看作一个二维平面
2. 根据位置旋转不同角度
3. 两个位置的内积自然包含它们的**相对距离**信息

### 怎样预计算 RoPE 的旋转频率？

```python
import torch
import math

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024),
                         rope_base: float = 1e6,        # ← 修正：rope_base 不是 repo_baseL
                         rope_scaling: dict = None):     # ← 修正：None 不是 Node
    """
    预计算 RoPE 旋转频率

    参数:
        dim: 头维度 head_dim = hidden_size / num_attention_heads
        end: 最大序列长度
        rope_base: 频率基数（越大频率越低）
        rope_scaling: YaRN 缩放配置（可选）

    返回:
        预计算的 cos 和 sin 值
    """
    # ===== 步骤 1: 计算每个维度的基础频率 =====
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # ← 修正：freqs 不是 frep，rope_base 不是 rope_baseL

    # ===== 步骤 2: YaRN 长度外推（可选） =====
    if rope_scaling is not None:  # ← 修正：None 不是 Node
        orig_max = rope_scaling.get("original_max_position_embeddings", 2048)
        factor = rope_scaling.get("factor", 4)          # 扩展倍数
        beta_fast = rope_scaling.get("beta_fast", 4.0)  # 高频缩放强度
        beta_slow = rope_scaling.get("beta_slow", 1.0)  # 低频缩放强度

        # 如果当前长度超过训练长度，应用 YaRN 缩放
        if end / orig_max > 1.0:  # ← 修正：> 1 不是 > 1（加 .0 更规范）
            # 找到临界维度（哪些频率需要调整）
            corr_dim = next(
                (i for i in range(dim // 2) if 2 * math.pi / freqs[i] > orig_max),
                dim // 2  # ← 修正：去掉了错误的分号
            )

            # 计算每个维度的缩放因子
            power = torch.arange(0, dim // 2, device=freqs.device).float() / max(dim // 2 - 1, 1)
            # ← 修正：.float() 前面要闭合括号，不是 freqs.device.float()
            beta = beta_slow + (beta_fast - beta_slow) * power

            # YaRN 标准公式: λ = (β·α - β + 1) / (β·α)
            scale = torch.where(
                torch.arange(dim // 2, device=freqs.device) < corr_dim,
                (beta * factor - beta + 1) / (beta * factor),  # ← 修正：beta 不是 deta
                1.0 / factor
            )
            freqs = freqs * scale  # ← 修正：缩进要和 torch.where 对齐

    # ===== 步骤 3: 为每个位置生成频率 =====
    t = torch.arange(end, device=freqs.device)  # 位置索引 [0, 1, 2, ..., end-1]
    freqs = torch.outer(t, freqs).float()       # 外积: [end, dim/2]
    # ← 修正：torch.outer 不是 torch.outor

    # ===== 步骤 4: 计算 cos 和 sin =====
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)  # [end, dim]
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)  # [end, dim]
    # ← 修正：freqs_cos/freqs_sin 不是 fre_cos/fre_sin，且原代码缺少这一步

    return freqs_cos, freqs_sin
```

**关键概念解释**

**`torch.arange(0, dim, 2)[:dim//2]`**：

```python
# 假设 dim = 64
torch.arange(0, 64, 2)   # → [0, 2, 4, 6, ..., 62]  共 32 个
[:32]                      # → [0, 2, 4, 6, ..., 62]  还是 32 个（冗余但安全）
```

**`rope_base ** (...)`**：

```python
# rope_base = 10000
# 指数从 0 到接近 1
# 结果从 1 到 10000
# 取倒数后：从 1.0 到 0.0001
# → 低索引维度频率高（旋转快），高索引维度频率低（旋转慢）
```

**`torch.outer(t, freqs)` 外积**：

```python
# t = [0, 1, 2, ..., end-1]     位置索引
# freqs = [f0, f1, ..., f31]    各维度频率
# 结果[i][j] = t[i] * freqs[j]
# → 每个位置在每个维度上的旋转角度
```

### 怎样把旋转作用到 Query 和 Key？

> 原代码修正

```python
def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """将 RoPE 应用到 Query 和 Key"""

    # 将实数向量转为复数
    # [batch, seq, heads, head_dim] → [batch, seq, heads, head_dim//2, 2] → [batch, seq, heads, head_dim//2]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))

    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 调整 freqs_cis 形状以便广播
    freqs_cis = freqs_cis[:, None, :]  # [seq, 1, head_dim//2]

    # 复数乘法 = 旋转
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

**逐行解释**

```python
xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
```

从内往外拆：

```
xq.shape                    → [batch, seq, heads, 64]
xq.shape[:-1]               → [batch, seq, heads]
*xq.shape[:-1]              → batch, seq, heads        # * 解包元组
.reshape(batch, seq, heads, -1, 2)  → [batch, seq, heads, 32, 2]  # -1 自动算
torch.view_as_complex(...)   → [batch, seq, heads, 32]  # 每两个数变成一个复数
```

**为什么转复数？** 因为二维平面上的旋转可以用复数乘法优雅地表示：

```
(a + bi) × (cosθ + i·sinθ) = 旋转 θ 角度后的 (a + bi)
```

```python
freqs_cis = freqs_cis[:, None, :]  # [seq, 32] → [seq, 1, 32]
```

**`None` 增加维度**：让 freqs_cis 能和 xq_ 广播：

```
xq_:        [batch, seq, heads, 32]
freqs_cis:  [seq,    1,       32]     # 1 会自动广播到 heads
```

```python
xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
```

```
xq_ * freqs_cis              → [batch, seq, heads, 32]  # 复数乘法 = 旋转
torch.view_as_real(...)       → [batch, seq, heads, 32, 2]  # 复数 → 实数对
.flatten(3)                   → [batch, seq, heads, 64]  # 恢复原始维度
```

### 怎样把 RoPE 接到 Attention 实现里？

```python
class Attention(nn.Module):
    def forward(self, x, pos_ids, mask):
        batch, seq_len, _ = x.shape  # ← 修正：x.shape 不是 s.shape

        # 1. 计算 Q, K, V
        xq = self.wq(x)
        xk = self.wk(x)
        xv = self.wv(x)  # ← 修正：self.wv 不是 self.wx

        # 2. 重塑为多头形式
        xq = xq.view(batch, seq_len, self.n_heads, self.head_dim)
        # ← 修正：seq_len 不是 seg_len，self.head_dim 不是 self,head_dim
        xk = xk.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # 3. 应用 RoPE（只对 Q 和 K，不旋转 V）
        xq, xk = apply_rotary_emb(xq, xk, self.freqs_cis[pos_ids])

        # 4. 计算注意力分数
        scores = torch.matmul(xq, xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # ← 修正：torch.matmul 不是 torch.matul，math.sqrt 不是 math.sqart
```

---

<a id="moe-lora"></a>

## 3. MoE 怎样选择专家，LoRA 怎样更新权重？

### MoE 的路由和专家计算怎么实现？

```
class MOEFeedForword(nn.Module):
	def _init_(self, config:MiniMindConfig):
		self.gate = Linear(config.hidden_size, config.num_expert,bias=false)
		self.expert = nn.ModeleList([FeeForward(config,intermediate_size = config.moe_intermediate_size)for _ in  range(config.num_experts)])
	
	def forward(self , x):
		scores = softmax(self.gate(x_flat))
		topk_weight, topk_idx = topk(scores,k = num_experts_per_tok)
		
		for i, expert in enumerate(self.expert)
			mask = (yopk_idx == i)
			if  mask.any():
				y[token_idx] + = expert(x[token_idx]) * weight
		self.aux_loss = (load * scores.mean(0)).sum() * num_experts* conf
```

### LoRA 的低秩矩阵怎么初始化和更新？

```
class LoRA(nn.Module):
	def _init_(self,in_feature,out_feature,rank):
		self.A = nn.linear(in_features , rank , bias = False)
		self.B = nn.linear(rank , out_feature, bias = False)
		
		#矩阵A 高斯化 B 全零化 
		self.A.weight.data.normal_ (mean = 0.0,std = 0.02)
		self.B.weight.data.normal_()
		
	def forward(self,x):
		return self.B(self.A(x))
	
   def apply_lora(model,rank = 16):
   	#给所有仿真linear 注入 LoRA
   	for name ,module in model.named_modules():
   		if isinstance(module, nn.linear) and module.weight.shape[0] == module.weight.shape[1]:
   			lora = LoRA(module.weight.shape[0],module.weight.shape[1],rank= rank).to(model.device)
   			setatte(module,"lora",lora)
   			original_forward = module.forward
   			
   			#显式绑定
   			def forward_with_lora(x,layer1 = original_forward,layer2 = lora):
   				return layer(x)+layer(x)
   			
   			module.forward = forward_with_lora
   			
   	def load_lora (model ,path):
   		state_dict = torch.load (path,map_location = model.device)
   		
   		state_dict = {(k[7:] if k.startswitch('modelu') else k):v
   		for k,v in state-dict.item()}
   		
   		for name,module in module.named_modules():
   			if hasattr(module, 'lora'):
   				lora_state = {
   				k.replace(f'{name}.lora.',''):v for k,v in state_dict.items() if f/{name}.lora.' in k)}
   				module.lora.load_state_dict(lora_state)		
```

<a id="pretraining"></a>

## 4. 预训练怎样准备数据并运行训练循环？

**预训练**

1. 步骤
2. 初始化分布式环境 多gpu协同 
3. 创建模型配置 检查是否断点续训
4. 设置混合精度  配置wandb  
5. 定义模型 数据集 优化器 
6. 从检查点回复  徐迅  
7. conpile加速 DDP分布式包装 
8. 训练主循环 
   1. 取一个batch  
   2. 前向传播 模型预测输出 加上loss
   3. 反向传播 计算每个模型的 梯度 
   4. 优化器优化  
   5. 循环1-4

预训练完会得到一个语言接龙机器 

流程设定 

```
# 数据增强 
def pre_processing_chat(conversations, add_system_radio = 0.2):
	# 20%概率在对话开头随机插入一个system prompt,因为有的原始数据 没有系统提示此 但是实际上会有  随机插入让模型按照人设进行回答 增强泛化
	if conversation[0].get('role') != 'system':
		if random.random() < add_system_radio:
			return [{'role':'system','content': random.choice(SYSTEM_PROMPTS)}] + comversations
		return conversitions
	
    
def post_processing_chat(prompt_content,empty_think_radio = 0.2):
	#80%替代掉空标签 是因为用户的问题不全是需要思考的 所以训练模型自动判断是否需要  原始数据有大量的空think标签 属于坏数据  让他认识正确标签 而不是让他学会无脑的输出空思考
	if '<think>\n\n</think>\n\n' in prompt_content and random
.random() > empty_think_radio:
		prompt_content = prompt_content.replace('<think>\n\n<think>\n\n','')
	return prompt_content



class pretraindataset(dataset):
	def _getitem_(self, index):
		sample = self.sample[index];
		#编码 截断留两个位置给bos 和eos;
		tokens = self.tokenizer(str(sa,mple['text']), add_special_tokens = False, max_length = self.max_length - 2, truncation = True).input_ids
		#加首尾标记
		tokens = [self.tokenizer.bos_token_ids] + tokens + [self.tokenizer.eos_token_id]
		#  padding到固定长度
      	input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length -len(token))
      	input_ids = torch

      # 4. labels = input_ids，padding位置标记为-100
      labels = input_ids.clone()
      labels[input_ids == self.tokenizer.pad_token_id] =
  -100



def train_epoch(epoch,loader, iters.start_step = 0 , wandb = Node):
	for  step, (input_ids , labels) in  enumerate(loader , start = start_step + 1):
		#余弦学习率
		lr  =  get_lr(epoch * iters + step ,arg.epochs * iters, args.learning_rates)
		
		#梯度累计 
		with autocast_ctx:
			loss = res.loss + res.aux_loss 
			loss = loss / args.accumulation_steps #缩小loss
			
		scaler.scale(loss).backward()  #累加损失 
		
		#每当accumulationsteps时更新参数   gpu现存有限 放不下大的batch 梯度累计 让小的batch模拟大的batch
		if step % args.accumulation_steps == 0 :
			scaler.unscale_(optimizer)	#梯度缩放到正常空间 
			clip_grad_norm_(model.parameters(),args.grad_clip)  		#梯度裁剪,避免梯度爆炸
			scaler.step(optimizer)		#更新参数 
			optimizer.zero_grad()		#梯度清零
			
```

<a id="sft-dpo"></a>

## 5. SFT 和 DPO 分别用什么数据，损失怎样计算？

**sft**

```
class SFTdatasets(dataset):
	#数据处理 切割成张量
	load_dataset(json),data_files  = jsonl_path,split = 'train',feature = feature)
	def create_chat_prompt(self,conversations):
		messages = []
		tools = Node
		for message in conversations:
			message = dict(message)
			if message.get("role") == "system" and message.get("tools"):
				tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
			if message.get("tool_calls") and isinstance(message["tool_calls"], str):
				message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
            
		return self.tokenizer.apply_chat_template(
				message,
				tokenize = false,
				add_generation_prompt = false,
             	 tools = tools)
         
         #label生成 用于标注模型需要预测的token部分 
		def generate_labels(self, input_ids):
			
```

补充损失计算

```
def forward (self , input_ids , attention_mask = None , past_key_value = None , use_cache = False logits+to_keep = 0, labels = None, **kwargs):
	#过去的kv缓存 mask掩码分成真实数据 和填充数据 label是正确答案 auxloss 是moe损失 
	#吧词id送入主干网络 得到每个词的向量位置 
	hidden_states , past_key_values , aux_loss = self.model (input_ids, attention_mask, past_keyt_value, use_cache,**kwargs)
	# 决定算那些地方的输出 
	slice_indices = slice(-logit_to_keep, keep) if isinstance(logit_to_keep, int) else logits_to_keep
	logits = self.lm_head(hidden_states[:,slice_indices,:])
	loss = None
	if label is not None
		x, y = logits[...,:-1,:].contiguous(), labels[...,1:].contiguous()
		loss = F.cross_eentropy(x.view(-1,x.size(-1)),y.view(-1),ignore_index = -100)
	return NoeCauselLMOueputWithPast(loss = loss, aux_loss = aux_loss, logits = logits,,,,,)
```

总结 

sft和预训练的核心区别 

1. 预训练只需要学习语言本身 每个字都算loss 学习语言之间的规律 
2. sft训练怎么回复问题 

代码区别 label

1. labels = [1,345,678,2]
2. labels = [-100,-100,-100,678,2]
3. 一个计算全局embedding 一个只计算答案 的loss

**DPO**

direct preference optimization 直接偏好优化

设定: 不需要显式的奖励模式 直接从偏好对中学习 

```
#数据集设定
class DPOdataset:
	#单样本处理 原始对话 构造完成对话字符串 
	def _getitem_(self, index):
	
	#生成损失函数  mask设定区分 prompt和 回复答案 
	#扫描到第一个 BOS，把回复1和EOS标记为1，跳到EOS之后。
	def generate_loss_mask(self, input_ids):
		loss_mask = [0] * len(inputs_ids)
		i = 0
		while i < len(inputs_ids):
			if inputs_ids [i :i+len(self.bos.id)] == self.bos_id:
				start  = i + len(self.bos_id)
				end = start
				while end < len(self.bos_id)
					if input_ids[end:end+ len(self.eos_id)] == self.eos_id:
						break
					end+ = 1
                   for j in  range(start,min(end +len(self.eos_id),self.max_length)):
                   		loss_mask[j] = 1
                   	i = end+ len(self.eos_id) if end< len(input_ids)else len(inputs_ids)
             else: 
             	i+= 1
        return  loss_mask
```

```
#训练 
def logits_to_log_probs(logits,labels):
	
	#logits设定 (batch, seq_len , vocab_size)
	log_probs = F.log_softmax(logits , dim = 2)#归一化 
	log_probs_per_token = torch.gather(log_probs,dim = 2,index = labels.unsqueeze(2)).squeeze(-1)#根据概率 算取出正确词
	return  log_probs_per_token

def dpo_loss(ref_log_probs, policy_log_probs,mask,beta):
	#排除 padding 和prompt 的部分 设为0 
	ref_log_probs = (ref_log_probs * mask).sum(dim = 1)
	policy_log_probs = (policy_log_probs )
	
	# batch分成两部分 
	batch_size = ref_log_probs[:batch_size //2]
	chosen_ref_log_probs = ref_log_probs[:batch_size //2]
	reject_ref_log_probs = ref_log_probs[:batch_size //2]
	
	#log比值算概率 
	pi_logrations = chosen_policy_log_probs - reject_policy_log_probs
	#DPO 核心公式 
	loss= -log_sigmoid(beta * (pi_radio -ref_ratio))
	#参考模型可以是训练好的sft模型权重不会更改 做基础锚点对比 
	ref_logrations = chosen_red_log_probs - reject_ref_;og_probs
```

<a id="ppo-grpo"></a>

## 6. PPO 和 GRPO 怎样采样、估计优势并更新策略？

**PPO**

```
#dataset
def create_chat_prompt:
	conversations = prr_processing_chat(conversations)
	use-thinking = random.random(), self.thinking_radio
	return self.tokenizer.apply_chayt_template(
		conversations[:-1],
		tokenize = fa;se,
		open_thinking = use_thinking,
		add_generation_prompt = False)
```

```
class criticModel(MiniMindForCausalLM):
		self.value_head = nn.linear(params.hidden_size,1)
	def forward:
		outputs = self.model(input_ids = inputs_ids , attrntion_mask = attention_mask , **kwarges)
		hidden_states = self.model.norm(outputs[0])
		values = self.value_head (hidden_stages).squeeze(-1)
		
		return values

#reward 构造奖励函数  根据长度和think思考标签加入奖励打分  
def calculate_rewards(prompts , responses , reward_model):
	for i , (prompt, response) in enumerate( zip (prompts, response)):
		pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
		matches = re.findall(pattern,prompt,re.DPTALL)
		messages = [{"role"Lrole,"content": content.strip()} for role, content in matches]
        answer = response
        reward[i] + = 0.5 if 20< = len(response.strip()) < = 800 else -0.5
        if '</think>' in response:
        	thinking_content, answer_content = response.split('</think',1)
        	reward[i] += 1.0 if 20 <= len(thinking_content.strip())< = 300 else -0.5
        	reward[i] += 0.25 if  response.count('</think>') ==1 else -0.5
        	answer = answer_content.strip()
        reward[i] -= rep_penalty(answer)
        
        score = reward_model.get_score(message, answer)
        reward_model_scores.append(score)
	reward_model_score = torch.tensor(reward_model_scores, devie =args.device)
	rewards+= reward_model_scores
	
```

```.sum(
def ppo_train_epoch(epoch,loader, iters):
	#阶段一 roollout生成回答 详细讲解 
	enc = tokenizer(
        prompts,
        return_tensors = "pt",
        padding= True,
        trancation = True,
        max_length = args.max_seg_len,
        padding_side = "left")
	rollout_result = rollout_engine.rollout(
	prompt_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            num_generations=1,
            max_new_tokens=args.max_gen_len,
            temperature=0.8,
	)
	
	#阶段二 生成mask和标签 主要标记回答在哪里开始 哪些位置是有效的 构建出 mask
	full_mask = (gen_out != tokenizer.pad_token_id).long()
	labels = gen_out[:,1].clone()
	#label存储预测的区域  所以保证右移一位 
	
	B = len (prompt)
	
	#阶段三 cirtic出价值分数   
   
	ref_resp_logp = F.log_softmax(red_model(input_ids = gen_out, attention_mask = full_mask).logit[:,:-1],dim = 1).gather(2,labels.unsqueeze(-1)).squeeze(-1).gather(1,logp_pos)
	token_rewards = torch,zeros_like(old_resp_logp)
	#构造token级别的奖励  创造一个全零张量 只有在最后有效的额tokrn创建外部奖励区域
	token_rewards[toech.arange(B)[valid_resp],last_idx[valid_resp]]+=rewards[valid_resp]
	#	GAE算法核心循环 计算优势函数
	gen_len = old_resp_values.size(1);
    lastgaelam = torch.zeros(B,device = args.device)
    #倒过来算 
    for t in  reversed(range(gen_lem)):
    	#	存储下一个位置的价值 
    	nextvalue = old_resp_values[:t+1] if t < gen_len -1 else 0.0
    	# TD误差 等于 当前位置奖励 加上 折扣后的下一个位置价值 减去预期价值 
    	delta = token_rewards[:,t] + args.gamma * nv - old_resp_values[:,t]
    	# 进一步递推公式 
    	lastgaelam = delta + aegs.gamma + args.lam * lastgaelam
    	advs_rev.append(lastgaelam)
    #反转回去  
    advantages = torch.stack(adv_rev[::-1] , dim = 1)
    # 返回这个位置的实际汇报估值
    returns = advanges + old_resp_values
    
    #计算优势均值 
    adv_mean = (advantages * resppolicy_mask.sum()/ resp_policy_mask.sum().clamp(min = 1))
    #计算优势方差 
    adv_var = ((advantages - adv_mean)**1*resp_policy_mask().sum()/resp_policy_mask.sum().clamp(min = 1))
    #标准化 
    advantages = (advantages - adv_mean) * torch.rsqart(adv_var + 1e -8)* resp_policy_mask
    
    
    #阶段4 ppo更新循环 
    mb_size = max(1,min(args.mini_batch_size,B))
    for ppo_epoch in range(arhs,ppo_updates_iters):
  		#random抽取 
    	b_ids = torch.random(B,device = args.device)
    	for i in range(0,B,mb.size):
    		inds = b_inds[i:i+mb_size]
    		
    		mb_values_seg = critic_unwrapped(inputs_ids = gen_out[inds], attention_mask = full_mask[inds])
    		mb_resp_values = m,b_values_seq.gather(1,logp_poos[inds])
    		
    		with autocas_ctx:
    			res = actor_unwrapped(input_ids = gen_out[ids],attention_mask = full_mask[inds])
    			aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device = args.device)
    			
    		mb_resp_logp = F.log_softmax(res.logits[:,:-1],dim = -1).gather(2,label[inds].unsqueeze(-1).gather(1,logp_pos[inds]))
    		
    		#计算新旧策略比值
    		loss_radio = mb_resp_logp - old_resp_logp[inds]
    		# KL 散度 用于计算现在策略和rollout的差异  一个是防止差异过大 早停 一个是做惩罚
    		approx_kl = (0.5*(log_radio ** 2) * resp_policy_mask[inds]).sum()/ resp_policy_mask[inds].sum()
    	.clamp(min = 1)
    	
    		
    		ratio = torch.exp(log_ratio)
             clipfrac = ((((ratio - 1.0).abs() > args.clip_epsilon).float() * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1))
    		
    		#kl模型损失 exp (a-b) - ab a:参考模型概率 b:当前策略模型概率 
    		kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp-(ref_resp_logp[ids]-mmb_resp-logp)-1.0)*res[_po;icy_mask[ids]].sum()/resp_policy_mask[ids].sum()
    		
    		#PPO核心损失  
    		policy_loss = (torch.max(-advantages[inds]* redio,-advange[inds]*torch.c;amp(radio,1.0+args.clip_epsilon))*resp_policy_mask[inds].sum() / resp_policy_mask[inds].sum().clamp(min = 1) + args.kl_coef_penalty
    		
    		#价值损失 
    		value_loss = 0.5 * (torch.max((mb_resp_values - returns[inds]) ** 2, (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value, old_resp_values[inds] + args.cliprange_value) - returns[inds]) ** 2) * resp_value_mask[inds]).sum() / resp_value_mask[inds].sum().clamp(min=1)
    		
```

温度的设定就是修改模型输出的概率分布 控制平衡  调节向量概率的差距 

**GRPO**

核心流程 

1. 采样 对每个prompt生成N个相应 
2. 打分 
3. 奖励 标准化 
4. 策略更新

<a id="distillation"></a>

## 7. 怎样做知识蒸馏，教师和学生的分布如何对齐？

**知识蒸馏**

```
蒸馏的核心思想 让学生模型学习教师模型的输出分布  
也学习 hard label (groud  truth)

```

```
知识蒸馏
def distillation_loss():
	with torch.no_grad():
		#温度平滑概率 
		teacher_probs = F.softmax(teacher_logit / temperature,dim = -1).detch();
		
	#学生输出经温度缩放后做logsoftmax
	student_log_probs = F.log_softmax(student_logit / temprerature , dim = -1).detach()
	
	*kl散度计算
	kl = F.kl_div(
		student_log_probs,
		teaacher_probs,
		reduction = reduction)
	return  (temperature ** 2) * kl
```

损失

```
#ce损失 标准交叉熵损失 
		shift_labels = labels[...,1:].contiguous()		#标签右移一位
		loss_mask_flat = loss_mask.view(-1)			
		
		ce_loss = F.cross_entropy(
			student_logits.view(-1,student_logits.size(-1),			#学生预测 
			shift_label.view(-1),								#真实标签 
			ignore_index = -100.								#忽略padding
			reduction = 'none'									#不求平均  
			)
		#只在有效token上计算平均
		ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
		
KL损失
		distill_loss =  distillation_loss(
			student_logit.view(-1,student_logit.size(-1))[loss_mask_flat ==1],
			teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
                temperature=temperature
                )
```

**RL**
