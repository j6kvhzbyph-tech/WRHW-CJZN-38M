# WRHW-38M 使用教程

> 一个从零训练的 3880 万参数中文作文生成模型。
> 不依赖任何基座模型，字符级架构，纯 PyTorch 实现。

---

## 一、这是什么

| 项 | 值 |
|---|---|
| 参数量 | 38,768,640（3880 万） |
| 架构 | 12 层 Transformer，d_model 512，8 注意力头（GQA，4 个 KV 头），FFN 1408（SwiGLU） |
| 上下文 | 1024 个字符（1 token = 1 个汉字） |
| 词表 | 6,575 个字符 |
| 训练数据 | 48,285 篇中小学作文，2,533 万字 |
| 训练结果 | val_loss 2.58 / ppl 13.2（预训练）；2.56 / ppl 13.0（SFT） |
| 硬件需求 | 有 2 GB 空闲内存就能跑，GPU 可选 |

**能做什么**：给一个作文题目（可以附带年级、字数要求），生成一篇结构完整的中小学生作文。

**不能做什么**：它不是聊天助手。问它「北京在哪」「1+1 等于几」，它会瞎编——训练语料里只有作文，没有任何百科、数学、代码知识。

---

## 二、你拿到了什么

解压 `WRHW-38M-full.tar.gz` 后：

```
WRHW-38M/
├── pretrain_best.pt      148 MB   预训练权重 → 续写模式
├── wrhw_sft_best.pt      148 MB   SFT 权重   → 命题作文模式（推荐）
├── vocab.json             44 KB   字符表，必需
├── meta.json               1 KB   数据集统计
├── log.csv                        预训练曲线
├── sft.log                        SFT 曲线
└── code/
    ├── sample.py                  推理入口
    ├── model.py                   模型定义
    ├── tokenizer.py               字符级分词器
    ├── device_utils.py            设备自动适配（CUDA / Intel XPU / CPU）
    └── cpu_env.py                 容器线程数修正
```

**两个权重的区别：**

| 权重 | 用法 | 效果 |
|---|---|---|
| `pretrain_best.pt` | 给个开头，它接着往下写 | 会写得散，容易跑题 |
| `wrhw_sft_best.pt` | 给题目，它写完整一篇 | **推荐用这个** |

---

## 三、环境准备

只需要 **Python + PyTorch**，没有别的依赖。

### 1. 检查 Python

```bash
python --version
```

要求 **Python 3.9 以上**（开发时用的是 3.13）。

### 2. 装 PyTorch

**先看有没有现成的：**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

有输出就跳下一步。没装的话：

```bash
# Windows / Linux，有 NVIDIA 显卡（推荐）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 纯 CPU（慢，但能跑）
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> Intel 显卡（Arc 系列）要装 XPU 版，配方见 `docs/A380_XPU环境搭建.md`。

### 3. 解压模型包

```bash
tar xzf WRHW-38M-full.tar.gz
cd WRHW-38M
```

---

## 四、三种用法

> 下面所有命令都假设你**已经 `cd` 到解压出来的 `WRHW-38M` 目录**（能看到 `pretrain_best.pt` 的那一层）。
> 先敲 `ls`（Windows 用 `dir`）确认能看见 `pretrain_best.pt` 和 `vocab.json`，再执行。

### 用法一：命题作文 ⭐ 最常用

给题目、年级、字数，写一整篇：

```bash
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . \
  --title "我的妈妈" --grade 5 --words 400
```

输出示例（真实生成，未修改）：

```
我的妈妈有一头乌黑的头发，一双大眼睛，一笑起来，好像两颗黑宝石。
我的妈妈有一个缺点，就是爱笑。记得有一次，我和她一起在家吃饭……
```

换题目就改 `--title`：

```bash
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --title "难忘的一件事" --grade 4 --words 350
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --title "这儿真美" --grade 3 --words 300
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --title "我的心爱之物" --grade 5 --words 500
```

`--grade` 取值 1~9，对应小学一年级到初三；`--words` 是期望字数（模型只是"尽量"满足，不保证精确）。

### 用法二：续写（给开头，往下接）

必须用预训练权重，并加 `--raw`：

```bash
python code/sample.py --ckpt pretrain_best.pt --data_dir . --raw --prompt "秋天到了，"
```

输出示例：

```
小花们都变成了金黄色，小草从地上变成了金色的，远处的树叶也变成了黄色……
田野里，玉米熟了，小麦像喝醉酒一样，好像在对我说："小朋友，快来摘我呀！"
```

也可以给更长的开头：

```bash
python code/sample.py --ckpt pretrain_best.pt --data_dir . --raw --prompt "那天下午，下起了大雨。"
```

### 用法三：交互模式（连续试）

```bash
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --chat
```

看到 `你 >` 提示符后输入要求，回车生成：

```
你 > 以《春天来了》为题写一篇三年级作文，300字
（生成中……）
你 > 以《我的好朋友》为题，四年级，400字
（生成中……）
你 >
```

**输入空行即退出。**

---

## 五、参数详解

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--ckpt` | out/wrhw_sft_best.pt | 权重文件路径 |
| `--data_dir` | data | 存放 `vocab.json` 的目录，用 `.` 表示当前目录 |
| `--title` | — | 作文题目（命题模式） |
| `--grade` | 5 | 年级 1~9 |
| `--words` | 500 | 期望字数 |
| `--prompt` | — | 自由文本提示（配合 `--raw` 用） |
| `--raw` | 关 | 续写模式，不加对话前缀 |
| `--chat` | 关 | 交互模式 |
| `--max_new_tokens` | 1200 | 最多生成多少字 |
| `--max_ctx` | 0 | 上下文窗口，0 = 用训练时的 1024 |
| `--temperature` | 0.85 | 随机性，越高越发散 |
| `--top_k` | 40 | 每步只从概率最高的 40 个字里选 |
| `--top_p` | 0.95 | 核采样阈值 |
| `--repetition_penalty` | 1.08 | 重复惩罚，越高越不易复读 |
| `--seed` | 随机 | 随机种子，固定它结果可复现 |

### 调参速查

| 现象 | 怎么改 |
|---|---|
| 车轱辘话（「有的…有的…」连好几遍） | `--repetition_penalty 1.15` |
| 写得太死板、老一套 | `--temperature 0.95` |
| 胡言乱语、句子崩坏 | `--temperature 0.7` |
| 同一个题目每次都想看不同的 | `--seed 42`、`--seed 7`……随便换 |
| 想写更长 | `--max_new_tokens 800` |
| 生成太慢 | 降低 `--max_new_tokens`，或用 GPU |

---

## 六、常见问题排查

### ❌ `can't open file 'C:\Windows\system32\code\sample.py'`

**原因**：没有先 `cd` 到模型目录，在别的目录下跑了。

**解决**：先 `cd` 到能看到 `pretrain_best.pt` 的那一层，再执行。

```bash
cd /path/to/WRHW-38M      # Windows: cd C:\Users\名字\Documents\WRHW-38M
ls                        # 确认能看到 pretrain_best.pt、vocab.json
```

### ❌ `FileNotFoundError: vocab.json`

**原因**：`--data_dir` 指错了。

**解决**：`vocab.json` 在模型包根目录，所以 `--data_dir` 用 `.`。

### ❌ `size mismatch for tok_emb.weight`

**原因**：`vocab.json` 和权重不配套（用了别的模型的 vocab）。

**解决**：用模型包里自带的那个 `vocab.json`，别换。

### ❌ 生成的是乱码 / 全是奇怪符号

**原因**：通常还是 vocab 不对，或者加载了错误的 ckpt。

**解决**：确认 `--ckpt` 和 `--data_dir` 都指向同一个模型包里的文件。

### ❌ 写几句就停了

**原因**：预训练权重用 `--title` 模式会这样（它只会续写，不知道什么时候该收尾）。

**解决**：命题作文请用 `--ckpt wrhw_sft_best.pt`。

### ⚠️ CPU 上特别慢

正常现象：这模型没做 KV-cache，每生成一个字都要重算整段上下文。实测速度：

| 硬件 | 速度 | 400 字耗时 |
|---|---|---|
| Intel Arc A380 | ~12 字/秒 | 35 秒 |
| 4 核 CPU | ~1.5 字/秒 | 4~5 分钟 |
| NVIDIA A10 | ~60 字/秒 | 7 秒 |

有 GPU 就自动用（`--device auto` 默认开启）。

---

## 七、进阶用法

### 批量生成多篇并保存

**Linux / macOS：**

```bash
mkdir -p 输出
for title in "我的妈妈" "难忘的一件事" "这儿真美" "春天来了"; do
  python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . \
    --title "$title" --grade 5 --words 400 --seed 1 > "输出/$title.txt" 2>&1
done
```

**Windows PowerShell：**

```powershell
New-Item -ItemType Directory -Force 输出 | Out-Null
foreach($t in @("我的妈妈","难忘的一件事","这儿真美","春天来了")){
  python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --title $t --grade 5 --words 400 --seed 1 |
    Out-File -Encoding utf8 "输出\$t.txt"
}
```

### 包成一个 HTTP 接口

建 `server.py`：

```python
from fastapi import FastAPI
from pydantic import BaseModel
import subprocess, sys

app = FastAPI()

class Req(BaseModel):
    title: str
    grade: int = 5
    words: int = 500

@app.post("/write")
def write(r: Req):
    cmd = [sys.executable, "code/sample.py", "--ckpt", "wrhw_sft_best.pt",
           "--data_dir", ".", "--title", r.title,
           "--grade", str(r.grade), "--words", str(r.words), "--seed", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8").stdout
    # 取分隔线之间的正文
    body = out.split("-" * 70)[1].strip() if "-" * 70 in out else out
    return {"title": r.title, "essay": body}
```

```bash
pip install fastapi uvicorn
uvicorn server:app --port 8000
```

```bash
curl -X POST http://localhost:8000/write -H "Content-Type: application/json" \
  -d '{"title":"我的妈妈","grade":5,"words":400}'
```

---

## 八、从零训练（复现）

如果你想自己重训一遍，项目里带完整流水线。

### 1. 准备语料

语料需要自己准备（本项目不提供，版权原因）。格式是一行一个 JSON：

```json
{"年级": 5, "标题": "我的妈妈", "字数": 512, "正文": "妈妈是一个普通的农村妇女……"}
```

放到某个目录下的 `*.jsonl`，然后：

```bash
python prepare_data.py --src /路径/到/语料目录 --out data
```

产出：`data/vocab.json`、`train.bin`、`val.bin`、`sft_train.jsonl`、`sft_val.jsonl`。

### 2. 预训练

```bash
python train.py --preset medium --data_dir data --out_dir out \
  --seq_len 1024 --batch_size 32 --grad_accum 2 --epochs 24 \
  --lr 6e-4 --min_lr_ratio 0.05 --warmup 300 --eval_interval 200
```

单卡 A10 24GB 约 2.6 小时。`--preset` 可选 `tiny`（1.6M）/ `small`（15.5M）/ `medium`（38.8M）。

### 3. SFT

```bash
python sft.py --data_dir data --pretrain out/pretrain_best.pt --out_dir out \
  --epochs 2 --batch_size 32 --max_len 1024 --eval_interval 200
```

约 20 分钟。

### 4. 推理

```bash
python sample.py --ckpt out/wrhw_sft_best.pt --data_dir data --title "我的妈妈" --grade 5
```

### 硬件参考

| 硬件 | 38.8M 模型 · 6 亿 token |
|---|---|
| NVIDIA A10 24GB | 2.6 小时 |
| Intel Arc A380 6GB | 约 40 小时（需 `--seq_len 512`） |
| 4 核 CPU | 约 5 天 |

---

## 九、能力边界（请务必了解）

**擅长**
- 生成语法正确、标点规范（全角）的中文段落
- 模仿中小学作文的固定结构：开头点题 → 中间叙事/写景 → 结尾抒情
- 按题目类型生成不同文体（写人、记事、写景、状物）

**不擅长**
- **逻辑一致性**：句子之间因果关系经常断裂，会出现「妈妈怕我摔坏了，就把自己弄得脏兮兮的」这种荒诞句
- **长程重复**：超过 300 字容易陷入「有的…有的…有的…」循环
- **字数控制**：要求 500 字可能只写 300 字，或写到 500 字后突然收尾
- **知识性内容**：没有任何常识、地理、历史、数学能力

**定位**：这是一个**作文风格生成器**，适合
- 教学演示 / 研究「小模型能学到什么程度」
- 作为文本风格化、数据增强的实验基线
- 展示完整的大模型训练流水线

**不适合**
- 直接当作业生成器使用（内容不可靠）
- 任何需要事实准确性的场景
- 商业产品（见许可条款）

---

## 十、许可

| 对象 | 协议 |
|---|---|
| 代码 | MIT |
| 模型权重 | 非商业研究用途（详见 `LICENSE_MODEL.md`） |

训练语料来自作文网（zuowen.com）公开学生习作与北师大公开数据集，**版权归各原作者所有**。
本项目**不发布训练语料**，仅发布训练得到的模型参数，仅供教学研究使用。
如需商业授权，请联系维护者。

---

## 附：一句话速查

```bash
# 命题作文（最常用）
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --title "我的妈妈" --grade 5 --words 400

# 续写
python code/sample.py --ckpt pretrain_best.pt --data_dir . --raw --prompt "秋天到了，"

# 交互
python code/sample.py --ckpt wrhw_sft_best.pt --data_dir . --chat

# 复读就加
--repetition_penalty 1.15

# 太死板就加
--temperature 0.95
```
