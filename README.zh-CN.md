# tinycall

**写几个 Python 函数，得到一个会调用它们的本地小模型。**

[English](README.md) | 简体中文

[![CI](https://github.com/HuaFlower2004/tinycall/actions/workflows/ci.yml/badge.svg)](https://github.com/HuaFlower2004/tinycall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

<img src="docs/assets/demo.svg" alt="三个函数、tinycall train，然后是中英文请求和对应的调用" width="860">

很多应用用到大模型，其实只为一件事：听懂用户这句话该调哪个函数、参数填什么。函数总共就十来个，也不常变。
tinycall 拿一个 6 亿参数的模型，专门在你这几个函数上微调。练好以后它跑在你自己的机器上，不用联网，
输出的永远是一个合法的调用。

**调得准不准？**拿真人对语音助手说过的 158 句话来考它，完全答对的占 74%<!-- people tinycall -->。
同一个模型训练之前是 66%<!-- people base_grammar -->，Claude Haiku 是 97%<!-- people haiku -->，而且这两个都得把全部函数说明塞进提示词。
换成专门为这些函数写的测试请求，训练的作用就大得多：从 32%<!-- author base_grammar --> 提高到 87%<!-- author tinycall -->。[完整结果](#效果)

## 三行跑起来

```sh
pip install tinycall
tinycall example               # 生成 home.py（智能家居的 8 个函数）和配套的 2000 句训练数据
tinycall train home.py         # 有 GPU 的话几分钟
tinycall run home.py "厨房黑得什么都看不见"
```

没有 GPU，或者不想等？练好的智能家居模型可以[直接下载][home]，16 MB。解压到 `home.py` 旁边，`tinycall train` 这一步就省了：

```sh
curl -LO https://github.com/HuaFlower2004/tinycall/releases/download/v0.1.0/home.tinycall.zip
python -m zipfile -e home.tinycall.zip .
tinycall run home.py "厨房黑得什么都看不见"
```

在一台很忙的笔记本上只用处理器（Ryzen 9 7945HX，不用 GPU），最后一条命令花了 20 秒，绝大部分是在加载模型，回答本身 1.6 秒。
不带句子运行 `tinycall run home.py`，它会一直开着，一行一句地读。

[home]: https://github.com/HuaFlower2004/tinycall/releases/download/v0.1.0/home.tinycall.zip

PyPI 发布之前先这样装：`pip install git+https://github.com/HuaFlower2004/tinycall`。
训练最好有一块 8 GB 显存的 N 卡。Windows 上 `pip` 默认装的 PyTorch 不带 GPU，请先到
[pytorch.org](https://pytorch.org/get-started/locally/) 按说明装好。第一次用到模型时会下载 Qwen3-0.6B，约 1.5 GB。

## 换成你自己的函数

写好类型标注，再用 docstring 说清楚函数是干什么的。上面动图里用的就是这个文件：

```python
# app.py
from datetime import date, time
from typing import Literal

Room = Literal["kitchen", "bedroom", "hall"]

def set_light(room: Room, on: bool, brightness: int | None = None):
    """Switch a light on or off, or dim it to a percentage."""

def play(music: str, volume: int | None = None):
    """Play an artist, a song or a genre."""

def remind(what: str, at: time, day: date | None = None):
    """Remind me of something at a time of day."""
```

```sh
tinycall data app.py --teacher openai/gpt-5-mini --languages Chinese,English
tinycall train app.py          # 得到 app.tinycall/，适配器 20 MB
tinycall eval app.py           # 在没见过的句子上打分
tinycall serve app.py          # /v1/chat/completions，任何 OpenAI 客户端都能连
```

`tinycall data` 请一个大一点的模型来写训练句子，只需要写这一次。产物 `app.data.jsonl` 是给人看、给人改的：
一行一条请求，后面跟着对应的调用。写错的改掉，再把真实用户说过的话加进去，效果最好。老师可以是 OpenAI 的模型、
任何兼容它接口的服务（Ollama 用 `--base-url http://localhost:11434/v1`）、Claude Code（`claude-cli/haiku`），
也可以是本机上的 Hugging Face 模型（`hf/...`）。

在 Python 里用：

```python
from tinycall import load

model = load("app.tinycall")
answer = model("卧室灯调到 30")
answer[0]              # set_light(room="bedroom", on=True, brightness=30)
answer[0].arguments    # {"room": "bedroom", "on": True, "brightness": 30}
answer[0]()            # 真正执行你的函数
answer.confidence      # 0 到 1
```

返回的是列表，因为“关灯，再放点爵士”是两个调用。没有合适的函数时列表为空。用户漏说了必填参数，
调用里会标出来：`answer[0].missing == ["at"]`，接下来该追问什么一目了然。

`tinycall export app.py` 会把适配器合进底座模型，存成 transformers 能直接加载的普通模型文件夹。
用 [llama.cpp](https://github.com/ggml-org/llama.cpp) 自带的转换脚本还能变成 GGUF，不需要编译：

```sh
pip install gguf sentencepiece
python llama.cpp/convert_hf_to_gguf.py app.merged --outfile app.gguf --outtype q8_0    # 640 MB
llama-server -m app.gguf       # 每条请求都要带上 "chat_template_kwargs": {"enable_thinking": false}
```

这时模型吐出来的是 `set_light(room="hall", on=False)` 这样的纯文本，没有人替你检查。只允许合法调用的那一部分留在 tinycall 里。

支持的类型：`str`、`int`、`float`、`bool`、`Literal`、`Enum`、`date`、`time`，由它们组成的列表（日期和时间除外），
可选参数，还有 `Annotated[int, range(0, 101)]` 这样的取值范围。

## 原理

1. **造数据。** 先随机抽一个调用，比如 `set_light(room="hall", on=False)`，再让老师写一句表达这个意思的话：
   有的惜字如金，有的客客气气，有的带错别字，有的只是暗示。然后只把这句话给老师看，让它反推是哪个调用。
   两边对得上才留下。有些请求故意漏掉必填参数，还有些是哪个函数都办不到的事。
2. **训练。** 给 Qwen3-0.6B 训一个 LoRA 适配器，代码就两个短文件（[train.py](src/tinycall/train.py)、
   [vary.py](src/tinycall/vary.py)），从头读到尾不费劲。模型只看到用户的话，学着写出调用，提示词里不需要放函数说明。
3. **解码。** 函数签名会变成一个以 token 为单位的自动机。每一步，模型只能从能通向合法调用的 token 里选；
   只剩一个可选时，连模型都不用跑。字符串参数只能从用户原话里照抄，所以引号、人名一个字都不会错，
   模型也编不出一个不存在的订单号。[这一段的讲解](docs/decoding.md)（英文）是整个项目里最值得读的部分。

## 效果

三组函数：智能家居（8 个）、git（12 个）、客服（15 个，好几个长得很像）。
函数对、每个参数也都对，才算对。括号里是 95% 置信区间。

<!-- table: arms zh -->
|  | 真人说的话<br>(158 条请求) | 逐条手写<br>(248 条请求) | 换一套提示词生成<br>(755 条请求) | 每条请求的 token 数 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B，提示词里带函数说明 | 65% (57–72) | 32% (27–38) | 45% (41–48) | 1,131 |
| 同上，只允许输出合法调用 | 66% (59–73) | 32% (27–38) | 44% (41–48) | 1,119 |
| 用你的函数训练过 | 73% (66–80) | 85% (80–89) | 70% (66–73) | 29 |
| **tinycall**：训练过，且只允许合法调用 | 74% (67–80) | 87% (82–91) | 72% (68–75) | 29 |
| Claude Haiku，提示词里带函数说明 | 97% (93–99) | 100% (98–100) | 96% (94–97) | 未测 |
<!-- end -->

- **起作用的是训练。** 只看确实该调用函数的请求：真人说的话，答对率从 51%<!-- people_call base_grammar --> 升到 74%<!-- people_call tinycall -->；
  逐条手写的，从 19%<!-- author_call base_grammar --> 升到 87%<!-- author_call tinycall -->。哪个函数都不合适的请求则相反，真人那组从 87%<!-- people_none base_grammar -->
  降到 74%<!-- people_none tinycall -->，因为没训练过的模型常常什么都不调用。
- **限制输出，图的是安全和速度。** 准确率只多一两个点，但结果永远不会是坏的；只剩一种写法的地方也不用跑模型。
- **它没把握的时候，自己知道。** 加上 `--min-confidence 0.9`，真人请求里有 66%<!-- answered people --> 由它直接回答，
  其中 91%<!-- trusted people --> 是对的。剩下的可以转给更大的模型（`--fallback`），或者反问用户。
- **真人的话比老师写的难懂。** 有人说“调暗灯”，它把灯关了；有人问能不能让咖啡机早上七点煮咖啡，它设了个七点的闹钟。
- **能用大模型的话，大模型更准。**

要准备多少句训练数据？几百句不够。智能家居这一组只用 200 句训练时，听真人说话并不比没训练过的模型强。（只在这一组上测过。）

<!-- table: curve zh -->
| 训练句数 | 200 | 全部（约 1770） |
| --- | ---: | ---: |
| 智能家居，真人说的话 | 61% (53–68) | 74% (67–80) |
| 智能家居，逐条手写 | 66% (56–75) | 86% (77–92) |
| 智能家居，换一套提示词生成 | 55% (49–61) | 68% (62–74) |
<!-- end -->

在笔记本的 GPU 上（RTX 4060，8 GB），一条请求用时 731<!-- cuda tinycall --> 毫秒；只用处理器的 8 个核（Ryzen 9 7945HX），
要 1,571<!-- cpu tinycall --> 毫秒。这是中位数，而且测的时候机器上还跑着别的程序，在空闲的机器上会更快。（动图里每条命令都要重新加载模型，第一条请求总是慢一些。）
tinycall 处理一条请求只读写 29<!-- tokens tinycall --> 个 token，没训练过的模型要 1,119<!-- tokens base_grammar --> 个，因为得先告诉它有哪些函数。
读这些说明，在 GPU 上多花 17<!-- cuda descriptions --> 毫秒，可以忽略；在处理器上多花 5,607<!-- cpu descriptions --> 毫秒，就很可观了。
用一组 2000 句训练一次，要 6<!-- training minutes --> 分钟、6.3<!-- training gigabytes --> GB 显存。

测试请求怎么来的、其余的数字、重跑的命令，都在 [benchmarks/README.md](benchmarks/README.md)（英文）。
答错的每一条都列在 [benchmarks/FAILURES.md](benchmarks/FAILURES.md)。

## 什么时候别用它

- **函数三天两头变，或者有上百个。** 那就该用运行时现读函数说明的模型：要么是 API 后面的大模型，
  要么是 [xLAM](https://arxiv.org/abs/2406.18518) 这类通用小模型。
  [Berkeley 函数调用排行榜](https://gorilla.cs.berkeley.edu/leaderboard.html)上有对比。
- **任务要分好几步，下一步取决于上一步的结果。** tinycall 只做一件事：一句话进，几个调用出。
  用小模型规划多步调用，可以看 [TinyAgent](https://arxiv.org/abs/2409.00608)。
- **要放进手机 App。** Google 的 [FunctionGemma](https://gemma.ai/models/functiongemma/) 只有 2.7 亿参数，
  本来就是拿来这样微调的，手机端教程也齐全。
- **想让任意模型按任意 schema 输出 JSON。** 用 [Outlines](https://github.com/dottxt-ai/outlines)
  或 [XGrammar](https://github.com/mlc-ai/xgrammar)。

在固定函数上微调过的小模型不需要在提示词里放函数说明，这一点 [Octopus v2](https://arxiv.org/abs/2404.01744) 早就验证过；
生成数据要层层把关，来自 [APIGen](https://arxiv.org/abs/2406.18518)。tinycall 把这些做法收进一条命令，
再加上一个只能照抄原话的解码器。

## 局限

- **它没见过你的用户。** 训练句子是模型写的，真人说话不是这个样子。本页开头那个数字说的就是这件事，而且只在智能家居这一组上测过。
  把真实用户说过的话加进数据文件，最管用。
- **不该动手的时候，它有时也会动手。** 遇到哪个函数都办不到的请求，仍有 20%<!-- false tinycall --> 会给出一个调用，比训练之前（11%<!-- false base_grammar -->）还多。
  可以用 `--min-confidence` 设门槛；凡是不能撤销的操作，先问用户一句。
- **字符串参数只照抄，不改写。** 不会概括，不会翻译，也不会纠正错别字。
- **没有记忆。** 每句话单独处理，“再把它关掉”里的“它”是什么，它不知道。
- **只认识训练过的函数。** 签名改了就得重新训练。
- **大部分测试题不是真人写的。** 真人的有 158 条，另外 1,003 条出自 Claude；标签也没有第二个人复核过。
- **一个底座模型、一台笔记本、每个数字只训练了一次。** 结构相同的其他底座模型也许能用（`--model`），但没人试过。不用 GPU 训练要多久，没有测。

## 参与

最有用的贡献是一条答错的请求，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

[MIT](LICENSE) 许可。底座模型 Qwen3-0.6B 来自通义千问团队，Apache 2.0。真人请求取自 MASSIVE 1.1，CC BY 4.0，
出处见 [benchmarks/README.md](benchmarks/README.md#sources)。
