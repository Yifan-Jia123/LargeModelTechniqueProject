# 基于约束反馈与数据库检索的旅行规划智能体

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| ______ | ______ | 行程生成、模型接口与单轮修复 |
| ______ | ______ | 住宿约束、候选检索与返程规划 |
| ______ | ______ | 对照实验、自动化测试与离线展示 |

## 研究问题

大模型可以写出看似合理的旅行计划，但可能选到要求住满五晚的房源，而用户只停留两晚。如果在修复前先查数据库，能否让住宿合规？修好住宿后，整趟行程能否通过检查？

我们基于 TravelPlanner 的请求、行程示例和评估器，实现按连续入住区间检索、限制模型选择范围、检查修复副作用的流程。**180 条离线回放中，约束检索使住宿通过数从 14 增至 56，但仍没有整单通过。** 进一步补全返程后，有 2 条通过全部检查。

![住宿通过率与在线实验完成情况](results/comparison.svg)

## 快速体验

下载仓库后直接用浏览器打开 [离线演示](results/demo.html)，展开第 13、38、67 条可比较四种方法。GitHub 文件页可能只显示 HTML 源码。[原始运行记录节选](results/examples.jsonl) 包含每一天的行程、候选、检查结果和调用次数。

在仓库根目录使用 Python 3.8 或以上版本。离线回放只需标准库，无需密钥、联网或额外下载。

```bash
python travel.py --id 13
python travel.py
python dashboard.py out/trace.jsonl
python -m unittest -v test_travel
```

第一条命令打印单例的初始计划、违规原因、候选与修复结果。第二条运行全部 180 条。每次运行覆盖所选输出目录中的 trace.jsonl 和 summary.json，可用 --out 指定其他目录。第三条生成 out/demo.html。默认只检查住宿，整单结果为 null。第四条测试规则边界、空候选、跨夜合并、返程选择、模拟 API 和全量回归。

## 方法与实现

[travel.py](travel.py) 读取同一编号的任务、参考库和行程，去掉行程字段附带的费用备注，保留真实实体名中的逗号。离线使用已有行程，在线可重新生成。各方法共享同一份初始行程。

1. **A 原始行程**。按每日到达城市和房源名称合并连续住宿，末日不计住宿。若天数不符，保留为失败。按同城名称精确匹配，检查单套容量、最短入住、房型和禁止事项。
2. **B 单轮反馈**。仅处理违规区间。离线选同城最低价房源，在线把错误和完整同城房源列表交给模型选择。
3. **C 约束检索**。在 B 的选择前过滤违规房源，按每晚价格、名称排序，最多保留三个。离线取首项，在线只允许模型返回候选下标。没有可行项就保留原安排并记录问题。B 和 C 各至多调用一次，所有入住区间合并请求，避免反复修改。
4. **D 返程扩展**。复用 C 的输出。当末日没有交通安排、尚未回到出发地、允许飞行且没有自驾时，查找当日 18 点起飞或更晚、时刻显示当天抵达的最低价直达航班。此启发式不核验实际登机余量或时区。D 是查看前三组失败案例后增加的探索实验。

完整模式调用 evaluation 下的常识和硬约束检查，覆盖城市顺序、餐饮景点、交通、实体有效性、住宿、偏好和总费用。信息缺失或实体无效时跳过硬约束并判整单失败。整单还须通过本项目的天数和住宿检查。规则要求单套容纳全部旅客，比允许多订几套更严格。结果不能直接与论文排行榜比较。

## 离线实验报告

数据为 [示例行程](postprocess/example_evaluation.jsonl) 编号 1–180，按编号关联 [验证请求](validation_tasks.jsonl) 和 [参考库](database/validation_ref_info.jsonl)。19 条空行程和 2 条天数不符均计入分母。第 162 条示例文本的聚会要求与验证请求的吸烟要求不同，统一使用验证请求。未使用测试集调参。

| 方法 | 住宿通过 / 180 | 可修复区间修好 / 100 | 原通过检查转失败次数 | 整单通过 / 180 |
| --- | ---: | ---: | ---: | ---: |
| A 原始行程 | 14 (7.78%) | 0 | 0 | 0 (0%) |
| B 同城最低价 | 24 (13.33%) | 22 | 19 | 0 (0%) |
| C 约束检索 | 56 (31.11%) | 100 | 6 | 0 (0%) |
| D 检索与返程 | 56 (31.11%) | 100 | 7 | 2 (1.11%) |

[运行汇总](results/summary.json) 来自离线规则回放，每个请求新增模型调用均为 0。示例行程的生成模型未确认。本实验衡量固定输入上的修复策略，不能据此判断模型能力或声称复现了原报告的模型通过率。可修复区间指 A 中违规且有合规候选的连续住宿段。检索和复核共用同一套住宿规则，因此 100/100 是规则一致性的结果。没有候选的区间仍影响整单。退化次数按 A 中为真、修复后明确为假的检查项累计，不计未执行项。

- **第 13 条**。匹兹堡往返巴尔的摩，预算 1,200 美元。原住宿名缺少 Entire house，最低价备选又不满足起住夜数。C 找到每晚 290 美元的合规房源。D 补上 F3994096 后总费用从 1,097 增至 1,182 美元，通过全部检查。
- **第 38 条**。修复后总费用从 3,475 升至 4,745 美元，超过 3,500 美元预算。当前策略只在修改后复核总价。后续可先预留餐饮和交通费用，再联合分配多城市住宿预算。

## 复现整单评估

使用 Python 3.12，安装以下依赖。下载上游 [完整数据库](https://drive.google.com/file/d/1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE/view?usp=drive_link)，将解压后的 database 目录合并到仓库同名目录，保留原有 JSONL。确认 database 下有 accommodations、attractions、background、flights、googleDistanceMatrix、restaurants，且 flights 内有 clean_Flights_2022.csv。

```bash
python -m pip install pandas==2.2.2 numpy requests tqdm
python travel.py --full --out out/full
python dashboard.py out/full/trace.jsonl
```

将 out/full/summary.json 与 results/summary.json 对照。单例可追加 --id 13。完整模式会在内存中加载航班表。

## DeepSeek 实测与失败分析

使用 deepseek-v4-pro，温度为 0。正式批次按 3、5、7 天和 easy、medium、hard 交叉分为九组，每组选取三个编号。[预定编号](results/live/manifest.json) · [正式批次记录](results/live/trace.jsonl) · [逐条查看](results/live/demo.html) · [汇总](results/live/summary.json)

**本批次无法验证在线检索是否提高通过率。** 31 次请求尝试中，27 次用于生成，只有编号 1、2、3、21、22 返回合格格式，均属于简单难度。另有 11 次 SSLError 和 11 次 URLError。第 2、21 条分别触发 B、C 修复，4 次调用均连接失败，D 复用 C。日志只记录了异常类别，无法确定具体网络原因。这里的请求次数不代表实际计费次数。

| 正式批次 | A 直接生成 | B 同城全列表反馈 | C 检索反馈 | D 追加返程 |
| --- | ---: | ---: | ---: | ---: |
| 住宿通过，含生成失败 | 3/27 | 3/27 | 3/27 | 3/27 |
| 整单通过，含生成失败 | 0/27 | 0/27 | 0/27 | 0/27 |
| 独立修复请求成功数 / 尝试数 | 无 | 0/2 | 0/2 | 复用 C |

[第 13 条独立试跑](results/pilot/demo.html) 不计入正式批次。此次生成、B 和 C 三次请求均成功。两种方法都修好了巴尔的摩的起住夜数问题，但匹兹堡住宿没有匹配项，整单仍失败。这里的模型生成结果与上文离线第 13 条使用不同的初始行程。

### 固定模型输出，复核规则效果

复用正式批次 5 条有效初始行程，逐条校验 A 组与原在线记录完全一致后，改用离线规则修复。B 修好 0/2 个可修复区间，C 修好 2/2 个。第 2 条在 Oakland、第 21 条在 St. Louis 仍缺少可匹配候选，因此四组住宿均为 3/5，整单均为 0/5。5 条都存在餐食或景点缺项。该样本小且难度单一，不适合与 180 条样例直接比较，也不能推断在线修复成功率。[复核报告](results/paired/demo.html) · [复核记录](results/paired/trace.jsonl)

安装上文完整评估依赖和数据库后，可以不使用密钥复核这 5 条。输出在 out/paired。

```bash
python replay_live.py results/live/trace.jsonl out/paired
```

## 在线运行与续跑

安装完整评估依赖和数据库后，可用以下命令复用已成功的初始行程并补跑失败请求。密钥可在终端隐藏输入。正常完成预计还需 22 次生成、4 次原失败修复，以及新行程可能触发的最多 44 次修复。请求可能产生费用。连接异常时先排查网络、代理和证书，保留 HTTPS 验证。恢复后重复同一命令，沿用输出目录中的进度。

```bash
python live_study.py --batch --model deepseek-v4-pro --resume-from results/live/trace.jsonl --out out/retry27
```

新结果在 out/retry27 下，保留首轮记录用于对照。汇总中的 recorded_calls 统计当前记录所代表的生成与修复次数，包括复用结果，不是累计重试账单。若需从头独立运行，去掉 --resume-from 及其路径，指定新的输出目录。

通过环境变量 DEEPSEEK_API_KEY 提供密钥。不要写入代码。将 MODEL_ID 换成账号可用、能输出 JSON 的模型名。以下命令会发送公开旅行任务与参考数据并可能产生费用。

```bash
python travel.py --id 13 --model MODEL_ID --generate --out out/live
python travel.py --id 13 --model MODEL_ID --out out/replay
```

第一条生成新行程再修复，第二条只对已有行程做模型修复。加 --full 可复核预算。温度为 0。generation_calls 记录共享生成次数，calls 为各方法修复尝试数，D 沿用 C 的次数。请求失败或非法下标记为失败并保留输入。

## 来源与许可

- Xie 等，[TravelPlanner: A Benchmark for Real-World Planning with Language Agents](https://arxiv.org/abs/2402.01622)，ICML 2024。[上游代码](https://github.com/OSU-NLP-Group/TravelPlanner) 提供评估器、数据库接口和示例，沿用 [MIT 许可证](LICENSE)。
- [TravelPlanner 数据集](https://huggingface.co/datasets/osunlp/TravelPlanner)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。validation_tasks.jsonl 从验证集版本 8736504ecfc31b7f8b7e40122873c337e83fff7c 移除重复参考文本并转换字段类型。数据库按上游说明单独获取。
- 可选 [DeepSeek API](https://platform.deepseek.com/) 按服务商使用条款和账号权限使用，仓库不分发模型权重。
