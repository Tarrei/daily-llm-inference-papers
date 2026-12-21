# 大模型推理优化与系统论文周报（GitHub Actions）

**每周一 10:30（北京时间 `Asia/Shanghai`，对应 UTC 周一 02:30）** 自动拉取过去一周 **arXiv** 与 **HuggingFace Daily Papers** 中与**大语言模型推理优化及系统**相关的最新高质量学术论文，生成中文精选周报并推送至你的**飞书群**。

## 核心特性

- **零第三方依赖**：纯 Python 3.11 标准库实现，GitHub Actions 启动快、稳定不出错。
- **聚焦推理优化与系统方向**：覆盖 KV Cache 压缩/管理、量化/低比特推理（FP8/FP4/INT4）、投机解码、稀疏/线性注意力、Serving 与调度系统（vLLM/SGLang/Prefill-Decode 分离）、MoE 与分布式并行、GPU/NPU Kernel（CUDA/Triton/FlashAttention）与编译器/硬件协同优化。
- **节假日自动兜底**：若过去 7 天命中较少，自动扩展回溯至 10 天补充高相关候选，避免空跑。
- **双模式总结**：
  - **Gemini 动态择优精选模式（推荐）**：配置 `GEMINI_API_KEY` 后，每次运行先自动查询 `v1beta/models` 获取当前 Key 可调用的全部 Gemini 模型，按代际版本（如 Gemini 4 > 3 > 2.5）、能力定位（`carbon`/`neon`/`helium`/`pro`/`flash`）、上下文容量与稳定性综合评分，自动选用最优模型并按序降级兜底，输出高质量中文精炼摘要与推荐理由。
  - **零成本规则模式（开箱即用）**：不配置 `GEMINI_API_KEY` 也可直接运行，按领域相关性、HuggingFace 热度、机构与开源代码综合排序推送。
- **飞书交互卡片推送**：支持自定义机器人 **Webhook URL**、可选**签名校验（Secret）**及**自定义关键词**。

---

## 快速部署步骤

### 1. 创建飞书群自定义机器人
1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 复制生成的 **Webhook 地址**（形如 `https://open.feishu.cn/open-apis/bot/v2/hook/...`）。
3. 推荐在安全设置中勾选 **签名校验**（复制 Secret）或配置 **自定义关键词**（如 `论文日报`）。

### 2. 推送本仓库到 GitHub
在本项目目录执行：

```bash
git init
git add .
git commit -m "feat: add daily LLM inference papers GitHub Action"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<你的仓库名>.git
git push -u origin main
```

### 3. 在 GitHub 配置 Secrets 和 Variables
打开 GitHub 仓库 → **Settings** → **Secrets and variables** → **Actions**：

#### Secrets（`Repository secrets`）
| 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `FEISHU_WEBHOOK_URL` | **必填** | 飞书群自定义机器人 Webhook URL |
| `FEISHU_SECRET` | 可选 | 飞书机器人开启「签名校验」时填入 Secret |
| `FEISHU_KEYWORD` | 可选 | 飞书机器人开启「自定义关键词」时填入关键词 |
| `GEMINI_API_KEY` | 可选（推荐） | Google Gemini API Key，每次运行先自动查询可用模型并综合评分择优调用 |

#### Variables（`Repository variables`，可选）
| 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | 自动探测择优 | 留空即每次自动查询并综合选择最优可用 Gemini 模型；填写则优先尝试指定模型 |

### 4. 手动触发验证
进入仓库 **Actions** 页面 → 左侧选择 **Daily LLM Inference & Systems Papers** → 点击 **Run workflow**：
- 首次测试可将 `dry_run` 设为 `true`（仅在 Artifact 中预览生成的 `digest.md` 和 `feishu_card.json`），或直接保持 `false` 推送测试卡片到飞书群。

---

## 本地试运行

```bash
# 仅拉取与生成预览（不推送飞书）
python3 scripts/run_daily_digest.py --dry-run

# 实际推送到飞书群
FEISHU_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxx" \
python3 scripts/run_daily_digest.py
```

## 定时说明
- GitHub Actions `cron: '30 2 * * 1'` 使用 UTC 时间，对应**北京时间每周一 10:30**。
- 注：GitHub Actions 定时触发在高峰时段可能存在数分钟至十余分钟的正常队列延迟。
