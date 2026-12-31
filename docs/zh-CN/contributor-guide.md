# Local AI Registry 贡献者指南

`registry/` 目录是整个项目的唯一事实来源，所有贡献都以 Pull Request（PR）的形式提交，用于新增或修正配置记录，并通过本地校验。关于数据集合划分与信任边界的整体说明，可参考 [README.md](../../README.md)。

仓库中目前包含两套相互衔接的贡献路径：

- **Lab 自动化测试流（`lab/`）**：面向 `registry/recipes/` 的实机测试、六项门禁验收、批量测试计划（campaign）以及赏金提交。
- **底层数据维护流（`scripts/`）**：面向硬件规格、模型与量化产物、候选 recipe 编写、手工验收提权、推荐排序与外部证据导入。

你可以按自己的贡献类型直接跳到对应章节。

---

## 环境准备

本地开发和校验需要 **Python 3.10+**（仅使用标准库，无需额外装包）和 **Node 24**。

```bash
git clone https://github.com/0xSero/local-ai-registry
cd local-ai-registry
npm ci
make check
```

与贡献直接相关的核心目录如下：

- `registry/cards/<vendor>/<card>.json`：显卡信息（名称、显存及检测方式）
- `registry/engines/<profile>.json`：推理引擎模板（固定摘要的镜像、参数、配置与默认值）
- `registry/launches/<name>.json`：按验收时原样冻结的启动定义（每个 recipe 对应一份，直到新的 lab 实测将其替换）
- `registry/recipes/<vendor>/<card>/<model>.<engine>.<context>k[.<n>x].json`：单条 recipe（`n` 表示多卡配置中的卡数），记录权重、引擎、参数覆盖与验收证明
- `registry/models.json`：模型基础信息（系列、发布时间、用途）
- `lab/`：执行、校验与发布 recipe 的工具链（`lab.py`、`campaign.py` 等）
- `site/`：静态站点及模型卡片、硬件图片元数据

---

## 理解 Recipe 结构与契约

先看一条典型的 recipe 示例（`registry/recipes/nvidia/rtx-3070-ti-8gb/qwen3.5-9b.tabbyapi.64k.json`）：

```json
{"model":"qwen3.5-9b","weights":"TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938",
 "engine":"tabbyapi-exl3@0f83e6198dc3","set":{"ctx":65536,"draft":"mtp"},"card":"rtx-3070-ti-8gb",
 "proof":[{"at":"2026-09-25","on":"vast","gpu":"RTX 3070 Ti","gates":"load chat reasoning tools context speed",
           "tps":105.3,"prefill":1485,"served":"Qwen3.5-9B-exl3-22ef1303","log":"sha256:6fc6fe2e6f2cead9"}]}
```

### 核心字段

- `weights`：Hugging Face 仓库及**完整 commit 哈希**，不能只写分支名。
- `engine`：`registry/engines/` 中定义的引擎模板，且必须锁定到具体的镜像摘要（digest）。
- `set`：只写与引擎模板默认值不同的覆盖项，不重复抄写默认参数。
- `proof`：最近通过验收的实测记录。带 `proxy` 标记的代表是在同系兄弟卡（字段中会注明型号）上测得的；带 `legacy` 标记的代表仅通过了早期的加载与对话校验，仍在等待完整的六项门禁复测。

想查看一条 recipe 渲染后的完整启动信息（镜像、启动参数、配置文件、权重路径与端口），运行：

```sh
python3 lab/lab.py render <recipe>
```

### 撤回失效的启动配置

如果某条已收录的启动配置出现了可复现的故障，可以在其 `proof` 数组最前面追加一条包含 `withdrawn: true`、问题来源 URL 和撤回原因的记录。发布目录和插件导出会自动忽略已撤回的配置，但历史 proof 与 recipe ID 会继续留在源码中。日后若要重新上线，必须针对完全一致的启动定义重新跑出一条通过的 lab proof。

### 宿主机资源需求（`needs`）

如果推理过程中需要把权重常驻系统内存，或在服务期间持续从磁盘读取权重，recipe 还必须声明显卡之外的宿主机需求，插件只会在满足条件的机器上展示该配置：

```json
"needs": {"host_ram_gb": 75, "disk_gb": 85.14, "fast_storage": "nvme"}
```

- `host_ram_gb`：所需**可用系统内存**。按实测口径计算——取 lab 门禁启动前到运行期间 `MemAvailable` 最低点的实际降幅，向上取整并加上有据可查的安全余量（**不要**直接填权重文件大小；插件会拿它与机器当前的 `MemAvailable` 比对）。
- `disk_gb`：存放权重所需的磁盘空间。
- `fast_storage: "nvme"`：要求权重目录位于本地 NVMe SSD 上。

以上字段会由 `lab.py check` 校验，并透传到插件导出结果中。

### 预处理权重与容器资源限制（v3 契约）

涉及权重预处理或显式容器资源限制的启动配置，在 v3 插件契约中通过以下字段表达：

- `prepare: {at, args, verifyArgs, gpu, sizeGb}`：预处理阶段复用推理镜像、环境变量和资源限制，原始输入始终只读挂载；校验阶段将所有输入与生成产物只读挂载，且不分配 GPU。
- `resources: {memoryBytes, memorySwapBytes, memlockUnlimited, ipcLock}`：`memorySwapBytes` 对应 Docker 的「内存 + Swap」总额，将其设为与 `memoryBytes` 相等即表示禁用 Swap。插件导出**不接受**任意自定义 Docker 参数。
- **类型化启动证明绑定**：任何使用类型化启动定义的 recipe，其通过证明都必须绑定到完整渲染结果的 `launch_sha256`。只要镜像、输入、环境变量、资源限制或预处理步骤有任意改动，都必须重新验收。v2 导出会直接剔除需要预处理或类型化资源的 recipe，不会静默丢弃约束。
- **环境变量校验**：变量名区分大小写，须符合 `[A-Za-z_][A-Za-z0-9_]*`（以兼容 Intel 等大小写混合的运行时开关）；变量值必须为不含 NUL 字符的字符串，同样不允许借此注入任意 Docker 选项。

---

## 添加和验证 Recipe（Lab 工作流）

### 1. 先用 `--dry-run` 预览

正式租卡或发起请求前，可以离线预览单条启动配置或整个批量测试计划（不触发租机，也不联网）：

```sh
python3 lab/lab.py try nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80 \
  --model qwen3.8-27b --engine vllm --card rtx-pro-6000-blackwell-96gb --set ctx=262144 --dry-run
python3 lab/campaign.py lab/plans/vllm-nvfp4.txt --engine vllm --jobs 2 --dry-run
```

### 2. 执行实测与六项门禁

去掉 `--dry-run` 后，默认会发起付费的 Vast 云端租机。单次 `lab.py try` 也支持以下运行方式：

- 使用 RunPod 租机；
- 通过 `--on endpoint --endpoint <url>` 指向你自己的推理服务端点（**多卡环境请使用此方式**）。

Lab 会记录每一次尝试，但**只有当六项门禁全部通过时**，才会生成并写入 recipe：

1. 加载（`load`）
2. 基础对话（`chat`）
3. 推理能力（`reasoning`）
4. 工具调用（`tools`）
5. 上下文长度（`context`）
6. 解码速度（`speed`）

如果要将某张卡下的 `legacy` 旧配置重测升级，可以运行 `lab.py convert <card>`。

### 3. 批量运行 Campaign 的注意事项

- 启动前会一次性校验计划文件里的所有行，存在写入冲突会直接拒绝执行；
- 只会复用「完全匹配的直接启动通过记录」，升级配置计划时务必先人工复核；
- 缺少对应 launch hash 的旧 proof 会被重新排入测试队列；若想连完全匹配的记录也重跑一遍，加上 `--rerun`；
- 每次尝试都有独立的子日志，并汇总在 `lab/runs/campaign-*/` 下的 `jobs.jsonl` 中；只要有任一子任务失败，整个 campaign 就会判定失败。

### 4. 并发压测（可选扩展）

六项门禁负责准入判定。如果需要补充多并发性能数据，可在同一端点上单独运行 [streaming sweep](../../docs/sweeps.md)，在启动配置承受范围内测量 C1、C2、C4、C8 并发下的聚合解码速度、端到端吞吐与首字延迟（TTFT）。目录仅收录经校验的汇总结果。

更完整的工作流说明（包括何时应该单独拆分硬件变体），请参阅 [agent skill](../../.agents/skills/local-ai-recipe/SKILL.md)。

---

## 维护底层数据记录与脚本验证

如果你需要新增硬件规格、模型/量化产物、手动编写候选 recipe，或导入外部测试证据，请按以下流程操作。

### 添加硬件

1. 参照 `registry/schema/hardware.schema.json` 新建 `registry/hardware/<chip>-<memory>.json`。
2. 硬件 ID 必须采用「芯片代号 + 显存容量」的命名方式，**不要**使用零售商品名。商品名放进 `aliases`，零售 SKU 放进 `products`。
3. 填写 `accelerator_backend`、`memory.capacity_gb`，有权威来源时补充 `memory.bandwidth_gbps`。**每一个数值都必须附带 `provenance` 来源**；查不到的信息保持缺省或填 `null`，切勿凭经验猜测。
4. 硬件详情页的图片与署名信息维护在 `site/lib/hardware-photos.json`，新增硬件时一并补充原厂来源图片与版权归属。

### 添加模型或权重产物

- 基础模型定义放在 `registry/model/<id>.json`，每个可下载的量化版本单独建一份 `registry/model-instance/<id>.json`。
- `revision` 必须填写完整的 Hugging Face commit 哈希。
- `huggingface.link_type` 只能填 `repository`（精确仓库）或 `search`（显式回退搜索），绝不能由其中一个去推导另一个。
- 大部分基础字段可直接通过 `scripts/import_hf_models.py` 从 Hugging Face Hub 拉取填充。
- 站点静态构建离线读取 `site/lib/model-cards.data.json` 中的模型卡片快照。新增模型后，进入 `site/` 目录运行 `npm run refresh:cards` 拉取新卡片（全量刷新用 `npm run refresh:cards -- --refresh`），并在提交前仔细审阅快照 diff。

### 手动新增候选 Recipe

1. 复制一份最接近的现有 recipe，或运行 `scripts/clone_candidate.py` 生成模板。
2. 填好 `hardware_id`、`hardware_count`、`model_instance_id`、`engine`、`serving.max_context_tokens` 与 `capabilities`。
3. 编写 `launch` 配置（**严禁使用 shell 命令字符串**）：
   - **Docker 启动**：`kind: docker`，镜像 `image` 必须锁定 digest 并带 `provenance`，参数用 argv 数组形式写在 `arguments` 中，配齐 `environment`、`mounts`、宿主机/容器双端口、`accelerator_backend` 以及 `network_mode: bridge`。
   - **AMD NPU 宿主机 / FLM 启动**：`kind: host`，引擎填 `flm`，不填镜像，配置 `container_port`、`accelerator_backend: amd-npu` 与 `network_mode: bridge`。
4. `status` 字段留空或填 `candidate`。**切勿手动填写 `validated`**，该状态只能由验收证据推导得出。
5. 运行 `make index && make check` 检查索引与格式。

### 实机验收与状态提权

在对应型号的真实硬件上跑通服务后，运行验收脚本记录证据：

```bash
python3 scripts/accept_recipe.py <recipe-id> --endpoint http://127.0.0.1:<port>/v1
# or, on a rented card:
python3 scripts/validate_rented.py <recipe-id>
```

`accept_recipe.py` 会依次校验对外暴露的模型 ID、真实补全输出、所声明的工具调用能力并测算解码速度，随后写入一条带 `source.kind: acceptance-run` 的 `speed-sweep` 记录，并在 recipe 上补充 `metadata.acceptance`。

接着执行提权与全量校验：

```bash
make trust    # status becomes validated because the evidence now proves it
make index
make check
```

如果执行 `make trust` 后状态依然停留在 `candidate`，运行 `python3 scripts/trust.py` 查看具体原因。此时应**修正数据记录本身，不要去强行改写状态字段**。

### 调整推荐位与导入外部证据

- **推荐 recipe（`recommended`）**：由 `scripts/recommend.py` 统一计算，每张硬件卡只允许有一个推荐项（校验器会拒绝同卡出现两个 `recommended`）。若需调整推荐结果，应修改排序所依赖的输入条件（分层映射、引擎优先级、上下文长度、验收日期）后重新运行脚本。
- **导入外部证据**：`scripts/import_*.py` 负责将 LocalMaxxing、local.ai 发布数据、Hugging Face 与价格快照规范化为候选记录和元数据。所有外部导入的观测结果一律标记为 `candidate` 且 `launch.kind: reference`，并须在 `provenance` 中记录对应的快照哈希。

---

## 提交要求与审核红线

### 提交前必跑的本地检查

1. 在开 PR 前先运行 `make` 和 `make check`，确保产物生成无误且基础校验全部通过。
2. 完成 git commit 后，在干净的工作区中执行投稿级校验：

```sh
make check-submission BASE=origin/main
```

该命令不需要 GPU，也不会触发任何租机，它会自动检查生成文件是否同步、Linux 客户端行为、推荐项（picks）变动、镜像来源证明、双语言 SDK 以及静态站点构建。注意：如果引入了新的容器镜像摘要，校验过程需要能够访问对应的镜像 attestation。

### PR 自查清单

提交 PR 前，请逐项确认：

- [ ] `make check`（及干净工作区下的 `make check-submission BASE=origin/main`）已在本地通过。
- [ ] 所有新增数值都附带包含 URL 和 `captured_at` 的 `provenance` 来源记录。
- [ ] 没有手动修改 `registry/index/` 或 `registry/schema/types.ts`（两者均为自动生成）。
- [ ] 新增模型或硬件时，已按需同步更新 `site/lib/model-cards.data.json` 或 `site/lib/hardware-photos.json` 并审阅过 diff。
- [ ] PR 描述中清楚写明了测试所用的硬件型号、实际运行内容以及复现命令。

### 审核红线（触发即打回）

以下情况会直接导致 PR 无法通过审核：

- 手动把 `status` 写成 `validated`。
- `launch` 配置中出现 shell 字符串、未锁定摘要的可变镜像 tag、host 网络模式或 eager-mode 参数。
- 贴出了基准性能数字，却没有给出产生该数据的具体工作负载。
- 凭感觉猜测显卡代际、显存容量或模型能力——拿不准的字段写 `null` 并注明原因才是正确做法。

---

## 赏金流程（Bounties）

目前尚未拥有实测 recipe 的显卡和模型都带有 **$50 赏金**，可在 [open bounties](https://github.com/sybil-solutions/local-ai-registry/issues?q=is%3Aissue+is%3Aopen+label%3Abounty) 列表中挑选待认领的任务。

完整参与步骤如下：

1. **认领任务**：在目标 Issue 下评论 `/attempt`。
2. **实机测试**：使用 [recipe kit](https://github.com/sybil-solutions/local-ai-recipe-kit) 在对应硬件上跑通测试与校验。
3. **打包提交单个 PR**：在同一个 PR 中同时包含：
   - 由 `lab.py try --on endpoint` 生成的 recipe 文件；
   - recipe kit 产出的提交记录，存放在 [`data/sources/recipe-kit/<card id>/`](../../data/sources/recipe-kit/README.md) 目录下。
4. **本地校验**：提交前确保 `make`、`make check` 与 `make check-submission BASE=origin/main` 全部通过。

赏金发放细则见 [BOUNTIES.md](https://github.com/sybil-solutions/.github/blob/main/BOUNTIES.md)，所有 PR 均须遵循项目通用的 [CONTRIBUTING](https://github.com/sybil-solutions/.github/blob/main/CONTRIBUTING.md) 规范。
