# Atlas 助手与站点

## 选择交付方式

普通模型可视化用 `-o 文件.html`，所有图谱资源内嵌，完全不加载助手。需要静态站点时使用独立输出目录。已有的多文件网站可只接入插件，无需重新生成整个网站。

```sh
python "<skill>/scripts/render.py" --model "Kimi K3.1 Pro" --site "atlas-site"
node "<skill>/scripts/check.mjs" "atlas-site/index.html" "Kimi K3.1 Pro"
```

`--site` 会导出 `index.html` 和 `plugins/atlas/`。默认关闭插件，浏览图谱无需联网。若用户要求启用助手且已有可信的兼容服务，使用它的 HTTPS 源地址替换下面的保留示例。有效地址只含协议、域名与可选端口。本机模拟可用回环 HTTP。

```sh
python "<skill>/scripts/render.py" --model DeepSeek-V4.1-Flash --site "atlas-with-assistant" --assistant-api https://atlas-api.example.org
```

生成器只写文件，不部署或调用服务。不要将 DeepSeek 的 API 地址直接填入此选项。浏览器需要访问兼容的口令与签名服务。缺少服务时可以先交付禁用状态的站点和服务模板。用户要求发布时，只发布生成的静态目录，保持相对路径，使用 HTTPS 访问。通过 `file://` 打开时助手会跳过初始化。

## 接到已有图谱

将 [插件目录](../assets/plugins/atlas/) 复制到网站的 `plugins/atlas/`。在加载主应用脚本之后引入以下一行，顺序与主脚本一致。

```html
<script defer src="./plugins/atlas/atlas.js" data-enabled="true" data-api="https://atlas-api.example.org"></script>
```

`atlas.js` 是与图谱交互的适配层，依赖图谱的模型注册表、当前选中节点、路由，以及 `#mast`、`#workspace`、`#inspector`。切换模型时停止进行中的回答。更新图谱时保持对话、存储和请求逻辑在插件内部。新模型正常注册后即可复用助手。

## 跨模型提问

在多模型站点中，解锁后点「对比」，可以为当前模型再选一到两款。也可以直接在问题里写型号，例如「Step 5 和 DeepSeek V4.1 Flash 的稀疏选块有什么不同？」。可追问「那它们的专家路由呢？」。每轮最多三款，手动选择会保留到取消或切换模型。单型号导出没有其他图谱可供比较。

插件中的 [compare.js](../assets/plugins/atlas/compare.js) 在发送时读取模型注册表，按问题匹配各自的模块与层号，提取结构摘要并写入 `context.comparison`。显式指定的不同层号或不同模块分别匹配，未指定时采用各模型图谱中的代表层。不要把未匹配到模块解释为模型没有这种结构。签名、服务端 7,200 字符的上下文上限、限流与每轮单次生成保持不变。额外资料可能增加单次输入 token 数。

## 自行托管问答服务

[Worker 模板](../assets/assistant-service/worker.mjs) 和 [计数表](../assets/assistant-service/schema.sql) 供支持 Web Crypto、流式响应及 D1 的环境使用。二者不进入静态导出目录。用户授权部署时按目标环境绑定数据库并应用表结构，已有库先核对表定义。不要覆盖已有密钥或把凭据写进页面、源码、示例、日志、命令行参数或提交。

| 配置 | 用途 |
| --- | --- |
| `ATLAS_SITE_ORIGIN` | 允许的图谱站点源，例如 `https://example.github.io`。项目路径不属于源。使用专用站点源可隔离浏览器存储。 |
| `DB` | 绑定 D1 数据库。仅记录临时限流、防重放计数。 |
| `DEEPSEEK_API_KEY` | 服务端秘密变量。通过服务商提供的密文渠道配置。 |
| `ATLAS_PASSPHRASE` | 服务端秘密变量。使用足够长的随机口令。 |
| `ATLAS_SIGNING_KEY` | 服务端独立秘密变量。使用至少 32 字节随机材料。更换它或口令会使已签发的设备凭证失效。 |
| `ATLAS_DISABLED` | 设为 `1` 并部署后停止解锁及新问答。 |

浏览器向 `POST /v1/unlock` 提交口令。本机将设备密钥以不可导出的 CryptoKey 存入 IndexedDB。随后用该密钥为带时间与随机数的 `POST /v1/ask` 请求签名，读取 NDJSON 响应。具体协议见 [客户端](../assets/plugins/atlas/client.js) 和 Worker。来源校验不能替代口令、签名和用量控制。

模板调用 DeepSeek 的 `deepseek-flash` 接口，预设「默认情况下用简单易懂的方式（ELI5）跟我解释，如果我要求，再深入讲解。」问题默认最多 1,500 字符，普通与深入讲解分别限制 1,400 和 2,400 个输出 token。默认每台设备每分钟 10 次，全站每天共 200 次问答尝试，按北京时间零点重置。次数和长度限制不能保证固定金额。更改配额时同步调整 `panel.js` 的提示。

## 数据与验收

- 按 A 打开助手，查看当前模型、层、模块及详情标签。选中详情文字后点击「问 Atlas」只预填草稿。试用「我懂了」、进度回跳、模型切换、停止、复制和刷新恢复。
- 浏览器按模型在 localStorage 明文保存进度及最近 40 轮对话。发送问题时会提交当前图谱摘要、选文、进度与最近至多 4 轮同模型有效历史。跨模型提问会附上相关型号的结构摘要，不读取其他模型的对话或学习进度。作为对比对象的自定义型号需要手动选择。共用设备建议清除本机数据。处理私有模型前确认用户允许把相关资料传给所选服务。
- 用 Node.js 24 运行 `node --test "<skill>/scripts/test-comparison.mjs"`，核对内置型号的两两对比、系列名消歧、指定层号、追问和请求大小。
- 用 Node.js 24 运行 `node --test "<skill>/scripts/test-service.mjs"`。使用内存数据库和模拟上游，覆盖授权、重放、限流、停用与流式解析。用本机模拟回答联调插件时保留服务端签名路径。只有在用户授权相应调用和费用时才发起真实生成。区分模拟回答、服务可用性和真实生成的测试结果。
- 验收停用时，先在服务端设置 `ATLAS_DISABLED=1`，再把入口的 `data-enabled` 改为 `false` 并重新发布。仅关闭前端入口无法阻止已打开页面继续发起请求。单页可调用 `window.AtlasAssistant?.destroy()` 卸载。完全移除时删除插件标签与目录，复测模型菜单、搜索、主题和公式。停用不会自动抹除历史。
