# 本书的 Markdown 版本

由 `_build/tools/md_export.py` 从本仓库的 MyST / RST 源码直接转换而来，用于离线阅读
（Obsidian、Typora、VS Code、GitHub 均可）。**没有改动任何原始章节文件。**

## 目录结构

```
md/
├── index.md            # 导航页：中英版本入口 + 章节速查（中英对照表）
├── en/                 # 英文版，入口 en/index.md
│   ├── index.md
│   ├── chapter_*/
│   ├── appendix/
│   ├── tirx_guide/
│   └── assets/         # img/、demo/、tirx-layout-demo/
└── zh/                 # 中文版，入口 zh/index.md
    ├── index.md
    ├── ...
    └── assets/         # img/、demo_zh/、tirx-layout-demo/
```

- 每个源文件对应一个 `.md`，目录层级与源码一致（`chapter_x/index.md`）。
- `index.md` 里的 Sphinx toctree 已转成按“部分”分组的链接列表，可当作目录页。
- 图片与交互 demo 放在各自的 `assets/` 下，链接已改写为相对路径。

## 阅读建议

- **Obsidian**：打开 `en/`（或 `zh/`）文件夹作为 vault，从 `index.md` 进入；公式是标准
  `$...$` / `$$...$$`，可直接渲染。
- **Typora / VS Code 预览 / GitHub**：直接打开 `index.md` 即可，图片和页内链接正常。
- 不支持的公式的阅读器会显示原始 LaTeX，不影响文字阅读。

## 与原版 Sphinx 站点的差异

| 原版 | Markdown 版 |
|---|---|
| 21 个可交互 iframe demo | 🎬 链接，指向 `assets/demo*/` 里自包含的单文件 HTML（双击即可打开，无需服务器） |
| 章节开头的 `admonition` 提示框 | 引用块 + 加粗标题 |
| `{ref}` 交叉引用 | 相对 `.md` 链接（跳到目标页顶部，不带小节锚点） |
| toctree 侧边栏目录 | `index.md` 中的分部分链接列表 |
| MathJax 公式 | 保留 LaTeX 源（`$...$`、`$$...$$`） |
| 代码复制按钮、搜索 | 无（Markdown 阅读器自带的能力） |

其余内容（正文、代码块、公式、表格、图片、脚注式说明）与原版逐字一致。

## 重新生成

```bash
python _build/tools/md_export.py        # 中英文都生成
python _build/tools/md_export.py en     # 只生成英文
python _build/tools/md_export.py zh     # 只生成中文
```

脚本只读源码、只写 `_build/md/`，可反复运行；章节更新后重跑即可。

## 统计

- 英文：27 页，约 7.2 万词，29 张图，21 个 demo 链接
- 中文：29 页，约 7.2 万汉字，29 张图，21 个 demo 链接
- 本地链接自检：英文 120 条、中文 121 条，均无失效
