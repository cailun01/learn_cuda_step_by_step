/*
 * KaTeX 渲染脚本（配合 pymdownx.arithmatex 的 generic: true 使用）。
 *
 * 页面中的公式会被 arithmatex 包进 <span class="arithmatex">…</span>，
 * 这里用 KaTeX 的 auto-render 扩展对这些元素做渲染。
 *
 * 需要同时引入：
 *   - https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js
 *   - https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js
 *   - https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css  (extra_css)
 * 离线时把上述文件放到 markdowns/javascripts/katex/ 下，并在 mkdocs.yml 的
 * extra_javascript / extra_css 里改成对应的本地路径即可。
 *
 * 说明：本脚本文件名沿用 mkdocs-material 官方 arithmatex 文档的写法（mathjax.js），
 * 但实际使用的是 KaTeX 的 renderMathInElement。
 * 如果开启了 theme.features 里的 navigation.instant（即时加载），
 * 可把下面的 DOMContentLoaded 监听换成 material 的 document$.subscribe(...)，
 * 这里保留 window.MathJax 配置对象只是为了兼容文档里的写法，KaTeX 不会读取它。
 */

// 兼容官方文档写法：保留 MathJax 风格的配置对象（KaTeX 渲染不依赖它）。
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*",
    processHtmlClass: "arithmatex"
  }
};

// 用 KaTeX 的 auto-render 渲染 arithmatex 生成的公式。
function renderArithmatex() {
  if (typeof renderMathInElement !== "function") {
    // auto-render.min.js 未加载（例如离线且未改成本地文件）时直接跳过。
    return;
  }
  renderMathInElement(document.body, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "$$", right: "$$", display: true },
      { left: "\\(", right: "\\)", display: false },
      { left: "$", right: "$", display: false }
    ],
    // 跳过导航栏 / 搜索索引，避免误处理 —— 只渲染正文里的 arithmatex 公式。
    ignoredClasses: ["md-nav", "md-search-result"],
    throwOnError: false
  });
}

document.addEventListener("DOMContentLoaded", renderArithmatex);

// 兼容 mkdocs-material 的即时加载（navigation.instant）：页面内容替换后重新渲染。
if (typeof document$ !== "undefined" && document$ && typeof document$.subscribe === "function") {
  document$.subscribe(renderArithmatex);
}
