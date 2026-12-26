/**
 * LatentLab Research Blog Post Registry
 * -------------------------------------
 * How to publish a new blog post (e.g., Post #02 RL):
 *   1. Edit `posts/rl-blog-template.html` (or copy it to `posts/<your-slug>.html`).
 *   2. Update the entry below (or add a new object at the top of the array):
 *      - Set `status: "published"`
 *      - Set `href: "posts/<your-slug>.html"`
 *      - Fill in `dateZh`, `dateEn`, `readMin`, `titleZh`, `titleEn`, `summaryZh`, `summaryEn`, and optional `cover` / `kpis`.
 *   3. Refresh `index.html` — the homepage featured card, category filters, and post feed update automatically.
 */
window.LATENTLAB_BLOG_CONFIG = {
  categories: [
    { id: "all", labelZh: "全部文章", labelEn: "All Posts" },
    { id: "jepa", labelZh: "World Models & JEPA", labelEn: "World Models & JEPA" },
    { id: "rl", labelZh: "Reinforcement Learning", labelEn: "Reinforcement Learning" }
  ],
  /**
   * Legacy section anchors from the original single-page JEPA blog.
   * Visiting `LatentLab/#anti-collapse` automatically redirects to `posts/why-jepa-what-jepa.html#anti-collapse`.
   */
  legacyAnchors: {
    target: "posts/why-jepa-what-jepa.html",
    hashes: [
      "#overview",
      "#intro",
      "#why-jepa",
      "#where-gains",
      "#anti-collapse",
      "#three-stage",
      "#deep-analysis",
      "#settings-cookbook",
      "#scaling-todos",
      "#applications",
      "#takeaways",
      "#ack",
      "#cite",
      "#sec-fulltable",
      "#fig-ranking",
      "#fig-gains",
      "#fig-collapse",
      "#fig-3stage"
    ]
  }
};

window.LATENTLAB_POSTS = [
  {
    id: "why-jepa-what-jepa",
    number: "01",
    status: "published",
    featured: true,
    href: "posts/why-jepa-what-jepa.html",
    dateZh: "2026 年 12 月 21 日",
    dateEn: "Dec 21, 2026",
    readMin: 18,
    category: "jepa",
    categoryLabelZh: "World Models & JEPA",
    categoryLabelEn: "World Models & JEPA",
    tagsZh: ["JEPA", "防坍缩消融", "512× 并行规划", "评测基准"],
    tagsEn: ["JEPA", "Anti-Collapse", "512× Planning", "Benchmark"],
    titleZh: "Why JEPA, What JEPA：JEPA 到底适合干嘛，以及怎么把它训稳",
    titleEn: "Why JEPA, What JEPA: Probing the Niche and Training Recipe of Latent World Models",
    summaryZh:
      "我们开源了 LatentLab：用 Toy 做训练期快速体检，Simple 做标准测试，Hard 留给社区一起挑战。在同等预算下系统对比 15 种防坍缩算子、1.03B DiT、VLM+JEV 与 512 并发潜空间规划，把「为什么用 JEPA」和「JEPA 怎么训不崩」讲清楚。",
    summaryEn:
      "We release LatentLab: separating Toy training probes, Simple closed-loop tests, and Hard community frontiers. Under matched budgets, we benchmark 15 anti-collapse regularizers, 1.03B DiT, VLM+JEV, and 512-world latent planning to clarify Why JEPA and What JEPA.",
    cover: {
      type: "video",
      src: "assets/latentlab_10s_hero.mp4",
      poster: "assets/fig_0_nxn_grid_hero.png",
      badgeZh: "交互式长文 · 含 10s 实机演进 & 沙盒",
      badgeEn: "Interactive Essay · 10s Motion Demo & Sandbox"
    },
    kpis: [
      {
        value: "53.8 ms",
        tone: "blue",
        labelZh: "512 并发世界单步规划（比 1B DiT 快 44×）",
        labelEn: "512-world step (44× faster than 1B DiT)"
      },
      {
        value: "43.4 → 63.9",
        tone: "green",
        labelZh: "Qwen3.5-2B + JEV 规划头综合提升",
        labelEn: "Qwen3.5-2B + JEV overall score gain"
      },
      {
        value: "15 Methods",
        tone: "terra",
        labelZh: "同等预算防坍缩消融 & Ctrl-Var 诊断",
        labelEn: "Matched-budget anti-collapse & Ctrl-Var"
      }
    ]
  },
  {
    id: "explore-rl-in-latent-space",
    number: "02",
    status: "published",
    featured: true,
    href: "posts/explore-rl-in-latent-space.html",
    dateZh: "2026 年 12 月 25 日",
    dateEn: "Dec 25, 2026",
    readMin: 10,
    category: "rl",
    categoryLabelZh: "Reinforcement Learning",
    categoryLabelEn: "Reinforcement Learning",
    tagsZh: ["Latent RL", "多模态推理", "因果检验", "并行搜索", "世界模型"],
    tagsEn: ["Latent RL", "Multimodal", "Causal Check", "Latent Search", "World Models"],
    titleZh: "Explore RL in Latent Space：在潜空间里做强化学习，到底卡在哪、又该怎么用",
    titleEn: "Explore RL in Latent Space",
    summaryZh:
      "跨问答、视觉推理、COCO 看图、文生图、世界模型和 3D 机器人跑完 50 多组对照实验后，把「为什么去潜空间、直接跑为什么会崩、怎么验证模型没在装思考、算力到底该怎么扩」四个问题讲透。",
    summaryEn:
      "Across 50+ controlled runs in QA, vision, text-to-image, world models, and 3D robotics, we unpack why continuous latent RL silently breaks, how to catch fake thinking for free, and why parallel search beats serial depth.",
    cover: {
      type: "image",
      src: "assets/rl_blog/fig_rl_04_serial_vs_parallel_scaling.png",
      badgeZh: "交互式长文 · 50+ 组跨模态实测",
      badgeEn: "Interactive Essay · 50+ Cross-Modal Runs"
    },
    kpis: [
      {
        value: "101.3 CIDEr",
        tone: "blue",
        labelZh: "COCO 图像描述，4 步流形内隐思考（置零掉 3.8 分）",
        labelEn: "COCO captioning with 4 latent steps (−3.8 when zeroed)"
      },
      {
        value: "56.2% → 72.9%",
        tone: "green",
        labelZh: "文生图潜空间搜索（N=8，无需外置奖励模型）",
        labelEn: "Text-to-image latent search (N=8, no external RM)"
      },
      {
        value: "3.05× Faster",
        tone: "terra",
        labelZh: "7B 通用问答反超 24-token CoT（+3.2% OOD）",
        labelEn: "7B QA beats 24-token CoT (+3.2% OOD)"
      }
    ]
  }
];
