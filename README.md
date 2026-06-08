# 🎤 周杰伦声音复刻

用 RVC（Retrieval-based Voice Conversion）克隆周杰伦歌声，唱他写给别人的歌。

## 项目结构

```
周杰伦声音复刻/
├── dataset/
│   ├── jay_chou_vocals/      # 训练用干声片段（200-400 个 WAV）
│   └── jay_chou_songs/       # 原始提取的完整干声
├── target_songs/             # 目标歌曲（周杰伦写给别人的）
│   ├── 淘汰-陈奕迅/
│   │   ├── accompaniment.wav # 伴奏
│   │   ├── vocals_original.wav  # 原唱干声
│   │   └── vocals_converted.wav # 转换后干声
│   └── ...
├── model/                    # 训练好的 RVC 模型
│   ├── G_200.pth            # 模型权重
│   └── jay_chou_v2.index    # 特征索引
├── scripts/
│   └── preprocess.py         # 音频预处理脚本
├── output/                   # 最终成品
└── README.md
```

## 整体流程

```
收集周杰伦歌曲 → UVR提取干声 → 预处理切片 → 云端训练RVC → 下载模型
                                                          ↓
目标歌曲 → UVR提取原唱干声 → 本地RVC推理转换 → 混音 → 🎵成品
```

## 工具清单

| 工具 | 用途 | 平台 |
|------|------|------|
| **UVR v5.6** | 人声/伴奏分离 | Windows |
| **Audacity** | 音频编辑/混音 | Windows |
| **RVC WebUI** | 声音训练+推理 | AutoDL云端 + Windows本地 |
| **Python 3.12** | 预处理脚本 | Windows |

## 训练歌曲清单（25首）

| 类型 | 曲目 |
|------|------|
| 早期/情歌 | 安静、简单爱、星晴、黑色幽默、龙卷风 |
| 中国风 | 东风破、发如雪、青花瓷、千里之外 |
| 快歌/说唱 | 听妈妈的话、夜曲、爱在西元前 |
| 高音/力量型 | 搁浅、枫、一路向北、菊花台 |
| 中速温暖 | 晴天、七里香、稻香、彩虹、等你下课 |
| 补充 | 半岛铁盒、回到过去、给我一首歌的时间、蒲公英的约定、说好的幸福呢 |

## 目标歌曲清单（20首·周杰伦写给别人的歌）

| # | 歌名 | 原唱 | 
|----|------|------|
| 1 | 淘汰 | 陈奕迅 |
| 2 | 倒带 | 蔡依林 |
| 3 | 我爱的人 | 陈小春 |
| 4 | 如果你也听说 | 张惠妹 |
| 5 | 夏天的风 | 温岚 |
| 6 | 亲爱的，那不是爱情 | 张韶涵 |
| 7 | 小小 | 容祖儿 |
| 8 | 热带雨林 | S.H.E |
| 9 | 刀马旦 | 李玟 |
| 10 | 献世 | 陈小春 |
| 11 | 失忆 | 梁静茹 |
| 12 | 连名带姓 | 张惠妹 |
| 13 | 夏天 | 李玖哲 |
| 14 | 瓦解 | 南拳妈妈 |
| 15 | 说爱你 | 蔡依林 |
| 16 | 布拉格广场 | 蔡依林 |
| 17 | 候鸟 | S.H.E |
| 18 | 蜗牛 | 许茹芸 |
| 19 | 屋顶 | 温岚+周杰伦 |
| 20 | 自我催眠 | 罗志祥 |

## RVC 训练参数

| 参数 | 值 |
|------|-----|
| 版本 | RVC v2 |
| 采样率 | 40k |
| GPU | RTX 3090 (24GB) |
| Batch Size | 8-12 |
| Epochs | 200 |
| F0 方法 | RMVPE |
| 预计训练时间 | 1.5-3 小时 |
| 预计费用 | ~9 元 |

## RVC 推理参数

| 参数 | 推荐值 |
|------|--------|
| Index Rate | 0.6 |
| Filter Radius | 3 |
| RMS Mix Rate | 0.25 |
| Protect | 0.33 |
| F0 Method | RMVPE |

## 快速开始

### 1. 安装依赖
```bash
pip install pydub librosa soundfile numpy tqdm
```

### 2. UVR 提取干声
打开 UVR GUI，选择 MDX23C 模型，提取所有歌曲的人声

### 3. 预处理
```bash
python scripts/preprocess.py --input ./dataset/jay_chou_songs/ --output ./dataset/jay_chou_vocals/
```

### 4. 云端训练
上传 dataset 到 AutoDL，运行 RVC WebUI 训练

### 5. 本地推理
```bash
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git
python infer-web.py --port 6969
```

## 注意事项

- 女声歌曲（蔡依林/张惠妹等）推理前需降 2-5 个半音
- UVR 提取质量是最终效果的关键
- 训练完记得关 AutoDL 实例
- CPU 推理较慢，一首歌约 8-15 分钟
