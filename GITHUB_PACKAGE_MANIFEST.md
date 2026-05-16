# GitHub Package Manifest

This package contains the source code and documentation needed to publish the
current Mamba3 / PolyStrokeGraph curve extraction project to GitHub.

## Included

- Core Mamba3 curve extraction source files.
- PolyStrokeGraph v2 model, training, evaluation, and PBS scripts.
- Dataset splitting and LabelMe parsing utilities.
- Axis calibration and YOLO/OCR bridge utilities.
- Cluster and local training scripts.
- Requirements files.
- Project README, protocol notes, and selected reporting documents.
- Current English PPT and bilingual speech/report documents.

## Excluded

- Real and synthetic datasets.
- Model checkpoints and weights.
- Virtual environments.
- Python caches and IDE folders.
- Training output folders, visualization folders, and generated logs.
- Previous intermediate update ZIP files.

## Recommended Repository Layout

```text
.
├── README.md
├── requirements.txt
├── train.py
├── dataset.py
├── evaluate.py
├── 新版模型/
│   ├── polystrokegraph_net_v2.py
│   ├── train_polystrokegraph_v2.py
│   ├── evaluate_polystrokegraph.py
│   └── PolyStrokeGraph_v2_A40_query_refine_v9_blend.pbs
└── docs/
    ├── Curve_Extraction_Training_Process_EN.pptx
    ├── Curve_Extraction_Bilingual_Speech_Concise_Focused.docx
    └── 曲线提取模型训练迭代总结报告.docx
```

