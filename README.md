# Lstm_project
Deep learning-based sentiment classification project using BiLSTM on the IMDB dataset. This repository contains the source code, environment configuration, and training documentation for reproducing the sentiment analysis experiment.
# Lstm_project

本仓库包含一个基于 BiLSTM（双向长短期记忆网络）的情感分类实验项目。该项目旨在通过处理 IMDB 数据集，实现对电影评论情感倾向（正面/负面）的自动分类。
# 1. 数据集准备 (Dataset Setup)
本项目使用 **IMDB Dataset** 进行模型训练与评估。由于数据集文件较大，请按照以下步骤获取：
1. **下载地址**：请前往 [Kaggle IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) 下载 `IMDB Dataset.csv`。
2. **存放位置**：下载完成后，请将 `IMDB Dataset.csv` 文件放置在项目根目录下（与 `lstm.py` 同级）。

# 2. 环境配置 (Dependencies)

本项目基于 Python 和 PyTorch 框架开发，运行前请确保已安装以下依赖：
* **Python 版本**: 3.8+
* **核心依赖库**:
  ```bash
  pip install torch pandas
  
# 3. 项目结构 (Project Structure)
lstm_project/
├── IMDB Dataset.csv    # 电影评论数据集 (需手动放入)
├── lstm.py             # 核心模型结构与训练流程代码
└── README.md           # 项目说明文档
# 4. 运行指南 (Usage)
确保数据集已放入根目录，并在终端中运行以下命令即可启动模型训练：
python lstm.py
运行说明：
代码会自动读取 IMDB Dataset.csv，将前 40,000 条数据作为训练集，后 10,000 条作为测试集。
模型共进行 20 个 Epoch 的训练，并在特定轮次输出训练集准确率。
训练结束，程序会自动进入评估模式，并输出最终在测试集上的准确率。

# 5. 核心逻辑说明
模型结构：使用 nn.Embedding 层进行词向量化，通过 nn.LSTM(bidirectional=True) 构建双向 LSTM 网络。
数据适配：自定义 IMDBDataset 类，将文本转换为字符编码向量，并使用 collate_fn 实现动态补全。
