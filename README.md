# 烟草文本情感预测系统

基于PaddlePaddle BERT模型的烟草行业文本情感分析工具，带有Streamlit可视化界面。

## 功能特性

- **单文本预测**：输入单条烟草相关文本，预测情感倾向（消极/中性/积极）并展示置信度
- **批量预测**：支持上传TXT、CSV或Excel文件，批量分析文本情感并导出结果
- **可视化展示**：包含情感分布饼图和情感词云
- **用户友好**：界面简洁易用，适配新手操作

## 环境要求

- 操作系统: Windows/Linux/macOS
- Python版本: 3.7+
- 包管理器: Conda (推荐) 或 pip

## 安装步骤

### 方法一：使用 Conda（推荐）

1. **创建并激活虚拟环境**
   ```bash
   conda create -n paddle_env python=3.7 -y
   conda activate paddle_env
   ```

2. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

### 方法二：使用 pip

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

## 准备模型

- 请将训练好的BERT模型放置在 `./bert_tobacco_sentiment` 目录下
- 模型目录应包含以下文件：
  - `model_state.pdparams`
  - `config.json`
  - `tokenizer_config.json`
  - `vocab.txt`

## 启动应用

```bash
streamlit run app.py
```

## 使用说明

### 单文本预测
1. 在左侧"单文本预测"标签页中输入烟草相关文本
2. 点击"预测情感"按钮
3. 查看预测结果、置信度和情感得分详情

### 批量预测
1. 在右侧"批量预测"标签页中上传包含文本的文件
   - TXT文件：每行一条文本
   - CSV/Excel文件：需包含名为"text"的列
   - 支持格式：TXT、CSV、XLSX、XLS
2. 点击"批量预测"按钮
3. 查看分析结果和性能信息
4. 点击"下载XLSX结果"按钮导出分析结果
5. 查看情感分布饼图
6. 查看各情感类别的词云可视化

## 模型说明

- 模型基于PaddlePaddle的BERT预训练模型
- 针对烟草行业文本进行了微调
- 支持三分类情感预测：消极、中性、积极

## 注意事项

- 首次运行时，Streamlit会自动下载所需的依赖
- 模型预测速度取决于设备性能，批量预测大量文本时可能需要较长时间
- 如遇到内存不足问题，建议减少批量处理的文本数量
- 词云生成可能需要一定时间，请耐心等待

## 错误处理

- 系统会自动处理空文本和格式错误的情况
- 批量预测时会跳过错误文本并继续处理其他文本
- 所有错误信息会在界面上显示，便于用户排查问题

## 文件结构

```
chyc_sentiment/
├── app.py                # Streamlit应用主文件
├── sentiment_analyzer.py # 情感分析核心逻辑
├── requirements.txt      # 依赖库列表
├── domain_keywords.json  # 领域关键词配置
├── bert_tobacco_sentiment/  # BERT模型目录
│   ├── model_state.pdparams
│   ├── config.json
│   ├── tokenizer_config.json
│   └── vocab.txt
└── README.md             # 项目说明文档
```
