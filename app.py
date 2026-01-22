import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page configuration
st.set_page_config(
    page_title="烟草文本情感预测",
    page_icon="🚬",
    layout="wide"
)

# Check if model directory exists
model_dir = "./bert_tobacco_sentiment"
if not os.path.exists(model_dir):
    st.error(f"错误：模型目录 '{model_dir}' 不存在")
    st.info("请按照README.md中的说明，将训练好的BERT模型放置在该目录下")
    st.stop()

# Check if required model files exist
required_files = ["model_state.pdparams", "config.json", "tokenizer_config.json", "vocab.txt"]
missing_files = []
for file in required_files:
    file_path = os.path.join(model_dir, file)
    if not os.path.exists(file_path):
        missing_files.append(file)

if missing_files:
    st.error(f"错误：缺少必要的模型文件：{', '.join(missing_files)}")
    st.info("请确保模型目录包含所有必要的文件：model_state.pdparams、config.json、tokenizer_config.json、vocab.txt")
    st.stop()

# Initialize the sentiment analyzer
@st.cache_resource
def get_analyzer():
    from sentiment_analyzer import SentimentAnalyzer
    return SentimentAnalyzer()

# Try to initialize analyzer
try:
    analyzer = get_analyzer()
except Exception as e:
    st.error(f"初始化模型时出错：{str(e)}")
    st.info("请检查模型文件是否完整且格式正确")
    st.stop()

# Title and introduction
st.title("烟草文本情感预测系统")
st.markdown("基于PaddlePaddle BERT模型的烟草行业文本情感分析工具")

# Create tabs
tab1, tab2 = st.tabs(["单文本预测", "批量预测"])

# Tab 1: Single text prediction
with tab1:
    st.subheader("单文本情感分析")
    st.markdown("输入烟草相关文本，系统将预测其情感倾向并展示置信度")
    
    # Text input
    user_input = st.text_area(
        "请输入文本：",
        height=150,
        placeholder="例如：烟草公司的服务很周到，客户经理经常上门拜访了解需求。"
    )
    
    # Predict button
    if st.button("预测情感", key="predict_single"):
        if user_input.strip():
            with st.spinner("分析中..."):
                sentiment, confidence, detailed_scores = analyzer.predict(user_input)
            
            # Display results
            st.success(f"预测结果：{sentiment}")
            st.info(f"置信度：{confidence:.4f}")
            
            # Detailed scores
            st.subheader("情感得分详情")
            scores_df = pd.DataFrame(
                list(detailed_scores.items()),
                columns=["情感", "得分"]
            )
            
            # Create bar chart for detailed scores
            fig = px.bar(
                scores_df,
                x="情感",
                y="得分",
                color="情感",
                color_discrete_map={"消极": "#FF6B6B", "中性": "#4ECDC4", "积极": "#45B7D1"},
                range_y=[0, 1],
                title="各情感类别得分"
            )
            fig.update_layout(
                xaxis_title="情感类别",
                yaxis_title="得分",
                font=dict(size=14)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("请输入文本后再进行预测")

# Tab 2: Batch prediction
with tab2:
    st.subheader("批量文本情感分析")
    st.markdown("上传包含烟草相关文本的文件，系统将批量预测情感并导出结果")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "请上传文件（支持TXT或Excel格式）：",
        type=["txt", "xlsx", "xls"]
    )
    
    if uploaded_file is not None:
        # Read file based on type
        try:
            if uploaded_file.name.endswith('.txt'):
                # Read text file
                texts = uploaded_file.read().decode('utf-8').split('\n')
                # Remove empty lines
                texts = [text.strip() for text in texts if text.strip()]
                df = pd.DataFrame({"text": texts})
            else:
                # Read Excel file
                df = pd.read_excel(uploaded_file)
                # Check if 'text' column exists
                if 'text' not in df.columns:
                    st.error("Excel文件必须包含名为'text'的列")
                    st.stop()
                texts = df['text'].tolist()
            
            st.success(f"成功读取 {len(texts)} 条文本")
            
            # Show sample texts
            st.subheader("文本预览")
            st.dataframe(df.head(), use_container_width=True)
            
            # Predict button for batch
            if st.button("批量预测", key="predict_batch"):
                with st.spinner(f"正在分析 {len(texts)} 条文本..."):
                    results = analyzer.batch_predict(texts)
                
                # Create results DataFrame
                results_df = pd.DataFrame([
                    {
                        'text': r['text'],
                        'sentiment': r['sentiment'],
                        'confidence': r['confidence'],
                        '消极得分': r['detailed_scores'].get('消极', 0),
                        '中性得分': r['detailed_scores'].get('中性', 0),
                        '积极得分': r['detailed_scores'].get('积极', 0)
                    }
                    for r in results
                ])
                
                # Display results
                st.subheader("预测结果")
                st.dataframe(results_df, use_container_width=True)
                
                # Visualizations
                st.subheader("情感分布")
                
                # Pie chart for sentiment distribution
                sentiment_counts = results_df['sentiment'].value_counts()
                fig_pie = px.pie(
                    sentiment_counts,
                    values=sentiment_counts.values,
                    names=sentiment_counts.index,
                    color=sentiment_counts.index,
                    color_discrete_map={"消极": "#FF6B6B", "中性": "#4ECDC4", "积极": "#45B7D1"},
                    title="情感分布饼图"
                )
                fig_pie.update_layout(
                    font=dict(size=14),
                    legend_title="情感类别"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
                
                # Confidence distribution
                st.subheader("置信度分布")
                fig_hist = px.histogram(
                    results_df,
                    x="confidence",
                    color="sentiment",
                    color_discrete_map={"消极": "#FF6B6B", "中性": "#4ECDC4", "积极": "#45B7D1"},
                    nbins=20,
                    title="置信度分布直方图"
                )
                fig_hist.update_layout(
                    xaxis_title="置信度",
                    yaxis_title="数量",
                    font=dict(size=14)
                )
                st.plotly_chart(fig_hist, use_container_width=True)
                
                # Export results
                st.subheader("导出结果")
                
                # Convert to CSV
                csv = results_df.to_csv(index=False, encoding='utf-8-sig')
                
                # Download button
                st.download_button(
                    label="下载CSV结果",
                    data=csv,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"文件处理错误：{str(e)}")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"+
    "© 2026 烟草文本情感预测系统 | 基于PaddlePaddle BERT模型"+
    "</div>",
    unsafe_allow_html=True
)
