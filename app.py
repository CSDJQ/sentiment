import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import jieba
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import base64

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
    st.markdown("上传包含烟草相关文本的文件（包含'text'列），系统将批量预测情感并导出结果")
    
    # Initialize session state
    if 'uploaded_data' not in st.session_state:
        st.session_state.uploaded_data = None
    if 'results_df' not in st.session_state:
        st.session_state.results_df = None
    
    # 添加批处理大小选择
    batch_size = st.selectbox(
        "选择批处理大小：",
        options=[8, 16, 32, 64, 128],
        index=1,  # 默认选16
        help="数值越大处理越快，但占用内存越多。如果程序运行中崩溃，请减小此值。"
    )
    
    # File uploader
    uploaded_file = st.file_uploader(
        "请上传文件（支持TXT、CSV或Excel格式）：",
        type=["txt", "csv", "xlsx", "xls"]
    )
    
    if uploaded_file is not None:
        # Process file and store in session state
        if st.session_state.uploaded_data is None:
            try:
                if uploaded_file.name.endswith('.txt'):
                    # Read text file
                    texts = uploaded_file.read().decode('utf-8').split('\n')
                    # Remove empty lines
                    texts = [text.strip() for text in texts if text.strip()]
                    df = pd.DataFrame({"text": texts})
                elif uploaded_file.name.endswith('.csv'):
                    # Read CSV file
                    df = pd.read_csv(uploaded_file)
                    # Check if 'text' column exists
                    if 'text' not in df.columns:
                        st.error("CSV文件必须包含名为'text'的列")
                        st.stop()
                    texts = df['text'].tolist()
                else:
                    # Read Excel file
                    df = pd.read_excel(uploaded_file)
                    # Check if 'text' column exists
                    if 'text' not in df.columns:
                        st.error("Excel文件必须包含名为'text'的列")
                        st.stop()
                    texts = df['text'].tolist()
                
                # Store in session state
                st.session_state.uploaded_data = {
                    'texts': texts,
                    'df': df
                }
                
                st.success(f"成功读取 {len(texts)} 条文本")
            except Exception as e:
                st.error(f"文件处理错误：{str(e)}")
                st.stop()
        else:
            # Use stored data
            texts = st.session_state.uploaded_data['texts']
            df = st.session_state.uploaded_data['df']
            
            st.success(f"成功读取 {len(texts)} 条文本")
        
        # Predict button for batch
        if st.button("批量预测", key="predict_batch"):
            # 创建进度条和状态显示
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # 进度回调函数
            def update_progress(current_batch, total_batches):
                progress = current_batch / total_batches
                progress_bar.progress(progress)
                status_text.text(f"处理中：批次 {current_batch}/{total_batches}")
            
            try:
                with st.spinner(f"正在批量分析 {len(texts)} 条文本..."):
                    # 调用优化后的批量预测方法
                    results = analyzer.batch_predict(
                        texts, 
                        batch_size=batch_size,
                        progress_callback=update_progress
                    )
                
                # 清空进度显示
                progress_bar.empty()
                status_text.empty()
                
                # Create results DataFrame
                results_df = pd.DataFrame([
                    {
                        'text': r['text'],
                        'sentiment': r['sentiment'],
                        '消极得分': r['detailed_scores'].get('消极', 0),
                        '中性得分': r['detailed_scores'].get('中性', 0),
                        '积极得分': r['detailed_scores'].get('积极', 0)
                    }
                    for r in results
                ])
                
                # Store results in session state
                st.session_state.results_df = results_df
                
                # 显示性能信息
                valid_results = results_df[results_df['sentiment'] != '无效']
                st.info(f"分析完成！有效文本：{len(valid_results)}条，无效/空文本：{len(results_df) - len(valid_results)}条")
                
                # Export results as XLSX
                st.subheader("导出结果")
                
                # Create XLSX file in memory
                import io
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    results_df.to_excel(writer, index=False, sheet_name='预测结果')
                output.seek(0)
                
                # Download button
                st.download_button(
                    label="下载XLSX结果",
                    data=output,
                    file_name="sentiment_analysis_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
                
                # Function to generate word cloud
                def generate_wordcloud(texts, title, color):
                    # Combine all texts
                    all_text = ' '.join(texts)
                    
                    # Tokenize with jieba
                    words = jieba.cut(all_text)
                    words = [word for word in words if len(word) > 1]
                    word_freq = ' '.join(words)
                    
                    # Generate word cloud
                    wc = WordCloud(
                        font_path='simhei.ttf',  # Use Chinese font
                        background_color='white',
                        width=800,
                        height=600,
                        max_words=100,
                        colormap=color
                    ).generate(word_freq)
                    
                    # Convert to base64 for display in Streamlit
                    img = io.BytesIO()
                    plt.figure(figsize=(10, 8))
                    plt.imshow(wc, interpolation='bilinear')
                    # Remove title from word cloud image
                    plt.axis('off')
                    plt.tight_layout()
                    plt.savefig(img, format='png')
                    img.seek(0)
                    plt.close()
                    
                    return img
                
                # Visualizations
                st.subheader("情感分布")
                
                # 只对有效结果进行可视化
                if len(valid_results) > 0:
                    # Pie chart for sentiment distribution
                    sentiment_counts = valid_results['sentiment'].value_counts()
                    fig_pie = px.pie(
                        sentiment_counts,
                        values=sentiment_counts.values,
                        names=sentiment_counts.index,
                        color=sentiment_counts.index,
                        color_discrete_map={"消极": "#FF6B6B", "中性": "#4ECDC4", "积极": "#45B7D1", "无效": "#CCCCCC"},
                        title="情感分布饼图"
                    )
                    fig_pie.update_layout(
                        font=dict(size=14),
                        legend_title="情感类别"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                    # Word clouds for each sentiment
                    st.subheader("情感词云")
                    
                    # Get texts by sentiment
                    sentiment_texts = {}
                    for sentiment in ['积极', '消极', '中性']:
                        sentiment_texts[sentiment] = valid_results[valid_results['sentiment'] == sentiment]['text'].tolist()
                    
                    # Generate and display word clouds with loading spinner
                    with st.spinner("正在生成词云..."):
                        cols = st.columns(3)
                        color_maps = {"积极": "Greens", "消极": "Reds", "中性": "Blues"}
                        
                        for i, (sentiment, texts) in enumerate(sentiment_texts.items()):
                            if texts:
                                with cols[i]:
                                    st.markdown(f"<h5>{sentiment}词云</h5>", unsafe_allow_html=True)
                                    img = generate_wordcloud(texts, f"{sentiment}文本词云", color_maps[sentiment])
                                    st.image(img, use_column_width=True)
                            else:
                                with cols[i]:
                                    st.markdown(f"<h5>{sentiment}词云</h5>", unsafe_allow_html=True)
                                    st.info(f"没有{sentiment}文本可用于生成词云")
                else:
                    st.warning("没有有效的文本可用于可视化分析")
                
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f"批量预测过程中出错：{str(e)}")
                st.info("请尝试减小批处理大小后重试")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"+
    "© 从化区局烟草文本情感预测系统V1.0 | 基于PaddlePaddle BERT模型"+
    "</div>",
    unsafe_allow_html=True
)