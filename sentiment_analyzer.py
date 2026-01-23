import pandas as pd
import numpy as np
import paddle
import json
import os
import jieba
import re
from paddlenlp.transformers import BertForSequenceClassification, BertTokenizer
from collections import Counter

class Config:
    MODEL_PATH = "./bert_tobacco_sentiment"
    DOMAIN_KEYWORDS_PATH = "./domain_keywords.json"
    NUM_CLASSES = 3
    MAX_SEQ_LEN = 128
    USE_GPU = paddle.is_compiled_with_cuda()

config = Config()

if config.USE_GPU:
    paddle.set_device("gpu")
else:
    paddle.set_device("cpu")

class TextPreprocessor:
    def __init__(self):
        jieba.initialize()
        
        self.tobacco_terms = {
            '缺烟': '缺货', '紧俏烟': '紧俏产品', '零包': '散包', '条烟': '条装卷烟',
            '包烟': '包装卷烟', '细支': '细支卷烟', '中支': '中支卷烟',
            '窜货': '跨区销售', '档位': '档位评级', '云pos': '云POS系统',
            '价签': '价格标签', '断货': '缺货', '滞销': '销售不畅', '畅销': '销售良好',
            '动销': '销售周转', '陈列': '商品摆放', '促销': '推广活动',
            '到店拜访': '上门拜访', '访销': '拜访销售', '客户经理': '客户代表',
            '订货会': '订货会议', '配送': '物流配送', '补货': '补充货源',
            '烟草公司': '烟草企业', '烟草局': '烟草部门', '烟草证': '烟草许可证',
            '批发价': '批发价格', '零售价': '零售价格', '指导价': '指导价格',
            '调拨': '调拨商品', '盘点': '库存清点', '库存': '货物库存'
        }
        
        self.sentiment_keywords = {
            "消极": [
                "延误", "缺货", "破损", "困惑", "延迟", "不足", "问题", "错误", "投诉",
                "缺烟", "窜货", "不满意", "困难", "麻烦", "差评", "断货", "滞销", "下降",
                "减少", "取消", "拒绝", "失败", "损失", "浪费", "混乱", "复杂", "昂贵",
                "涨价", "下跌", "违约", "违规", "处罚", "罚款", "警告", "批评", "指责",
                "抱怨", "失望", "愤怒", "不满意", "糟糕", "差劲", "不及时", "不处理",
                "难办", "难操作", "问题多", "体验差", "服务差", "态度差", "效率低"
            ],
            "积极": [
                "及时", "满意", "周到", "支持", "帮助", "解决", "快速", "专业", "充足",
                "到店拜访", "每月", "感谢", "优秀", "好评", "推荐", "畅销", "动销", "增长",
                "增加", "提高", "提升", "改进", "改善", "优化", "成功", "顺利", "便捷",
                "方便", "实惠", "便宜", "降价", "优惠", "奖励", "表扬", "称赞", "认可",
                "感谢", "满意", "高兴", "愉快", "很好", "不错", "优秀", "专业", "快速",
                "及时解决", "服务好", "态度好", "效率高", "体验好", "操作简单", "方便快捷"
            ],
            "中性": [
                "申请", "查询", "订货", "增加", "调整", "咨询", "反馈", "建议", "了解",
                "询问", "确认", "回复", "通知", "报告", "提交", "审核", "批准", "备案",
                "登记", "统计", "分析", "评估", "检查", "监督", "管理", "运营", "销售",
                "采购", "配送", "库存", "盘点", "陈列", "请问", "需要", "希望", "想要",
                "准备", "计划", "安排", "协调", "沟通", "讨论", "会议", "培训", "学习"
            ]
        }
        
        self._load_custom_dict()
        
    def _load_custom_dict(self):
        for term in self.tobacco_terms.keys():
            jieba.add_word(term, freq=1000)
        for sentiment_words in self.sentiment_keywords.values():
            for word in sentiment_words:
                jieba.add_word(word, freq=500)
        # Load custom dictionary if exists
        if os.path.exists('./custom_dict.txt'):
            jieba.load_userdict('./custom_dict.txt')
        
    def clean_text(self, text):
        if not text or pd.isna(text):
            return ""
        text = str(text)
        for term, standard in self.tobacco_terms.items():
            text = text.replace(term, standard)
        text = re.sub(r'[^\u4e00-\u9fa5，。！？；：、（）《》【】" "\n]', '', text)
        text = re.sub(r'\s+', ' ', text)
        words = text.split()
        cleaned_words = []
        for word in words:
            if len(word) > 1 or word in ['是', '的', '了', '在', '有', '和']:
                cleaned_words.append(word)
        return ' '.join(cleaned_words).strip()
        
    def tokenize(self, text):
        return jieba.lcut(text)

def init_predictor():
    preprocessor = TextPreprocessor()
    tokenizer = BertTokenizer.from_pretrained(config.MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(
        config.MODEL_PATH,
        num_classes=config.NUM_CLASSES
    )
    if os.path.exists(config.DOMAIN_KEYWORDS_PATH):
        with open(config.DOMAIN_KEYWORDS_PATH, 'r', encoding='utf-8') as f:
            domain_keywords = json.load(f)
        for term in domain_keywords['tobacco_terms']:
            tokenizer.add_tokens([term])
        for sentiment_words in domain_keywords['sentiment_keywords'].values():
            for word in sentiment_words:
                tokenizer.add_tokens([word])
        model.resize_token_embeddings(len(tokenizer))
    model.eval()
    return preprocessor, tokenizer, model

@paddle.no_grad()
def predict_single_text(text, preprocessor, tokenizer, model):
    cleaned_text = preprocessor.clean_text(text)
    if not cleaned_text:
        return {
            "原始文本": text,
            "清洗后文本": "",
            "预测标签": -1,
            "情感类别": "无效文本",
            "置信度": 0.0,
            "各类别置信度": {
                "中性(0)": 0.0,
                "积极(1)": 0.0,
                "消极(2)": 0.0
            }
        }
    encoded_input = tokenizer(
        text=cleaned_text,
        max_length=config.MAX_SEQ_LEN,
        padding="max_length",
        truncation=True,
        return_token_type_ids=True
    )
    input_ids = paddle.to_tensor([encoded_input["input_ids"]], dtype="int64")
    token_type_ids = paddle.to_tensor([encoded_input["token_type_ids"]], dtype="int64")
    logits = model(input_ids=input_ids, token_type_ids=token_type_ids)
    probs = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]
    pred_label = np.argmax(probs).item()
    confidence = probs[pred_label].item()
    sentiment_mapping = {0: "中性", 1: "积极", 2: "消极"}
    sentiment = sentiment_mapping.get(pred_label, "未知")
    result = {
        "原始文本": text,
        "清洗后文本": cleaned_text,
        "预测标签": pred_label,
        "情感类别": sentiment,
        "置信度": round(confidence, 4),
        "各类别置信度": {
            "中性(0)": round(probs[0].item(), 4),
            "积极(1)": round(probs[1].item(), 4),
            "消极(2)": round(probs[2].item(), 4)
        }
    }
    return result

@paddle.no_grad()
def predict_batch_texts(text_list, preprocessor, tokenizer, model, batch_size=8, progress_callback=None):
    """
    优化的批量预测函数 - 实现真正的批处理
    """
    all_results = []
    
    # 1. 预处理整个列表
    cleaned_texts = [preprocessor.clean_text(text) for text in text_list]
    
    # 过滤掉空文本，并记录有效索引
    valid_indices = []
    valid_texts = []
    for idx, (orig, cleaned) in enumerate(zip(text_list, cleaned_texts)):
        if cleaned:  # 非空文本
            valid_indices.append(idx)
            valid_texts.append(cleaned)
    
    # 如果全部是空文本，直接返回空结果
    if not valid_texts:
        return [{
            "原始文本": text,
            "清洗后文本": "",
            "预测标签": -1,
            "情感类别": "无效文本",
            "置信度": 0.0,
            "各类别置信度": {"中性(0)": 0.0, "积极(1)": 0.0, "消极(2)": 0.0}
        } for text in text_list]
    
    # 2. 批量推理
    batch_results = []
    total_batches = (len(valid_texts) + batch_size - 1) // batch_size
    
    for batch_idx in range(0, len(valid_texts), batch_size):
        batch_texts = valid_texts[batch_idx:batch_idx+batch_size]
        
        # 核心优化：一次性对整批文本编码
        encoded_inputs = tokenizer(
            batch_texts,
            max_length=config.MAX_SEQ_LEN,
            padding=True,  # 关键：动态padding，减少计算量
            truncation=True,
            return_token_type_ids=True,
            return_tensors='pd'  # 直接返回Paddle Tensor，避免多次转换
        )
        
        # 一次性模型前向计算
        logits = model(
            input_ids=encoded_inputs['input_ids'],
            token_type_ids=encoded_inputs['token_type_ids']
        )
        probs = paddle.nn.functional.softmax(logits, axis=-1).numpy()
        
        # 处理本批次结果
        for j in range(len(batch_texts)):
            prob = probs[j]
            pred_label = np.argmax(prob).item()
            confidence = prob[pred_label].item()
            sentiment_mapping = {0: "中性", 1: "积极", 2: "消极"}
            sentiment = sentiment_mapping.get(pred_label, "未知")
            
            batch_results.append({
                "原始文本": text_list[valid_indices[batch_idx+j]],  # 用原始索引获取原文本
                "清洗后文本": batch_texts[j],
                "预测标签": pred_label,
                "情感类别": sentiment,
                "置信度": round(confidence, 4),
                "各类别置信度": {
                    "中性(0)": round(prob[0].item(), 4),
                    "积极(1)": round(prob[1].item(), 4),
                    "消极(2)": round(prob[2].item(), 4)
                }
            })
        
        # 更新进度回调
        if progress_callback:
            current_batch = (batch_idx // batch_size) + 1
            progress_callback(current_batch, total_batches)
    
    # 3. 合并结果（包括无效文本）
    all_results = []
    result_idx = 0
    for idx, text in enumerate(text_list):
        if idx in valid_indices:
            all_results.append(batch_results[result_idx])
            result_idx += 1
        else:
            # 无效文本的占位结果
            all_results.append({
                "原始文本": text,
                "清洗后文本": "",
                "预测标签": -1,
                "情感类别": "无效文本",
                "置信度": 0.0,
                "各类别置信度": {"中性(0)": 0.0, "积极(1)": 0.0, "消极(2)": 0.0}
            })
    
    return all_results

def save_predict_results(results, save_path="./预测结果.xlsx"):
    df = pd.DataFrame(results)
    df["中性置信度"] = df["各类别置信度"].apply(lambda x: x["中性(0)"])
    df["积极置信度"] = df["各类别置信度"].apply(lambda x: x["积极(1)"])
    df["消极置信度"] = df["各类别置信度"].apply(lambda x: x["消极(2)"])
    df = df.drop(columns=["各类别置信度"])
    df.to_excel(save_path, index=False, encoding="utf-8")
    return df

class SentimentAnalyzer:
    def __init__(self):
        self.preprocessor, self.tokenizer, self.model = init_predictor()
        
    def predict(self, text):
        result = predict_single_text(text, self.preprocessor, self.tokenizer, self.model)
        sentiment = result["情感类别"]
        confidence = result["置信度"]
        detailed_scores = {
            "中性": result["各类别置信度"]["中性(0)"],
            "积极": result["各类别置信度"]["积极(1)"],
            "消极": result["各类别置信度"]["消极(2)"]
        }
        return sentiment, confidence, detailed_scores

    def batch_predict(self, texts, batch_size=8, progress_callback=None):
        """
        优化的批量预测方法
        """
        # 直接调用优化后的批量函数
        raw_results = predict_batch_texts(
            texts, 
            self.preprocessor, 
            self.tokenizer, 
            self.model,
            batch_size=batch_size,
            progress_callback=progress_callback
        )
        
        # 转换为前端需要的格式
        results = []
        for r in raw_results:
            if r["情感类别"] == "无效文本":
                results.append({
                    'text': r["原始文本"],
                    'sentiment': '无效',
                    'confidence': 0.0,
                    'detailed_scores': {'消极': 0.0, '中性': 0.0, '积极': 0.0}
                })
            else:
                results.append({
                    'text': r["原始文本"],
                    'sentiment': r["情感类别"],
                    'confidence': r["置信度"],
                    'detailed_scores': {
                        '消极': r["各类别置信度"]["消极(2)"],
                        '中性': r["各类别置信度"]["中性(0)"],
                        '积极': r["各类别置信度"]["积极(1)"]
                    }
                })
        
        return results

if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    test_text = "近期紧俏烟一直缺货，客户经理也不及时补货，对店铺影响很大"
    result = analyzer.predict(test_text)
    print(f"Test result: {result}")
    
    test_texts = [
        "客户经理服务很专业，补货很及时，非常满意！",
        "请问本月订货会的具体时间是什么时候？",
        "跨区销售问题未处理，造成库存积压，体验很差",
        "烟草证办理流程简单，工作人员态度很好",
        "细支烟动销很快，希望烟草公司能多配送一些",
        "",
        None,
        "价格标签摆放混乱，零售价格不统一，客户投诉多"
    ]
    batch_results = analyzer.batch_predict(test_texts)
    print(f"Batch results: {batch_results}")