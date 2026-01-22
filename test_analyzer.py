#!/usr/bin/env python3
# Test script for sentiment analyzer

from sentiment_analyzer import SentimentAnalyzer

# Test cases
test_texts = [
    "烟草公司的服务很周到，客户经理经常上门拜访了解需求。",
    "最近烟草供应不足，很多畅销品牌都断货了。",
    "请问如何提高烟草零售档位？",
    "烟草局的审批流程太复杂，效率低下。",
    "新到的细支卷烟很受顾客欢迎，销量很好。"
]

print("Testing sentiment analyzer...")
print("=" * 60)

# Initialize analyzer
try:
    analyzer = SentimentAnalyzer()
    print("✓ SentimentAnalyzer initialized successfully")
except Exception as e:
    print(f"✗ Failed to initialize SentimentAnalyzer: {e}")
    exit(1)

# Test each text
for i, text in enumerate(test_texts, 1):
    print(f"\nTest {i}: {text}")
    print("-" * 60)
    
    try:
        sentiment, confidence, detailed_scores = analyzer.predict(text)
        print(f"✓ Prediction successful")
        print(f"  Sentiment: {sentiment}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Detailed scores:")
        for label, score in detailed_scores.items():
            print(f"    {label}: {score:.4f}")
    except Exception as e:
        print(f"✗ Prediction failed: {e}")

print("\n" + "=" * 60)
print("Test completed!")
