import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from wordcloud import WordCloud

df = pd.read_csv('student_feedback.csv')

for col in ['Unnamed: 0', 'Student ID']:
    if col in df.columns:
        df = df.drop(columns=[col])

print("First 5 rows:")
print(df.head())
print("\nSummary statistics:")
print(df.describe())

numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
avg_ratings = df[numeric_cols].mean().sort_values(ascending=False)
print("\nAverage ratings per criterion:")
print(avg_ratings)

plt.figure(figsize=(10,6))
sns.barplot(x=avg_ratings.index, y=avg_ratings.values)
plt.xticks(rotation=45, ha='right')
plt.ylabel('Average Rating')
plt.title('Average Ratings per Course Criterion')
plt.tight_layout()
plt.savefig('average_ratings.png')
plt.show()

plt.figure(figsize=(12,8))
for i, col in enumerate(numeric_cols):
    plt.subplot(3,3,i+1)
    sns.histplot(df[col], bins=10, kde=False)
    plt.title(col)
plt.tight_layout()
plt.savefig('ratings_distribution.png')
plt.show()

corr = df[numeric_cols].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between Criteria')
plt.tight_layout()
plt.savefig('criteria_correlation.png')
plt.show()

if 'Feedback' in df.columns:
    df['Sentiment Score'] = df['Feedback'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

    def classify_sentiment(score):
        if score > 0.1:
            return 'Positive'
        elif score < -0.1:
            return 'Negative'
        else:
            return 'Neutral'

    df['Sentiment'] = df['Sentiment Score'].apply(classify_sentiment)
    sentiment_counts = df['Sentiment'].value_counts()

    plt.figure(figsize=(6,6))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('Sentiment Distribution')
    plt.savefig('sentiment_distribution.png')
    plt.show()

    text = " ".join(df['Feedback'].dropna())
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

    plt.figure(figsize=(10,6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud of Feedback')
    plt.savefig('feedback_wordcloud.png')
    plt.show()

df.to_csv('cleaned_feedback.csv', index=False)
print("\nCleaned data saved as 'cleaned_feedback.csv'")
