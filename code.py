# Install required libraries 
!pip install pyspark wordcloud



# Import libraries
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Create Spark Session
spark = SparkSession.builder.appName("SentimentMining").getOrCreate()

# Load dataset (CSV file)
df = spark.read.csv("inorbit_mall_5000_reviews_unique.csv", header=True, inferSchema=True)

# Show data
df.show(5)

# Import libraries
from pyspark.sql import SparkSession
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load dataset using pandas (simpler for your case)
df = pd.read_csv("inorbit_mall_5000_reviews_unique.csv")

# Separate positive and negative reviews
positive_reviews = df[df['label'] == 1]['comment']
negative_reviews = df[df['label'] == 0]['comment']

# Combine text
pos_text = " ".join(positive_reviews.astype(str)).lower()
neg_text = " ".join(negative_reviews.astype(str)).lower()

# Create WordClouds
pos_wc = WordCloud(width=800, height=400, background_color='white').generate(pos_text)
neg_wc = WordCloud(width=800, height=400, background_color='black').generate(neg_text)

# Display
plt.figure(figsize=(12,5))

# Positive WordCloud
plt.subplot(1,2,1)
plt.imshow(pos_wc, interpolation='bilinear')
plt.axis("off")
plt.title("Positive WordCloud")


# Negative WordCloud
plt.subplot(1,2,2)
plt.imshow(neg_wc, interpolation='bilinear')
plt.axis("off")
plt.title("Negative WordCloud")

plt.show()
