from transformers import pipeline
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt

# model_path = "models/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english/snapshots/714eb0fa89d2f80546fda750413ed43d93601a13"
model = pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

def analyze_review(input):
    result=model(input)
    return result[0]['label']



def read_reviews_and_analyze_sentiment(file_object):
    df=pd.read_excel(file_object)

    if "Reviews" not in df.columns:
        raise ValueError("Excel file doesnt contain column 'Reviews'")

    df["Sentiment"] = df["Reviews"].apply(analyze_review)

    plt=create_chart(df)
    return df, plt

def create_chart(df):
    # Count occurrences of each sentiment
    sentiment_counts = df["Sentiment"].value_counts()

    # Plot pie chart
    plt.figure(figsize=(6, 6))
    plt.pie(
        sentiment_counts,
        labels=sentiment_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        shadow=True
    )
    plt.title("Sentiment Distribution")
    return plt


# print(read_reviews_and_analyze_sentiment("D:\projects\python\Sentiment-Analyzer\Files\sample_file.xlsx"))

gr.close_all()
demo=gr.Interface(fn=read_reviews_and_analyze_sentiment,
                  inputs=[gr.File(file_types=['.xlsx'], label="Enter the text to analyze")],
                  outputs=[gr.Dataframe(label="Your analyzed text"), gr.Plot(label="Sentiment Analysis")],
                  title="@GenAI Project: SENTIMENT ANALYZER",
                  description = "THIS APPLICATION WILL BE USED TO PERFORM SENTIMENT ANALYZE ON THE FILE"
                  )

demo.launch()
