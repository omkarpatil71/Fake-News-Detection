import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import string
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# read data
Real=pd.read_csv("C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/True.csv")
fake=pd.read_csv("C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/Fake.csv")

# print(Real, "/n", fake)

# labeling data
Real['Lable']=1
fake['Lable']=0

df=pd.concat([Real,fake])
# print(df)
# print(df.isnull().sum())

# removing punctuations and converting text to lowercase
df['text']=df['text'].str.lower()

df['text'] = df['text'].apply(lambda x: x.translate(str.maketrans('', '', string.punctuation)))

# remove stopwords like 'and, is, or' etc
stop_words = set(stopwords.words('english'))
df['text'] = df['text'].apply(lambda x: ' '.join([word for word in x.split() if word not in stop_words]))
# print(df['text'])

# training-testing

x_train, x_test, y_train, y_test=train_test_split(df['text'], df['Lable'], train_size=0.7, test_size=0.3, random_state=100)

# vectorize
vectorize = TfidfVectorizer()
x_train_vec = vectorize.fit_transform(x_train)
x_test_vec = vectorize.transform(x_test)

# model
model=LogisticRegression()
model.fit(x_train_vec, y_train)

y_pred=model.predict(x_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:/n", confusion_matrix(y_test, y_pred))
print("/nClassification Report:/n", classification_report(y_test, y_pred))

# saving vectorize and model using joblib
import joblib

joblib.dump(model, 'C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/logistic_model.pkl')
joblib.dump(vectorize, 'C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/vectorize.pkl')