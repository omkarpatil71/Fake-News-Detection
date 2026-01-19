import joblib 

model=joblib.load('C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/logistic_model.pkl')
vectorize=joblib.load('C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/vectorize.pkl')


text=["""Meghalaya honeymoon murder: Sonam, Raj sought to shift blame during questioning, investigators say
On Wednesday, a district and sessions court in Meghalaya sent Sonam and four others to eight days in police custody after the police submitted that they needed to confront them with evidence and recreate the crime scene"""]

x_input=vectorize.transform(text)
prediction=model.predict(x_input)

print(prediction)