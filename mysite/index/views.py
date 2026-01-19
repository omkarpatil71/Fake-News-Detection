from django.shortcuts import render, redirect
import joblib
# Create your views here.

model=joblib.load('C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/logistic_model.pkl')
vectorize=joblib.load('C:/Users/omkarpc/OneDrive/Desktop/python placements/Fake-news-detection/models/vectorize.pkl')

def index(request):
    if request.method == 'POST':
        text_data = request.POST.get('text_data', '')
        if text_data.strip():
            transformed = vectorize.transform([text_data])
            prediction = model.predict(transformed)[0]
            label = "Real" if prediction == 1 else "Fake"
            return render(request, 'index.html', {'label': label, 'text': text_data})
    
    return render(request, 'index.html')