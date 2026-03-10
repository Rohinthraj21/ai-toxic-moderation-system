import pickle

model = pickle.load(open("model/toxic_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

def predict_comment(text):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)

    if prediction == 1:
        return "Toxic Comment"
    else:
        return "Safe Comment"