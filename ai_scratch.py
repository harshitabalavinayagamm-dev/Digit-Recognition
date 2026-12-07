import streamlit as st
from sklearn.datasets import load_digits 
from sklearn.neural_network import MLPClassifier
st.title("Handwriiten Digit Recognition detector")
X,y=load_digits(return_X_y=True)
model=MLPClassifier(max_iter=1000)
model.fit(X[:1500],y[:1500])
st.metric("Accuracy",f"{model.score(X[1500:], y[1500:])*100:.0f}")
i=st.slider("Select a digit to test",1500,1796)
st.image(X[i].reshape(8,8),width=200,clamp=True)
st.success(f"AI says:{model.predict(X[i].reshape(1,-1))[0]} | Actual: {y[i]}")