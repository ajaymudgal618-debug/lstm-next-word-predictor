import streamlit as st
import numpy as np 
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

### load th model
model = load_model("next_word_predict.keras")

# load tokenozer
with open("tokenizer.pickle","rb") as handle:
    tokenizer= pickle.load(handle)

# function to predict next word
def predict_next_word(model, tokenizer, text , max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list)>= max_sequence_len-1:
        token_list = token_list[-(max_sequence_len-1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
        
    return None

# streamlit app
st.title("next word predictor")
input_text = st.text_input("enter your text here")

if st.button("predict next word"):
    max_sequence_len = model.input_shape[1]+1
    next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
    if next_word:
        st.write(f"next word is : {next_word}")
    else:
        st.write("could not predict the next word")