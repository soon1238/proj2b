import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("nextword_lstm_model.h5")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()

# numlines=10000

# df = pd.read_parquet("train-00000-of-00010.parquet", engine="pyarrow")
# corpus = df["text"].dropna().tolist()[:numlines]
# Get max sequence length from training (adjust if needed)
max_seq_len = 72  # Change this if your model expects a different length
# input_sequences = []
# for line in corpus:
#     token_list = tokenizer.texts_to_sequences([line])[0]
#     for i in range(1, len(token_list)):
#         n_gram_sequence = token_list[:i+1]
#         input_sequences.append(n_gram_sequence)

# max_seq_len = max([len(x) for x in input_sequences])
# input_sequences = pad_sequences(input_sequences, maxlen=max_seq_len, padding='pre')

st.title("Next Word Prediction (LSTM)")

user_input = st.text_input("Enter a sentence:")

if st.button("Predict Next Word"):
    # Preprocess input
    token_list = tokenizer.texts_to_sequences([user_input])[0]
    token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')
    # Predict
    predicted = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(predicted, axis=-1)[0]
    # Map index to word
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    next_word = index_word.get(predicted_index, "(unknown)")
    st.write("Predicted next word:", next_word)