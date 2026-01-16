import pandas as pd
import numpy as np

data = pd.read_csv("/content/drive/MyDrive/new.csv")

data['text'] = data['text'].str.lower()

texts = data['text'].values
labels = data['label'].values

vocab = {}

for text in texts:
    for word in text.split():
        vocab[word] = vocab.get(word, 0) + 1

vocab = list(vocab.keys())
X = []

for text in texts:
    vec = []
    words = text.split()
    for word in vocab:
        vec.append(words.count(word))
    X.append(vec)

X = np.array(X)
unique_labels = list(set(labels))
label_to_index = {label: i for i, label in enumerate(unique_labels)}
y = np.array([label_to_index[label] for label in labels])

num_classes = len(unique_labels)
num_features = X.shape[1]

class_counts = np.zeros(num_classes)
word_counts = np.zeros((num_classes, num_features))

for i in range(len(X)):
    class_counts[y[i]] += 1
    word_counts[y[i]] += X[i]

class_prob = class_counts / len(X)
word_prob = (word_counts + 1) / (word_counts.sum(axis=1, keepdims=True) + num_features)
def predict(text):
    vec = np.array([text.split().count(word) for word in vocab])
    scores = []

    for i in range(num_classes):
        score = np.log(class_prob[i]) + np.sum(vec * np.log(word_prob[i]))
        scores.append(score)

    return unique_labels[np.argmax(scores)]

correct = 0

for i in range(len(texts)):
    if predict(texts[i]) == labels[i]:
        correct += 1

accuracy = correct / len(texts) * 100
print("Accuracy:", accuracy)

print(predict("AI is growing fast"))
