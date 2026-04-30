import tensorflow as tf
from transformers import (
    TFBertForSequenceClassification,
    TFDistilBertForSequenceClassification,
    BertTokenizerFast,
    DistilBertTokenizerFast,
)


#wraps the HF model so keras gets a plain tensor back instead of a dataclass
class KerasSentimentModel(tf.keras.Model):
    def __init__(self, hf_model):
        super().__init__()
        self.hf = hf_model

    def call(self, inputs, training=False):
        out = self.hf(inputs, training=training)
        return out.logits


def load_bert():
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    hf_model = TFBertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )
    return KerasSentimentModel(hf_model), tokenizer


def load_distilbert():
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    hf_model = TFDistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )
    return KerasSentimentModel(hf_model), tokenizer
