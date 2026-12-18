# TransformerNLP: BERT vs. DistilBERT

This project asks a simple question: if you make an AI model smaller and faster, how much accuracy do you give up? I trained two language models, BERT and a smaller version called DistilBERT, to decide whether a movie review is positive or negative, then compared them. The smaller one was about 1 point less accurate (91.4% vs. 92.4%) but 39% smaller and about twice as fast to train.

---

Fine tunes BERT and DistilBERT on the IMDB movie review dataset for binary sentiment classification. Compares both models across accuracy, F1, parameter count, and training time.

Tested on: Apple Mac mini M4, 10-core CPU/GPU, 16 GB unified memory

https://github.com/fonseca04Lenin/TransformerNLP

#How to run

```bash
pip install -r requirements.txt
python3 main.py
```
