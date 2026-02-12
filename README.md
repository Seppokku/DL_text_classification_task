# BBC Text Classification

## Постановка задачи
- **Цель:** по тексту новости предсказать её категорию.
- **Таргет:** `category` (классы: `business`, `entertainment`, `politics`, `sport`, `tech`).
- **Признаки:** `text` — полный текст новости.
- **Размер данных:** 2225 текстов; в каждом тексте более 10 слов.

## EDA (исследовательский анализ)
- Классы распределены равномерно: `sport` 511, `business` 510, `politics` 417, `tech` 401, `entertainment` 386.
- Построены распределения длины текстов по словам/символам и по классам.
- Выполнен частотный анализ токенов, лемм, биграмм и триграмм по корпусу и по классам; проверены стоп‑слова и их влияние.

## Baseline
Использованы `CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer` в комбинации с классическими моделями.

**Сравнение моделей (test):**

| Модель | Accuracy | F1-macro |
|---|---:|---:|
| Count + MultinomialNB | 0.9843 | 0.9840 |
| Count + LinearSVC | 0.9798 | 0.9793 |
| TF-IDF + LogisticRegression | 0.9798 | 0.9790 |
| Hashing + LinearSVC | 0.9798 | 0.9789 |
| TF-IDF + LinearSVC | 0.9798 | 0.9788 |
| TF-IDF + MultinomialNB | 0.9753 | 0.9743 |
| Count + LogisticRegression | 0.9708 | 0.9708 |
| Hashing + LogisticRegression | 0.9416 | 0.9398 |

**Лучшая базовая модель:** `CountVectorizer + MultinomialNB`  
`accuracy = 0.98`, `f1_macro = 0.98`

**Важности фич:** извлечены топ-токены для каждого класса (для NB через `feature_log_prob_`, для линейных моделей через `coef_`).

## Improvements
### 1) Отбор токенов (TF‑IDF + chi2)
Сравнение вариантов предобработки:

| Вариант | Accuracy | F1-macro |
|---|---:|---:|
| stopwords | 0.9730 | 0.9728 |
| stem | 0.9730 | 0.9728 |
| lemma | 0.9730 | 0.9728 |
| raw | 0.9730 | 0.9723 |

**Вывод:** отбор токенов не превосходит лучший baseline.

### 2) Модели «с нуля»
- **CNN:** `F1-macro = 0.9343`
- **LSTM:** `F1-macro = 0.3608` (значительное падение качества)

### 3) Готовые эмбеддинги (GloVe)
- Покрытие словаря: `19354/19999` токенов.
- **GloVe + GlobalMaxPooling:** `F1-macro = 0.8075`

### 4) Предобученные модели (Transformers)
Использована `distilbert-base-uncased`:
- `eval_accuracy = 0.9820`
- `eval_f1_macro = 0.9819`

**Вывод:** лучшие результаты остаются у классического baseline; DistilBERT даёт сравнимое качество, но требует больше ресурсов. Отбор токенов и GloVe не дали прироста относительно baseline.
