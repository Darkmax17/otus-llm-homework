
from collections import defaultdict


class TestLLM:
    def __init__(self):
        # Словарь для хранения частоты следующих слов
        self.ngram_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Список предложений, на которых обучается модель
        self.train_data: list[str] = []

    def train(self, data: list[str]) -> None:
        """
        Обучает модель на текстовых предложениях.
        Считает, какое слово чаще всего встречается после каждого слова.
        """

        self.train_data = data
        self.ngram_counts.clear()

        # Перебираем все предложения
        for sentence in data:

            # Разбиваем предложение на отдельные слова
            words = sentence.lower().split()

            # Перебираем слова, кроме последнего
            for i in range(len(words) - 1):

                current_word = words[i]
                next_word = words[i + 1]

                # Увеличиваем счётчик следующего слова
                self.ngram_counts[current_word][next_word] += 1

    def predict_next_word(self, start_word: str) -> str:
        """
        Предсказывает наиболее частое следующее слово.
        """

        start_word = start_word.lower()

        # Проверяем, встречалось ли слово при обучении
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."

        next_words = self.ngram_counts[start_word]

        # Проверяем наличие следующих слов
        if not next_words:
            return "Нет данных для предсказания."

        # Выбираем самое часто встречающееся слово
        most_frequent = max(next_words, key=next_words.get)

        return most_frequent

    
# Обучающий датасет
data: list[str] = [
    "кот спит на диване",
    "кот ест рыбу",
    "кот играет с мячом",
    "кот спит на окне",
    "кот гуляет по улице",
    "кот ест молоко",
    "кот играет с мышкой",
    "кот спит в коробке",
    "кот смотрит в окно",
    "кот гуляет в парке"
]


# Создаём экземпляр модели
test_llm_model = TestLLM()

# Обучаем модель
test_llm_model.train(data)


# Проверяем предсказания
test_words = ["кот", "спит", "ест", "играет", "гуляет"]

print("\nРезультаты предсказаний:")

for word in test_words:
    prediction = test_llm_model.predict_next_word(word)
    print(f"Входное слово: '{word}'")
    print(f"Предсказанное следующее слово: '{prediction}'")
    print("-" * 40)


# Проверяем неизвестное слово
print("Проверка неизвестного слова:")
print(test_llm_model.predict_next_word("собака"))