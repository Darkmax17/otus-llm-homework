
from pathlib import Path

import torch

from model import SimpleTransformer


# 1. Определяем устройство
device = torch.device("cpu")

# 2. Загружаем обученную модель
model_path = Path(__file__).resolve().parent / "model.pt"

checkpoint = torch.load(model_path, map_location=device)

# 3. Загружаем словари
word_to_id = checkpoint["word_to_id"]
id_to_word = checkpoint["id_to_word"]

# 4. Создаём архитектуру модели
model = SimpleTransformer(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"]
).to(device)

# Загружаем обученные веса
model.load_state_dict(checkpoint["model_state_dict"])

# Переводим модель в режим генерации
model.eval()


def generate_text(
    start_text: str,
    total_length: int = 40
) -> str:
    """
    Генерирует текст заданной длины.
    Начальная последовательность включается в итоговый текст.
    """

    # Разбиваем начальный текст на токены
    start_tokens = start_text.lower().split()

    if not start_tokens:
        raise ValueError("Начальная последовательность не должна быть пустой.")

    # Проверяем наличие слов в словаре
    for word in start_tokens:
        if word not in word_to_id:
            raise ValueError(f"Слово '{word}' отсутствует в словаре.")

    if len(start_tokens) > total_length:
        raise ValueError("Начальная последовательность длиннее итогового текста.")

    # Преобразуем слова в индексы
    generated_ids = [
        word_to_id[word] for word in start_tokens
    ]

    # Генерируем текст до 40 токенов
    with torch.no_grad():

        while len(generated_ids) < total_length:

            # Используем последние токены как контекст
            context = generated_ids[-checkpoint["context_length"]:]

            input_ids = torch.tensor(
                [context],
                dtype=torch.long,
                device=device
            )

            # Получаем оценки следующего токена
            logits = model(input_ids)

            # Преобразуем оценки в вероятности
            probabilities = torch.softmax(logits, dim=-1)

            # Выбираем наиболее вероятный токен
            next_token_id = torch.argmax(
                probabilities,
                dim=-1
            ).item()

            generated_ids.append(next_token_id)

    # Преобразуем индексы обратно в слова
    generated_words = [
        id_to_word[token_id]
        for token_id in generated_ids
    ]

    return " ".join(generated_words)


# 5. Генерируем текст
start_text = "кот любит молоко кот"

generated_text = generate_text(
    start_text=start_text,
    total_length=40
)
start_tokens = start_text.lower().split()
generated_tokens = generated_text.split()

print("\nПредсказанный следующий токен:")
print(generated_tokens[len(start_tokens)])

# 6. Выводим результат
print("Начальная последовательность:")
print(start_text)

print("\nСгенерированный текст:")
print(generated_text)

print("\nКоличество токенов:", len(generated_text.split()))

print(
    "Проверка длины:",
    "УСПЕШНО" if len(generated_text.split()) == 40 else "ОШИБКА"
)