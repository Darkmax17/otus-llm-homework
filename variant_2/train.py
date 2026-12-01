
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import SimpleTransformer


# 1. Подготавливаем собственный текстовый датасет
text = """
кот любит молоко
кот играет с мячом
кот спит дома
кот ест рыбу
кот гуляет в парке
кот любит рыбу
кот играет дома
кот спит на диване
кот ест молоко
кот гуляет по улице
кот любит молоко
кот играет с мячом
кот спит дома
кот ест рыбу
кот гуляет в парке
кот любит рыбу
кот играет дома
кот спит на диване
кот ест молоко
кот гуляет по улице
"""

# 2. Разбиваем текст на токены
tokens = text.lower().split()

# Создаём словарь уникальных слов
vocab = sorted(set(tokens))

# Сопоставляем каждому слову числовой индекс
word_to_id = {word: idx for idx, word in enumerate(vocab)}

# Создаём обратный словарь
id_to_word = {idx: word for word, idx in word_to_id.items()}

# Преобразуем текст в последовательность индексов
token_ids = [word_to_id[token] for token in tokens]


# 3. Подготавливаем пары input и target
# seq_len = 5 означает:
# input содержит 4 токена, target — следующий токен

seq_len = 5

inputs = []
targets = []

for i in range(len(token_ids) - seq_len + 1):
    sequence = token_ids[i:i + seq_len]

    input_sequence = sequence[:-1]
    target_token = sequence[-1]

    inputs.append(input_sequence)
    targets.append(target_token)


# Преобразуем данные в тензоры PyTorch
X = torch.tensor(inputs, dtype=torch.long)
y = torch.tensor(targets, dtype=torch.long)


# Показываем информацию о датасете
print("Подготовка датасета завершена")
print(f"Количество токенов: {len(tokens)}")
print(f"Размер словаря: {len(vocab)}")
print(f"Количество обучающих пар: {len(X)}")

print("\nПример обучающей пары:")
print("Input:", [id_to_word[token_id] for token_id in X[0].tolist()])
print("Target:", id_to_word[y[0].item()])


# 4. Создаём DataLoader
dataset = TensorDataset(X, y)

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)


# 5. Создаём модель
torch.manual_seed(42)

device = torch.device("cpu")

model = SimpleTransformer(
    vocab_size=len(vocab),
    embedding_dim=32
).to(device)


# 6. Функция потерь и оптимизатор
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 7. Обучение модели на 15 эпохах
epochs = 15

print("\nНачало обучения модели:\n")

for epoch in range(epochs):

    model.train()

    total_loss = 0.0

    for batch_inputs, batch_targets in dataloader:

        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)

        # Обнуляем градиенты
        optimizer.zero_grad()

        # Получаем предсказание модели
        predictions = model(batch_inputs)

        # Вычисляем ошибку
        loss = criterion(predictions, batch_targets)

        # Обратное распространение ошибки
        loss.backward()

        # Обновляем веса модели
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {average_loss:.4f}"
    )


# 8. Сохраняем обученную модель и словари
model_path = Path(__file__).resolve().parent / "model.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "word_to_id": word_to_id,
        "id_to_word": id_to_word,
        "vocab_size": len(vocab),
        "embedding_dim": 32,
        "context_length": seq_len - 1
    },
    model_path
)

print("\nОбучение завершено!")
print(f"Модель сохранена: {model_path}")
