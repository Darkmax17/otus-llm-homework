
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    """Один слой причинного Self-Attention."""

    def __init__(self, embedding_dim: int):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size, seq_length, embedding_dim = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Вычисляем оценки внимания
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / (embedding_dim ** 0.5)

        # Запрещаем смотреть на будущие токены
        mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        # Softmax
        attention_weights = torch.softmax(scores, dim=-1)

        # Применяем веса к Value
        attention_output = torch.matmul(attention_weights, v)

        return self.output(attention_output)


class SimpleTransformer(nn.Module):
    """Простая языковая модель на одном слое Attention."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.attention = SelfAttention(embedding_dim)

        self.layer_norm = nn.LayerNorm(embedding_dim)

        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:

        # Эмбеддинг токенов
        x = self.embedding(input_ids)

        # Self-Attention с остаточным соединением
        attention_output = self.attention(x)
        x = self.layer_norm(x + attention_output)

        # Берём последний токен последовательности
        last_token = x[:, -1, :]

        # Предсказываем следующий токен
        logits = self.output_layer(last_token)

        return logits
