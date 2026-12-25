import math

STORAGE_EMBEDDING_DIM = 384


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


# 使用固定种子的稀疏随机投影将任意维度向量投影到标准存储维度并归一化
def adapt_embedding(input_vec: list[float], target_dim: int = STORAGE_EMBEDDING_DIM) -> list[float]:
    if len(input_vec) == target_dim:
        return l2_normalize(list(input_vec))
    result = [0.0] * target_dim
    mask64 = (1 << 64) - 1
    for idx, value in enumerate(input_vec):
        for seed in range(3):
            h = ((idx * 0x9E3779B97F4A7C15) + ((seed + 1) * 0xD1B54A32D192ED03)) & mask64
            h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask64
            h = (h ^ (h >> 31)) & mask64
            bucket = (h >> 1) % target_dim
            if (h & 1) == 0:
                result[bucket] += value
            else:
                result[bucket] -= value
    return l2_normalize(result)
