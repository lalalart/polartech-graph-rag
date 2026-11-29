"""Сопоставление названий из словаря с текстом без модели."""


def stems(name: str) -> list[str]:
    """Основы слов названия: «пусковое реле» -> ["пусков", "реле"]. Короткие слова остаются целиком."""
    return [word[:-2] if len(word) > 5 else word for word in name.lower().split()]


def mentioned(name: str, text: str) -> bool:
    """Название встречается в тексте с точностью до окончаний: «пускового реле» подходит для «пусковое реле»."""
    lowered = text.lower()
    return name.lower() in lowered or all(stem in lowered for stem in stems(name))


def find_names_loose(text: str, vocabulary: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Названия из словаря в тексте, в том числе в косвенных падежах. Пары (тип, название)."""
    return [(kind, name) for kind, names in vocabulary.items() for name in names if mentioned(name, text)]
