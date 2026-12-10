from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import json

MODEL = "qwen3:4b"

RULES = {
    "приёмка товара": ["приемк", "приёмк", "наклад", "артикул",
                       "колич", "упаков", "расхожд"],
    "сборка заказа": ["сборк", "заказ", "ячейк", "замен",
                      "старш", "позици"],
    "повреждённый товар": ["поврежд", "брак", "качеств",
                           "остат", "годн"],
}


def load_instructions():
    text = Path(__file__).with_name("procedures.md").read_text(
        encoding="utf-8"
    )
    instructions = []
    title = None
    body = []

    for line in text.splitlines():
        if line.startswith("## "):
            if title:
                instructions.append((title, "\n".join(body).strip()))
            title = line[3:].strip()
            body = []
        elif title:
            body.append(line)

    if title:
        instructions.append((title, "\n".join(body).strip()))

    return instructions


def find_instruction(question, instructions):
    question = question.lower()
    matches = []

    for title, body in instructions:
        keywords = RULES.get(title.lower(), [])
        score = sum(1 for word in keywords if word in question)

        if score:
            matches.append((score, title, body))

    if not matches:
        return None

    matches.sort(reverse=True)
    _, title, body = matches[0]
    return title, body


def ask_model(question, title, instruction):
    prompt = (
        f"Вопрос пользователя: {question}\n\n"
        f"Инструкция «{title}»:\n{instruction}"
    )

    payload = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты помощник по учебным инструкциям склада. "
                    "Отвечай кратко по-русски и только на основании "
                    "переданной инструкции. Не придумывай правила. "
                    "Если ответа в инструкции нет, так и скажи."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }

    request = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["message"]["content"]


instructions = load_instructions()
print("Помощник по инструкциям. Для выхода введи: выход")

while True:
    question = input("\nТы: ").strip()

    if question.lower() == "выход":
        break

    result = find_instruction(question, instructions)

    if not result:
        print("\nНе нашёл подходящую инструкцию в базе.")
        continue

    title, instruction = result
    print(f"\nИсточник: {title}")

    try:
        answer = ask_model(question, title, instruction)
        print(f"Ответ: {answer}")
    except (URLError, TimeoutError, KeyError, json.JSONDecodeError):
        print(
            "\nНе удалось связаться с Ollama. "
            "Проверь, что Ollama запущен и модель загружена."
        )