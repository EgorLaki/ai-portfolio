from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import json
import math
import gradio as gr

CHAT_MODEL = "qwen3:4b"
EMBED_MODEL = "bge-m3"
MIN_SIMILARITY = 0.45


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


def ollama_request(endpoint, payload):
    request = Request(
        f"http://localhost:11434{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def get_embeddings(texts):
    result = ollama_request(
        "/api/embed",
        {"model": EMBED_MODEL, "input": texts},
    )
    return result["embeddings"]


def cosine_similarity(first, second):
    dot = sum(a * b for a, b in zip(first, second))
    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))

    if not first_length or not second_length:
        return 0.0

    return dot / (first_length * second_length)


instructions = load_instructions()
instruction_embeddings = None


def find_instruction(question):
    global instruction_embeddings

    if instruction_embeddings is None:
        texts = [
            f"{title}\n{body}"
            for title, body in instructions
        ]
        instruction_embeddings = get_embeddings(texts)

    question_embedding = get_embeddings([question])[0]
    question_lower = question.lower()

    assembly_hint = any(
        word in question_lower
        for word in ("похож", "замен", "вместо отсутств", "аналог", "нужного товара нет")
    )
    damage_hint = any(
        word in question_lower
        for word in ("поврежд", "дефект", "треснул", "треснула", "слом", "царап", "брак")
    )

    matches = []

    for (title, body), document_embedding in zip(
        instructions, instruction_embeddings
    ):
        score = cosine_similarity(question_embedding, document_embedding)
        ranking_score = score

        if title == "Сборка заказа" and assembly_hint:
            ranking_score += 0.20
        if title == "Повреждённый товар" and damage_hint:
            ranking_score += 0.20

        matches.append((ranking_score, score, title, body))

    _, score, title, body = max(matches)
    return title, body, score


def ask_model(question, title, instruction):
    prompt = (
        f"Вопрос пользователя: {question}\n\n"
        f"Инструкция «{title}»:\n{instruction}"
    )

    payload = {
        "model": CHAT_MODEL,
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

    result = ollama_request("/api/chat", payload)
    return result["message"]["content"]


def respond(message, history):
    try:
        result = find_instruction(message)

        if not result:
            return "Не нашёл подходящую инструкцию в базе."

        title, instruction, score = result

        if score < MIN_SIMILARITY:
            return "Не нашёл подходящую инструкцию в базе."

        answer = ask_model(message, title, instruction)
        quoted_instruction = "\n> ".join(instruction.splitlines())

        return (
            f"{answer}\n\n"
            f"Источник: {title} · сходство поиска: {score:.2f}\n\n"
            f"Основание — инструкция:\n> {quoted_instruction}"
        )

    except (URLError, TimeoutError, KeyError, json.JSONDecodeError):
        return "Не удалось связаться с Ollama. Проверь, что она запущена."

demo = gr.ChatInterface(
    fn=respond,
    title="Помощник по инструкциям склада",
    description="Отвечает по учебной базе процедур и указывает источник.",
    examples=[
        "Что делать, если при приемке не совпало количество?",
        "Что делать с поврежденным товаром?",
        "Можно ли заменить товар при сборке заказа?",
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)
